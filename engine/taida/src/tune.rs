//! Tuning the search's parameters by self-play: SPSA (simultaneous perturbation stochastic
//! approximation), as chess engines tune theirs.
//!
//! Each iteration perturbs every tuned parameter at once, up or down at random by its current
//! step `c_k`, and plays a pair of games on one layout (each side once with each color) between
//! the parameters moved up and those moved down. Every parameter then moves in the direction of
//! the side that scored better, by `a_k / c_k` times the score difference, from which the luck of
//! the reveals has been taken out (`reveal_luck`): the same direction on average, with less noise.
//! The steps shrink as the iterations go on (`c_k = c / k^0.101`, `a_k = a / (A + k)^0.602`), so
//! that the parameters settle. Iterations run on many threads at once, each reading the parameters
//! as they are.
//!
//! ```text
//! taida tune --net n.jnn --tune "rfp_margin=80:40:160:8,lmp_base=24:8:48:3" --iterations 20000
//! ```
//!
//! Each tuned parameter is `name=start:min:max:c_end`, `c_end` its perturbation at the end; the
//! learning rate at the end, `--r-end` (0.002 by default), is shared, as in fishtest.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use jieqi_core::Side;
use jieqi_engine_kit::cli::{option, parse};
use jieqi_engine_kit::lock;
use jieqi_engine_kit::rng::Rng;

use crate::nnue::Network;
use crate::search::{Params, available_threads};
use crate::selfplay::{Budget, Player, Starts, play_out};

/// One tuned parameter.
#[derive(Clone, Debug)]
struct Tuned {
    name: String,
    value: f64,
    min: f64,
    max: f64,
    c_end: f64,
}

/// Reads `name=start:min:max:c_end,...`.
fn parse_tuned(text: &str) -> Result<Vec<Tuned>, String> {
    let mut out = Vec::new();
    for item in text.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let bad = || format!("cannot read \"{item}\": name=start:min:max:c_end");
        let (name, spec) = item.split_once('=').ok_or_else(bad)?;
        let numbers: Vec<f64> = spec
            .split(':')
            .map(|v| v.trim().parse().map_err(|_| bad()))
            .collect::<Result<_, _>>()?;
        let [value, min, max, c_end] = numbers[..] else { return Err(bad()) };
        Params::default().set(name.trim(), 0)?;
        out.push(Tuned { name: name.trim().to_string(), value, min, max, c_end });
    }
    Ok(out)
}

/// The parameters with the tuned ones at `values`, rounded.
fn params_at(base: &Params, tuned: &[Tuned], values: &[f64]) -> Params {
    let mut params = *base;
    for (t, &v) in tuned.iter().zip(values) {
        let _ = params.set(&t.name, v.round() as i32);
    }
    params
}

/// The `tune` command.
pub fn tune_command(args: &[String]) -> Result<(), String> {
    let net = match option(args, "--net") {
        Some(path) => Arc::new(Network::load(path).map_err(|e| format!("{path}: {e}"))?),
        None => return Err("tune needs --net FILE".into()),
    };
    let tuned = parse_tuned(option(args, "--tune").ok_or("tune needs --tune")?)?;
    let base = Params::parse(option(args, "--params").unwrap_or(""))?;
    let iterations: u64 = parse(args, "--iterations", 10_000)?;
    let threads: usize = parse(args, "--threads", available_threads())?;
    let budget = match option(args, "--limit") {
        Some(text) => Budget::parse(text)?,
        None => Budget::Nodes(parse(args, "--nodes", 5000)?),
    };
    let r_end: f64 = parse(args, "--r-end", 0.002)?;
    let seed = option(args, "--seed").unwrap_or("tune").to_string();
    let starts = Starts::from_args(args)?;
    let max_plies: u32 = parse(args, "--max-plies", 600)?;
    let report_every: u64 = parse(args, "--report-every", 1000)?;

    let (alpha, gamma) = (0.602, 0.101);
    let n = iterations as f64;
    let big_a = 0.1 * n;
    // c and a such that c_k and a_k / c_k² reach c_end and r_end at the last iteration.
    let cs: Vec<f64> = tuned.iter().map(|t| t.c_end * n.powf(gamma)).collect();
    let a_s: Vec<f64> =
        tuned.iter().map(|t| r_end * t.c_end * t.c_end * (big_a + n).powf(alpha)).collect();

    let values = Mutex::new(tuned.iter().map(|t| t.value).collect::<Vec<f64>>());
    let next = AtomicU64::new(1);
    let done = AtomicU64::new(0);
    let start = Instant::now();
    eprintln!("tune: {} parameters, {iterations} iterations of two games, {budget:?}", tuned.len());

    let worker = |thread: usize| -> Result<(), String> {
        let mut players = [Player::new(net.clone(), 16), Player::new(net.clone(), 16)];
        let mut rng = Rng::new(0x5EED ^ thread as u64);
        loop {
            let k = next.fetch_add(1, Ordering::Relaxed);
            if k > iterations {
                return Ok(());
            }
            let kf = k as f64;
            let theta = lock(&values).clone();
            let flips: Vec<f64> =
                tuned.iter().map(|_| if rng.next_u64() & 1 == 1 { 1.0 } else { -1.0 }).collect();
            let c_k: Vec<f64> = cs.iter().map(|c| c / kf.powf(gamma)).collect();
            let plus: Vec<f64> = (0..tuned.len())
                .map(|i| (theta[i] + c_k[i] * flips[i]).clamp(tuned[i].min, tuned[i].max))
                .collect();
            let minus: Vec<f64> = (0..tuned.len())
                .map(|i| (theta[i] - c_k[i] * flips[i]).clamp(tuned[i].min, tuned[i].max))
                .collect();
            players[0].set_params(params_at(&base, &tuned, &plus));
            players[1].set_params(params_at(&base, &tuned, &minus));
            let game = format!("{seed}-{k}");
            let mut points = 0.0;
            for side in Side::ALL {
                let mut table = Starts::table(starts.as_ref(), &game)?;
                points += play_out(&mut players, side, &mut table, [budget; 2], max_plies, &net).1;
            }
            // The first player's points less the second's, over the two games.
            let result = 2.0 * (points - 1.0);
            {
                let mut v = lock(&values);
                for i in 0..tuned.len() {
                    let a_k = a_s[i] / (big_a + kf).powf(alpha);
                    let r_k = a_k / (c_k[i] * c_k[i]);
                    v[i] =
                        (v[i] + r_k * c_k[i] * result * flips[i]).clamp(tuned[i].min, tuned[i].max);
                }
            }
            let finished = done.fetch_add(1, Ordering::Relaxed) + 1;
            if finished.is_multiple_of(report_every) {
                let v = lock(&values).clone();
                let list: Vec<String> =
                    tuned.iter().zip(&v).map(|(t, x)| format!("{}={:.2}", t.name, x)).collect();
                eprintln!(
                    "tune: {finished} iterations, {:.0}s: {}",
                    start.elapsed().as_secs_f64(),
                    list.join(",")
                );
            }
        }
    };
    std::thread::scope(|scope| {
        let worker = &worker;
        let workers: Vec<_> = (0..threads.max(1)).map(|t| scope.spawn(move || worker(t))).collect();
        workers.into_iter().try_for_each(|w| w.join().expect("a tuning thread panicked"))
    })?;
    let v = values.into_inner().unwrap_or_else(|e| e.into_inner());
    let list: Vec<String> =
        tuned.iter().zip(&v).map(|(t, x)| format!("{}={}", t.name, x.round() as i32)).collect();
    let exact: Vec<String> =
        tuned.iter().zip(&v).map(|(t, x)| format!("{}={x:.2}", t.name)).collect();
    println!("{}", list.join(","));
    eprintln!("tune: finished in {:.0}s: {}", start.elapsed().as_secs_f64(), exact.join(","));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tuned_parameters_are_read() {
        let t = parse_tuned("rfp_margin=80:40:160:8, lmp_base=24:8:48:3").unwrap();
        assert_eq!(t.len(), 2);
        assert_eq!((t[0].value, t[0].min, t[0].max, t[0].c_end), (80.0, 40.0, 160.0, 8.0));
        assert!(parse_tuned("nothing=1:2:3:4").is_err());
        assert!(parse_tuned("rfp_margin=1:2").is_err());
        let p = params_at(&Params::default(), &t, &[71.6, 30.2]);
        assert_eq!((p.rfp_margin, p.lmp_base), (72, 30));
    }
}
