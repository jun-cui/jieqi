//! Tuning the search's parameters by self-play: SPSA (simultaneous perturbation stochastic
//! approximation), as chess engines tune theirs.
//!
//! Each iteration moves every tuned parameter at once, up or down at random by its current step
//! `c_k`, and plays a pair of games from one start (each side once with each color) between the
//! parameters moved one way and the same ones moved the other way. Every parameter then goes in
//! the direction of the side that scored better, by `a_k / c_k` times the score difference, from
//! which the luck of the reveals has been taken out ([`super::luck`]): the same direction on
//! average, with less noise. The steps shrink as the iterations go on (`c_k = c / k^0.101`,
//! `a_k = a / (A + k)^0.602`), so that the parameters settle. Iterations run on many threads at
//! once, each reading the parameters as they are.
//!
//! ```text
//! makojie-ab tune --net n.jnn --tune "rfp_margin=80:40:160:8,lmp_base=24:8:48:3" --iterations 20000
//! ```
//!
//! Each tuned parameter is `name=start:min:max:c_end`, `c_end` its step at the end; the learning
//! rate at the end, `--r-end` (0.002 by default), is shared, as in fishtest.

use std::sync::Mutex;
use std::time::Instant;

use jieqi_engine_kit::cli::{option, parse};
use jieqi_engine_kit::rng::Rng;
use jieqi_engine_kit::threads::{available_threads, lock, run_jobs};

use super::matches::{Budget, Contender, Match};
use super::starts::Starts;
use crate::nnue::Network;
use crate::search::Params;

/// How fast the steps `a_k` and `c_k` shrink, as SPSA recommends.
const ALPHA: f64 = 0.602;
const GAMMA: f64 = 0.101;

/// One tuned parameter.
#[derive(Clone, Debug)]
struct Tuned {
    name: String,
    /// Where it is now.
    value: f64,
    min: f64,
    max: f64,
    /// How far it is moved in the last iteration.
    c_end: f64,
}

impl Tuned {
    /// Where it is after a step, inside its range.
    fn moved(&self, step: f64) -> f64 {
        (self.value + step).clamp(self.min, self.max)
    }
}

/// Reads `name=start:min:max:c_end,...`.
fn parse_tuned(text: &str) -> Result<Vec<Tuned>, String> {
    let read = |item: &str| {
        let bad = || format!("cannot read \"{item}\": name=start:min:max:c_end");
        let (name, spec) = item.split_once('=').ok_or_else(bad)?;
        let numbers: Result<Vec<f64>, _> = spec.split(':').map(|v| v.trim().parse()).collect();
        let [value, min, max, c_end] = numbers.map_err(|_| bad())?[..] else { return Err(bad()) };
        let sound = [value, min, max, c_end].iter().all(|x| x.is_finite()) && min <= max;
        if !sound {
            return Err(bad());
        }
        Params::default().set(name.trim(), 0)?;
        Ok(Tuned { name: name.trim().to_string(), value, min, max, c_end })
    };
    text.split(',').map(str::trim).filter(|item| !item.is_empty()).map(read).collect()
}

/// A run of SPSA.
struct Spsa {
    tuned: Vec<Tuned>,
    /// The values of the parameters that are not tuned.
    base: Params,
    /// How many iterations there are, and how many are finished.
    iterations: u64,
    finished: u64,
    /// The learning rate at the end.
    r_end: f64,
}

impl Spsa {
    /// How far iteration `k`, the first being 1, moves a parameter, and how much of that it learns
    /// for each point of the score difference: `c_k`, and `a_k / c_k²`. They come to `c_end` and
    /// `r_end` at the last iteration.
    fn steps(&self, tuned: &Tuned, k: u64) -> (f64, f64) {
        let (n, k) = (self.iterations as f64, k as f64);
        let slowed = 0.1 * n;
        let c_k = tuned.c_end * (n / k).powf(GAMMA);
        let a_k = self.r_end * tuned.c_end.powi(2) * ((slowed + n) / (slowed + k)).powf(ALPHA);
        (c_k, a_k / c_k.powi(2))
    }

    /// The parameters iteration `k` tries: each tuned one moved the way its sign says, and rounded.
    fn trial(&self, k: u64, signs: impl Iterator<Item = f64>) -> Params {
        let mut params = self.base;
        for (tuned, sign) in self.tuned.iter().zip(signs) {
            let value = tuned.moved(self.steps(tuned, k).0 * sign);
            params.set(&tuned.name, value.round() as i32).expect("a parameter's name");
        }
        params
    }

    /// Learns from iteration `k`: the side moved by `signs` scored `difference` points more than
    /// the side moved the other way.
    fn learn(&mut self, k: u64, signs: &[f64], difference: f64) {
        let steps: Vec<_> = self.tuned.iter().map(|tuned| self.steps(tuned, k)).collect();
        for ((tuned, (c_k, r_k)), sign) in self.tuned.iter_mut().zip(steps).zip(signs) {
            tuned.value = tuned.moved(r_k * c_k * difference * sign);
        }
        self.finished += 1;
    }

    /// The tuned parameters as they are now, their values written by `format`.
    fn list(&self, format: impl Fn(f64) -> String) -> String {
        let items = self.tuned.iter().map(|t| format!("{}={}", t.name, format(t.value)));
        items.collect::<Vec<_>>().join(",")
    }
}

/// The `tune` command.
pub fn command(args: &[String]) -> Result<(), String> {
    let side = Contender {
        net: Network::open(option(args, "--net").ok_or("tune needs --net FILE")?)?,
        params: Params::parse(option(args, "--params").unwrap_or(""))?,
        budget: Budget::from_args(args, "")?.unwrap_or(Budget::Nodes(5000)),
        threads: 1,
        hash_mb: 16,
    };
    let spsa = Spsa {
        tuned: parse_tuned(option(args, "--tune").ok_or("tune needs --tune")?)?,
        base: side.params,
        iterations: parse(args, "--iterations", 10_000)?,
        finished: 0,
        r_end: parse(args, "--r-end", 0.002)?,
    };
    let games = Match {
        contenders: [side.clone(), side],
        starts: Starts::from_args(args)?,
        seed: option(args, "--seed").unwrap_or("tune").to_string(),
        max_plies: parse(args, "--max-plies", 600)?,
    };
    let threads = parse(args, "--threads", available_threads())?;
    let report_every: u64 = parse(args, "--report-every", 1000)?;

    let (iterations, start) = (spsa.iterations, Instant::now());
    eprintln!(
        "tune: {} parameters, {iterations} iterations of two games, {:?}",
        spsa.tuned.len(),
        games.contenders[0].budget
    );
    let spsa = Mutex::new(spsa);
    let begin = |thread| (games.players(), Rng::new(0x5EED ^ thread as u64));
    run_jobs(iterations, threads, begin, |(players, rng), index| {
        let k = index + 1;
        let signs: Vec<f64> = {
            let spsa = lock(&spsa);
            let up_or_down = |_| if rng.next_u64() & 1 == 1 { 1.0 } else { -1.0 };
            let signs: Vec<f64> = spsa.tuned.iter().map(up_or_down).collect();
            players[0].set_params(spsa.trial(k, signs.iter().copied()));
            players[1].set_params(spsa.trial(k, signs.iter().map(|sign| -sign)));
            signs
        };
        let points = games.play_pair(players, k)?.points;
        let mut spsa = lock(&spsa);
        // Of the two points there are, what one side has more than the other.
        spsa.learn(k, &signs, 2.0 * (points - 1.0));
        if spsa.finished.is_multiple_of(report_every) {
            let (seconds, now) = (start.elapsed().as_secs_f64(), spsa.list(|v| format!("{v:.2}")));
            eprintln!("tune: {} iterations, {seconds:.0}s: {now}", spsa.finished);
        }
        Ok::<_, String>(())
    })?;
    let spsa = lock(&spsa);
    println!("{}", spsa.list(|value| (value.round() as i32).to_string()));
    let (seconds, exact) = (start.elapsed().as_secs_f64(), spsa.list(|v| format!("{v:.2}")));
    eprintln!("tune: finished in {seconds:.0}s: {exact}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spsa(tuned: &str) -> Spsa {
        Spsa {
            tuned: parse_tuned(tuned).unwrap(),
            base: Params::default(),
            iterations: 1000,
            finished: 0,
            r_end: 0.002,
        }
    }

    #[test]
    fn tuned_parameters_are_read() {
        let t = parse_tuned("rfp_margin=80:40:160:8, lmp_base=24:8:48:3").unwrap();
        assert_eq!(t.len(), 2);
        assert_eq!((t[0].value, t[0].min, t[0].max, t[0].c_end), (80.0, 40.0, 160.0, 8.0));
        for bad in
            ["nothing=1:0:3:4", "rfp_margin=1:2", "rfp_margin=5:9:1:1", "rfp_margin=nan:1:9:1"]
        {
            assert!(parse_tuned(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn parameters_go_where_the_better_side_was() {
        let mut spsa = spsa("rfp_margin=80:40:160:8,lmp_base=24:8:25:3");
        // The steps shrink to what was asked for at the end.
        let (first, last) = (spsa.steps(&spsa.tuned[0], 1), spsa.steps(&spsa.tuned[0], 1000));
        assert!(first.0 > last.0 && first.1 > last.1);
        assert!((last.0 - 8.0).abs() < 1e-9 && (last.1 - 0.002).abs() < 1e-9);

        // One goes up and the other down, but for its limit.
        let up_down = [1.0, -1.0];
        let (one, other) =
            (spsa.trial(1000, up_down.into_iter()), spsa.trial(1000, [-1.0, 1.0].into_iter()));
        assert_eq!((one.rfp_margin, one.lmp_base), (88, 21));
        assert_eq!((other.rfp_margin, other.lmp_base), (72, 25));

        spsa.learn(1000, &up_down, 2.0);
        assert!(spsa.tuned[0].value > 80.0 && spsa.tuned[1].value < 24.0);
        let moved = spsa.list(|value| format!("{value:.3}"));
        assert_eq!(moved, "rfp_margin=80.032,lmp_base=23.988");
        spsa.learn(1000, &up_down, -2.0);
        assert_eq!(spsa.list(|value| format!("{value:.3}")), "rfp_margin=80.000,lmp_base=24.000");
        assert_eq!(spsa.finished, 2);
    }
}
