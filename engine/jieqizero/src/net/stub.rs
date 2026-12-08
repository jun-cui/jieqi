//! Evaluators without a network: the uniform one, which knows nothing, and a deterministic stand
//! in for a network, which tests and the bench search with.

use crate::encode::{GLOBALS, Inputs, MAX_EDGES, MAX_MOVES, POINTS, VALUES};
use crate::net::{Evaluator, Outputs};

/// Every move equally likely, every position even: the search plays by proven results alone.
pub struct Uniform;

impl Evaluator for Uniform {
    fn evaluate(&self, inputs: &Inputs, outputs: &mut Outputs) -> Result<(), String> {
        for i in 0..inputs.len {
            outputs.policy[i * MAX_MOVES..(i + 1) * MAX_MOVES].fill(0.0);
            outputs.values[i * MAX_MOVES * VALUES..(i + 1) * MAX_MOVES * VALUES].fill(0.5);
            outputs.wdl[i * 3..i * 3 + 3].copy_from_slice(&[0.25, 0.5, 0.25]);
            outputs.moves_left[i] = 60.0;
        }
        Ok(())
    }

    fn history(&self) -> usize {
        3
    }

    fn name(&self) -> (String, String) {
        ("00000000".into(), "uniform evaluator, no network".into())
    }
}

/// Outputs that look like a network's, made up from a hash of the input: deterministic, so that
/// the same search searches the same nodes, and different for every position, so that the
/// search has something to choose between.
pub struct Hashed;

fn mix(mut z: u64) -> u64 {
    z = (z ^ z >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ z >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ z >> 31
}

fn unit(z: u64) -> f32 {
    (z >> 40) as f32 / (1u64 << 24) as f32
}

impl Evaluator for Hashed {
    fn evaluate(&self, inputs: &Inputs, outputs: &mut Outputs) -> Result<(), String> {
        for i in 0..inputs.len {
            let mut h = 0x5151_u64;
            for &b in &inputs.cur[i * POINTS..(i + 1) * POINTS] {
                h = mix(h ^ u64::from(b));
            }
            for &g in &inputs.glob[i * GLOBALS..(i + 1) * GLOBALS] {
                h = mix(h ^ u64::from(g.to_bits()));
            }
            let edges = usize::from(inputs.counts[i * 2]);
            h = mix(h
                ^ edges as u64
                ^ inputs.edges[i * MAX_EDGES..i * MAX_EDGES + edges].len() as u64);
            let moves = usize::from(inputs.counts[i * 2 + 1]);
            for m in 0..moves {
                let k = i * MAX_MOVES + m;
                let z = mix(h ^ (u64::from(inputs.mfrom[k]) << 8 | u64::from(inputs.mto[k])));
                outputs.policy[k] = 3.0 * unit(z) - 1.5;
                for v in 0..VALUES {
                    outputs.values[k * VALUES + v] = 0.2 + 0.6 * unit(mix(z ^ v as u64));
                }
            }
            let (a, b) = (unit(mix(h ^ 1)), unit(mix(h ^ 2)));
            let win = 0.1 + 0.6 * a;
            let draw = (0.9 - win) * b;
            outputs.wdl[i * 3..i * 3 + 3].copy_from_slice(&[win, draw, 1.0 - win - draw]);
            outputs.moves_left[i] = 20.0 + 80.0 * unit(mix(h ^ 3));
        }
        Ok(())
    }

    fn history(&self) -> usize {
        3
    }

    fn name(&self) -> (String, String) {
        ("0000000h".into(), "hashed stand-in for a network".into())
    }
}
