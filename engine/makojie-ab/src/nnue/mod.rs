//! The evaluation network, an efficiently updatable neural network (NNUE).
//!
//! The first layer, the feature transformer, turns the active features of each side's view into
//! sums of one row of weights per active feature, so a move only adds and subtracts the few rows
//! it changes ([`accumulator`]). Where the pieces stand ([`features`]) is summed into 512 numbers
//! per side, and which piece attacks which ([`threats`]) into 256, which are added to the first
//! half of those. The rest is small: the numbers are clipped to 0..1, the two halves of each side
//! multiplied into 256, the two sides' 256 are joined (side to move first), and one of eight layer
//! stacks, chosen by how many pieces are on the board and how many of them are dark, takes them
//! through 16 and 32 clipped units to one output.
//!
//! The output is the logit of the expected score of the side to move, divided by four. Everything
//! is computed in integers, with the scales chosen so that the trainer's floating-point network
//! and this one agree up to rounding (`train/makojie_ab/model.py` mirrors this file): the first
//! layer's weights and sums are 16-bit with 1.0 = 255, the threat features' weights bytes on the
//! same scale (the trainer keeps them inside ±0.5); the pairwise products are bytes with
//! 1.0 = 127; the first hidden layer's weights are bytes with 1.0 = 128 and the others' with
//! 1.0 = 64; biases and the output are 32-bit with 1.0 = 127 · 64.

pub mod accumulator;
pub mod features;
mod layers;
pub mod threats;

use std::fmt;
use std::path::Path;
use std::sync::Arc;

use jieqi_engine_kit::memory::{self, Memory, Plain};

pub use accumulator::AccumulatorStack;
use features::FEATURES;
use threats::THREAT_FEATURES;

use crate::score::{EVAL_MAX, Score};

/// Outputs of the feature transformer per side.
pub const L1: usize = 512;
/// Half of them: the sums that threat features add to, and the pairwise products per side.
pub const HALF: usize = L1 / 2;
/// Units of the first hidden layer.
pub const L2: usize = 16;
/// Units of the second hidden layer.
pub const L3: usize = 32;
/// Layer stacks (see [`features::stack_of`]).
pub const STACKS: usize = 8;

/// The version of the file format, which changes with the architecture or the integer scales.
pub const FORMAT_VERSION: u32 = 4;
const MAGIC: &[u8; 4] = b"JQNN";
/// The sizes a network file states after its version: piece features, threat features, the
/// first layer's outputs per side, the two hidden layers, the layer stacks.
const DIMENSIONS: [u32; 6] =
    [FEATURES as u32, THREAT_FEATURES as u32, L1 as u32, L2 as u32, L3 as u32, STACKS as u32];

/// Turns the network's output (the logit / 4, times 127 · 64) into a score: score units per
/// logit (400) times 4 over 127 · 64 = 1600 / 8128 = 25 / 127.
#[inline(always)]
pub fn output_to_score(output: i32) -> Score {
    (output.saturating_mul(25) / 127).clamp(-EVAL_MAX + 1, EVAL_MAX - 1)
}

/// One row of the first layer's weights, aligned for vector loads.
#[derive(PartialEq)]
#[repr(C, align(64))]
pub struct Row<W, const N: usize>(pub [W; N]);

/// One layer stack. The weights of the two hidden layers are kept in the order the vector code
/// reads them (`l2_index`, `l3_index`).
#[derive(PartialEq)]
#[repr(C, align(64))]
pub(crate) struct Stack {
    pub l2_weights: [i8; L2 * L1],
    pub l3_weights: [i8; L3 * L2],
    pub l2_bias: [i32; L2],
    pub l3_bias: [i32; L3],
    pub l4_weights: [i8; L3],
    pub l4_bias: i32,
}

/// Where the weight from input `k` to output `j` of the first hidden layer is kept: in blocks of
/// sixteen inputs, and within a block the sixteen weights of outputs 0, 4, 8, 12, 1, 5 and so on.
#[inline(always)]
pub(crate) const fn l2_index(j: usize, k: usize) -> usize {
    ((k / 16 * 4 + j % 4) * 4 + j / 4) * 16 + k % 16
}

/// Where the weight from input `k` to output `j` of the second hidden layer is kept: in groups of
/// four inputs, and within a group every output's four weights in turn.
#[inline(always)]
pub(crate) const fn l3_index(j: usize, k: usize) -> usize {
    (k / 4) * (L3 * 4) + j * 4 + k % 4
}

/// Every weight of a network, as they lie in memory.
#[derive(PartialEq)]
#[repr(C)]
pub(crate) struct Weights {
    /// What the first layer's sums start from.
    pub bias: Row<i16, L1>,
    /// The first layer's row of every piece feature.
    pub pieces: [Row<i16, L1>; FEATURES],
    /// The first layer's row of every threat feature.
    pub threats: [Row<i8, HALF>; THREAT_FEATURES],
    pub stacks: [Stack; STACKS],
}

// SAFETY: integers alone, in the order of `repr(C)`.
unsafe impl Plain for Weights {}

/// The evaluation network.
pub struct Network {
    description: String,
    checksum: u64,
    pub(crate) weights: Memory<Weights>,
}

/// Why bytes are not a network.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NetError {
    /// The file does not start like a network.
    Magic,
    /// The file is of another version or architecture than this engine's.
    Architecture(String),
    /// The file ends early or goes on too long.
    Size,
    /// The checksum does not match.
    Checksum,
    /// The file could not be read.
    Io(String),
}

impl fmt::Display for NetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NetError::Magic => f.write_str("not a Makojie AB network (no JQNN header)"),
            NetError::Architecture(what) => {
                write!(f, "the network does not fit this engine: {what}")
            }
            NetError::Size => f.write_str("the network file is truncated or too long"),
            NetError::Checksum => f.write_str("the network file is damaged (checksum mismatch)"),
            NetError::Io(error) => write!(f, "cannot read the network: {error}"),
        }
    }
}

impl std::error::Error for NetError {}

/// FNV-1a, 64 bits: the checksum at the end of a network file.
pub fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], NetError> {
        let end = self.at.checked_add(n).ok_or(NetError::Size)?;
        let slice = self.bytes.get(self.at..end).ok_or(NetError::Size)?;
        self.at = end;
        Ok(slice)
    }

    fn u32(&mut self) -> Result<u32, NetError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("four bytes")))
    }

    fn i16s(&mut self, out: &mut [i16]) -> Result<(), NetError> {
        let bytes = self.take(out.len() * 2)?;
        for (value, &chunk) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
            *value = i16::from_le_bytes(chunk);
        }
        Ok(())
    }

    fn i32s(&mut self, out: &mut [i32]) -> Result<(), NetError> {
        let bytes = self.take(out.len() * 4)?;
        for (value, &chunk) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *value = i32::from_le_bytes(chunk);
        }
        Ok(())
    }

    fn i8s(&mut self, out: &mut [i8]) -> Result<(), NetError> {
        let bytes = self.take(out.len())?;
        for (value, &b) in out.iter_mut().zip(bytes) {
            *value = b as i8;
        }
        Ok(())
    }
}

impl Network {
    /// The network whose every weight is zero. It scores every position as even, so a search
    /// with it plays by proven results alone; self-play starts from it.
    pub fn zero() -> Network {
        Network::new("zero", memory::zeroed())
    }

    fn new(description: &str, weights: Box<Weights>) -> Network {
        let weights = Memory::new(weights);
        let mut net = Network { description: description.to_string(), checksum: 0, weights };
        net.checksum = fnv1a(&net.to_bytes_unchecked());
        net
    }

    /// What the network says about itself: for trained networks the run and generation.
    pub fn description(&self) -> &str {
        &self.description
    }

    /// A short identifier of the weights.
    pub fn id(&self) -> String {
        format!("{:08x}", (self.checksum >> 32) as u32 ^ self.checksum as u32)
    }

    /// Reads a network file. Processes that load the same network keep one copy of its weights
    /// between them, where the system lets them.
    pub fn load(path: impl AsRef<Path>) -> Result<Network, NetError> {
        let bytes = std::fs::read(path).map_err(|e| NetError::Io(e.to_string()))?;
        let mut net = Network::from_bytes(&bytes)?;
        net.weights = net.weights.shared(&format!("makojie-ab-{:016x}", net.checksum));
        Ok(net)
    }

    /// The same for a file that the user names: a network to share, or an error that names the
    /// file.
    pub fn open(path: &str) -> Result<Arc<Network>, String> {
        Network::load(path).map(Arc::new).map_err(|error| format!("{path}: {error}"))
    }

    /// Reads a network from the bytes of a file.
    pub fn from_bytes(bytes: &[u8]) -> Result<Network, NetError> {
        if bytes.len() < 8 || &bytes[..4] != MAGIC {
            return Err(NetError::Magic);
        }
        let (body, tail) = bytes.split_at(bytes.len().saturating_sub(8));
        let stored = u64::from_le_bytes(tail.try_into().map_err(|_| NetError::Size)?);
        if fnv1a(body) != stored {
            return Err(NetError::Checksum);
        }
        let mut r = Reader { bytes: body, at: 4 };
        let version = r.u32()?;
        let dims = [r.u32()?, r.u32()?, r.u32()?, r.u32()?, r.u32()?, r.u32()?];
        if (version, dims) != (FORMAT_VERSION, DIMENSIONS) {
            return Err(NetError::Architecture(format!(
                "version {version} with sizes {dims:?}, this engine reads version {FORMAT_VERSION} with sizes {DIMENSIONS:?}"
            )));
        }
        let length = r.u32()? as usize;
        let description = String::from_utf8_lossy(r.take(length)?).into_owned();
        let mut weights = memory::zeroed::<Weights>();
        r.i16s(&mut weights.bias.0)?;
        for row in &mut weights.pieces {
            r.i16s(&mut row.0)?;
        }
        for row in &mut weights.threats {
            r.i8s(&mut row.0)?;
        }
        for stack in &mut weights.stacks {
            r.i32s(&mut stack.l2_bias)?;
            let mut l2 = vec![0i8; L2 * L1];
            r.i8s(&mut l2)?;
            for j in 0..L2 {
                for k in 0..L1 {
                    stack.l2_weights[l2_index(j, k)] = l2[j * L1 + k];
                }
            }
            r.i32s(&mut stack.l3_bias)?;
            let mut l3 = vec![0i8; L3 * L2];
            r.i8s(&mut l3)?;
            for j in 0..L3 {
                for k in 0..L2 {
                    stack.l3_weights[l3_index(j, k)] = l3[j * L2 + k];
                }
            }
            let mut bias = [0i32; 1];
            r.i32s(&mut bias)?;
            stack.l4_bias = bias[0];
            r.i8s(&mut stack.l4_weights)?;
        }
        if r.at != body.len() {
            return Err(NetError::Size);
        }
        Ok(Network { description, checksum: stored, weights: Memory::new(weights) })
    }

    /// The bytes of a network file.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = self.to_bytes_unchecked();
        let checksum = fnv1a(&bytes);
        bytes.extend_from_slice(&checksum.to_le_bytes());
        bytes
    }

    fn to_bytes_unchecked(&self) -> Vec<u8> {
        // The two tables of the first layer, and room for everything else.
        let tables = FEATURES * L1 * 2 + THREAT_FEATURES * HALF;
        let mut b = Vec::with_capacity(tables + 64 * 1024);
        b.extend_from_slice(MAGIC);
        b.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        for v in DIMENSIONS {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&(self.description.len() as u32).to_le_bytes());
        b.extend_from_slice(self.description.as_bytes());
        let i16s = |b: &mut Vec<u8>, values: &[i16]| {
            for v in values {
                b.extend_from_slice(&v.to_le_bytes());
            }
        };
        let i32s = |b: &mut Vec<u8>, values: &[i32]| {
            for v in values {
                b.extend_from_slice(&v.to_le_bytes());
            }
        };
        i16s(&mut b, &self.weights.bias.0);
        for row in &self.weights.pieces {
            i16s(&mut b, &row.0);
        }
        for row in &self.weights.threats {
            b.extend(row.0.iter().map(|&w| w as u8));
        }
        for stack in &self.weights.stacks {
            i32s(&mut b, &stack.l2_bias);
            for j in 0..L2 {
                for k in 0..L1 {
                    b.push(stack.l2_weights[l2_index(j, k)] as u8);
                }
            }
            i32s(&mut b, &stack.l3_bias);
            for j in 0..L3 {
                for k in 0..L2 {
                    b.push(stack.l3_weights[l3_index(j, k)] as u8);
                }
            }
            i32s(&mut b, &[stack.l4_bias]);
            b.extend(stack.l4_weights.iter().map(|&w| w as u8));
        }
        b
    }

    /// The output of layer stack `stack` for the two sides' piece and threat sums, the side to
    /// move's first.
    #[inline]
    pub fn output(
        &self,
        us: (&[i16; L1], &[i16; HALF]),
        them: (&[i16; L1], &[i16; HALF]),
        stack: usize,
    ) -> i32 {
        let mut x = layers::Input([0; L1]);
        let (first, second) = x.0.split_at_mut(HALF);
        layers::transform(us.0, us.1, first.try_into().expect("half"));
        layers::transform(them.0, them.1, second.try_into().expect("half"));
        layers::propagate(&self.weights.stacks[stack], &x)
    }

    /// A network of small pseudo-random weights, for tests.
    #[cfg(test)]
    pub(crate) fn randomized(seed: u64) -> Network {
        let mut state = seed;
        // Small enough that outputs stay well inside the score range.
        let mut small = move |range: u64| {
            (jieqi_core::splitmix64(&mut state) % (2 * range + 1)) as i64 - range as i64
        };
        let mut weights = memory::zeroed::<Weights>();
        weights.bias.0.iter_mut().for_each(|b| *b = 32 + small(32) as i16);
        weights.pieces.iter_mut().flat_map(|r| &mut r.0).for_each(|w| *w = small(10) as i16);
        weights.threats.iter_mut().flat_map(|r| &mut r.0).for_each(|w| *w = small(10) as i8);
        for stack in &mut weights.stacks {
            stack.l2_weights.iter_mut().for_each(|w| *w = small(3) as i8);
            stack.l3_weights.iter_mut().for_each(|w| *w = small(20) as i8);
            stack.l4_weights.iter_mut().for_each(|w| *w = small(10) as i8);
            stack.l2_bias.iter_mut().for_each(|b| *b = small(2000) as i32);
            stack.l3_bias.iter_mut().for_each(|b| *b = small(2000) as i32);
            stack.l4_bias = small(2000) as i32;
        }
        Network::new(&format!("random {seed}"), weights)
    }
}

impl fmt::Debug for Network {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Network({}, {})", self.id(), self.description)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn networks_round_trip_through_bytes() {
        let net = Network::randomized(7);
        let bytes = net.to_bytes();
        let back = Network::from_bytes(&bytes).unwrap();
        assert_eq!(back.to_bytes(), bytes);
        assert_eq!(back.description(), "random 7");
        let mut damaged = bytes;
        damaged[1000] ^= 1;
        assert_eq!(Network::from_bytes(&damaged).unwrap_err(), NetError::Checksum);
        assert_eq!(Network::from_bytes(b"nope").unwrap_err(), NetError::Magic);
        let zero = Network::zero();
        assert_eq!(Network::from_bytes(&zero.to_bytes()).unwrap().id(), zero.id());
    }
}
