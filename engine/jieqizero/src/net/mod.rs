//! Networks: the file format, and the evaluators that turn inputs into outputs.
//!
//! A network file (`.jzn`) is built like Jieqifish's: a header, the network itself and a
//! checksum, from which the network's id is made.
//!
//! | bytes | contents                                                        |
//! |-------|-----------------------------------------------------------------|
//! | 4     | `JZNN`                                                          |
//! | 4     | the format, 1                                                   |
//! | 4 + n | the length of the description, and the description in UTF-8    |
//! | 4 + n | the length of the configuration, and the configuration in JSON  |
//! | 8 + n | the length of the model, and the model in ONNX                  |
//! | 8     | FNV-1a of everything before it                                  |
//!
//! The configuration says which encoding the network reads (it must be [`ENCODING`]), how many
//! earlier positions (`history`), and the shape of the network for people to read.

use std::path::Path;

use serde_json::Value;

use crate::encode::{ENCODING, HISTORY, Inputs, MAX_MOVES, VALUES};

#[cfg(feature = "ort")]
pub mod onnx;
pub mod stub;

/// The magic number of a network file.
pub const MAGIC: &[u8; 4] = b"JZNN";
/// The format of network files written now.
pub const FORMAT: u32 = 1;

/// A batch of outputs, row for row with the [`Inputs`] they came from.
pub struct Outputs {
    /// Rows the batch can hold.
    pub capacity: usize,
    /// One logit per legal move.
    pub policy: Vec<f32>,
    /// [`VALUES`] expected scores per legal move, for the side that makes it.
    pub values: Vec<f32>,
    /// The probabilities of a win, a draw and a loss for the side to move.
    pub wdl: Vec<f32>,
    /// The moves the network expects the game to last.
    pub moves_left: Vec<f32>,
}

impl Outputs {
    /// An empty batch of `capacity` rows.
    pub fn new(capacity: usize) -> Outputs {
        Outputs {
            capacity,
            policy: vec![0.0; capacity * MAX_MOVES],
            values: vec![0.5; capacity * MAX_MOVES * VALUES],
            wdl: vec![0.0; capacity * 3],
            moves_left: vec![0.0; capacity],
        }
    }

    /// Row `i`, for `moves` legal moves.
    pub fn row(&self, i: usize, moves: usize) -> Output<'_> {
        Output {
            policy: &self.policy[i * MAX_MOVES..i * MAX_MOVES + moves],
            values: &self.values[i * MAX_MOVES * VALUES..(i * MAX_MOVES + moves) * VALUES],
            wdl: [self.wdl[i * 3], self.wdl[i * 3 + 1], self.wdl[i * 3 + 2]],
            moves_left: self.moves_left[i],
        }
    }
}

/// The outputs for one position.
#[derive(Clone, Copy, Debug)]
pub struct Output<'a> {
    /// One logit per legal move.
    pub policy: &'a [f32],
    /// [`VALUES`] expected scores per legal move.
    pub values: &'a [f32],
    /// Win, draw and loss for the side to move.
    pub wdl: [f32; 3],
    /// Moves left.
    pub moves_left: f32,
}

/// The outputs for one position, kept: what the evaluation cache holds.
#[derive(Clone, Debug, PartialEq)]
pub struct Evaluation {
    /// One logit per legal move.
    pub policy: Vec<f32>,
    /// [`VALUES`] expected scores per legal move.
    pub values: Vec<f32>,
    /// Win, draw and loss for the side to move.
    pub wdl: [f32; 3],
    /// Moves left.
    pub moves_left: f32,
}

impl Evaluation {
    /// Keeps an output.
    pub fn of(output: Output) -> Evaluation {
        Evaluation {
            policy: output.policy.to_vec(),
            values: output.values.to_vec(),
            wdl: output.wdl,
            moves_left: output.moves_left,
        }
    }

    /// The output it holds.
    pub fn output(&self) -> Output<'_> {
        Output {
            policy: &self.policy,
            values: &self.values,
            wdl: self.wdl,
            moves_left: self.moves_left,
        }
    }
}

/// Something that evaluates batches of positions.
pub trait Evaluator: Send + Sync {
    /// Evaluates the rows of `inputs` in use, writing their outputs.
    fn evaluate(&self, inputs: &Inputs, outputs: &mut Outputs) -> Result<(), String>;
    /// How many earlier positions it reads.
    fn history(&self) -> usize;
    /// Its id, as hello reports it, and its description.
    fn name(&self) -> (String, String);
    /// The batch size it works best with.
    fn batch(&self) -> usize {
        64
    }
    /// Makes ready what evaluating batches of up to `batch` positions needs (0 for its own
    /// size), so that the first searches do not wait for it.
    fn prepare(&self, _batch: usize) {}
}

/// A network file.
#[derive(Clone, Debug)]
pub struct NetFile {
    /// What the network is, for people: "jieqizero gen 37 T8-256".
    pub description: String,
    /// The configuration.
    pub config: Value,
    /// The model, in ONNX.
    pub model: Vec<u8>,
    /// The checksum, from which the id is made.
    pub checksum: u64,
}

/// FNV-1a, 64 bits.
pub fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash
}

impl NetFile {
    /// The id the engine reports for the network: eight hex digits.
    pub fn id(&self) -> String {
        format!("{:08x}", (self.checksum >> 32) as u32 ^ self.checksum as u32)
    }

    /// How many earlier positions the network reads.
    pub fn history(&self) -> usize {
        self.config.get("history").and_then(Value::as_u64).map_or(3, |h| h as usize).min(HISTORY)
    }

    /// The file's bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&FORMAT.to_le_bytes());
        let description = self.description.as_bytes();
        bytes.extend_from_slice(&(description.len() as u32).to_le_bytes());
        bytes.extend_from_slice(description);
        let config = self.config.to_string();
        bytes.extend_from_slice(&(config.len() as u32).to_le_bytes());
        bytes.extend_from_slice(config.as_bytes());
        bytes.extend_from_slice(&(self.model.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&self.model);
        let checksum = fnv1a(&bytes);
        bytes.extend_from_slice(&checksum.to_le_bytes());
        bytes
    }

    /// Reads a network file from its bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<NetFile, String> {
        let damaged = || "not a JieqiZero network file, or a damaged one".to_string();
        if bytes.len() < 32 || &bytes[..4] != MAGIC {
            return Err(damaged());
        }
        let (body, tail) = bytes.split_at(bytes.len() - 8);
        let checksum = u64::from_le_bytes(tail.try_into().map_err(|_| damaged())?);
        if fnv1a(body) != checksum {
            return Err("the network file is damaged (checksum mismatch)".into());
        }
        let mut at = 4;
        let mut take = |n: usize| -> Result<&[u8], String> {
            let part = body.get(at..at + n).ok_or_else(damaged)?;
            at += n;
            Ok(part)
        };
        let format = u32::from_le_bytes(take(4)?.try_into().map_err(|_| damaged())?);
        if format != FORMAT {
            return Err(format!("network format {format}; this engine reads format {FORMAT}"));
        }
        let n = u32::from_le_bytes(take(4)?.try_into().map_err(|_| damaged())?) as usize;
        let description = String::from_utf8_lossy(take(n)?).into_owned();
        let n = u32::from_le_bytes(take(4)?.try_into().map_err(|_| damaged())?) as usize;
        let config: Value = serde_json::from_slice(take(n)?).map_err(|e| e.to_string())?;
        let n = u64::from_le_bytes(take(8)?.try_into().map_err(|_| damaged())?) as usize;
        let model = take(n)?.to_vec();
        let encoding = config.get("encoding").and_then(Value::as_u64).unwrap_or(0);
        if encoding != u64::from(ENCODING) {
            return Err(format!(
                "the network reads input encoding {encoding}; this engine writes encoding {ENCODING}"
            ));
        }
        Ok(NetFile { description, config, model, checksum })
    }

    /// Reads a network file.
    pub fn read(path: &Path) -> Result<NetFile, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        NetFile::from_bytes(&bytes).map_err(|e| format!("{}: {e}", path.display()))
    }
}

/// The evaluator a network file runs with, on `backend` ("auto", "directml", "cpu"), or the
/// uniform evaluator if there is none.
pub fn load(path: Option<&Path>, backend: &str) -> Result<std::sync::Arc<dyn Evaluator>, String> {
    let Some(path) = path else {
        return Ok(std::sync::Arc::new(stub::Uniform));
    };
    let file = NetFile::read(path)?;
    #[cfg(feature = "ort")]
    {
        Ok(std::sync::Arc::new(onnx::OnnxNet::new(&file, backend)?))
    }
    #[cfg(not(feature = "ort"))]
    {
        let _ = (file, backend);
        Err("this build of JieqiZero runs no networks (built without ONNX Runtime)".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn network_files_round_trip_and_damage_is_found() {
        let file = NetFile {
            description: "test".into(),
            config: json!({ "encoding": ENCODING, "history": 3 }),
            model: vec![1, 2, 3],
            checksum: 0,
        };
        let bytes = file.to_bytes();
        let read = NetFile::from_bytes(&bytes).unwrap();
        assert_eq!((read.description.as_str(), read.model.as_slice()), ("test", &[1u8, 2, 3][..]));
        assert_eq!(read.history(), 3);
        assert_eq!(read.id().len(), 8);
        let mut damaged = bytes;
        damaged[20] ^= 1;
        assert!(NetFile::from_bytes(&damaged).is_err());
        let old = NetFile { config: json!({ "encoding": 0 }), ..file };
        assert!(NetFile::from_bytes(&old.to_bytes()).is_err());
    }
}
