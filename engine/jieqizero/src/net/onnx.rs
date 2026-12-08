//! Networks run with ONNX Runtime: DirectML on Windows, which serves any GPU there, and the CPU
//! everywhere.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use ort::ep;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;

use crate::encode::{
    ABSENT, GLOBALS, HISTORY, Inputs, MAX_EDGES, MAX_MOVES, NO_EDGE, PAD_POINT, POINTS, VALUES,
};
use crate::net::{Evaluator, NetFile, Outputs};

fn text<E: std::fmt::Display>(error: E) -> String {
    error.to_string()
}

/// The ONNX Runtime environment, made once.
fn environment() -> Result<&'static ort::environment::Environment, String> {
    static ENVIRONMENT: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();
    ENVIRONMENT
        .get_or_init(|| ort::init().with_name("jieqizero").build().map_err(text))
        .as_ref()
        .map_err(Clone::clone)
}

/// A network running in ONNX Runtime.
///
/// DirectML runs a session fastest at the batch size it first ran, and other sizes about half as
/// slowly again, so on the GPU each batch size gets a session of its own, made when first needed.
pub struct OnnxNet {
    sessions: Mutex<Sessions>,
    /// The ONNX model, for the sessions still to be made.
    model: Vec<u8>,
    history: usize,
    id: String,
    description: String,
    /// Where it runs: "directml" or "cpu".
    pub device: &'static str,
}

/// The sessions of a network.
#[derive(Default)]
struct Sessions {
    /// One that has not run yet: it becomes the session of the first batch size it runs.
    spare: Option<Session>,
    /// By batch size on the GPU; on the CPU, one for every size, under 0.
    by_batch: HashMap<usize, Session>,
}

/// A session for `model`, on DirectML or on the CPU.
fn build(model: &[u8], gpu: bool) -> Result<Session, String> {
    let builder = Session::builder(environment()?).map_err(text)?;
    let builder = builder.with_optimization_level(GraphOptimizationLevel::Level3).map_err(text)?;
    let mut builder = if gpu {
        gpu_provider(builder)?
    } else {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        builder.with_intra_threads(threads).map_err(text)?
    };
    builder.commit_from_memory(model).map_err(text)
}

impl OnnxNet {
    /// The network of `file` on `backend`: "auto" (DirectML where there is one, else the CPU),
    /// "directml" or "cpu".
    pub fn new(file: &NetFile, backend: &str) -> Result<OnnxNet, String> {
        let gpu = match backend {
            "cpu" => false,
            "directml" | "gpu" => true,
            "auto" | "" => cfg!(windows),
            other => return Err(format!("unknown backend \"{other}\": auto, directml or cpu")),
        };
        let (session, device) = match build(&file.model, gpu) {
            Ok(session) => (session, if gpu { "directml" } else { "cpu" }),
            Err(error) if gpu && backend != "directml" => {
                eprintln!("DirectML is not available ({error}); the network runs on the CPU");
                (build(&file.model, false)?, "cpu")
            }
            Err(error) => return Err(error),
        };
        Ok(OnnxNet {
            sessions: Mutex::new(Sessions { spare: Some(session), by_batch: HashMap::new() }),
            model: file.model.clone(),
            history: file.history(),
            id: file.id(),
            description: file.description.clone(),
            device,
        })
    }
}

/// Sets up a session builder for DirectML, the one GPU provider of the Windows build.
#[cfg(windows)]
fn gpu_provider(
    builder: ort::session::builder::SessionBuilder,
) -> Result<ort::session::builder::SessionBuilder, String> {
    let directml = ep::DirectML::default()
        .with_performance_preference(ep::directml::PerformancePreference::HighPerformance)
        .build()
        .error_on_failure();
    builder
        .with_execution_providers([directml])
        .map_err(text)?
        .with_memory_pattern(false)
        .map_err(text)?
        .with_parallel_execution(false)
        .map_err(text)
}

/// Elsewhere networks run on the CPU.
#[cfg(not(windows))]
fn gpu_provider(
    _: ort::session::builder::SessionBuilder,
) -> Result<ort::session::builder::SessionBuilder, String> {
    let _ = ep::CPU::default();
    Err("this build has no GPU provider".into())
}

/// A batch size rounded up to one of a few, each with a session of its own on the GPU: 8 for a
/// root alone, 64 for the first batches of a search, multiples of 256 after that.
fn bucket(n: usize) -> usize {
    match n {
        0..=8 => 8,
        9..=64 => 64,
        _ => n.div_ceil(256) * 256,
    }
}

impl Evaluator for OnnxNet {
    fn evaluate(&self, inputs: &Inputs, outputs: &mut Outputs) -> Result<(), String> {
        let n = inputs.len;
        if n == 0 {
            return Ok(());
        }
        let b = bucket(n);
        let (edges, moves) = inputs.widest();
        let e = edges.max(1).div_ceil(128) * 128;
        let m = moves.max(1).div_ceil(32) * 32;
        let e = e.min(MAX_EDGES);
        let m = m.min(MAX_MOVES);

        let mut cur = vec![0u8; b * POINTS];
        cur[..n * POINTS].copy_from_slice(&inputs.cur[..n * POINTS]);
        let mut hist = vec![ABSENT; b * POINTS * HISTORY];
        hist[..n * POINTS * HISTORY].copy_from_slice(&inputs.hist[..n * POINTS * HISTORY]);
        let mut feat = vec![0u8; b * POINTS * 2];
        feat[..n * POINTS * 2].copy_from_slice(&inputs.feat[..n * POINTS * 2]);
        let mut glob = vec![0f32; b * GLOBALS];
        glob[..n * GLOBALS].copy_from_slice(&inputs.glob[..n * GLOBALS]);
        let mut mix = vec![0f32; b * 12];
        mix[..n * 12].copy_from_slice(&inputs.mix[..n * 12]);
        let mut edge = vec![NO_EDGE; b * e];
        let mut mfrom = vec![PAD_POINT; b * m];
        let mut mto = vec![PAD_POINT; b * m];
        for i in 0..n {
            edge[i * e..(i + 1) * e]
                .copy_from_slice(&inputs.edges[i * MAX_EDGES..i * MAX_EDGES + e]);
            mfrom[i * m..(i + 1) * m]
                .copy_from_slice(&inputs.mfrom[i * MAX_MOVES..i * MAX_MOVES + m]);
            mto[i * m..(i + 1) * m].copy_from_slice(&inputs.mto[i * MAX_MOVES..i * MAX_MOVES + m]);
        }

        let feeds = ort::inputs![
            "cur" => Tensor::from_array(([b, POINTS], cur)).map_err(text)?,
            "hist" => Tensor::from_array(([b, POINTS, HISTORY], hist)).map_err(text)?,
            "feat" => Tensor::from_array(([b, POINTS, 2], feat)).map_err(text)?,
            "glob" => Tensor::from_array(([b, GLOBALS], glob)).map_err(text)?,
            "mix" => Tensor::from_array(([b, 12], mix)).map_err(text)?,
            "edges" => Tensor::from_array(([b, e], edge)).map_err(text)?,
            "mfrom" => Tensor::from_array(([b, m], mfrom)).map_err(text)?,
            "mto" => Tensor::from_array(([b, m], mto)).map_err(text)?,
        ];
        let mut sessions = self.sessions.lock().unwrap_or_else(|p| p.into_inner());
        let key = if self.device == "directml" { b } else { 0 };
        if !sessions.by_batch.contains_key(&key) {
            let session = match sessions.spare.take() {
                Some(session) => session,
                None => build(&self.model, self.device == "directml")?,
            };
            sessions.by_batch.insert(key, session);
        }
        let session = sessions.by_batch.get_mut(&key).expect("a session for this batch size");
        let results = session.run(feeds).map_err(text)?;
        let (_, policy) = results["policy"].try_extract_tensor::<f32>().map_err(text)?;
        let (_, values) = results["values"].try_extract_tensor::<f32>().map_err(text)?;
        let (_, wdl) = results["wdl"].try_extract_tensor::<f32>().map_err(text)?;
        let (_, moves_left) = results["moves_left"].try_extract_tensor::<f32>().map_err(text)?;
        for i in 0..n {
            outputs.policy[i * MAX_MOVES..i * MAX_MOVES + m]
                .copy_from_slice(&policy[i * m..(i + 1) * m]);
            outputs.values[i * MAX_MOVES * VALUES..(i * MAX_MOVES + m) * VALUES]
                .copy_from_slice(&values[i * m * VALUES..(i + 1) * m * VALUES]);
            outputs.wdl[i * 3..i * 3 + 3].copy_from_slice(&wdl[i * 3..i * 3 + 3]);
            outputs.moves_left[i] = moves_left[i];
        }
        Ok(())
    }

    fn history(&self) -> usize {
        self.history
    }

    fn name(&self) -> (String, String) {
        (self.id.clone(), self.description.clone())
    }

    fn batch(&self) -> usize {
        if self.device == "cpu" { 16 } else { 256 }
    }

    fn prepare(&self, batch: usize) {
        if self.device != "directml" {
            return;
        }
        let largest = bucket(if batch == 0 { self.batch() } else { batch });
        for b in [8, 64, largest] {
            if b > largest || self.sessions.lock().is_ok_and(|s| s.by_batch.contains_key(&b)) {
                continue;
            }
            // The shape searches mostly have: up to 128 edges and 64 legal moves a position.
            let mut inputs = Inputs::new(b);
            inputs.len = b;
            inputs.counts[0] = 1;
            inputs.counts[1] = 33;
            if let Err(error) = self.evaluate(&inputs, &mut Outputs::new(b)) {
                eprintln!("the network could not be prepared: {error}");
                return;
            }
        }
    }
}
