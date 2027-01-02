//! Builds Makojie AB with a profile of its own search, as chess engines are built: compiled with
//! counters in it, the program searches the positions of `makojie-ab bench`; compiled again, it is
//! laid out for what they counted, such as which way each branch goes and which calls are worth
//! inlining. It plays the same, node for node, only faster.
//!
//! `cargo profile-build` runs this (an alias in `.cargo/config.toml`). The result takes the place
//! of what `cargo build --release -p makojie-ab` makes, `target/release/makojie-ab`. Whatever has
//! not changed since the last time is neither compiled nor counted again.

use std::env::consts::EXE_SUFFIX;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::time::SystemTime;
use std::{env, fs};

fn main() -> ExitCode {
    match profile_build() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("profile-build: {error}");
            ExitCode::FAILURE
        }
    }
}

fn profile_build() -> Result<(), Box<dyn Error>> {
    let profdata = llvm_profdata()?;
    env::set_current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))?;
    let folder = env::current_dir()?.join("target").join("profile-build");
    let program = folder.join("release").join(format!("makojie-ab{EXE_SUFFIX}"));
    let counts = folder.join("makojie-ab.profraw");
    let profile = folder.join("makojie-ab.profdata");

    build(&format!("-Cprofile-generate={}", folder.display()), Some(&folder))?;
    if modified(&profile) < modified(&program) {
        eprintln!("{:>12} makojie-ab bench", "Profiling");
        // With the zero network, the quickest to search. A trained one makes no better a profile.
        let mut bench = Command::new(program);
        bench.arg("bench").env_remove("JIEQI_NET").env("LLVM_PROFILE_FILE", &counts);
        run(bench.stdout(Stdio::null()).stderr(Stdio::null()))?;
        run(Command::new(profdata).arg("merge").arg("-o").arg(&profile).arg(&counts))?;
    }
    // Cargo sees when the profile is a new one: to the compiler it is one of the sources.
    build(&format!("-Cprofile-use={}", profile.display()), None)
}

/// The tool that makes a profile of the counts: the one that came with the compiler, since the
/// format of both changes from version to version.
fn llvm_profdata() -> Result<PathBuf, Box<dyn Error>> {
    let rustc = Command::new("rustc").args(["--print", "target-libdir"]).output()?;
    let libraries = String::from_utf8(rustc.stdout)?;
    let tool = Path::new(libraries.trim()).join(format!("../bin/llvm-profdata{EXE_SUFFIX}"));
    if !tool.exists() {
        return Err("this takes Rust's LLVM tools: rustup component add llvm-tools".into());
    }
    Ok(tool)
}

/// Builds Makojie AB with one more compiler flag, in the target folder `target` or the usual one.
fn build(flag: &str, target: Option<&Path>) -> Result<(), Box<dyn Error>> {
    let mut cargo = Command::new("cargo");
    cargo.args(["build", "--release", "--package", "makojie-ab"]);
    if let Some(target) = target {
        cargo.arg("--target-dir").arg(target);
    }
    // Where RUSTFLAGS is set, Cargo takes no flags from its configuration.
    match env::var("RUSTFLAGS") {
        Ok(flags) => cargo.env("RUSTFLAGS", format!("{flags} {flag}")),
        Err(_) => cargo.arg("--config").arg(format!("build.rustflags=[{flag:?}]")),
    };
    run(&mut cargo)
}

/// Runs a command to its end; an error unless it succeeds.
fn run(command: &mut Command) -> Result<(), Box<dyn Error>> {
    let status = command.status()?;
    if !status.success() {
        return Err(format!("{} failed ({status})", command.get_program().display()).into());
    }
    Ok(())
}

/// When a file was last written; None, which comes before any time, if there is no such file.
fn modified(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).and_then(|file| file.modified()).ok()
}
