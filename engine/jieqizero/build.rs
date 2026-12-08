//! On macOS, links Clang's runtime library into programs that run networks with ONNX Runtime.
//!
//! The ONNX Runtime library that `ort` downloads for macOS always holds its CoreML provider, whose
//! code checks the version of the system with `__isPlatformVersionAtLeast`. Clang's runtime library
//! defines it, but rustc links without the compiler's default libraries. Rust's standard library
//! has a copy of its own, which link-time optimization (`lto = "fat"` in the release profile) can
//! leave out, so the release build then fails to link. The runtime library's copy is only taken
//! where nothing else defines the function, so this changes nothing for other builds.

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos")
        || env::var_os("CARGO_FEATURE_ORT").is_none()
    {
        return;
    }
    // `cc` is the program rustc links with on macOS: the runtime library has to be its own.
    let Ok(output) = Command::new("cc").arg("--print-resource-dir").output() else { return };
    let resources = String::from_utf8_lossy(&output.stdout);
    let dir = PathBuf::from(resources.trim()).join("lib").join("darwin");
    if dir.join("libclang_rt.osx.a").is_file() {
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-lib=static:-bundle=clang_rt.osx");
    } else {
        println!("cargo:warning=Clang's runtime library is not in {}", dir.display());
    }
}
