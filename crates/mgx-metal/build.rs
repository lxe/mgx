use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=native/include/mgx_metal.h");
    println!("cargo:rerun-if-changed=native/src/metal_ctx.hpp");
    println!("cargo:rerun-if-changed=native/src/engine.mm");
    println!("cargo:rerun-if-changed=shaders/00_common.metal");
    println!("cargo:rerun-if-changed=shaders/01_fq4_gemm.metal");
    println!("cargo:rerun-if-changed=shaders/02_attention.metal");
    println!("cargo:rerun-if-changed=shaders/03_dflash2.metal");
    println!("cargo:rerun-if-changed=shaders/04_vision.metal");

    if env::var("CARGO_FEATURE_METAL").is_err() {
        return;
    }

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "macos" {
        panic!("mgx-metal feature `metal` is only supported on macOS Apple Silicon");
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj_path = out_dir.join("mgx_metal_engine.o");
    let lib_path = out_dir.join("libmgx_metal_core.a");

    let status = Command::new("clang++")
        .args([
            "-O3",
            "-std=c++20",
            "-fobjc-arc",
            "-march=armv8.6-a+bf16",
            "-Wno-deprecated-declarations",
            "-I",
            manifest_dir.join("native/include").to_str().unwrap(),
            "-I",
            manifest_dir.join("native/src").to_str().unwrap(),
            "-c",
            manifest_dir.join("native/src/engine.mm").to_str().unwrap(),
            "-o",
            obj_path.to_str().unwrap(),
        ])
        .status()
        .expect("failed to invoke clang++ for mgx-metal");
    assert!(status.success(), "clang++ failed compiling native/src/engine.mm");

    let ar_status = Command::new("ar")
        .args(["rcs", lib_path.to_str().unwrap(), obj_path.to_str().unwrap()])
        .status()
        .expect("failed to invoke ar for libmgx_metal_core.a");
    assert!(ar_status.success(), "ar failed archiving libmgx_metal_core.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=mgx_metal_core");
    println!("cargo:rustc-link-lib=c++");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
}
