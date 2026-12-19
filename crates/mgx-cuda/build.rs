use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=src/kernels");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=CUDA_ARCHS");

    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("mgx.fatbin");
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        std::fs::write(&out, []).unwrap();
        return;
    }

    let nvcc = env::var("NVCC").unwrap_or_else(|_| {
        for p in [
            "/usr/local/cuda/bin/nvcc",
            "/usr/local/cuda-13/bin/nvcc",
            "/opt/cuda/bin/nvcc",
        ] {
            if std::path::Path::new(p).exists() {
                return p.to_string();
            }
        }
        "nvcc".to_string()
    });

    let archs = env::var("CUDA_ARCHS").unwrap_or_else(|_| "86".into());

    let mut cmd = Command::new(&nvcc);
    cmd.args([
        "--fatbin",
        "-std=c++17",
        "-O3",
        "--prec-div=true",
        "--prec-sqrt=true",
        "-lineinfo",
        "-Isrc/kernels",
    ]);
    for a in archs.split(',') {
        let a = a.trim();
        if !a.is_empty() {
            cmd.arg(format!("-gencode=arch=compute_{a},code=sm_{a}"));
        }
    }
    cmd.arg("src/kernels/mgx.cu").arg("-o").arg(&out);

    let st = cmd
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke nvcc ({nvcc}): {e}"));
    assert!(st.success(), "mgx CUDA kernel compilation failed");
}
