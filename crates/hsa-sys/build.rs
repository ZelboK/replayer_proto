use std::env;
use std::path::PathBuf;

fn main() {
    let rocm_path = env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".to_string());
    let include_dir = format!("{rocm_path}/include");

    println!("cargo:rerun-if-changed=wrapper.h");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");

    // The HSA api-trace header is C++ (decltype), so compile the whole TU as C++.
    let bindings = bindgen::Builder::default()
        .header("wrapper.h")
        .clang_arg(format!("-I{include_dir}"))
        .clang_arg(format!("-I{include_dir}/hsa"))
        .clang_arg("-xc++")
        .clang_arg("-std=c++17")
        // Selects the flat `#include "hsa_ext_image.h"` paths that actually exist
        // in this install (vs the `inc/`-prefixed ones).
        .clang_arg("-DAMD_INTERNAL_BUILD")
        // Keep the surface to HSA symbols only.
        .allowlist_function("hsa_.*")
        .allowlist_type("hsa_.*")
        .allowlist_type("Hsa.*")
        .allowlist_type(".*ApiTable.*")
        .allowlist_type("CoreApiTable")
        .allowlist_type("AmdExtTable")
        .allowlist_type("ApiTableVersion")
        .allowlist_var("HSA_.*")
        .allowlist_var("ROCR_.*")
        // AQL packet / kernel-dispatch structures live under hsa_.* already.
        .derive_default(true)
        .derive_debug(true)
        .layout_tests(false)
        .generate_comments(false)
        // C++ standard library symbols are noise; block them.
        .blocklist_item("std.*")
        .blocklist_item("__gnu_cxx.*")
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate()
        .expect("failed to generate HSA bindings");

    let out_path = PathBuf::from(env::var("OUT_DIR").unwrap());
    bindings
        .write_to_file(out_path.join("bindings.rs"))
        .expect("failed to write bindings.rs");

    // Linking is opt-in: the type-only consumers (capture-core, capsule format)
    // never call into the runtime, while the shim and replay engine do.
    if env::var("CARGO_FEATURE_LINK_RUNTIME").is_ok() {
        println!("cargo:rustc-link-search=native={rocm_path}/lib");
        println!("cargo:rustc-link-lib=dylib=hsa-runtime64");
        // Ensure the runtime is found at load time without LD_LIBRARY_PATH.
        println!("cargo:rustc-link-arg=-Wl,-rpath,{rocm_path}/lib");
    }
}
