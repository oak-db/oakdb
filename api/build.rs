//! Generates the gRPC code from `proto/` into `OUT_DIR`.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Regenerate when any file in proto/ changes, including a newly added one.
    println!("cargo:rerun-if-changed=proto");

    // The vendored protoc, so none needs installing.
    let mut config = tonic_prost_build::Config::new();
    config.protoc_executable(protoc_bin_vendored::protoc_bin_path()?);
    tonic_prost_build::configure().compile_with_config(
        config,
        &["proto/engine/v1/engine.proto"],
        &["proto"],
    )?;
    Ok(())
}
