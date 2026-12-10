fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed=proto/engine.proto");

    // Ubuntu 22.04 ships protoc 3.12, which gates proto3 optional fields.
    tonic_prost_build::configure()
        .protoc_arg("--experimental_allow_proto3_optional")
        .compile_protos(&["proto/engine.proto"], &["proto"])?;

    Ok(())
}
