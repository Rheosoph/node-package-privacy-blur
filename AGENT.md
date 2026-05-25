# Repository Guidance

This repository contains a Flow-Like WASM node package written in Rust.

## Build

```bash
cargo build --release --target wasm32-wasip2
```

The release component is:

```text
target/wasm32-wasip2/release/privacy_blur.wasm
```

`mise run build` also copies the component to `node.wasm`.

## Test

```bash
cargo test --target "$(rustc -vV | awk '/host:/ {print $2}')"
```

## Important Constraints

- Keep `models/seeta_fd_frontal_v1.0.bin` tracked; it is embedded with
  `include_bytes!()`.
- Do not commit generated `node.wasm` or `target/`.
- Preserve `FlowPath` struct pins instead of using filesystem `PathBuf` pins.
- Keep input and output pin names distinct.
- Rebuild and run native tests after changing detector thresholds, image
  encoding, or node metadata.
