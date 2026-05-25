# Contributing

## Development Setup

Install Rust 1.82 or newer and the WASI Preview 2 target:

```bash
rustup target add wasm32-wasip2
```

Optional mise tasks are provided:

```bash
mise run setup
mise run test
mise run build
```

## Checks Before Submitting

Run:

```bash
cargo fmt --check
cargo test --target "$(rustc -vV | awk '/host:/ {print $2}')"
cargo build --release --target wasm32-wasip2
```

## Notes

- Keep the embedded model file tracked.
- Do not commit `node.wasm` or `target/`.
- Keep node metadata in `src/lib.rs`, `flow-like.toml`, and `README.md`
  synchronized.
- Detector threshold changes should be tested against images with both crowded
  groups and low-texture backgrounds to check recall and false positives.
