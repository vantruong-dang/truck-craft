## Summary

<!-- What does this PR change and why? -->

## Related Issue

<!-- Fixes #NNNN / Closes #NNNN -->

## Validation

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --workspace --all-targets -- -D warnings`
- [ ] `cargo test`
- [ ] `cargo check -p truck-craft-fillet -p truck-craft-solid -p truck-craft-geometry --target wasm32-unknown-unknown`
- [ ] No `unsafe` introduced (`unsafe_code = "forbid"`) and Apache-2.0 clean-room boundaries preserved
