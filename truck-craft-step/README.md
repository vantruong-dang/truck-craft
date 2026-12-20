# `truck-craft-step`

<!-- cargo-rdme start -->

**Deprecated.** STEP support moved into `truck_craft_io`, behind its
`step` feature.

Every format truck-craft reads or writes now lives in one crate with a
feature per format, so a caller reaches STEP, IGES and whatever follows
through a single dependency instead of one crate per format. This crate is a
re-export kept so that an existing `truck-craft-step = "0.3"` requirement
keeps resolving and compiling.

Migration is a dependency swap and a name change; the API is unchanged:

```toml
# before
truck-craft-step = "0.3"
# after
truck-craft-io = { version = "0.3", features = ["step"] }
```

```rust
// before
use truck_craft_step::load::Table;
// after
use truck_craft_io::step::load::Table;
```

<!-- cargo-rdme end -->

> The implementation moved to [`truck-craft-io`](../truck-craft-io/); this crate is a re-export.

## License

Apache License 2.0
