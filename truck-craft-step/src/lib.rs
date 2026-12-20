//! **Deprecated.** STEP support moved into [`truck_craft_io`], behind its
//! `step` feature.
//!
//! Every format truck-craft reads or writes now lives in one crate with a
//! feature per format, so a caller reaches STEP, IGES and whatever follows
//! through a single dependency instead of one crate per format. This crate is a
//! re-export kept so that an existing `truck-craft-step = "0.3"` requirement
//! keeps resolving and compiling.
//!
//! Migration is a dependency swap and a name change; the API is unchanged:
//!
//! ```toml
//! # before
//! truck-craft-step = "0.3"
//! # after
//! truck-craft-io = { version = "0.3", features = ["step"] }
//! ```
//!
//! ```ignore
//! // before
//! use truck_craft_step::load::Table;
//! // after
//! use truck_craft_io::step::load::Table;
//! ```

#![deny(clippy::all, rust_2018_idioms)]

#[doc(inline)]
pub use truck_craft_io::step::*;
