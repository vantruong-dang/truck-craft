//! Fillet operations for [`Shell`](truck_craft_topology::Shell) edges.
//!
//! Provides rolling-ball fillet operations: single-edge fillets,
//! fillets with side face updates, and fillets along open or closed wire chains.
//! The [`fillet_edges`] function provides a high-level API that automatically
//! resolves face adjacency from edge IDs.
//!
//! Fillets are POST-CSG and kernel-independent -- nothing here references a
//! boolean backend, which is why the crate sits below both the published
//! `truck-craft-solid` marching kernel and any external SSI boolean backend
//! rather than inside either.

#![forbid(unsafe_code)]
#![cfg_attr(not(debug_assertions), deny(warnings))]
#![deny(clippy::all, rust_2018_idioms)]
#![warn(
    missing_docs,
    missing_debug_implementations,
    trivial_casts,
    trivial_numeric_casts,
    unstable_features,
    unused_import_braces,
    unused_qualifications
)]

pub(crate) use rustc_hash::FxHashSet as HashSet;

#[allow(private_interfaces)]
mod chamfer;
#[allow(private_interfaces)]
mod edge_consumption;
#[allow(private_interfaces)]
mod edge_select;
#[allow(private_interfaces)]
mod ops;

mod chain;
mod convert;
#[allow(private_interfaces)]
mod curved_fillet;
mod error;
mod geometry;
mod params;
mod topology;
mod types;
#[allow(private_interfaces)]
mod vertex_blend;

#[cfg(test)]
mod tests;

pub use chamfer::{ChamferSpec, chamfer_edges, chamfer_edges_shell, chamfer_shell};
pub use convert::{FilletIntersectionCurve, FilletableCurve, FilletableSurface};
pub use edge_consumption::{
    ConsumptionStatus, classify_consumption, collapse_degenerate_edges,
    fillet_with_edge_consumption,
};
pub use edge_select::{fillet_edges, fillet_edges_generic, fillet_edges_with_options};
pub use error::FilletError;
pub use ops::{fillet, fillet_along_wire, fillet_with_side};
pub use params::{FilletOptions, FilletProfile, RadiusSpec};
pub use types::ParameterCurveLinear;
pub use vertex_blend::mixed::{
    EdgeConvexity, classify_edge_convexity, classify_shell_edge_convexity,
    fillet_mixed_convex_concave_corner,
};
pub use vertex_blend::valence_n::fillet_valence_n_vertex;
