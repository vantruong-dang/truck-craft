//! Boolean operations for solids. Fillets live in `truck-craft-fillet` and shape
//! healing in `truck-craft-healing`; both are post-CSG and kernel-independent.
//!
//! # Examples
//!
//! ```
//! use truck_craft_modeling::*;
//! use truck_craft_solid::or;
//!
//! // Two unit cubes overlapping in a 0.5 cube at one corner.
//! let v = builder::vertex(Point3::origin());
//! let cube_a: Solid = builder::extrude(
//!     &builder::extrude(&builder::extrude(&v, Vector3::unit_x()), Vector3::unit_y()),
//!     Vector3::unit_z(),
//! );
//! let cube_b = builder::translated(&cube_a, Vector3::new(0.5, 0.5, 0.5));
//!
//! // Boolean entry points are Result-shaped: `Ok(Solid)`, or a typed
//! // `ShapeOpsError` -- never a silent `None`.
//! // `truck_craft_modeling::*` brings its own 1-generic `Result` alias into
//! // scope, so leave the binding unannotated rather than shadowing it.
//! let union = or(&cube_a, &cube_b, 0.05);
//! assert!(union.is_ok());
//! ```

#![cfg_attr(not(debug_assertions), deny(warnings))]
#![deny(clippy::all, rust_2018_idioms)]
// Under `--no-default-features` no boolean backend is compiled: the classic
// marcher (`marching-ssi`, the published default) is off and the boolean entry
// points return `ShapeOpsError::NoBackend`. Their generic helpers then go
// unused, so allow dead code in exactly that no-backend configuration.
#![cfg_attr(not(feature = "marching-ssi"), allow(dead_code))]
#![warn(
    missing_docs,
    missing_debug_implementations,
    trivial_casts,
    trivial_numeric_casts,
    unstable_features,
    unused_import_braces,
    unused_qualifications
)]

mod post_audit;
pub use post_audit::{AuditFailure, AuditPolicy, UnauditedSolid};
mod transversal;
pub use transversal::{
    PlaneCut, ShapeOpsCurve, ShapeOpsError, ShapeOpsSurface, ShellOrientationHints,
    SnapCurveEndpoints, and, and_normalized, and_with_orientation_hints, clip_half_space_z,
    difference, difference_normalized, or, or_normalized, plane_cut, symmetric_difference,
};
mod offset;
pub use offset::{
    JoinMode, OffsetError, OffsetSide, OffsetSurface, ShellSide, ThickenInput,
    offset_analytic_surface, offset_solid, offset_surface, shell_solid_closed_void,
    shell_solid_side, shell_solid_with_side, thicken_shell, thicken_surface,
};
mod section;
pub use section::section_solid_by_plane;
pub use truck_craft_modeling::{
    AnalyticCurveKind, AnalyticSurfaceKind, edge_analytic_curve, face_analytic_carrier,
};
mod shelling;
mod shelling_rim;
pub use shelling::{ShellError, shell_solid};
pub mod direct_edit;
pub use direct_edit::{SolidError, delete_faces, move_faces, push_pull_face};
pub mod draft;
pub use draft::draft_faces;
pub mod feature;
pub use feature::{drill_hole_to_next_face, extrude_up_to_face};
