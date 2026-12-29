//! Integrated geometric and topological modeling algorithms.
//!
//! # Examples
//!
//! ```
//! use truck_craft_modeling::*;
//!
//! // Build a unit cube by three successive extrusions: point -> edge -> face -> solid
//! let v = builder::vertex(Point3::new(-0.5, -0.5, -0.5));
//! let e = builder::extrude(&v, Vector3::unit_x());
//! let f = builder::extrude(&e, Vector3::unit_y());
//! let cube: Solid = builder::extrude(&f, Vector3::unit_z());
//!
//! assert_eq!(cube.boundaries()[0].len(), 6); // six faces
//! ```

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

/// re-export `truck_craft_core`.
pub mod base {
    pub use truck_craft_core::{
        assert_near, assert_near2, bounding_box::BoundingBox, cgmath64::*, prop_assert_near,
        prop_assert_near2, tolerance::*,
    };
    pub use truck_craft_traits::*;
}
pub use base::*;

/// geometrical elements
pub mod geometry;
pub use geometry::*;

/// topological elements
pub mod topology {
    use crate::{Curve, Point3, Surface};
    truck_craft_topology::prelude!(Point3, Curve, Surface, pub);
}
pub use topology::*;

/// topological utility: [`Mapped`], [`Sweep`], and [`ClosedSweep`].
///
/// [`Mapped`]: ./topo_traits/trait.Mapped.html
/// [`Sweep`]: ./topo_traits/trait.Sweep.html
/// [`ClosedSweep`]: ./topo_traits/trait.ClosedSweep.html
pub mod topo_traits {
    /// Creates closure for transformation
    pub trait GeometricMapping<T>: Copy {
        /// Creates closure for transformation
        fn mapping(self) -> impl Fn(&T) -> T;
    }

    /// Creates closure for connect two geometries
    pub trait Connector<T, H>: Copy {
        /// Creates closure for connect two geometries
        fn connector(self) -> impl Fn(&T, &T) -> H;
    }

    /// Mapping, duplicates and moves a topological element.
    pub trait Mapped<T>: Sized {
        /// Returns a new topology whose points are mapped by `point_closure`,
        /// curves are mapped by `curve_closure`,
        /// and surfaces are mapped by `surface_closure`.
        #[doc(hidden)]
        fn mapped(&self, trans: T) -> Self;
    }

    /// Abstract sweeping, builds a circle-arc, a prism, a half torus, and so on.
    pub trait Sweep<T, Pc, Cc, Swept> {
        /// Transform topologies and connect vertices and edges in boundaries.
        fn sweep(&self, trans: T, point_connector: Pc, curve_connector: Cc) -> Swept;
    }

    /// Abstract multi sweeping, builds a circle-arc, a prism, a half torus, and so on.
    pub trait MultiSweep<T, Pc, Cc, Swept> {
        /// Transform topologies and connect vertices and edges in boundaries.
        fn multi_sweep(
            &self,
            trans: T,
            point_connector: Pc,
            curve_connector: Cc,
            division: usize,
        ) -> Swept;
    }

    /// closed sweep, builds a closed torus, and so on.
    pub trait ClosedSweep<T, Pc, Cc, Swept>: MultiSweep<T, Pc, Cc, Swept> {
        /// Transform topologies and connect vertices and edges in boundaries.
        fn closed_sweep(
            &self,
            trans: T,
            point_connector: Pc,
            curve_connector: Cc,
            division: usize,
        ) -> Swept;
    }
}
pub use topo_traits::*;

/// `Result` with crate's errors.
pub type Result<T> = std::result::Result<T, errors::Error>;

/// Axis-aligned bounds that are actually bounds (unlike a vertex hull).
pub mod bounding;
/// the building model utility API
pub mod builder;
pub use builder::{
    AnalyticRevolveAngle, ArcSweepProfile, revolve_analytic, sweep_along_arc_analytic,
};
mod closed_sweep;
/// declare errors
pub mod errors;
mod geom_impls;
mod mapped;
mod multi_sweep;
/// primitive shapes
pub mod primitive;
/// Planar profile normalization and solid construction from profiles.
pub mod profile;
#[path = "sweep.rs"]
mod sweep;
/// General RMF path sweep with analytic surface preservation and corner modes.
#[path = "sweep/mod.rs"]
pub mod sweep_path;
pub use sweep_path::{
    CornerMode, ModelingError, RmfFrame, SweepOptions, compute_double_reflection_frames,
    sweep_profile_along_path,
};
/// N-sided boundary wire surface fill via exact compatible Coons patches.
pub mod fill;
pub use fill::fill_boundary_wire;
/// General multi-section loft supporting wire-to-wire and corner-to-side transitions.
pub mod loft;
pub use loft::{LoftOptions, LoftSeamAlignment, LoftSection, loft_sections};
/// Analytical swept-volume envelope construction for linear and planar-arc motions.
pub mod swept;
pub use swept::{sweep_solid_linear, sweep_solid_planar_arc};
mod topo_impls;

#[cfg(feature = "fillet")]
mod fillet_impl;

/// Font outline ingestion and conversion to wires.
///
/// Requires the `font` feature flag. Re-exports from [`ttf_parser`].
#[cfg(feature = "font")]
pub mod text;

/// Fillet operations for shell edges.
///
/// Requires the `fillet` feature flag. Re-exports from [`truck_craft_fillet`].
#[cfg(feature = "fillet")]
pub use truck_craft_fillet::{
    FilletError, FilletIntersectionCurve, FilletOptions, FilletProfile, RadiusSpec,
    fillet_edges_generic as fillet_edges,
};
