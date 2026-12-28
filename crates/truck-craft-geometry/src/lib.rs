//! Geometric primitives: knot vectors, B-splines, NURBS, and T-splines.
//!
//! # Examples
//!
//! ```
//! use truck_craft_geometry::prelude::*;
//!
//! // A quadratic Bezier curve from (0,0,0) through (1,1,0) to (2,0,0)
//! let knot_vec = KnotVector::bezier_knot(2);
//! let ctrl_pts = vec![
//!     Point3::new(0.0, 0.0, 0.0),
//!     Point3::new(1.0, 1.0, 0.0),
//!     Point3::new(2.0, 0.0, 0.0),
//! ];
//! let curve = BsplineCurve::new(knot_vec, ctrl_pts);
//!
//! let mid = curve.evaluate(0.5);    // Point3 at parameter t=0.5
//! let tan = curve.derivative(0.5);  // tangent vector
//! let (t0, t1) = curve.range_tuple(); // (0.0, 1.0)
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

use serde::{Deserialize, Serialize};
use std::{fmt::Debug, ops::Bound};
use truck_craft_core::bounding_box::Bounded;

const INCLUDE_CURVE_TRIALS: usize = 100;
const PRESEARCH_DIVISION: usize = 50;

/// re-export `truck_craft_core`
pub mod base {
    pub use truck_craft_core::{
        assert_near, assert_near2, bounding_box::BoundingBox, cgmath64::*, hash, hash::HashGen,
        prop_assert_near, prop_assert_near2, tolerance::*,
    };
    pub use truck_craft_traits::*;
}
/// NURBS and B-spline curves, surfaces, and knot vectors.
pub mod nurbs;

/// Error types for geometry operations.
pub mod errors;

/// Concrete geometric primitives: [`Plane`](crate::specifieds::Plane), [`Sphere`](crate::specifieds::Sphere), [`Line`](crate::specifieds::Line), etc.
pub mod specifieds;

/// Composite geometry: revolved curves, intersection curves, processor wrappers.
pub mod decorators;

/// T-Spline and T-NURCC surface types.
pub mod t_spline;

mod analytic_curve;
/// Canonical analytic surface recognition and closed-form SSI dispatch.
pub mod analytic_ssi;
mod analytic_surface;
/// [`DeterministicContentHash`](truck_craft_core::DeterministicContentHash) impls for geometry types.
mod content_hash_impls;
/// Subdivision-based topology-guaranteed NURBS surface/surface intersection.
pub mod nurbs_ssi;
/// Kernel spine primitives: canonical coordinate frames and compute budgets.
pub mod spine;
/// Unified intersection topology and second-order surface jet evaluation.
pub mod ssi_topology;
/// Generalized winding numbers with the Antipodal method.
pub mod winding;

/// Trait for extracting an exact polynomial B-spline surface representation.
mod bspline_conversion;
mod parameter_boundary;

/// re-export all modules.
pub mod prelude {
    use crate::*;
    pub use analytic_curve::{AnalyticCircle, AnalyticCurveKind, AnalyticEllipse};
    pub use analytic_ssi::{
        AnalyticIntersection, CanonicalSurface, Cone, Cylinder, IntersectionBranch,
        intersect_canonical, intersect_surfaces, provably_disjoint,
    };
    pub use analytic_surface::{
        AnalyticSurfaceKind, HomogeneousExtrusionSurface, SphericalRevolutionSurface,
        SurfaceParameterAxis, ToroidalSurface, TryIntoAnalyticSurfaceKind,
    };
    pub use base::*;
    pub use bspline_conversion::{
        HomogeneousSurfaceConversion, SupportsExactPatchDomains, SurfaceFrameAxes,
        SurfaceParameterRectangle, TryIntoBsplineSurface, TryIntoHomogeneousBsplineCurve,
        TryIntoHomogeneousBsplineSurface,
    };
    pub use decorators::*;
    pub use errors::*;
    pub use nurbs::*;
    pub use nurbs_ssi::{
        CellKey, GeneralSurfacePatch, IntersectionBranchKind, NormalCone, NurbsIntersection,
        NurbsIntersectionBranch, NurbsIntersectionPoint, OverlapCellInfo, OverlapCellState,
        SsiBudget, SsiError, SsiScratch, SsiSurfaceSource, SurfaceDomain, are_coincident_canonical,
        extract_bilevel_overlap, intersect_bspline_surfaces, intersect_general_surfaces,
        intersect_nurbs_surfaces, intersect_surface_patches, intersect_surface_patches_topology,
        intersect_surface_patches_topology_with_budget, intersect_surface_patches_with_budget,
        intersect_surface_patches_with_scratch, try_analytic_overlap,
    };
    pub use parameter_boundary::BoundaryCurve2D;
    pub use specifieds::*;
    pub use spine::{
        BudgetError, BudgetGuard, CanonicalFrame, ComputeBudget, LocalPoint, LocalVector,
        ScratchVec, try_reserve_budgeted,
    };
    pub use ssi_topology::{
        IntoSsiError, Jet2, OverlapLoop, SingularPoint, SsiTopology, SurfaceJet2, TrimmedSsiCurve,
    };
    pub use t_spline::*;
    pub use winding::{WindingMesh, generalized_winding_number};
}
