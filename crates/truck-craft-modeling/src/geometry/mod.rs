use super::*;
use derive_more::From;
use truck_craft_core::{ContentHasher, DeterministicContentHash};
pub use truck_craft_geometry::prelude::{
    AnalyticCircle, AnalyticCurveKind, AnalyticEllipse, AnalyticSurfaceKind, CanonicalSurface,
    Cone, Cylinder,
};
use truck_craft_geometry::prelude::{
    BoundaryCurve2D, HomogeneousSurfaceConversion, SupportsExactPatchDomains,
    SurfaceParameterRectangle, TryIntoAnalyticSurfaceKind, TryIntoBsplineSurface,
    TryIntoHomogeneousBsplineCurve, TryIntoHomogeneousBsplineSurface,
};
#[doc(hidden)]
pub use truck_craft_geometry::prelude::{algo, inv_or_zero};
pub use truck_craft_geometry::{decorators::*, nurbs::*, specifieds::*, t_spline::*};
mod analytic_metadata;
pub use analytic_metadata::{edge_analytic_curve, face_analytic_carrier};
pub use truck_craft_mesh::PolylineCurve;
use truck_craft_topology::compress::{CompressedTrimmedShell, CompressedTrimmedSolid};
use truck_craft_topology::trimmed::{TrimmedShell, TrimmedSolid};
// Only the rayon-parallel (native) `to_trimmed_with_parameter_curves` builds
// faces directly; the wasm32 arm goes through `to_trimmed_with_face_trims`.
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use rustc_hash::FxHashMap as HashMap;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::hash::Hasher;
use std::{env, iter};
#[cfg(not(target_arch = "wasm32"))]
use truck_craft_topology::trimmed::TrimmedFace;
use truck_craft_traits::SnapCurveEndpoints;
// `web_time::Instant` is `std::time::Instant` on native and falls back to the
// browser performance clock on wasm32, where `std::time::Instant::now()` panics.
use web_time::Instant;

mod conic_arcs;
mod content_hash;
mod curve;
mod domain_projection;
mod parameter_curves;
mod surface;

pub use conic_arcs::{ellipse_arc, hyperbola_segment, parabola_segment};
pub use curve::{Conic2D, Curve, Curve2D};
pub use parameter_curves::{ToCompressedTrimmedParameterCurves, ToTrimmedParameterCurves};
pub use surface::Surface;
