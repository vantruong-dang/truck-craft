//! Topology-guaranteed NURBS surface/surface intersection.
//!
//! The module follows the subdivision + normal-cone paradigm of Yang, Jia and
//! Yan (ACM Transactions on Graphics 42(6), 2023): candidate surface pairs are
//! extracted as positive-weight rational Bezier patches, pruned by convex-hull
//! bounding boxes, subdivided adaptively around small loops
//! and tangencies, and finally traced in both parameter domains with Newton
//! refinement.
//!
//! The public entry points accept trimmed parameter rectangles and a geometric
//! tolerance. Every reported sample is refined onto both surfaces; singular
//! contacts and isolated points are reported separately. Coincident open
//! regions are detected and flagged instead of being emitted as spurious
//! curves.

mod bezier;
mod eval;
mod overlap;
mod root;
mod search;
mod singular;
mod trace;

use crate::prelude::*;
use crate::spine::ComputeBudget;
use bezier::{Aabb3, domain_control_bbox, extract_bezier_patches_overlapping};
use eval::PreparedSurface;
use rustc_hash::FxHashMap;
use search::SearchOptions;
use std::fmt;
use trace::{RawBranch, SeedOutcome, StopKind, TangentKind, Tracer};

pub use overlap::{
    CellKey, MAX_CELL_LEVEL, NormalCone, OverlapCellInfo, OverlapCellState,
    are_coincident_canonical, extract_bilevel_overlap, try_analytic_overlap,
};
pub use singular::{
    CellSingularOutcome, HessianAnalysis, HessianKind, analyze_hessian, converge_singular_point,
    det2x2_exact, detect_small_closed_loop, extract_singular_graph, solve_saddle_directions,
    split_f64, two_prod, two_sum,
};

/// Error returned by the general NURBS intersection entry points.
#[derive(Clone, Debug, PartialEq)]
pub enum SsiError {
    /// The requested UV rectangle is empty, non-finite or outside the surface.
    InvalidDomain,
    /// The geometric tolerance is not a finite positive number.
    InvalidTolerance,
    /// The surface representation cannot be converted to a supported form.
    UnsupportedSurface,
    /// The tracing budget was exhausted before the request could be completed.
    BudgetExceeded,
}

impl fmt::Display for SsiError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDomain => formatter.write_str("invalid surface parameter domain"),
            Self::InvalidTolerance => formatter.write_str("invalid intersection tolerance"),
            Self::UnsupportedSurface => {
                formatter.write_str("surface representation is unsupported for NURBS SSI")
            }
            Self::BudgetExceeded => formatter.write_str("NURBS SSI tracing budget was exhausted"),
        }
    }
}

impl std::error::Error for SsiError {}
pub(crate) type SsiResult<T> = std::result::Result<T, SsiError>;

/// Closed `(u, v)` rectangle in a surface's own parameter domain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceDomain {
    /// The inclusive `u` parameter interval.
    pub u: (f64, f64),
    /// The inclusive `v` parameter interval.
    pub v: (f64, f64),
}

impl SurfaceDomain {
    /// Creates a domain after validating that both intervals are finite and ordered.
    pub fn new(u0: f64, u1: f64, v0: f64, v1: f64) -> SsiResult<Self> {
        if !u0.is_finite()
            || !u1.is_finite()
            || !v0.is_finite()
            || !v1.is_finite()
            || u1 <= u0
            || v1 <= v0
        {
            return Err(SsiError::InvalidDomain);
        }
        Ok(Self {
            u: (u0, u1),
            v: (v0, v1),
        })
    }

    /// Builds the full knot domain of a homogeneous B-spline surface.
    pub fn full(surface: &BsplineSurface<Vector4>) -> SsiResult<Self> {
        let ku = surface.knot_vector_u();
        let kv = surface.knot_vector_v();
        if ku.is_empty() || kv.is_empty() {
            return Err(SsiError::UnsupportedSurface);
        }
        Self::new(ku[0], ku[ku.len() - 1], kv[0], kv[kv.len() - 1])
    }

    /// Returns the rectangle in the tuple form used by the geometry conversion traits.
    pub fn rectangle(&self) -> ((f64, f64), (f64, f64)) {
        (self.u, self.v)
    }

    fn contains_point(&self, parameter: Point2) -> bool {
        parameter.x >= self.u.0
            && parameter.x <= self.u.1
            && parameter.y >= self.v.0
            && parameter.y <= self.v.1
    }
}

/// A homogeneous B-spline surface restricted to a trimmed parameter rectangle.
#[derive(Clone, Debug)]
pub struct GeneralSurfacePatch {
    surface: BsplineSurface<Vector4>,
    domain: SurfaceDomain,
}

impl GeneralSurfacePatch {
    /// Wraps a homogeneous B-spline surface and validates the requested domain.
    pub fn new(surface: BsplineSurface<Vector4>, domain: SurfaceDomain) -> SsiResult<Self> {
        let full = SurfaceDomain::full(&surface)?;
        if domain.u.1 <= full.u.0
            || domain.u.0 >= full.u.1
            || domain.v.1 <= full.v.0
            || domain.v.0 >= full.v.1
        {
            return Err(SsiError::InvalidDomain);
        }
        Ok(Self { surface, domain })
    }

    /// Wraps a NURBS surface with the given domain.
    pub fn from_nurbs(surface: &NurbsSurface<Vector4>, domain: SurfaceDomain) -> SsiResult<Self> {
        Self::new(surface.non_rationalized().clone(), domain)
    }

    /// Wraps a NURBS surface over its full knot domain.
    pub fn full_nurbs(surface: &NurbsSurface<Vector4>) -> SsiResult<Self> {
        let domain = SurfaceDomain::full(surface.non_rationalized())?;
        Self::new(surface.non_rationalized().clone(), domain)
    }

    /// Returns the homogeneous B-spline carrier.
    pub fn surface(&self) -> &BsplineSurface<Vector4> {
        &self.surface
    }

    /// Returns the trimmed parameter domain.
    pub fn domain(&self) -> SurfaceDomain {
        self.domain
    }
}

/// Type that can supply a homogeneous surface patch for intersection.
pub trait SsiSurfaceSource {
    /// Builds the patch used by the NURBS intersection engine.
    fn to_ssi_patch(&self, domain: SurfaceDomain) -> SsiResult<GeneralSurfacePatch>;
}

impl SsiSurfaceSource for GeneralSurfacePatch {
    fn to_ssi_patch(&self, _domain: SurfaceDomain) -> SsiResult<GeneralSurfacePatch> {
        Ok(self.clone())
    }
}

impl SsiSurfaceSource for NurbsSurface<Vector4> {
    fn to_ssi_patch(&self, domain: SurfaceDomain) -> SsiResult<GeneralSurfacePatch> {
        GeneralSurfacePatch::from_nurbs(self, domain)
    }
}

impl SsiSurfaceSource for BsplineSurface<Vector4> {
    fn to_ssi_patch(&self, domain: SurfaceDomain) -> SsiResult<GeneralSurfacePatch> {
        GeneralSurfacePatch::new(self.clone(), domain)
    }
}

impl SsiSurfaceSource for BsplineSurface<Point3> {
    fn to_ssi_patch(&self, domain: SurfaceDomain) -> SsiResult<GeneralSurfacePatch> {
        let rows = self
            .control_points()
            .iter()
            .map(|row| {
                row.iter()
                    .map(|point| Vector4::new(point.x, point.y, point.z, 1.0))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let surface = BsplineSurface::new_unchecked(self.knot_vectors().clone(), rows);
        GeneralSurfacePatch::new(surface, domain)
    }
}

impl SsiSurfaceSource for Plane {
    fn to_ssi_patch(&self, domain: SurfaceDomain) -> SsiResult<GeneralSurfacePatch> {
        let (u0, u1) = domain.u;
        let (v0, v1) = domain.v;
        let p00 = self.evaluate(u0, v0);
        let p10 = self.evaluate(u1, v0);
        let p01 = self.evaluate(u0, v1);
        let p11 = self.evaluate(u1, v1);
        let lift = |point: Point3| Vector4::new(point.x, point.y, point.z, 1.0);
        let rows = vec![vec![lift(p00), lift(p01)], vec![lift(p10), lift(p11)]];
        let knots = (
            KnotVector::from(vec![u0, u0, u1, u1]),
            KnotVector::from(vec![v0, v0, v1, v1]),
        );
        let surface = BsplineSurface::new_unchecked(knots, rows);
        GeneralSurfacePatch::new(surface, domain)
    }
}

impl SsiSurfaceSource for Sphere {
    fn to_ssi_patch(&self, domain: SurfaceDomain) -> SsiResult<GeneralSurfacePatch> {
        let surface = self
            .try_into_homogeneous_bspline_surface()
            .ok_or(SsiError::UnsupportedSurface)?;
        GeneralSurfacePatch::new(surface, domain)
    }
}

impl SsiSurfaceSource for Torus {
    fn to_ssi_patch(&self, domain: SurfaceDomain) -> SsiResult<GeneralSurfacePatch> {
        let surface = self
            .try_into_homogeneous_bspline_surface()
            .ok_or(SsiError::UnsupportedSurface)?;
        GeneralSurfacePatch::new(surface, domain)
    }
}

/// Kind of an intersection branch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntersectionBranchKind {
    /// A transversal branch with distinct surface normals along the curve.
    Transverse,
    /// A tangential (grazing) branch whose normals remain parallel.
    Tangential,
}

/// One sampled intersection branch in both surface parameter frames.
#[derive(Clone, Debug, PartialEq)]
pub struct NurbsIntersectionBranch {
    /// Ordered model-space samples along the branch.
    pub points: Vec<Point3>,
    /// Parameter samples on the first surface.
    pub uv_a: Vec<Point2>,
    /// Parameter samples on the second surface.
    pub uv_b: Vec<Point2>,
    /// Whether the branch closes back onto its first point.
    pub closed: bool,
    /// Whether the branch is transversal or tangential.
    pub kind: IntersectionBranchKind,
}

/// An isolated or singular contact sample with both surface parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NurbsIntersectionPoint {
    /// Model-space position.
    pub point: Point3,
    /// Parameter on the first surface.
    pub uv_a: Point2,
    /// Parameter on the second surface.
    pub uv_b: Point2,
}

/// Full result of a NURBS/NURBS intersection.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NurbsIntersection {
    /// Traced intersection branches.
    pub branches: Vec<NurbsIntersectionBranch>,
    /// Isolated tangential contacts.
    pub isolated_points: Vec<NurbsIntersectionPoint>,
    /// Points where branches meet or the intersection has a singularity.
    pub singular_points: Vec<NurbsIntersectionPoint>,
    /// Whether an open coincident region was detected and excluded.
    pub has_coincident_region: bool,
}

impl NurbsIntersection {
    /// Returns whether no branch, point or coincident region was reported.
    pub fn is_empty(&self) -> bool {
        self.branches.is_empty()
            && self.isolated_points.is_empty()
            && self.singular_points.is_empty()
            && !self.has_coincident_region
    }
}

/// Intersects two NURBS surface patches restricted to the supplied domains.
pub fn intersect_nurbs_surfaces(
    surface_a: &NurbsSurface<Vector4>,
    domain_a: SurfaceDomain,
    surface_b: &NurbsSurface<Vector4>,
    domain_b: SurfaceDomain,
    tolerance: f64,
) -> SsiResult<NurbsIntersection> {
    let patch_a = GeneralSurfacePatch::from_nurbs(surface_a, domain_a)?;
    let patch_b = GeneralSurfacePatch::from_nurbs(surface_b, domain_b)?;
    intersect_surface_patches(&patch_a, &patch_b, tolerance)
}

/// Intersects two homogeneous B-spline surface patches restricted to the supplied domains.
pub fn intersect_bspline_surfaces(
    surface_a: &BsplineSurface<Vector4>,
    domain_a: SurfaceDomain,
    surface_b: &BsplineSurface<Vector4>,
    domain_b: SurfaceDomain,
    tolerance: f64,
) -> SsiResult<NurbsIntersection> {
    let patch_a = GeneralSurfacePatch::new(surface_a.clone(), domain_a)?;
    let patch_b = GeneralSurfacePatch::new(surface_b.clone(), domain_b)?;
    intersect_surface_patches(&patch_a, &patch_b, tolerance)
}

/// Intersects two general homogeneous-patch sources with explicit UV domains.
pub fn intersect_general_surfaces<S0, S1>(
    surface_a: &S0,
    domain_a: SurfaceDomain,
    surface_b: &S1,
    domain_b: SurfaceDomain,
    tolerance: f64,
) -> SsiResult<NurbsIntersection>
where
    S0: SsiSurfaceSource,
    S1: SsiSurfaceSource,
{
    let patch_a = surface_a.to_ssi_patch(domain_a)?;
    let patch_b = surface_b.to_ssi_patch(domain_b)?;
    intersect_surface_patches(&patch_a, &patch_b, tolerance)
}

/// Hard resource budget guarding subdivision, overlap extraction, and
/// boundary chaining against degenerate runaway allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SsiBudget {
    /// Maximum number of 4D subdivision cells visited before failing closed.
    pub max_subdivision_cells: usize,
    /// Maximum subdivision depth.
    pub max_depth: u8,
    /// Maximum number of confirmed 2D overlap cells retained.
    pub max_overlap_cells: usize,
    /// Maximum number of boundary half-edge chaining steps.
    pub max_boundary_steps: usize,
}

impl Default for SsiBudget {
    fn default() -> Self {
        Self {
            max_subdivision_cells: 65_536,
            max_depth: 30,
            max_overlap_cells: 16_384,
            max_boundary_steps: 4_096,
        }
    }
}

/// Reusable per-worker scratch memory for subdivision, overlap extraction, and
/// tracing.
///
/// The search stack and overlap buffers are cleared, never reallocated, between
/// surface pairs. Callers keep one `SsiScratch` per worker thread and wrap it
/// in a `std::mem::DropGuard` so early error returns release the logical
/// contents while retaining the allocation for the next pair.
#[derive(Clone, Debug, Default)]
pub struct SsiScratch {
    pub(crate) search_cells: Vec<search::SearchCell>,
    pub(crate) coarse_queue: Vec<CellKey>,
    pub(crate) degenerate_cells: Vec<CellKey>,
    pub(crate) overlap_cells: FxHashMap<CellKey, OverlapCellInfo>,
    pub(crate) boundary_scratch: Vec<[f64; 4]>,
}

impl SsiScratch {
    /// Creates an empty scratch workspace.
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears every logical buffer while retaining its allocation.
    pub fn clear(&mut self) {
        self.search_cells.clear();
        self.coarse_queue.clear();
        self.degenerate_cells.clear();
        self.overlap_cells.clear();
        self.boundary_scratch.clear();
    }

    /// Whether every logical buffer in this scratch workspace is empty.
    pub fn is_empty(&self) -> bool {
        self.search_cells.is_empty()
            && self.coarse_queue.is_empty()
            && self.degenerate_cells.is_empty()
            && self.overlap_cells.is_empty()
            && self.boundary_scratch.is_empty()
    }

    /// Total retained capacity across reusable buffers.
    pub fn retained_capacity(&self) -> usize {
        self.search_cells.capacity()
            + self.coarse_queue.capacity()
            + self.degenerate_cells.capacity()
            + self.overlap_cells.capacity()
            + self.boundary_scratch.capacity()
    }
}

/// Core intersection routine operating on validated homogeneous patches.
pub fn intersect_surface_patches(
    patch_a: &GeneralSurfacePatch,
    patch_b: &GeneralSurfacePatch,
    tolerance: f64,
) -> SsiResult<NurbsIntersection> {
    let mut scratch = SsiScratch::new();
    intersect_surface_patches_with_scratch(patch_a, patch_b, tolerance, &mut scratch)
}

/// Core intersection routine reusing the supplied worker-local [`SsiScratch`].
///
/// A `DropGuard` clears the scratch on every exit path, including `?` errors,
/// so the next pair starts from a clean workspace with retained capacity.
pub fn intersect_surface_patches_with_scratch(
    patch_a: &GeneralSurfacePatch,
    patch_b: &GeneralSurfacePatch,
    tolerance: f64,
    scratch: &mut SsiScratch,
) -> SsiResult<NurbsIntersection> {
    intersect_surface_patches_with_budget(
        patch_a,
        patch_b,
        tolerance,
        SsiBudget::default(),
        scratch,
    )
}

/// Core intersection routine with an explicit [`SsiBudget`] and reusable
/// [`SsiScratch`].
pub fn intersect_surface_patches_with_budget(
    patch_a: &GeneralSurfacePatch,
    patch_b: &GeneralSurfacePatch,
    tolerance: f64,
    budget: SsiBudget,
    scratch: &mut SsiScratch,
) -> SsiResult<NurbsIntersection> {
    let mut scratch = std::mem::DropGuard::new(scratch, |workspace| workspace.clear());
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(SsiError::InvalidTolerance);
    }
    if !patch_a
        .domain
        .contains_point(Point2::new(patch_a.domain.u.0, patch_a.domain.v.0))
    {
        return Err(SsiError::InvalidDomain);
    }
    let prepared_a = PreparedSurface::new(&patch_a.surface, patch_a.domain)?;
    let prepared_b = PreparedSurface::new(&patch_b.surface, patch_b.domain)?;
    let scene_scale = prepared_a.scale.max(prepared_b.scale);
    let accept_tolerance = tolerance.min(scene_scale * 1.0e-11).max(1.0e-15);
    let bbox_tolerance = (scene_scale * 1.0e-12).max(accept_tolerance * 0.25);
    let stop_diagonal = (prepared_a.scale.min(prepared_b.scale) / 8.0).max(scene_scale * 1.0e-7);
    let coincident_tolerance = (scene_scale * 1.0e-12).max(1.0e-13);

    let bbox_a = domain_control_bbox(&prepared_a.surface, patch_a.domain);
    let bbox_b = domain_control_bbox(&prepared_b.surface, patch_b.domain);
    if let (Some(ba), Some(bb)) = (bbox_a.as_ref(), bbox_b.as_ref())
        && !ba.intersects(bb, bbox_tolerance)
    {
        return Ok(NurbsIntersection::default());
    }
    let mut extract_budget = ComputeBudget::new(
        budget.max_subdivision_cells,
        budget.max_subdivision_cells.max(65_536),
        usize::from(budget.max_depth).max(1),
        64 * 1024 * 1024,
    );
    let patches_a = extract_bezier_patches_overlapping(
        &prepared_a.surface,
        patch_a.domain,
        bbox_b.as_ref(),
        bbox_tolerance,
        &mut extract_budget,
    )?;
    let patches_b = extract_bezier_patches_overlapping(
        &prepared_b.surface,
        patch_b.domain,
        bbox_a.as_ref(),
        bbox_tolerance,
        &mut extract_budget,
    )?;
    if patches_a.is_empty() || patches_b.is_empty() {
        return Ok(NurbsIntersection::default());
    }
    let search = search::search_intersections(
        &patches_a,
        &patches_b,
        &SearchOptions {
            tolerance: accept_tolerance,
            bbox_tolerance,
            stop_diagonal,
            coincident_tolerance,
            budget,
        },
        &mut scratch,
    )?;
    let tracer = Tracer::new(&prepared_a, &prepared_b, accept_tolerance, scene_scale);
    let mut seeds = search.seeds;
    seeds.sort_by(|left, right| {
        left.point
            .to_vec()
            .magnitude2()
            .total_cmp(&right.point.to_vec().magnitude2())
            .then_with(|| left.state[0].total_cmp(&right.state[0]))
            .then_with(|| left.state[1].total_cmp(&right.state[1]))
            .then_with(|| left.state[2].total_cmp(&right.state[2]))
            .then_with(|| left.state[3].total_cmp(&right.state[3]))
    });

    let mut raw_branches = Vec::new();
    let mut branch_bboxes: Vec<BranchAabbIndex> = Vec::new();
    let mut isolated = Vec::new();
    let mut singular = Vec::new();
    let mut has_coincident_region = search.coincident;
    for seed in seeds {
        if tracer.is_coincident_state(seed.state, coincident_tolerance) {
            has_coincident_region = true;
            continue;
        }
        let skip_tolerance = (seed.cell_size * 0.02).max(accept_tolerance * 100.0);
        if branch_covers_seed(&raw_branches, &branch_bboxes, &tracer, seed, skip_tolerance) {
            continue;
        }
        let outcome = tracer.trace_seed(seed.state, seed.cell_size);
        match outcome {
            SeedOutcome::Branch(branch) => {
                branch_bboxes.push(BranchAabbIndex::from_nodes(&branch.nodes));
                raw_branches.push(branch);
            }
            SeedOutcome::SingularBranches(point, state, branches) => {
                singular.push(NurbsIntersectionPoint {
                    point,
                    uv_a: Point2::new(state[0], state[1]),
                    uv_b: Point2::new(state[2], state[3]),
                });
                for branch in branches {
                    branch_bboxes.push(BranchAabbIndex::from_nodes(&branch.nodes));
                    raw_branches.push(branch);
                }
            }
            SeedOutcome::Isolated(point, state) => {
                isolated.push(NurbsIntersectionPoint {
                    point,
                    uv_a: Point2::new(state[0], state[1]),
                    uv_b: Point2::new(state[2], state[3]),
                });
            }
            SeedOutcome::Singular(point, state) => {
                singular.push(NurbsIntersectionPoint {
                    point,
                    uv_a: Point2::new(state[0], state[1]),
                    uv_b: Point2::new(state[2], state[3]),
                });
            }
            SeedOutcome::Failed => {}
        }
    }

    let point_tolerance = scene_scale * 1.0e-5;
    let stitch_tolerance = point_tolerance * 10.0;
    let micro_limit = scene_scale * 1.0e-2;
    let mut singular_candidates = singular;
    let mut micro_isolated = Vec::new();
    let mut filtered_branches = Vec::new();
    for mut branch in raw_branches {
        if let StopKind::Singular(point) = branch.start_stop {
            singular_candidates.push(point.into_intersection_point(&branch, true));
        }
        if let StopKind::Singular(point) = branch.end_stop {
            singular_candidates.push(point.into_intersection_point(&branch, false));
        }
        let branch_max_sin = branch
            .nodes
            .iter()
            .step_by((branch.nodes.len() / 16).max(1))
            .map(|node| tracer.normal_sin_at(node.state))
            .fold(0.0_f64, f64::max);
        let tangent_branch = branch_kind(&tracer, &branch) == IntersectionBranchKind::Tangential
            || branch_max_sin < 1.0e-2;
        if !tangent_branch {
            for node in &branch.singular_nodes {
                singular_candidates.push(NurbsIntersectionPoint {
                    point: node.point,
                    uv_a: node.uv_a,
                    uv_b: node.uv_b,
                });
            }
        }
        if let Some(node) = branch.nodes.get(branch.nodes.len() / 2)
            && tracer.is_coincident_state(node.state, coincident_tolerance)
        {
            has_coincident_region = true;
            continue;
        }
        let length = branch_length(&branch);
        let valid_tiny_loop =
            branch.closed && branch.nodes.len() >= 8 && length > accept_tolerance * 10.0;
        if length < micro_limit && !valid_tiny_loop {
            for node in &branch.nodes {
                micro_isolated.push(NurbsIntersectionPoint {
                    point: node.point,
                    uv_a: node.uv_a,
                    uv_b: node.uv_b,
                });
            }
            continue;
        }
        if !branch.closed && branch.nodes.len() >= 2 {
            let first = branch.nodes[0];
            let last = branch.nodes[branch.nodes.len() - 1];
            if first.point.distance(last.point) <= stitch_tolerance {
                let start_step = branch.nodes[1].point - first.point;
                let end_step = branch.nodes[branch.nodes.len() - 2].point - last.point;
                if start_step.dot(end_step) < 0.0 {
                    branch.closed = true;
                    branch.start_stop = StopKind::None;
                    branch.end_stop = StopKind::None;
                } else {
                    for node in &branch.nodes {
                        micro_isolated.push(NurbsIntersectionPoint {
                            point: node.point,
                            uv_a: node.uv_a,
                            uv_b: node.uv_b,
                        });
                    }
                    continue;
                }
            }
        }
        let mut branch = branch;
        clean_branch_nodes(&mut branch.nodes);
        filtered_branches.push(branch);
    }
    let mut raw_branches = dedup_branches(filtered_branches, scene_scale);
    let mut branch_singular_hits = Vec::with_capacity(raw_branches.len());
    for branch in &raw_branches {
        let hits = branch_singular_points(&tracer, branch);
        for (_, node) in &hits {
            singular_candidates.push(NurbsIntersectionPoint {
                point: node.point,
                uv_a: node.uv_a,
                uv_b: node.uv_b,
            });
        }
        branch_singular_hits.push(hits);
    }
    let mut singular_points = dedup_points(singular_candidates, scene_scale * 1.0e-3);
    let mut split_branches = Vec::new();
    for (branch_index, branch) in raw_branches.iter().enumerate() {
        let mut cuts: Vec<(usize, trace::TraceNode)> = branch_singular_hits[branch_index]
            .iter()
            .filter(|(_, node)| tracer.node_on_trim_boundary(node))
            .cloned()
            .collect();
        cuts.sort_by_key(|(index, _)| *index);
        cuts.dedup_by_key(|(index, _)| *index);
        cuts.retain(|(index, _)| *index > 0 && *index + 1 < branch.nodes.len());
        if branch.closed || cuts.is_empty() {
            split_branches.push(branch.clone());
            continue;
        }
        let mut boundaries = vec![(0_usize, branch.nodes[0])];
        boundaries.extend(cuts.iter().copied());
        boundaries.push((branch.nodes.len() - 1, branch.nodes[branch.nodes.len() - 1]));
        for window_index in 0..boundaries.len() - 1 {
            let (start_index, start_node) = boundaries[window_index];
            let (end_index, end_node) = boundaries[window_index + 1];
            let mut nodes = branch.nodes[start_index..=end_index].to_vec();
            if let Some(first) = nodes.first_mut() {
                *first = start_node;
            }
            if let Some(last) = nodes.last_mut() {
                *last = end_node;
            }
            if nodes.len() < 2 {
                continue;
            }
            let start_stop = if window_index == 0 {
                branch.start_stop
            } else {
                StopKind::None
            };
            let end_stop = if window_index + 2 == boundaries.len() {
                branch.end_stop
            } else {
                StopKind::None
            };
            split_branches.push(RawBranch {
                nodes,
                closed: false,
                start_stop,
                end_stop,
                singular_nodes: Vec::new(),
            });
        }
    }
    let split_branches = dedup_branches(split_branches, scene_scale);
    let split_branches = remove_redundant_branches(split_branches, scene_scale);
    raw_branches = stitch_branches(split_branches, &tracer, stitch_tolerance);
    raw_branches = dedup_branches(raw_branches, scene_scale);
    raw_branches = remove_redundant_branches(raw_branches, scene_scale);
    let mut branches = Vec::with_capacity(raw_branches.len());
    for branch in &raw_branches {
        let (points, uv_a, uv_b) = branch_arrays(branch);
        let kind = branch_kind(&tracer, branch);
        branches.push(NurbsIntersectionBranch {
            points,
            uv_a,
            uv_b,
            closed: branch.closed,
            kind,
        });
    }
    isolated.extend(micro_isolated);
    let mut isolated_points: Vec<_> = dedup_points(isolated, point_tolerance)
        .into_iter()
        .filter(|point| {
            let nearest = raw_branches
                .iter()
                .map(|branch| polyline_distance(point.point, &branch.nodes))
                .fold(f64::INFINITY, f64::min);
            // A near-tangent point inside a small closed transverse loop is
            // the loop center sampled within tolerance, not a genuine contact:
            // the exact intersection is the surrounding circle. Drop it so a
            // tiny circle stays a TransverseCurves loop with no fake singular
            // node. Genuine isolated tangencies have no enclosing closed loop
            // and are kept.
            nearest > point_tolerance
                && !raw_branches
                    .iter()
                    .any(|branch| point_inside_closed_branch_uv(point.uv_a, point.uv_b, branch))
        })
        .collect();
    let branch_touch_tolerance = scene_scale * 1.0e-2;
    let candidates = std::mem::take(&mut singular_points);
    singular_points = Vec::new();
    for candidate in candidates {
        let distances: Vec<f64> = raw_branches
            .iter()
            .map(|branch| polyline_distance(candidate.point, &branch.nodes))
            .collect();
        let nearest = distances.iter().copied().fold(f64::INFINITY, f64::min);
        if nearest > branch_touch_tolerance {
            isolated_points.push(candidate);
            continue;
        }
        if tracer.uv_on_collapsed_boundary(candidate.uv_a, candidate.uv_b) {
            let branches_near = distances
                .iter()
                .filter(|distance| **distance <= point_tolerance * 10.0)
                .count();
            // A parameter pole crossed by a single smooth branch is a regular
            // curve point; two or more branches meeting there form a true
            // singular contact.
            if branches_near < 2 {
                continue;
            }
        }
        singular_points.push(candidate);
    }
    isolated_points = dedup_points(isolated_points, point_tolerance);
    isolated_points.retain(|point| {
        singular_points
            .iter()
            .all(|candidate| candidate.point.distance(point.point) > point_tolerance * 10.0)
    });
    singular_points.retain(|candidate| {
        isolated_points
            .iter()
            .all(|point| candidate.point.distance(point.point) > point_tolerance * 10.0)
    });
    sort_branches(&mut branches);
    Ok(NurbsIntersection {
        branches,
        isolated_points,
        singular_points,
        has_coincident_region,
    })
}

/// Intersects two homogeneous surface patches and returns the unified
/// [`SsiTopology`], populating [`SsiTopology::OverlapRegions`] boundary loops
/// via bilevel 4D extraction when a coincident region is found.
pub fn intersect_surface_patches_topology(
    patch_a: &GeneralSurfacePatch,
    patch_b: &GeneralSurfacePatch,
    tolerance: f64,
) -> SsiResult<SsiTopology> {
    let mut scratch = SsiScratch::new();
    intersect_surface_patches_topology_with_budget(
        patch_a,
        patch_b,
        tolerance,
        SsiBudget::default(),
        &mut scratch,
    )
}

/// Intersects two homogeneous surface patches with explicit [`SsiBudget`] and
/// reusable [`SsiScratch`], returning the unified [`SsiTopology`].
pub fn intersect_surface_patches_topology_with_budget(
    patch_a: &GeneralSurfacePatch,
    patch_b: &GeneralSurfacePatch,
    tolerance: f64,
    budget: SsiBudget,
    scratch: &mut SsiScratch,
) -> SsiResult<SsiTopology> {
    let result =
        intersect_surface_patches_with_budget(patch_a, patch_b, tolerance, budget, scratch)?;
    if result.has_coincident_region
        && let Some(topology) = extract_bilevel_overlap(
            patch_a,
            patch_a.domain(),
            patch_b,
            patch_b.domain(),
            tolerance,
            budget,
            scratch,
        )?
    {
        return Ok(topology);
    }
    Ok(SsiTopology::from_nurbs_intersection(result))
}

trait PointExt {
    fn into_intersection_point(self, branch: &RawBranch, start: bool) -> NurbsIntersectionPoint;
}

impl PointExt for Point3 {
    fn into_intersection_point(self, branch: &RawBranch, start: bool) -> NurbsIntersectionPoint {
        let node = if start {
            branch.nodes.first().copied()
        } else {
            branch.nodes.last().copied()
        };
        match node {
            Some(node) => NurbsIntersectionPoint {
                point: self,
                uv_a: node.uv_a,
                uv_b: node.uv_b,
            },
            None => NurbsIntersectionPoint {
                point: self,
                uv_a: Point2::origin(),
                uv_b: Point2::origin(),
            },
        }
    }
}

fn branch_arrays(branch: &RawBranch) -> (Vec<Point3>, Vec<Point2>, Vec<Point2>) {
    let points = branch.nodes.iter().map(|node| node.point).collect();
    let uv_a = branch.nodes.iter().map(|node| node.uv_a).collect();
    let uv_b = branch.nodes.iter().map(|node| node.uv_b).collect();
    (points, uv_a, uv_b)
}

fn branch_kind(tracer: &Tracer<'_>, branch: &RawBranch) -> IntersectionBranchKind {
    let index = branch.nodes.len() / 2;
    let tangent = tracer.tangent_set(branch.nodes[index].state);
    match tangent.kind {
        TangentKind::Tangential => IntersectionBranchKind::Tangential,
        _ => IntersectionBranchKind::Transverse,
    }
}

fn branch_singular_points(
    tracer: &Tracer<'_>,
    branch: &RawBranch,
) -> Vec<(usize, trace::TraceNode)> {
    if branch.nodes.len() < 5 || branch_kind(tracer, branch) == IntersectionBranchKind::Tangential {
        return Vec::new();
    }
    let count = branch.nodes.len();
    let is_open = !branch.closed;
    let samples: Vec<f64> = branch
        .nodes
        .iter()
        .map(|node| tracer.normal_sin_at(node.state))
        .collect();
    let max_sin = samples.iter().copied().fold(0.0_f64, f64::max);
    // A branch whose normals stay nearly parallel everywhere is a tangential
    // curve, not a sequence of isolated singular contacts.
    if max_sin < 1.0e-2 {
        return Vec::new();
    }
    let mut result = Vec::new();
    for index in 0..count {
        if is_open && (index == 0 || index + 1 == count) {
            continue;
        }
        let previous = (index + count - 1) % count;
        let next = (index + 1) % count;
        if samples[index] > samples[previous] || samples[index] > samples[next] {
            continue;
        }
        let secondary_previous = (index + count - 2) % count;
        let secondary_next = (index + 2) % count;
        let local_peak = samples[previous]
            .max(samples[next])
            .max(samples[secondary_previous])
            .max(samples[secondary_next]);
        let plateau = local_peak <= 1.0e-6;
        let a = branch.nodes[previous].state;
        let b = branch.nodes[index].state;
        let c = branch.nodes[next].state;
        let evaluate = |parameter: f64| -> (f64, [f64; 4]) {
            let (start, end, weight) = if parameter <= 1.0 {
                (a, b, parameter)
            } else {
                (b, c, parameter - 1.0)
            };
            let state: [f64; 4] = std::array::from_fn(|dimension| {
                start[dimension] + (end[dimension] - start[dimension]) * weight
            });
            let refined = tracer.refine_state(state).unwrap_or(state);
            (tracer.normal_sin_at(refined), refined)
        };
        let mut low = 0.0_f64;
        let mut high = 2.0_f64;
        for _ in 0..30 {
            let first = low + (high - low) / 3.0;
            let second = high - (high - low) / 3.0;
            if evaluate(first).0 <= evaluate(second).0 {
                high = second;
            } else {
                low = first;
            }
        }
        let (sin_angle, state) = evaluate(0.5 * (low + high));
        if sin_angle <= 1.0e-5 {
            let node = tracer.intersection_node(state);
            let on_boundary = tracer.node_on_trim_boundary(&node);
            if !plateau || on_boundary {
                result.push((index, node));
            }
        }
    }
    result
}

fn clean_branch_nodes(nodes: &mut Vec<trace::TraceNode>) {
    nodes.dedup_by(|left, right| left.point.distance(right.point) <= 1.0e-12);
    loop {
        if nodes.len() < 3 {
            break;
        }
        let mut removed = false;
        let mut index = 1;
        while index + 1 < nodes.len() {
            let previous = nodes[index - 1].point;
            let current = nodes[index].point;
            let next = nodes[index + 1].point;
            let first_step = previous.distance(current);
            let second_step = current.distance(next);
            let chord = previous.distance(next);
            if chord <= 0.25 * (first_step + second_step) && chord > 0.0 {
                let _ = nodes.try_remove(index);
                removed = true;
            } else {
                index += 1;
            }
        }
        if !removed {
            break;
        }
    }
}

fn stitch_branches(
    branches: Vec<RawBranch>,
    tracer: &Tracer<'_>,
    tolerance: f64,
) -> Vec<RawBranch> {
    let count = branches.len();
    if count < 2 {
        return branches;
    }
    let mut endpoint_nodes: Vec<Option<trace::TraceNode>> = vec![None; count * 2];
    let mut directions: Vec<Vector3> = vec![Vector3::zero(); count * 2];
    let mut blocked: Vec<bool> = vec![false; count * 2];
    for (branch_index, branch) in branches.iter().enumerate() {
        if branch.closed || branch.nodes.len() < 2 {
            blocked[branch_index * 2] = true;
            blocked[branch_index * 2 + 1] = true;
            continue;
        }
        let first = branch.nodes[0];
        let second = branch.nodes[1];
        let last = branch.nodes[branch.nodes.len() - 1];
        let before_last = branch.nodes[branch.nodes.len() - 2];
        endpoint_nodes[branch_index * 2] = Some(first);
        endpoint_nodes[branch_index * 2 + 1] = Some(last);
        let start_vector = second.point - first.point;
        let end_vector = before_last.point - last.point;
        directions[branch_index * 2] = start_vector / start_vector.magnitude().max(1.0e-30);
        directions[branch_index * 2 + 1] = end_vector / end_vector.magnitude().max(1.0e-30);
        blocked[branch_index * 2] = tracer.node_on_trim_boundary(&first) && !branch.closed;
        blocked[branch_index * 2 + 1] = tracer.node_on_trim_boundary(&last) && !branch.closed;
    }
    let mut candidates: Vec<(f64, f64, usize, usize)> = Vec::new();
    for left in 0..count * 2 {
        let Some(left_node) = endpoint_nodes[left] else {
            continue;
        };
        if blocked[left] {
            continue;
        }
        for right in (left + 1)..count * 2 {
            if right / 2 == left / 2 {
                continue;
            }
            let Some(right_node) = endpoint_nodes[right] else {
                continue;
            };
            if blocked[right] {
                continue;
            }
            let distance = left_node.point.distance(right_node.point);
            if distance > tolerance {
                continue;
            }
            let alignment = directions[left].dot(directions[right]).abs();
            if alignment >= 0.5 {
                candidates.push((alignment, distance, left, right));
            }
        }
    }
    candidates.sort_by(|left, right| {
        right
            .0
            .total_cmp(&left.0)
            .then_with(|| left.1.total_cmp(&right.1))
    });
    let mut partner: Vec<Option<usize>> = vec![None; count * 2];
    for (_, _, left, right) in candidates {
        if partner[left].is_none() && partner[right].is_none() {
            partner[left] = Some(right);
            partner[right] = Some(left);
        }
    }
    // Connect any remaining free endpoints that coincide spatially, even if
    // the tangent turns sharply there, as at a cusp.
    let mut leftover: Vec<usize> = (0..count * 2)
        .filter(|index| {
            endpoint_nodes[*index].is_some() && !blocked[*index] && partner[*index].is_none()
        })
        .collect();
    while let Some(left) = leftover.pop() {
        let Some((position, right)) = leftover.iter().enumerate().find_map(|(position, right)| {
            endpoint_nodes[left]
                .zip(endpoint_nodes[*right])
                .filter(|(first, second)| first.point.distance(second.point) <= tolerance)
                .map(|_| (position, *right))
        }) else {
            continue;
        };
        partner[left] = Some(right);
        partner[right] = Some(left);
        let _ = leftover.try_remove(position);
    }
    let mut visited = vec![false; count];
    let mut result = Vec::new();
    for start_branch in 0..count {
        if visited[start_branch] {
            continue;
        }
        if endpoint_nodes[start_branch * 2].is_none() {
            visited[start_branch] = true;
            result.push(branches[start_branch].clone());
            continue;
        }
        visited[start_branch] = true;
        let start_left = start_branch * 2;
        let start_right = start_branch * 2 + 1;
        let mut nodes = branches[start_branch].nodes.clone();
        let mut right = start_right;
        while let Some(next_endpoint) = partner[right] {
            let next_branch = next_endpoint / 2;
            if visited[next_branch] {
                break;
            }
            visited[next_branch] = true;
            let enter_at_start = next_endpoint % 2 == 0;
            let oriented: Vec<_> = if enter_at_start {
                branches[next_branch].nodes.clone()
            } else {
                branches[next_branch].nodes.iter().rev().copied().collect()
            };
            right = if enter_at_start {
                next_branch * 2 + 1
            } else {
                next_branch * 2
            };
            nodes.extend(oriented.into_iter().skip(1));
        }
        let mut left = start_left;
        while let Some(previous_endpoint) = partner[left] {
            let previous_branch = previous_endpoint / 2;
            if visited[previous_branch] {
                break;
            }
            visited[previous_branch] = true;
            let entered_at_end = previous_endpoint % 2 == 1;
            // Prepend the previous branch so that its paired endpoint joins
            // the current first node, then continue from the branch's far end.
            let oriented: Vec<_> = if entered_at_end {
                branches[previous_branch].nodes.clone()
            } else {
                branches[previous_branch]
                    .nodes
                    .iter()
                    .rev()
                    .copied()
                    .collect()
            };
            left = if entered_at_end {
                previous_branch * 2
            } else {
                previous_branch * 2 + 1
            };
            let mut prefix = oriented;
            prefix.pop();
            prefix.extend(nodes);
            nodes = prefix;
        }
        let closed =
            nodes.len() >= 2 && nodes[0].point.distance(nodes[nodes.len() - 1].point) <= tolerance;
        result.push(RawBranch {
            nodes,
            closed,
            start_stop: StopKind::None,
            end_stop: StopKind::None,
            singular_nodes: Vec::new(),
        });
    }
    let mut merged: Vec<RawBranch> = Vec::with_capacity(result.len());
    let mut consumed = vec![false; result.len()];
    for index in 0..result.len() {
        if consumed[index] {
            continue;
        }
        consumed[index] = true;
        let mut branch = result[index].clone();
        if branch.closed && branch.nodes.len() >= 2 {
            let start = branch.nodes[0].point;
            let first_step = branch.nodes[1].point - start;
            if first_step.magnitude() > 1.0e-14 {
                let direction = first_step.normalize();
                for other_index in (index + 1)..result.len() {
                    if consumed[other_index] {
                        continue;
                    }
                    let other = &result[other_index];
                    if !other.closed || other.nodes.len() < 2 {
                        continue;
                    }
                    let other_start = other.nodes[0].point;
                    if other_start.distance(start) > tolerance {
                        continue;
                    }
                    let other_step = other.nodes[1].point - other_start;
                    if other_step.magnitude() <= 1.0e-14
                        || direction.dot(other_step.normalize()) > -0.9
                    {
                        continue;
                    }
                    consumed[other_index] = true;
                    branch.nodes.extend(other.nodes.iter().copied());
                    branch
                        .singular_nodes
                        .extend(other.singular_nodes.iter().copied());
                }
            }
        }
        merged.push(branch);
    }
    merged
}

const BRANCH_CHUNK_LEN: usize = 16;

/// Hierarchical chunked AABB index for a traced branch so seed deduplication
/// and branch redundancy pruning skip disjoint turns in O(1).
// INVARIANT (WHY): Multi-turn helical SSI curves contain thousands of traced
// nodes and thousands of subdivision seeds; indexing each branch into 16-node
// AABB chunks eliminates O(seeds * nodes) quadratic scans while producing
// identical seed-skip and redundancy decisions. Guarded by
// `stage2g_4a_acid3_acid6_timeouts::helical_thread_cut_3axis_matrix`.
struct BranchAabbIndex {
    overall: Aabb3,
    chunks: Vec<(usize, usize, Aabb3)>,
}

impl BranchAabbIndex {
    fn from_nodes(nodes: &[trace::TraceNode]) -> Self {
        let mut overall = Aabb3 {
            min: Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
            max: Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
        };
        let mut chunks = Vec::new();
        if nodes.len() < 2 {
            if let Some(first) = nodes.first() {
                overall = Aabb3 {
                    min: first.point,
                    max: first.point,
                };
            }
            return Self { overall, chunks };
        }
        let seg_count = nodes.len() - 1;
        let mut start = 0usize;
        while start < seg_count {
            let end = (start + BRANCH_CHUNK_LEN).min(seg_count);
            let mut chunk_bb = Aabb3 {
                min: nodes[start].point,
                max: nodes[start].point,
            };
            for node in &nodes[(start + 1)..=end] {
                chunk_bb.min.x = chunk_bb.min.x.min(node.point.x);
                chunk_bb.min.y = chunk_bb.min.y.min(node.point.y);
                chunk_bb.min.z = chunk_bb.min.z.min(node.point.z);
                chunk_bb.max.x = chunk_bb.max.x.max(node.point.x);
                chunk_bb.max.y = chunk_bb.max.y.max(node.point.y);
                chunk_bb.max.z = chunk_bb.max.z.max(node.point.z);
            }
            overall.min.x = overall.min.x.min(chunk_bb.min.x);
            overall.min.y = overall.min.y.min(chunk_bb.min.y);
            overall.min.z = overall.min.z.min(chunk_bb.min.z);
            overall.max.x = overall.max.x.max(chunk_bb.max.x);
            overall.max.y = overall.max.y.max(chunk_bb.max.y);
            overall.max.z = overall.max.z.max(chunk_bb.max.z);
            chunks.push((start, end, chunk_bb));
            start = end;
        }
        Self { overall, chunks }
    }

    #[inline]
    fn aabb_contains_point(aabb: &Aabb3, point: Point3, tolerance: f64) -> bool {
        point.x >= aabb.min.x - tolerance
            && point.x <= aabb.max.x + tolerance
            && point.y >= aabb.min.y - tolerance
            && point.y <= aabb.max.y + tolerance
            && point.z >= aabb.min.z - tolerance
            && point.z <= aabb.max.z + tolerance
    }

    fn within_distance(
        &self,
        nodes: &[trace::TraceNode],
        point: Point3,
        tolerance: f64,
    ) -> Option<usize> {
        if !Self::aabb_contains_point(&self.overall, point, tolerance) {
            return None;
        }
        for &(start, end, ref chunk_bb) in &self.chunks {
            if !Self::aabb_contains_point(chunk_bb, point, tolerance) {
                continue;
            }
            for index in start..end {
                let a = nodes[index].point;
                let b = nodes[index + 1].point;
                if point_segment_distance(point, a, b) <= tolerance {
                    return Some(if a.distance(point) <= b.distance(point) {
                        index
                    } else {
                        index + 1
                    });
                }
            }
        }
        None
    }
}

fn remove_redundant_branches(branches: Vec<RawBranch>, scene_scale: f64) -> Vec<RawBranch> {
    if branches.len() < 2 {
        return branches;
    }
    let tolerance = scene_scale * 8.0e-4;
    let indices: Vec<BranchAabbIndex> = branches
        .iter()
        .map(|branch| BranchAabbIndex::from_nodes(&branch.nodes))
        .collect();
    let mut redundant = vec![false; branches.len()];
    for (index, branch) in branches.iter().enumerate() {
        if branch.nodes.is_empty() {
            redundant[index] = true;
            continue;
        }
        let covered = branch
            .nodes
            .iter()
            .filter(|node| {
                branches.iter().enumerate().any(|(other_index, other)| {
                    other_index != index
                        && !redundant[other_index]
                        && indices[other_index]
                            .within_distance(&other.nodes, node.point, tolerance)
                            .is_some()
                })
            })
            .count();
        if covered * 100 >= branch.nodes.len() * 98 {
            redundant[index] = true;
        }
    }
    branches
        .into_iter()
        .enumerate()
        .filter_map(|(index, branch)| (!redundant[index]).then_some(branch))
        .collect()
}

fn branch_covers_seed(
    branches: &[RawBranch],
    branch_bboxes: &[BranchAabbIndex],
    tracer: &Tracer<'_>,
    seed: search::Seed,
    tolerance: f64,
) -> bool {
    if branches.is_empty() {
        return false;
    }
    let seed_tangent = tracer.tangent_set(seed.state);
    if seed_tangent.directions.len() != 1 {
        if seed_tangent.directions.is_empty() {
            return branches
                .iter()
                .zip(branch_bboxes.iter())
                .any(|(branch, idx)| {
                    idx.within_distance(&branch.nodes, seed.point, tolerance * 0.25)
                        .is_some()
                });
        }
        return false;
    }
    let seed_direction = seed_tangent.directions[0].1;
    for (branch, idx) in branches.iter().zip(branch_bboxes.iter()) {
        if !BranchAabbIndex::aabb_contains_point(&idx.overall, seed.point, tolerance) {
            continue;
        }
        for &(start, end, ref chunk_bb) in &idx.chunks {
            if !BranchAabbIndex::aabb_contains_point(chunk_bb, seed.point, tolerance) {
                continue;
            }
            for index in start..end {
                let a = branch.nodes[index].point;
                let b = branch.nodes[index + 1].point;
                if point_segment_distance(seed.point, a, b) <= tolerance {
                    let node_index = if a.distance(seed.point) <= b.distance(seed.point) {
                        index
                    } else {
                        index + 1
                    };
                    let tangent = tracer.tangent_set(branch.nodes[node_index].state);
                    if tangent.directions.len() == 1
                        && tangent.directions[0].1.dot(seed_direction).abs() > 0.95
                    {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn point_segment_distance(point: Point3, start: Point3, end: Point3) -> f64 {
    let direction = end - start;
    let length2 = direction.magnitude2();
    let parameter = if length2 > 0.0 {
        ((point - start).dot(direction) / length2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (point - (start + direction * parameter)).magnitude()
}

/// Whether the point lies strictly inside the closed parameter-space polygon
/// of one traced branch on both surfaces.
fn point_inside_closed_branch_uv(point_a: Point2, point_b: Point2, branch: &RawBranch) -> bool {
    branch.closed
        && branch.nodes.len() >= 3
        && point_inside_branch_uv(point_a, branch, false)
        && point_inside_branch_uv(point_b, branch, true)
}

fn point_inside_branch_uv(point: Point2, branch: &RawBranch, second_surface: bool) -> bool {
    let mut inside = false;
    let mut previous = branch.nodes.len() - 1;
    for (index, node) in branch.nodes.iter().enumerate() {
        let previous_node = &branch.nodes[previous];
        let (current, last) = if second_surface {
            (node.uv_b, previous_node.uv_b)
        } else {
            (node.uv_a, previous_node.uv_a)
        };
        let crosses = (current.y > point.y) != (last.y > point.y);
        if crosses {
            let crossing_x =
                last.x + (point.y - last.y) * (current.x - last.x) / (current.y - last.y);
            if point.x < crossing_x {
                inside = !inside;
            }
        }
        previous = index;
    }
    inside
}

fn polyline_distance(point: Point3, nodes: &[trace::TraceNode]) -> f64 {
    if nodes.is_empty() {
        return f64::INFINITY;
    }
    if nodes.len() == 1 {
        return nodes[0].point.distance(point);
    }
    nodes
        .windows(2)
        .map(|pair| point_segment_distance(point, pair[0].point, pair[1].point))
        .fold(f64::INFINITY, f64::min)
}

fn branches_equivalent(left: &RawBranch, right: &RawBranch, tolerance: f64) -> bool {
    let left_length = branch_length(left);
    let right_length = branch_length(right);
    let scale = left_length.max(right_length).max(1.0e-12);
    if (left_length - right_length).abs() > tolerance * 4.0 + scale * 0.08 {
        return false;
    }
    if left.closed != right.closed {
        return false;
    }
    let step_left = (left.nodes.len() / 16).max(1);
    let step_right = (right.nodes.len() / 16).max(1);
    left.nodes
        .iter()
        .step_by(step_left)
        .all(|node| polyline_distance(node.point, &right.nodes) <= tolerance)
        && right
            .nodes
            .iter()
            .step_by(step_right)
            .all(|node| polyline_distance(node.point, &left.nodes) <= tolerance)
}

fn branch_length(branch: &RawBranch) -> f64 {
    branch
        .nodes
        .windows(2)
        .map(|pair| pair[0].point.distance(pair[1].point))
        .sum()
}

fn dedup_branches(branches: Vec<RawBranch>, scene_scale: f64) -> Vec<RawBranch> {
    let tolerance = scene_scale * 8.0e-4;
    let mut kept: Vec<RawBranch> = Vec::new();
    for branch in branches {
        if kept
            .iter()
            .any(|existing| branches_equivalent(existing, &branch, tolerance))
        {
            continue;
        }
        kept.push(branch);
    }
    kept
}

fn dedup_points(
    points: Vec<NurbsIntersectionPoint>,
    tolerance: f64,
) -> Vec<NurbsIntersectionPoint> {
    let mut kept: Vec<NurbsIntersectionPoint> = Vec::new();
    for point in points {
        if kept
            .iter()
            .any(|existing| existing.point.distance(point.point) <= tolerance)
        {
            continue;
        }
        kept.push(point);
    }
    kept
}

fn sort_branches(branches: &mut [NurbsIntersectionBranch]) {
    branches.sort_by(|left, right| {
        let key = |branch: &NurbsIntersectionBranch| {
            branch
                .points
                .first()
                .map_or(f64::INFINITY, |point| point.to_vec().magnitude2())
        };
        key(left)
            .total_cmp(&key(right))
            .then_with(|| left.closed.cmp(&right.closed))
            .then_with(|| left.points.len().cmp(&right.points.len()))
    });
}
