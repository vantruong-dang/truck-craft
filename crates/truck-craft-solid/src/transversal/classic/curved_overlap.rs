//! Curved face overlap detection and Boolean algebra integration.
//!
//! Parallel to [`super::coplanar`], this module detects 2D surface overlaps
//! between non-planar faces using [`are_coincident_canonical`] (analytic fast
//! path) and [`extract_bilevel_overlap`] (general NURBS/mixed path), computes
//! the oriented `same_sense` sign from actual face normals, and marks fully
//! overlapping faces so the classic Boolean pipeline skips redundant 1D SSI
//! marching and applies exact Boolean algebra (`Union`, `Intersection`,
//! `Difference`) to the overlapping pair.

use super::super::integrate::{ShapeOpsCurve, ShapeOpsSurface};
use super::coplanar::Overlap;
use rustc_hash::FxHashMap as HashMap;
use rustc_hash::FxHashSet as HashSet;
use truck_craft_geometry::analytic_ssi::CanonicalSurface;
use truck_craft_geometry::prelude::*;
use truck_craft_topology::*;

/// Result of curved overlap detection between two shells.
pub(super) struct CurvedImprinted<S> {
    pub(super) overlap0: HashMap<FaceId<S>, Overlap>,
    pub(super) overlap1: HashMap<FaceId<S>, Overlap>,
    pub(super) skip_pairs: HashSet<(FaceId<S>, FaceId<S>)>,
}

fn face_bounds<C, S>(face: &Face<Point3, C, S>) -> Option<BoundingBox<Point3>>
where
    C: BoundedCurve<Point = Point3> + ParametricCurve<Point = Point3, Vector = Vector3>,
{
    let mut bounds = BoundingBox::<Point3>::new();
    for edge in face.edge_iter() {
        edge.with_curve(|curve| {
            let (t0, t1) = curve.range_tuple();
            for i in 0..=8 {
                let t = t0 + (t1 - t0) * (i as f64 / 8.0);
                bounds.push(curve.evaluate(t));
            }
        });
    }
    (!bounds.is_empty()).then_some(bounds)
}

fn bounds_touch(a: &BoundingBox<Point3>, b: &BoundingBox<Point3>, margin: f64) -> bool {
    (0..3).all(|axis| {
        a.min()[axis] <= b.max()[axis] + margin && b.min()[axis] <= a.max()[axis] + margin
    })
}

fn face_interior_sample<C, S>(face: &Face<Point3, C, S>) -> Option<(Point3, Vector3)>
where
    C: BoundedCurve<Point = Point3> + ParametricCurve<Point = Point3, Vector = Vector3>,
    S: ShapeOpsSurface,
{
    let surface = face.surface();
    let mut u_sum = 0.0_f64;
    let mut v_sum = 0.0_f64;
    let mut count = 0_usize;
    let mut hint: Option<(f64, f64)> = None;
    for edge in face.edge_iter() {
        edge.with_curve(|curve| {
            let (t0, t1) = curve.range_tuple();
            for frac in [0.25, 0.5, 0.75] {
                let p = curve.evaluate(t0 + (t1 - t0) * frac);
                if let Some((u, v)) = surface.search_nearest_parameter(p, hint, 16) {
                    u_sum += u;
                    v_sum += v;
                    count += 1;
                    hint = Some((u, v));
                }
            }
        });
    }
    if count == 0 {
        return None;
    }
    let u = u_sum / count as f64;
    let v = v_sum / count as f64;
    let p = surface.evaluate(u, v);
    let mut n = surface.normal(u, v);
    if !face.orientation() {
        n = -n;
    }
    (n.magnitude2() > 1.0e-30).then_some((p, n.normalize()))
}

fn oriented_same_sense<C, S>(face1: &Face<Point3, C, S>, sample0: (Point3, Vector3)) -> Option<bool>
where
    S: ShapeOpsSurface,
{
    let surface1 = face1.surface();
    let (u1, v1) = surface1.search_nearest_parameter(sample0.0, None, 32)?;
    let mut n1 = surface1.normal(u1, v1);
    if !face1.orientation() {
        n1 = -n1;
    }
    let n1_len = n1.magnitude();
    if !n1_len.is_finite() || n1_len <= 1.0e-18 {
        return None;
    }
    Some(sample0.1.dot(n1 / n1_len) > 0.0)
}

fn cylinder_axial_span<C, S>(
    face: &Face<Point3, C, S>,
    origin: Point3,
    axis: Vector3,
) -> Option<(f64, f64)>
where
    C: BoundedCurve<Point = Point3> + ParametricCurve<Point = Point3, Vector = Vector3>,
{
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for edge in face.edge_iter() {
        edge.with_curve(|curve| {
            let (t0, t1) = curve.range_tuple();
            for i in 0..=8 {
                let t = t0 + (t1 - t0) * (i as f64 / 8.0);
                let z = (curve.evaluate(t) - origin).dot(axis);
                lo = lo.min(z);
                hi = hi.max(z);
            }
        });
    }
    (lo.is_finite() && hi.is_finite() && hi > lo).then_some((lo, hi))
}

/// Detects overlapping curved face pairs between `shell0` and `shell1`.
///
/// Uses analytic coincidence checks first for canonical curved faces, and
/// falls back to [`extract_bilevel_overlap`] for general NURBS/mixed pairs
/// when bounding boxes touch. Returns `None` when a budget limit is exceeded
/// so callers fail closed.
pub(super) fn detect<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    shell0: &Shell<Point3, C, S>,
    shell1: &Shell<Point3, C, S>,
    coplanar_eps: f64,
    marching_tol: f64,
) -> Option<CurvedImprinted<S>> {
    let faces0: Vec<&Face<Point3, C, S>> = shell0.face_iter().collect();
    let faces1: Vec<&Face<Point3, C, S>> = shell1.face_iter().collect();

    let canonical0: Vec<Option<CanonicalSurface>> = faces0
        .iter()
        .map(|f| {
            f.with_surface(|s| {
                s.try_into_analytic_surface_kind()
                    .and_then(CanonicalSurface::from_analytic_kind)
            })
        })
        .collect();
    let canonical1: Vec<Option<CanonicalSurface>> = faces1
        .iter()
        .map(|f| {
            f.with_surface(|s| {
                s.try_into_analytic_surface_kind()
                    .and_then(CanonicalSurface::from_analytic_kind)
            })
        })
        .collect();
    let bounds0: Vec<Option<BoundingBox<Point3>>> = faces0.iter().map(|f| face_bounds(f)).collect();
    let bounds1: Vec<Option<BoundingBox<Point3>>> = faces1.iter().map(|f| face_bounds(f)).collect();

    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for i in 0..faces0.len() {
        if matches!(canonical0[i], Some(CanonicalSurface::Plane(_))) {
            continue;
        }
        for j in 0..faces1.len() {
            if matches!(canonical1[j], Some(CanonicalSurface::Plane(_))) {
                continue;
            }
            if let (Some(b0), Some(b1)) = (&bounds0[i], &bounds1[j]) {
                let margin = (b0.diameter() + b1.diameter()) * 1.0e-6 + marching_tol;
                if !bounds_touch(b0, b1, margin) {
                    continue;
                }
            }
            if let (Some(c0), Some(c1)) = (canonical0[i], canonical1[j])
                && !are_coincident_canonical(c0, c1, coplanar_eps)
            {
                continue;
            }
            pairs.push((i, j));
        }
    }
    if pairs.is_empty() {
        return Some(CurvedImprinted {
            overlap0: HashMap::default(),
            overlap1: HashMap::default(),
            skip_pairs: HashSet::default(),
        });
    }
    pairs.sort_unstable();

    let check_pair = |scratch: &mut SsiScratch,
                      &(i, j): &(usize, usize)|
     -> Option<Option<Overlap>> {
        let f0 = faces0[i];
        let f1 = faces1[j];
        if let (Some(c0), Some(c1)) = (canonical0[i], canonical1[j]) {
            if !are_coincident_canonical(c0, c1, coplanar_eps) {
                return Some(None);
            }
            if let (CanonicalSurface::Cylinder(cyl0), CanonicalSurface::Cylinder(cyl1)) = (c0, c1) {
                let (z0_lo, z0_hi) = cylinder_axial_span(f0, cyl0.origin(), cyl0.axis())?;
                let (z1_lo, z1_hi) = cylinder_axial_span(f1, cyl0.origin(), cyl0.axis())?;
                let ov_lo = z0_lo.max(z1_lo);
                let ov_hi = z0_hi.min(z1_hi);
                if ov_hi <= ov_lo + coplanar_eps {
                    return Some(None);
                }
                let _ = cyl1;
                let sample0 = face_interior_sample(f0)?;
                let same = oriented_same_sense(f1, sample0)?;
                return Some(Some(if same {
                    Overlap::Same
                } else {
                    Overlap::Opposite
                }));
            }
            let sample0 = face_interior_sample(f0)?;
            let same = oriented_same_sense(f1, sample0)?;
            return Some(Some(if same {
                Overlap::Same
            } else {
                Overlap::Opposite
            }));
        }
        // Only run the general NURBS bilevel extractor when both surfaces are
        // non-canonical (analytic pairs were already ruled out above).
        let h0 = f0.with_surface(|s| s.try_into_homogeneous_bspline_surface())?;
        let h1 = f1.with_surface(|s| s.try_into_homogeneous_bspline_surface())?;
        let d0 = SurfaceDomain::full(&h0).ok()?;
        let d1 = SurfaceDomain::full(&h1).ok()?;
        let p0 = GeneralSurfacePatch::new(h0, d0).ok()?;
        let p1 = GeneralSurfacePatch::new(h1, d1).ok()?;
        let result = extract_bilevel_overlap(
            &p0,
            d0,
            &p1,
            d1,
            marching_tol,
            SsiBudget::default(),
            scratch,
        );
        match result {
            Ok(Some(SsiTopology::OverlapRegions { boundary_loops, .. }))
                if !boundary_loops.is_empty() =>
            {
                let sample0 = face_interior_sample(f0)?;
                let same = oriented_same_sense(f1, sample0)?;
                Some(Some(if same {
                    Overlap::Same
                } else {
                    Overlap::Opposite
                }))
            }
            Ok(_) => Some(None),
            Err(SsiError::BudgetExceeded) => None,
            Err(_) => Some(None),
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    let results: Vec<Option<Overlap>> = {
        use rayon::prelude::*;
        pairs
            .par_iter()
            .map_init(SsiScratch::new, |scratch, pair| {
                let mut guard = std::mem::DropGuard::new(scratch, |ws| ws.clear());
                check_pair(&mut guard, pair)
            })
            .collect::<Option<Vec<_>>>()?
    };
    #[cfg(target_arch = "wasm32")]
    let results: Vec<Option<Overlap>> = {
        let mut scratch = SsiScratch::new();
        pairs
            .iter()
            .map(|pair| {
                let mut guard = std::mem::DropGuard::new(&mut scratch, |ws| ws.clear());
                check_pair(&mut guard, pair)
            })
            .collect::<Option<Vec<_>>>()?
    };

    let mut overlap0 = HashMap::default();
    let mut overlap1 = HashMap::default();
    let mut skip_pairs = HashSet::default();
    for ((i, j), mark) in pairs.into_iter().zip(results) {
        if let Some(mark) = mark {
            let id0 = faces0[i].id();
            let id1 = faces1[j].id();
            overlap0.entry(id0).or_insert(mark);
            overlap1.entry(id1).or_insert(mark);
            skip_pairs.insert((id0, id1));
        }
    }
    Some(CurvedImprinted {
        overlap0,
        overlap1,
        skip_pairs,
    })
}
