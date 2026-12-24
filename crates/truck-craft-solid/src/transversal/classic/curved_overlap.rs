//! Curved face overlap detection, partial-overlap splitting, and Boolean algebra integration.
//!
//! Parallel to [`super::coplanar`], this module detects 2D surface overlaps
//! between non-planar faces using [`are_coincident_canonical`] (analytic fast
//! path) and [`extract_bilevel_overlap`] (general NURBS/mixed path). When two
//! coincident curved faces overlap only partially, it splits each face along
//! the overlapping axial/parameter band into `overlap` and `non_overlap`
//! sub-faces, computes the oriented `same_sense` sign from actual face normals,
//! and marks the overlapping sub-faces so the classic Boolean pipeline skips
//! redundant 1D SSI marching and applies exact Boolean algebra (`Union`,
//! `Intersection`, `Difference`).

use super::super::integrate::{ShapeOpsCurve, ShapeOpsSurface};
use super::coplanar::Overlap;
use rustc_hash::FxHashMap as HashMap;
use rustc_hash::FxHashSet as HashSet;
use truck_craft_geometry::analytic_ssi::CanonicalSurface;
use truck_craft_geometry::prelude::*;
use truck_craft_topology::*;

/// Result of curved overlap detection and partial-overlap splitting between two shells.
pub(super) struct CurvedImprinted<C, S> {
    pub(super) shell0: Shell<Point3, C, S>,
    pub(super) shell1: Shell<Point3, C, S>,
    pub(super) overlap0: HashMap<FaceId<S>, Overlap>,
    pub(super) overlap1: HashMap<FaceId<S>, Overlap>,
    pub(super) skip_pairs: HashSet<(FaceId<S>, FaceId<S>)>,
    pub(super) changed: bool,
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

/// Checks whether a face's edges lie within `[z_lo - tol, z_hi + tol]` along `(origin, axis)`.
fn face_in_axial_band<C, S>(
    face: &Face<Point3, C, S>,
    origin: Point3,
    axis: Vector3,
    z_lo: f64,
    z_hi: f64,
    tol: f64,
) -> bool
where
    C: BoundedCurve<Point = Point3> + ParametricCurve<Point = Point3, Vector = Vector3>,
{
    cylinder_axial_span(face, origin, axis)
        .is_some_and(|(lo, hi)| lo >= z_lo - tol && hi <= z_hi + tol)
}

/// Collects axial split heights `z` needed to isolate `[ov_lo, ov_hi]` on a face with span `[lo, hi]`.
fn axial_cut_heights(lo: f64, hi: f64, ov_lo: f64, ov_hi: f64, tol: f64) -> Vec<f64> {
    let mut cuts = Vec::new();
    if ov_lo > lo + tol && ov_lo < hi - tol {
        cuts.push(ov_lo);
    }
    if ov_hi > lo + tol && ov_hi < hi - tol {
        cuts.push(ov_hi);
    }
    cuts
}

/// Finds the parameter `t` where an edge's curve crosses the plane `(p - origin) . axis = z`.
fn curve_plane_param<C>(curve: &C, origin: Point3, axis: Vector3, z: f64, tol: f64) -> Option<f64>
where
    C: BoundedCurve<Point = Point3> + ParametricCurve<Point = Point3, Vector = Vector3>,
{
    let (t0, t1) = curve.range_tuple();
    let f = |t: f64| (curve.evaluate(t) - origin).dot(axis) - z;
    let f0 = f(t0);
    let f1 = f(t1);
    if f0.abs() <= tol || f1.abs() <= tol {
        return None;
    }
    if (f0 > 0.0) == (f1 > 0.0) {
        return None;
    }
    let mut a = t0;
    let mut b = t1;
    let mut fa = f0;
    for _ in 0..64 {
        let mid = 0.5 * (a + b);
        let fm = f(mid);
        if fm == 0.0 || (b - a).abs() <= 1.0e-15 * (1.0 + a.abs() + b.abs()) {
            return Some(mid);
        }
        if (fa > 0.0) == (fm > 0.0) {
            a = mid;
            fa = fm;
        } else {
            b = mid;
        }
    }
    Some(0.5 * (a + b))
}

/// Splits a rectangular-wire coaxial cylinder face into two faces at height `z`.
///
/// The face must have a single boundary wire of 4 edges: two axial (vertical)
/// edges crossing `z` and two constant-`z` circular arc edges. Returns `None`
/// if the wire topology does not match this canonical pattern.
type SplitEdgeCache<C> = HashMap<EdgeId<C>, (Vertex<Point3>, Edge<Point3, C>, Edge<Point3, C>)>;
type CylBand = (Point3, Vector3, f64, f64);
type PairCheck = Option<(Overlap, Option<CylBand>)>;

fn split_cylinder_face_at_z<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    face: &Face<Point3, C, S>,
    origin: Point3,
    axis: Vector3,
    z: f64,
    tol: f64,
    splits: &mut SplitEdgeCache<C>,
) -> Option<[Face<Point3, C, S>; 2]> {
    let boundaries = face.absolute_boundaries();
    if boundaries.len() != 1 || boundaries[0].len() != 4 {
        return None;
    }
    let edges: Vec<Edge<Point3, C>> = boundaries[0].edge_iter().cloned().collect();
    let mut vertical = Vec::new();
    let mut horizontal = Vec::new();
    for (idx, edge) in edges.iter().enumerate() {
        let t_opt = edge.with_curve(|c| curve_plane_param(c, origin, axis, z, tol));
        if let Some(t) = t_opt {
            vertical.push((idx, t));
        } else {
            horizontal.push(idx);
        }
    }
    if vertical.len() != 2 || horizontal.len() != 2 {
        return None;
    }
    let (v0_idx, t0) = vertical[0];
    let (v1_idx, t1) = vertical[1];
    // Split each vertical edge once (shared across adjacent cylinder faces).
    let mut split_one =
        |edge: &Edge<Point3, C>, t: f64| -> (Vertex<Point3>, Edge<Point3, C>, Edge<Point3, C>) {
            if let Some(existing) = splits.get(&edge.id()) {
                return existing.clone();
            }
            let mut c0 = edge.curve();
            let c1 = c0.cut(t);
            let p = c0.evaluate(c0.range_tuple().1);
            let v_mid = Vertex::new(p);
            let e0 = Edge::new(edge.front(), &v_mid, c0);
            let e1 = Edge::new(&v_mid, edge.back(), c1);
            let res = (v_mid, e0, e1);
            splits.insert(edge.id(), res.clone());
            res
        };
    let (mv0, e0_a, e0_b) = split_one(&edges[v0_idx], t0);
    let (mv1, e1_a, e1_b) = split_one(&edges[v1_idx], t1);
    let h0 = &edges[horizontal[0]];
    let h1 = &edges[horizontal[1]];
    let surface = face.surface();
    let uv0 = surface.search_nearest_parameter(mv0.point(), None, 32)?;
    let uv1 = surface.search_nearest_parameter(mv1.point(), Some(uv0), 32)?;
    let seam_curve = C::try_from(ParameterCurve::new(
        Line(Point2::from(uv0), Point2::from(uv1)),
        surface.clone(),
    ))
    .ok()?;
    let seam_edge = Edge::new(&mv0, &mv1, seam_curve);
    let wire_a = Wire::from_iter([h0.clone(), e1_a, seam_edge.inverse(), e0_a.inverse()]);
    let wire_b = Wire::from_iter([seam_edge, e1_b, h1.clone(), e0_b.inverse()]);
    let f_a = Face::try_new(vec![wire_a], surface.clone()).ok()?;
    let f_b = Face::try_new(vec![wire_b], surface).ok()?;
    Some([
        if face.orientation() {
            f_a
        } else {
            f_a.inverse()
        },
        if face.orientation() {
            f_b
        } else {
            f_b.inverse()
        },
    ])
}

/// Detects overlapping curved face pairs between `shell0` and `shell1` and
/// splits partially overlapping coaxial cylinder faces along their shared
/// axial overlap band.
///
/// Uses analytic coincidence checks first for canonical curved faces, and
/// falls back to [`extract_bilevel_overlap`] for general NURBS/mixed pairs
/// when bounding boxes touch. Returns `None` when a budget limit is exceeded
/// so callers fail closed.
pub(super) fn imprint<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    shell0: &Shell<Point3, C, S>,
    shell1: &Shell<Point3, C, S>,
    coplanar_eps: f64,
    marching_tol: f64,
) -> Option<CurvedImprinted<C, S>> {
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
            shell0: shell0.clone(),
            shell1: shell1.clone(),
            overlap0: HashMap::default(),
            overlap1: HashMap::default(),
            skip_pairs: HashSet::default(),
            changed: false,
        });
    }
    pairs.sort_unstable();

    let check_pair =
        |scratch: &mut SsiScratch, &(i, j): &(usize, usize)| -> Option<PairCheck> {
        let f0 = faces0[i];
        let f1 = faces1[j];
        if let (Some(c0), Some(c1)) = (canonical0[i], canonical1[j]) {
            if !are_coincident_canonical(c0, c1, coplanar_eps) {
                return Some(None);
            }
            if let (CanonicalSurface::Cylinder(cyl0), CanonicalSurface::Cylinder(_cyl1)) = (c0, c1)
            {
                let (z0_lo, z0_hi) = cylinder_axial_span(f0, cyl0.origin(), cyl0.axis())?;
                let (z1_lo, z1_hi) = cylinder_axial_span(f1, cyl0.origin(), cyl0.axis())?;
                let ov_lo = z0_lo.max(z1_lo);
                let ov_hi = z0_hi.min(z1_hi);
                if ov_hi <= ov_lo + coplanar_eps {
                    return Some(None);
                }
                let sample0 = face_interior_sample(f0)?;
                let same = oriented_same_sense(f1, sample0)?;
                let mark = if same {
                    Overlap::Same
                } else {
                    Overlap::Opposite
                };
                return Some(Some((
                    mark,
                    Some((cyl0.origin(), cyl0.axis(), ov_lo, ov_hi)),
                )));
            }
            let sample0 = face_interior_sample(f0)?;
            let same = oriented_same_sense(f1, sample0)?;
            return Some(Some((
                if same {
                    Overlap::Same
                } else {
                    Overlap::Opposite
                },
                None,
            )));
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
                Some(Some((
                    if same {
                        Overlap::Same
                    } else {
                        Overlap::Opposite
                    },
                    None,
                )))
            }
            Ok(_) => Some(None),
            Err(SsiError::BudgetExceeded) => None,
            Err(_) => Some(None),
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    let results = {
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
    let results = {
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
    let mut cyl_splits0: HashMap<usize, (Overlap, Point3, Vector3, f64, f64)> = HashMap::default();
    let mut cyl_splits1: HashMap<usize, (Overlap, Point3, Vector3, f64, f64)> = HashMap::default();

    for ((i, j), entry) in pairs.into_iter().zip(results) {
        let Some((mark, cyl_band)) = entry else {
            continue;
        };
        if let Some((origin, axis, ov_lo, ov_hi)) = cyl_band {
            cyl_splits0
                .entry(i)
                .or_insert((mark, origin, axis, ov_lo, ov_hi));
            cyl_splits1
                .entry(j)
                .or_insert((mark, origin, axis, ov_lo, ov_hi));
        } else {
            let id0 = faces0[i].id();
            let id1 = faces1[j].id();
            overlap0.entry(id0).or_insert(mark);
            overlap1.entry(id1).or_insert(mark);
            skip_pairs.insert((id0, id1));
        }
    }

    let mut changed = false;
    let mut out_shell0: Vec<Face<Point3, C, S>> = Vec::with_capacity(faces0.len());
    let mut out_shell1: Vec<Face<Point3, C, S>> = Vec::with_capacity(faces1.len());
    let mut ov_faces0: Vec<(FaceId<S>, Overlap)> = Vec::new();
    let mut ov_faces1: Vec<(FaceId<S>, Overlap)> = Vec::new();

    if !cyl_splits0.is_empty() || !cyl_splits1.is_empty() {
        let mut edge_splits0 = HashMap::default();
        for (idx, f) in faces0.iter().enumerate() {
            if let Some(&(mark, origin, axis, ov_lo, ov_hi)) = cyl_splits0.get(&idx) {
                let mut current = vec![(*f).clone()];
                if let Some((lo, hi)) = cylinder_axial_span(f, origin, axis) {
                    let cuts = axial_cut_heights(lo, hi, ov_lo, ov_hi, coplanar_eps);
                    if !cuts.is_empty() {
                        let mut did_split = false;
                        for z in cuts {
                            let mut next = Vec::with_capacity(current.len() + 1);
                            for piece in current {
                                if let Some([a, b]) = split_cylinder_face_at_z(
                                    &piece,
                                    origin,
                                    axis,
                                    z,
                                    coplanar_eps,
                                    &mut edge_splits0,
                                ) {
                                    next.push(a);
                                    next.push(b);
                                    did_split = true;
                                } else {
                                    next.push(piece);
                                }
                            }
                            current = next;
                        }
                        if did_split {
                            changed = true;
                            for piece in current {
                                if face_in_axial_band(
                                    &piece,
                                    origin,
                                    axis,
                                    ov_lo,
                                    ov_hi,
                                    coplanar_eps * 10.0,
                                ) {
                                    ov_faces0.push((piece.id(), mark));
                                }
                                out_shell0.push(piece);
                            }
                            continue;
                        }
                    }
                }
                ov_faces0.push((f.id(), mark));
            }
            out_shell0.push((*f).clone());
        }

        let mut edge_splits1 = HashMap::default();
        for (idx, f) in faces1.iter().enumerate() {
            if let Some(&(mark, origin, axis, ov_lo, ov_hi)) = cyl_splits1.get(&idx) {
                let mut current = vec![(*f).clone()];
                if let Some((lo, hi)) = cylinder_axial_span(f, origin, axis) {
                    let cuts = axial_cut_heights(lo, hi, ov_lo, ov_hi, coplanar_eps);
                    if !cuts.is_empty() {
                        let mut did_split = false;
                        for z in cuts {
                            let mut next = Vec::with_capacity(current.len() + 1);
                            for piece in current {
                                if let Some([a, b]) = split_cylinder_face_at_z(
                                    &piece,
                                    origin,
                                    axis,
                                    z,
                                    coplanar_eps,
                                    &mut edge_splits1,
                                ) {
                                    next.push(a);
                                    next.push(b);
                                    did_split = true;
                                } else {
                                    next.push(piece);
                                }
                            }
                            current = next;
                        }
                        if did_split {
                            changed = true;
                            for piece in current {
                                if face_in_axial_band(
                                    &piece,
                                    origin,
                                    axis,
                                    ov_lo,
                                    ov_hi,
                                    coplanar_eps * 10.0,
                                ) {
                                    ov_faces1.push((piece.id(), mark));
                                }
                                out_shell1.push(piece);
                            }
                            continue;
                        }
                    }
                }
                ov_faces1.push((f.id(), mark));
            }
            out_shell1.push((*f).clone());
        }

        for (id0, mark0) in &ov_faces0 {
            overlap0.entry(*id0).or_insert(*mark0);
        }
        for (id1, mark1) in &ov_faces1 {
            overlap1.entry(*id1).or_insert(*mark1);
        }
        for (id0, _) in &ov_faces0 {
            for (id1, _) in &ov_faces1 {
                skip_pairs.insert((*id0, *id1));
            }
        }
    } else {
        out_shell0 = faces0.into_iter().cloned().collect();
        out_shell1 = faces1.into_iter().cloned().collect();
    }

    Some(CurvedImprinted {
        shell0: Shell::from(out_shell0),
        shell1: Shell::from(out_shell1),
        overlap0,
        overlap1,
        skip_pairs,
        changed,
    })
}
