//! Booleans between faces that lie on one plane.
//!
//! Marching intersections finds nothing between coplanar faces, so before it runs,
//! each such face is divided along the outline of the faces it overlaps, and the
//! overlapping pieces are marked to be kept once or dropped.

use super::super::integrate::{ShapeOpsCurve, ShapeOpsSurface};
use rustc_hash::FxHashMap as HashMap;
use rustc_hash::FxHashSet as HashSet;
use truck_craft_geometry::prelude::*;
use truck_craft_topology::*;

mod arrangement;
pub(super) mod plane2d;
mod sew;
mod split;

use arrangement::*;
use plane2d::*;
pub(super) use sew::sew;
use split::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct PlaneOf {
    origin: Point3,
    normal: Vector3,
    min: Point3,
    max: Point3,
}

impl PlaneOf {
    fn corners(self) -> [Point3; 8] {
        // Sample all eight bounding-box corners so a tilted plane cannot pass
        // on the basis of a single overlapping point.
        let xs = [self.min.x, self.max.x];
        let ys = [self.min.y, self.max.y];
        let zs = [self.min.z, self.max.z];
        std::array::from_fn(|index| {
            Point3::new(xs[index & 1], ys[(index >> 1) & 1], zs[(index >> 2) & 1])
        })
    }

    fn max_distance_to(self, plane: PlaneOf) -> f64 {
        // Every point of this face lies on `self`'s supporting plane, so its
        // distance to `plane` is the origin offset plus the off-plane
        // component inside the face extent. Bound that component by the face
        // extent times the sine of the angle between the plane normals instead
        // of sampling raw bounding-box corners that are not on a rotated face.
        let extent = self
            .corners()
            .into_iter()
            .chain([self.origin])
            .map(|corner| corner.distance(self.origin))
            .fold(0.0, f64::max);
        let origin_distance = (self.origin - plane.origin).dot(plane.normal).abs();
        let raw_sin_angle = self.normal.cross(plane.normal).magnitude().min(1.0);
        // Treat round-off-level normal noise as exactly parallel; otherwise
        // the extent term inflates coincident opposite-facing faces above the
        // strict coplanarity layer across chained SE(3)/scale transforms.
        let sin_angle = if raw_sin_angle <= 64.0 * f64::EPSILON {
            0.0
        } else {
            raw_sin_angle
        };
        origin_distance + extent * sin_angle
    }
}

/// The three internal tolerance layers of the classic Boolean pipeline.
///
/// `coplanar_eps` is the strict, scale-aware geometric coplanarity threshold;
/// `local_tol` is the scale-aware threshold for merging coincident topology
/// produced by coplanar splitting; `marching_tol` is the caller's Boolean
/// tolerance, used only for approximate marching and tessellation.
#[derive(Clone, Copy, Debug)]
pub(super) struct ToleranceLayers {
    pub(super) coplanar_eps: f64,
    pub(super) local_tol: f64,
    pub(super) marching_tol: f64,
}

// INVARIANT (WHY): Extending `bounds` with interior-verified trimmed analytic
// samples prevents a large-radius sphere with a small flat cap (e.g. Ø1 flat
// on a Ø1000 sphere) from collapsing `coplanar_eps` by 1000x below 1-ULP
// transform round-trip precision while keeping all-planar cubes bit-identical
// so `gap = f64::EPSILON` near-misses stay separate shells. Guarded by
// `stage2g_4a_acid3_acid6_timeouts::large_sphere_high_ratio_cut_3axis_matrix`
// and `architecture_guards::coplanar_near_misses_do_not_merge_blocks_2557e35a_4772955b_06aa62ec`.
pub(super) fn tolerance_layers<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    shell0: &Shell<Point3, C, S>,
    shell1: &Shell<Point3, C, S>,
    marching_tol: f64,
) -> ToleranceLayers {
    let bounds = super::faces_geometric_bounds(shell0.face_iter().chain(shell1.face_iter()));
    let diameter = bounds.diameter();
    let scale = if diameter > 0.0 { diameter } else { 1.0 };
    ToleranceLayers {
        // Scale-aware coplanarity tolerance; absorbs the rounding drift of
        // computed coincident planes. Opposite-facing planes use a much
        // stricter check in `coplanar` so a real one-ULP near-miss is kept
        // apart.
        coplanar_eps: 1.0e-12 * scale,
        local_tol: 1.0e-10 * scale,
        marching_tol,
    }
}

/// Classifies a face once, returning both its coplanar plane data and its
/// canonical analytic carrier when recognized.
pub(super) fn plane_and_canonical<C, S: TryIntoAnalyticSurfaceKind + Clone>(
    face: &Face<Point3, C, S>,
) -> (Option<PlaneOf>, Option<CanonicalSurface>) {
    let Some(kind) = face.with_surface(|surface| surface.try_into_analytic_surface_kind()) else {
        return (None, None);
    };
    let canonical = CanonicalSurface::from_analytic_kind(kind.clone());
    let plane = match kind {
        AnalyticSurfaceKind::Plane(plane) => {
            let normal = plane.normal();
            let raw_origin = plane.origin();
            let bounds: BoundingBox<Point3> = face
                .absolute_boundaries()
                .iter()
                .flat_map(|wire| wire.vertex_iter())
                .map(|vertex| vertex.point())
                .collect();
            // INVARIANT (WHY): Anchor `PlaneOf::origin` at the face's own
            // boundary centroid projected onto the supporting plane instead of
            // a distant inherited carrier origin (e.g. the corner of a 1000x1000
            // `clip_half_space_z` cuboid 707 units from a Ø1 flat), preventing
            // 1-ULP normal noise on SE(3) rotated faces from amplifying across
            // an unrelated lever arm while preserving exact `f64::EPSILON`
            // separation on near-miss blocks. Guarded by
            // `stage2g_4a_acid3_acid6_timeouts::large_sphere_high_ratio_cut_3axis_matrix`
            // and `architecture_guards::coplanar_near_misses_do_not_merge_blocks_2557e35a_4772955b_06aa62ec`.
            let (origin, min, max) = match bounds.is_empty() {
                true => (raw_origin, raw_origin, raw_origin),
                false => {
                    let center = bounds.center();
                    let projected = center - normal * (center - raw_origin).dot(normal);
                    (projected, bounds.min(), bounds.max())
                }
            };
            Some(PlaneOf {
                origin,
                normal: if face.orientation() { normal } else { -normal },
                min,
                max,
            })
        }
        _ => None,
    };
    (plane, canonical)
}

pub(super) fn plane_of<C, S: TryIntoAnalyticSurfaceKind + Clone>(
    face: &Face<Point3, C, S>,
) -> Option<PlaneOf> {
    plane_and_canonical(face).0
}

pub(super) fn coplanar(a: PlaneOf, b: PlaneOf, tol: f64) -> bool {
    const NORMAL_ANGLE_EPS: f64 = 1.0e-9;
    // Reject tilted planes by their normal cross product before any distance
    // test; a shallow tilt over a large face must not count as coplanar.
    if a.normal.cross(b.normal).magnitude() > NORMAL_ANGLE_EPS {
        return false;
    }
    // Opposite-facing faces on a shared interface must be truly coincident up
    // to ~machine epsilon; a larger scale tolerance belongs only to faces that
    // face the same way and can accumulate arithmetic drift from earlier
    // operations.
    // INVARIANT (WHY): Axis-aligned planes keep the exact `tol * 8.0e-5`
    // threshold so `gap = f64::EPSILON` near-miss blocks stay separate shells;
    // oblique SE(3)-rotated planes incur a Wilkinson `R * R^-1` dot-product
    // round-off of a few ULPs (~3..8 * f64::EPSILON * coord_scale), so
    // flooring oblique opposite-facing planes at `16 * f64::EPSILON *
    // coord_scale` keeps SE(3) coincident interfaces closed while rejecting
    // real gaps (`>= 1e-12`). Guarded by
    // `stage2g_4a_acid3_acid6_timeouts::large_sphere_high_ratio_cut_3axis_matrix`
    // and `architecture_guards::coplanar_near_misses_do_not_merge_blocks_2557e35a_4772955b_06aa62ec`.
    let effective_tol = if a.normal.dot(b.normal) > 0.0 {
        tol
    } else {
        let base = tol * 8.0e-5;
        // INVARIANT (WHY): The opposite-facing threshold is SE(3)-invariant:
        // `sin_angle = |n_a x n_b|` bounds normal-noise drift across
        // `4 * lever * sin_angle` while `32 * f64::EPSILON * coord_scale`
        // covers coordinate round-off, keeping rotated coincident interfaces
        // closed without special-casing coordinate axes. Bit-exact parallel
        // normals have no normal-noise lever, so they keep the strict `base`
        // that separates `f64::EPSILON` near-miss blocks. Guarded by
        // `stage3a_hotfix_boolean_audit::clevis_regression_and_axis_matrix`
        // and `architecture_guards::coplanar_near_misses_do_not_merge_blocks_2557e35a_4772955b_06aa62ec`.
        let coord_scale = a
            .origin
            .to_vec()
            .magnitude()
            .max(b.origin.to_vec().magnitude())
            .max(1.0);
        let sin_angle = a.normal.cross(b.normal).magnitude();
        let lever = (b.origin - a.origin).magnitude();
        if sin_angle == 0.0 {
            base
        } else {
            base.max(32.0 * f64::EPSILON * coord_scale + 4.0 * lever * sin_angle)
        }
    };
    a.max_distance_to(b) <= effective_tol && b.max_distance_to(a) <= effective_tol
}

pub(super) fn inner_point<C, S: ShapeOpsSurface>(
    face: &Face<Point3, C, S>,
    tol: f64,
) -> Option<Point3>
where
    C: Clone
        + BoundedCurve
        + ParameterDivision1D<Point = Point3>
        + ParametricCurve<Point = Point3, Vector = Vector3>,
{
    let frame = Frame::new(plane_of(face)?);
    interior_point(&outline(face, &frame, tol), tol).map(|p| frame.lift(p))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Overlap {
    Same,
    Opposite,
}

pub(super) struct Imprinted<C, S> {
    pub(super) shell0: Shell<Point3, C, S>,
    pub(super) shell1: Shell<Point3, C, S>,
    pub(super) overlap0: HashMap<FaceId<S>, Overlap>,
    pub(super) overlap1: HashMap<FaceId<S>, Overlap>,
}

fn overlapping<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    a: &Face<Point3, C, S>,
    b: &Face<Point3, C, S>,
    frame: &Frame,
    tol: f64,
) -> bool {
    let (pa, pb) = (outline(a, frame, tol), outline(b, frame, tol));
    let strictly =
        |polygons: &[Vec<Point2>], p: Point2| inside(polygons, p) && !on_outline(polygons, p, tol);
    let probes = |polygons: &[Vec<Point2>]| -> Vec<Point2> {
        let mut points: Vec<Point2> = polygons.iter().flatten().copied().collect();
        for polygon in polygons {
            let n = polygon.len();
            for i in 0..n {
                let (a, b) = (polygon[i], polygon[(i + 1) % n]);
                let along = b - a;
                let length = along.magnitude();
                if length < tol {
                    continue;
                }
                let left = Vector2::new(-along.y, along.x) / length;
                for k in [0.25, 0.5, 0.75] {
                    for side in [1.0, -1.0] {
                        points.push(a + along * k + left * side * (length * 1.0e-2).max(tol * 4.0));
                    }
                }
            }
        }
        let corners: Vec<Point2> = polygons.iter().flatten().copied().collect();
        if let Some(first) = corners.first() {
            let (lo, hi) = corners.iter().fold((*first, *first), |(lo, hi), p| {
                (
                    Point2::new(lo.x.min(p.x), lo.y.min(p.y)),
                    Point2::new(hi.x.max(p.x), hi.y.max(p.y)),
                )
            });
            for i in 1..8 {
                for j in 1..8 {
                    points.push(Point2::new(
                        lo.x + (hi.x - lo.x) * i as f64 / 8.0,
                        lo.y + (hi.y - lo.y) * j as f64 / 8.0,
                    ));
                }
            }
        }
        points
            .into_iter()
            .filter(|p| inside(polygons, *p) || on_outline(polygons, *p, tol))
            .collect()
    };
    if probes(&pa)
        .into_iter()
        .any(|p| strictly(&pa, p) && strictly(&pb, p))
        || probes(&pb)
            .into_iter()
            .any(|p| strictly(&pb, p) && strictly(&pa, p))
    {
        return true;
    }
    let boundary_inside = |own: &[Vec<Point2>], other: &[Vec<Point2>]| {
        own.iter().any(|polygon| {
            let n = polygon.len();
            (0..n).any(|i| {
                let (a, b) = (polygon[i], polygon[(i + 1) % n]);
                [0.25, 0.5, 0.75]
                    .into_iter()
                    .any(|k| strictly(other, a + (b - a) * k))
            })
        })
    };
    if boundary_inside(&pa, &pb) || boundary_inside(&pb, &pa) {
        return true;
    }
    let segments = |polygons: &[Vec<Point2>]| -> Vec<(Point2, Point2)> {
        polygons
            .iter()
            .flat_map(|poly| (0..poly.len()).map(move |i| (poly[i], poly[(i + 1) % poly.len()])))
            .collect()
    };
    let (sa, sb) = (segments(&pa), segments(&pb));
    let coarse_crossing = sa.iter().any(|(a0, a1)| {
        sb.iter().any(|(b0, b1)| {
            crossing(*a0, *a1, *b0, *b1).is_some_and(|(s, t)| {
                s > 1.0e-6 && s < 1.0 - 1.0e-6 && t > 1.0e-6 && t < 1.0 - 1.0e-6
            })
        })
    });
    coarse_crossing || has_grazing_crossing(a, b, frame, tol)
}

pub(super) fn imprint<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    shell0: &Shell<Point3, C, S>,
    shell1: &Shell<Point3, C, S>,
    tol: f64,
) -> Option<Imprinted<C, S>> {
    // `tol` is the strict coplanar layer from `ToleranceLayers::coplanar_eps`,
    // never the caller's Boolean marching tolerance.
    let planes0: Vec<Option<PlaneOf>> = shell0.face_iter().map(plane_of).collect();
    let planes1: Vec<Option<PlaneOf>> = shell1.face_iter().map(plane_of).collect();
    let faces0: Vec<Face<Point3, C, S>> = shell0.face_iter().cloned().collect();
    let faces1: Vec<Face<Point3, C, S>> = shell1.face_iter().cloned().collect();
    // INVARIANT (WHY): Use the SSOT surface-aware `faces_geometric_bounds`
    // helper instead of vertex-only bounds so closed or trimmed analytic faces
    // in either operand never under-estimate the broad-phase box. Guarded by
    // `stage3a_boolean_deep_cuts::multi_component_sphere_cut_preserves_all_solids`.
    let overall0 = super::faces_geometric_bounds(faces0.iter());
    let overall1 = super::faces_geometric_bounds(faces1.iter());
    let max_diameter = overall0.diameter().max(overall1.diameter()).max(1.0);
    let broad_margin = 1.0e-3 * max_diameter + tol;
    let plane_overlaps_box = |plane: PlaneOf, other: &BoundingBox<Point3>, margin: f64| -> bool {
        if other.is_empty() {
            return false;
        }
        let pad = plane.min.distance(plane.max) * 0.5 + margin;
        plane.min.x - pad <= other.max().x
            && other.min().x <= plane.max.x + pad
            && plane.min.y - pad <= other.max().y
            && other.min().y <= plane.max.y + pad
            && plane.min.z - pad <= other.max().z
            && other.min().z <= plane.max.z + pad
    };
    let face_bounds =
        |faces: &[Face<Point3, C, S>], planes: &[Option<PlaneOf>], other: &BoundingBox<Point3>| {
            faces
                .iter()
                .zip(planes.iter())
                .map(|(face, plane)| {
                    let plane = (*plane)?;
                    if !plane_overlaps_box(plane, other, broad_margin) {
                        return Some(BoundingBox::from_iter([plane.min, plane.max]));
                    }
                    let frame = Frame::new(plane);
                    let mut bounds = BoundingBox::<Point3>::new();
                    for polygon in outline(face, &frame, tol) {
                        for point in polygon {
                            bounds.push(frame.lift(point));
                        }
                    }
                    (!bounds.is_empty()).then_some(bounds)
                })
                .collect::<Vec<_>>()
        };
    let bounds0 = face_bounds(&faces0, &planes0, &overall1);
    let bounds1 = face_bounds(&faces1, &planes1, &overall0);
    let broad0 = super::broad_phase::BroadPhase::from_bounds(&bounds0);
    let broad1 = super::broad_phase::BroadPhase::from_bounds(&bounds1);
    let pairs: Vec<(usize, usize)> = broad0
        .overlapping_pairs(&broad1, broad_margin)
        .into_iter()
        .filter(|&(i, j)| match (planes0[i], planes1[j]) {
            (Some(a), Some(b)) if coplanar(a, b, tol) => {
                overlapping(&faces0[i], &faces1[j], &Frame::new(a), tol)
            }
            _ => false,
        })
        .collect();
    let (base0, base1, overlap0, overlap1) = if pairs.is_empty() {
        (
            shell0.clone(),
            shell1.clone(),
            HashMap::default(),
            HashMap::default(),
        )
    } else {
        let (edges0, edges1) = (unique_edges(shell0), unique_edges(shell1));
        let (splits0, splits1) = split_points(&edges0, &edges1, &pairs, &faces0, &faces1, tol);
        let split0 = apply_splits(shell0, &edges0, &splits0);
        let split1 = apply_splits(shell1, &edges1, &splits1);
        let faces0: Vec<Face<Point3, C, S>> = split0.face_iter().cloned().collect();
        let faces1: Vec<Face<Point3, C, S>> = split1.face_iter().cloned().collect();
        let mut overlap0 = HashMap::default();
        let mut overlap1 = HashMap::default();
        let rebuild = |faces: &[Face<Point3, C, S>],
                       others: &[Face<Point3, C, S>],
                       partners: &dyn Fn(usize) -> Vec<usize>,
                       planes: &[Option<PlaneOf>],
                       other_planes: &[Option<PlaneOf>],
                       overlaps: &mut HashMap<FaceId<S>, Overlap>|
         -> Option<Shell<Point3, C, S>> {
            let mut shell = Shell::new();
            for (i, face) in faces.iter().enumerate() {
                let mine = partners(i);
                if mine.is_empty() {
                    shell.push(face.clone());
                    continue;
                }
                let theirs: Vec<&Face<Point3, C, S>> = mine.iter().map(|&j| &others[j]).collect();
                let divided = divide(face, &theirs, tol)?;
                for (piece, over) in divided {
                    if let Some(k) = over {
                        let same = match (planes[i], other_planes[mine[k]]) {
                            (Some(a), Some(b)) => a.normal.dot(b.normal) > 0.0,
                            _ => return None,
                        };
                        overlaps.insert(
                            piece.id(),
                            if same {
                                Overlap::Same
                            } else {
                                Overlap::Opposite
                            },
                        );
                    }
                    shell.push(piece);
                }
            }
            Some(shell)
        };
        let partners0 = |i: usize| pairs.iter().filter(|p| p.0 == i).map(|p| p.1).collect();
        let partners1 = |j: usize| pairs.iter().filter(|p| p.1 == j).map(|p| p.0).collect();
        let shell0 = rebuild(
            &faces0,
            &faces1,
            &partners0,
            &planes0,
            &planes1,
            &mut overlap0,
        )?;
        let shell1 = rebuild(
            &faces1,
            &faces0,
            &partners1,
            &planes1,
            &planes0,
            &mut overlap1,
        )?;
        (shell0, shell1, overlap0, overlap1)
    };
    let skip0: HashSet<FaceId<S>> = overlap0.keys().copied().collect();
    let skip1: HashSet<FaceId<S>> = overlap1.keys().copied().collect();
    let (shell0, shell1, edge_changed) =
        split_planar_by_other_edges(&base0, &base1, tol, &skip0, &skip1)?;
    if pairs.is_empty() && !edge_changed {
        return None;
    }
    Some(Imprinted {
        shell0,
        shell1,
        overlap0,
        overlap1,
    })
}

type ShellChange<C, S> = (Shell<Point3, C, S>, bool);
type SplitShells<C, S> = (Shell<Point3, C, S>, Shell<Point3, C, S>, bool);

/// Splits planar faces along boundary edges of the other shell that lie in
/// their plane. This catches cuts whose plane coincides with a seam or
/// meridian of a curved face, where the curved face's boundary edge -- not a
/// coplanar face -- supplies the outline of the cap.
fn split_planar_by_other_edges<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    shell0: &Shell<Point3, C, S>,
    shell1: &Shell<Point3, C, S>,
    tol: f64,
    skip0: &HashSet<FaceId<S>>,
    skip1: &HashSet<FaceId<S>>,
) -> Option<SplitShells<C, S>> {
    let edges0 = unique_edges(shell0);
    let edges1 = unique_edges(shell1);
    let split_shell = |shell: &Shell<Point3, C, S>,
                       other_edges: &[Edge<Point3, C>],
                       skip: &HashSet<FaceId<S>>|
     -> Option<ShellChange<C, S>> {
        let edge_probes: Vec<([Point3; 3], Point3, Point3)> = other_edges
            .iter()
            .map(|edge| {
                let curve = edge.curve();
                let (t0, t1) = curve.range_tuple();
                let p0 = curve.evaluate(t0);
                let p1 = curve.evaluate(t1);
                let pm = curve.evaluate((t0 + t1) * 0.5);
                let min = Point3::new(
                    p0.x.min(p1.x).min(pm.x),
                    p0.y.min(p1.y).min(pm.y),
                    p0.z.min(p1.z).min(pm.z),
                );
                let max = Point3::new(
                    p0.x.max(p1.x).max(pm.x),
                    p0.y.max(p1.y).max(pm.y),
                    p0.z.max(p1.z).max(pm.z),
                );
                ([p0, p1, pm], min, max)
            })
            .collect();
        let mut other_box = BoundingBox::<Point3>::new();
        for &(_, min, max) in &edge_probes {
            other_box.push(min);
            other_box.push(max);
        }
        let mut out = Shell::new();
        let mut changed = false;
        for face in shell.face_iter() {
            if skip.contains(&face.id()) {
                out.push(face.clone());
                continue;
            }
            let Some(plane) = plane_of(face) else {
                out.push(face.clone());
                continue;
            };
            let face_pad = plane.min.distance(plane.max) * 0.5 + tol * 4.0;
            if other_box.is_empty()
                || plane.max.x + face_pad < other_box.min().x
                || other_box.max().x + face_pad < plane.min.x
                || plane.max.y + face_pad < other_box.min().y
                || other_box.max().y + face_pad < plane.min.y
                || plane.max.z + face_pad < other_box.min().z
                || other_box.max().z + face_pad < plane.min.z
            {
                out.push(face.clone());
                continue;
            }
            let mut candidate_edges: Vec<&Edge<Point3, C>> = Vec::new();
            for (edge, &(probes, emin, emax)) in other_edges.iter().zip(edge_probes.iter()) {
                if probes
                    .iter()
                    .any(|p| ((*p - plane.origin).dot(plane.normal)).abs() > tol)
                {
                    continue;
                }
                let epad = emin.distance(emax) * 0.5 + tol * 4.0;
                if emax.x + epad < plane.min.x - face_pad
                    || plane.max.x + face_pad < emin.x - epad
                    || emax.y + epad < plane.min.y - face_pad
                    || plane.max.y + face_pad < emin.y - epad
                    || emax.z + epad < plane.min.z - face_pad
                    || plane.max.z + face_pad < emin.z - epad
                {
                    continue;
                }
                candidate_edges.push(edge);
            }
            if candidate_edges.is_empty() {
                out.push(face.clone());
                continue;
            }
            let frame = Frame::new(plane);
            let own_outline = outline(face, &frame, tol);
            let mut cutters = Vec::new();
            for edge in candidate_edges {
                let curve = edge.curve();
                let points: Vec<Point3> =
                    samples(&curve, tol).into_iter().map(|(_, p)| p).collect();
                if points.len() < 2 {
                    continue;
                }
                if points
                    .iter()
                    .any(|p| ((*p - plane.origin).dot(plane.normal)).abs() > tol)
                {
                    continue;
                }
                let flats: Vec<Point2> = points.iter().map(|p| frame.flat(*p)).collect();
                if flats.iter().any(|flat| {
                    !inside(&own_outline, *flat) && !on_outline(&own_outline, *flat, tol)
                }) {
                    continue;
                }
                if !flats.iter().any(|flat| {
                    inside(&own_outline, *flat) && !on_outline(&own_outline, *flat, tol)
                }) {
                    continue;
                }
                cutters.push(edge.clone());
            }
            if cutters.is_empty() {
                out.push(face.clone());
                continue;
            }
            let pieces = divide_by_edges(face, &cutters, tol)?;
            if pieces.len() > 1 {
                changed = true;
                out.extend(pieces);
            } else {
                out.push(face.clone());
            }
        }
        Some((out, changed))
    };
    let (shell0, changed0) = split_shell(shell0, &edges1, skip0)?;
    let (shell1, changed1) = split_shell(shell1, &edges0, skip1)?;
    Some((shell0, shell1, changed0 || changed1))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane(origin: Point3, normal: Vector3, min: Point3, max: Point3) -> PlaneOf {
        PlaneOf {
            origin,
            normal: normal.normalize(),
            min,
            max,
        }
    }

    #[test]
    fn coplanar_checks_angle_and_full_face_extent() {
        let base = plane(
            Point3::origin(),
            Vector3::unit_z(),
            Point3::new(-10.0, -10.0, 0.0),
            Point3::new(10.0, 10.0, 0.0),
        );
        assert!(coplanar(base, base, 1.0e-6));

        let roundoff = plane(
            Point3::new(0.0, 0.0, 2.0e-16),
            Vector3::unit_z(),
            Point3::new(-10.0, -10.0, 0.0),
            Point3::new(10.0, 10.0, 0.0),
        );
        assert!(coplanar(base, roundoff, 1.0e-6));

        let near_miss = plane(
            Point3::new(0.0, 0.0, 1.0e-4),
            Vector3::unit_z(),
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(10.0, 10.0, 0.0),
        );
        assert!(!coplanar(base, near_miss, 1.0e-6));

        let tilted = plane(
            Point3::origin(),
            Vector3::new(1.0e-7, 0.0, 1.0),
            Point3::new(-10.0, -10.0, 0.0),
            Point3::new(10.0, 10.0, 0.0),
        );
        assert!(!coplanar(base, tilted, 1.0e-6));

        let shallow_tilt = plane(
            Point3::origin(),
            Vector3::new(1.0e-10, 0.0, 1.0),
            Point3::new(-1.0e5, -10.0, -1.0e-5),
            Point3::new(1.0e5, 10.0, 1.0e-5),
        );
        assert!(!coplanar(base, shallow_tilt, 1.0e-6));
    }
}
