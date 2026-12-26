//! Curved face overlap detection, generalized 2D UV partial-overlap splitting,
//! and Boolean algebra integration.
//!
//! Parallel to [`super::coplanar`], this module detects 2D surface overlaps
//! between non-planar faces using [`are_coincident_canonical`] (analytic fast
//! path) and [`extract_bilevel_overlap`] (general NURBS/mixed path). When two
//! coincident curved faces overlap only partially, it splits shell edges at UV
//! crossings refined in 3D and arranges each face in its metric-scaled 2D UV
//! chart into `overlap` and `non_overlap` sub-faces, preserving exact 3D
//! surfaces and curves.

mod uv_arrange;

use super::super::integrate::{ShapeOpsCurve, ShapeOpsSurface};
use super::coplanar::Overlap;
use rustc_hash::FxHashMap as HashMap;
use rustc_hash::FxHashSet as HashSet;
use truck_craft_geometry::analytic_ssi::CanonicalSurface;
use truck_craft_geometry::prelude::*;
use truck_craft_topology::*;
use uv_arrange::{
    ArrangeOutcome, apply_curved_splits, arrange_uv_face, split_curved_edges, unique_edges,
    uv_faces_overlap,
};

/// Result of curved overlap detection and partial-overlap splitting between two shells.
pub(super) struct CurvedImprinted<C, S> {
    pub(super) shell0: Option<Shell<Point3, C, S>>,
    pub(super) shell1: Option<Shell<Point3, C, S>>,
    pub(super) overlap0: HashMap<FaceId<S>, Overlap>,
    pub(super) overlap1: HashMap<FaceId<S>, Overlap>,
    pub(super) skip_pairs: HashSet<(FaceId<S>, FaceId<S>)>,
    pub(super) remap0: HashMap<FaceId<S>, FaceId<S>>,
    pub(super) remap1: HashMap<FaceId<S>, FaceId<S>>,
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

/// Detects overlapping curved face pairs between `shell0` and `shell1` and
/// splits partially overlapping faces in metric-scaled 2D UV space.
///
/// Returns `None` when a budget limit is exceeded so callers fail closed.
pub(super) fn imprint<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    shell0: &Shell<Point3, C, S>,
    shell1: &Shell<Point3, C, S>,
    coplanar_eps: f64,
    local_tol: f64,
    marching_tol: f64,
) -> Option<CurvedImprinted<C, S>> {
    let surface_tol = (local_tol * 1.0e4)
        .min(marching_tol * 0.1)
        .max(coplanar_eps * 100.0);
    let split_tol = (local_tol * 1.0e2).max(coplanar_eps * 100.0);
    let uv_tol = split_tol;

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

    let max_diameter0 = bounds0
        .iter()
        .filter_map(|bounds| bounds.as_ref().map(|bounds| bounds.diameter()))
        .fold(0.0_f64, f64::max);
    let max_diameter1 = bounds1
        .iter()
        .filter_map(|bounds| bounds.as_ref().map(|bounds| bounds.diameter()))
        .fold(0.0_f64, f64::max);
    let broad_margin = (max_diameter0 + max_diameter1) * 1.0e-6 + marching_tol;
    let broad0 = super::broad_phase::BroadPhase::from_bounds(&bounds0);
    let broad1 = super::broad_phase::BroadPhase::from_bounds(&bounds1);
    let mut pairs: Vec<(usize, usize)> = broad0
        .overlapping_pairs(&broad1, broad_margin)
        .into_iter()
        .filter(|&(i, j)| {
            if matches!(canonical0[i], Some(CanonicalSurface::Plane(_)))
                || matches!(canonical1[j], Some(CanonicalSurface::Plane(_)))
            {
                return false;
            }
            if let (Some(b0), Some(b1)) = (&bounds0[i], &bounds1[j]) {
                let margin = (b0.diameter() + b1.diameter()) * 1.0e-6 + marching_tol;
                if !bounds_touch(b0, b1, margin) {
                    return false;
                }
            }
            if let (Some(c0), Some(c1)) = (canonical0[i], canonical1[j])
                && !are_coincident_canonical(c0, c1, coplanar_eps)
            {
                return false;
            }
            true
        })
        .collect();
    if pairs.is_empty() {
        return Some(CurvedImprinted {
            shell0: None,
            shell1: None,
            overlap0: HashMap::default(),
            overlap1: HashMap::default(),
            skip_pairs: HashSet::default(),
            remap0: HashMap::default(),
            remap1: HashMap::default(),
            changed: false,
        });
    }
    pairs.sort_unstable();

    let mut coincident_pairs: Vec<(usize, usize)> = Vec::new();
    for &(i, j) in &pairs {
        if let (Some(c0), Some(c1)) = (canonical0[i], canonical1[j])
            && are_coincident_canonical(c0, c1, coplanar_eps)
        {
            coincident_pairs.push((i, j));
        }
    }

    let check_pair = |scratch: &mut SsiScratch, &(i, j): &(usize, usize)| -> Option<Option<bool>> {
        let f0 = faces0[i];
        let f1 = faces1[j];
        if let (Some(c0), Some(c1)) = (canonical0[i], canonical1[j]) {
            if !are_coincident_canonical(c0, c1, coplanar_eps) {
                return Some(None);
            }
            return Some(uv_faces_overlap(f0, f1, surface_tol, uv_tol).map(|(_, same)| same));
        }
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
            local_tol.max(coplanar_eps * 100.0),
            SsiBudget::default(),
            scratch,
        );
        match result {
            Ok(Some(SsiTopology::OverlapRegions { boundary_loops, .. }))
                if !boundary_loops.is_empty() =>
            {
                Some(uv_faces_overlap(f0, f1, surface_tol, uv_tol).map(|(_, same)| same))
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

    let mut active_pairs: Vec<(usize, usize, Overlap)> = Vec::new();
    for ((i, j), hit) in pairs.into_iter().zip(results) {
        if let Some(same) = hit {
            active_pairs.push((
                i,
                j,
                if same {
                    Overlap::Same
                } else {
                    Overlap::Opposite
                },
            ));
        }
    }
    if active_pairs.is_empty() {
        return Some(CurvedImprinted {
            shell0: None,
            shell1: None,
            overlap0: HashMap::default(),
            overlap1: HashMap::default(),
            skip_pairs: HashSet::default(),
            remap0: HashMap::default(),
            remap1: HashMap::default(),
            changed: false,
        });
    }

    let pair_indices: Vec<(usize, usize)> = active_pairs.iter().map(|&(i, j, _)| (i, j)).collect();
    let owned0: Vec<Face<Point3, C, S>> = faces0.iter().map(|f| (*f).clone()).collect();
    let owned1: Vec<Face<Point3, C, S>> = faces1.iter().map(|f| (*f).clone()).collect();
    let edges0 = unique_edges(shell0);
    let edges1 = unique_edges(shell1);
    let (splits0, splits1) = split_curved_edges(
        &edges0,
        &edges1,
        &pair_indices,
        &owned0,
        &owned1,
        surface_tol,
        split_tol,
    );
    let split_changed = !splits0.is_empty() || !splits1.is_empty();
    let (split0, remap0) = apply_curved_splits(shell0, &edges0, &splits0);
    let (split1, remap1) = apply_curved_splits(shell1, &edges1, &splits1);
    let sf0: Vec<Face<Point3, C, S>> = split0.face_iter().cloned().collect();
    let sf1: Vec<Face<Point3, C, S>> = split1.face_iter().cloned().collect();

    let mut partners0: HashMap<usize, Vec<(usize, Overlap)>> = HashMap::default();
    let mut partners1: HashMap<usize, Vec<(usize, Overlap)>> = HashMap::default();
    for &(i, j, mark) in &active_pairs {
        partners0.entry(i).or_default().push((j, mark));
        partners1.entry(j).or_default().push((i, mark));
    }

    let mut changed = split_changed;
    let mut out0 = Vec::with_capacity(sf0.len());
    let mut out1 = Vec::with_capacity(sf1.len());
    let mut overlap0 = HashMap::default();
    let mut overlap1 = HashMap::default();
    let mut ov_ids0: Vec<(usize, FaceId<S>)> = Vec::new();
    let mut ov_ids1: Vec<(usize, FaceId<S>)> = Vec::new();
    let mut all_pieces0: Vec<Vec<FaceId<S>>> = Vec::with_capacity(sf0.len());
    let mut all_pieces1: Vec<Vec<FaceId<S>>> = Vec::with_capacity(sf1.len());

    for (i, face) in sf0.iter().enumerate() {
        let Some(plist) = partners0.get(&i) else {
            all_pieces0.push(vec![face.id()]);
            out0.push(face.clone());
            continue;
        };
        let pfaces: Vec<&Face<Point3, C, S>> = plist.iter().map(|&(j, _)| &sf1[j]).collect();
        match arrange_uv_face(face, &pfaces, surface_tol, uv_tol) {
            ArrangeOutcome::Split(pieces) => {
                if pieces.len() > 1 {
                    changed = true;
                }
                let mut ids = Vec::with_capacity(pieces.len());
                for (piece, mark) in pieces {
                    ids.push(piece.id());
                    if let Some(m) = mark {
                        overlap0.entry(piece.id()).or_insert(m);
                        ov_ids0.push((i, piece.id()));
                    }
                    out0.push(piece);
                }
                all_pieces0.push(ids);
            }
            ArrangeOutcome::Unsplit => {
                let mark = plist[0].1;
                overlap0.entry(face.id()).or_insert(mark);
                ov_ids0.push((i, face.id()));
                all_pieces0.push(vec![face.id()]);
                out0.push(face.clone());
            }
            ArrangeOutcome::Failed => return None,
        }
    }

    for (j, face) in sf1.iter().enumerate() {
        let Some(plist) = partners1.get(&j) else {
            all_pieces1.push(vec![face.id()]);
            out1.push(face.clone());
            continue;
        };
        let pfaces: Vec<&Face<Point3, C, S>> = plist.iter().map(|&(i, _)| &sf0[i]).collect();
        match arrange_uv_face(face, &pfaces, surface_tol, uv_tol) {
            ArrangeOutcome::Split(pieces) => {
                if pieces.len() > 1 {
                    changed = true;
                }
                let mut ids = Vec::with_capacity(pieces.len());
                for (piece, mark) in pieces {
                    ids.push(piece.id());
                    if let Some(m) = mark {
                        overlap1.entry(piece.id()).or_insert(m);
                        ov_ids1.push((j, piece.id()));
                    }
                    out1.push(piece);
                }
                all_pieces1.push(ids);
            }
            ArrangeOutcome::Unsplit => {
                let mark = plist[0].1;
                overlap1.entry(face.id()).or_insert(mark);
                ov_ids1.push((j, face.id()));
                all_pieces1.push(vec![face.id()]);
                out1.push(face.clone());
            }
            ArrangeOutcome::Failed => return None,
        }
    }

    let mut skip_pairs = HashSet::default();
    for &(i, j, _) in &active_pairs {
        for &id0 in &all_pieces0[i] {
            for &id1 in &all_pieces1[j] {
                skip_pairs.insert((id0, id1));
            }
        }
    }
    for &(i, j) in &coincident_pairs {
        for &id0 in &all_pieces0[i] {
            for &id1 in &all_pieces1[j] {
                skip_pairs.insert((id0, id1));
            }
        }
    }
    let _ = (ov_ids0, ov_ids1);

    Some(CurvedImprinted {
        shell0: changed.then(|| Shell::from(out0)),
        shell1: changed.then(|| Shell::from(out1)),
        overlap0,
        overlap1,
        skip_pairs,
        remap0,
        remap1,
        changed,
    })
}
