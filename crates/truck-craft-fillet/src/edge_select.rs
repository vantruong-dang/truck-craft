use std::collections::HashMap;
use std::env;

use crate::HashSet;

use smallvec::SmallVec;
use truck_craft_geometry::prelude::{
    BoundingBox, BsplineCurve, InnerSpace, KnotVector, NurbsCurve, NurbsSurface, Point3, Vector3,
    Vector4,
};
use truck_craft_topology::shell::ShellCondition;
use truck_craft_traits::{
    BoundedCurve, BoundedSurface, ParametricCurve, ParametricSurface, SearchNearestParameter,
};

use super::convert::{
    FilletableCurve, FilletableSurface, approximate_curve_to_nurbs, convert_shell_in_with_options,
    convert_shell_out,
};
use super::error::FilletError;
use super::ops;
use super::params::{FilletOptions, RadiusSpec};
use super::types::*;

type Result<T> = std::result::Result<T, FilletError>;

fn validate_closed_fillet_result(shell: &Shell, input_was_closed: bool) -> Result<()> {
    if input_was_closed {
        let edge_face_map = build_edge_face_map(shell);
        let closed_manifold = shell.shell_condition() == ShellCondition::Closed
            && edge_face_map.values().all(|faces| faces.len() == 2);
        if !closed_manifold || !shell_is_geometrically_consistent(shell) {
            return Err(FilletError::GeometryFailed {
                context: "fillet produced non-closed or geometrically inconsistent shell",
            });
        }
    }
    Ok(())
}

/// Face list for an edge. Manifold edges always have exactly 2 faces,
/// so `SmallVec<[usize; 2]>` avoids heap allocation.
type FaceList = SmallVec<[usize; 2]>;

fn is_manifold_edge(edge_face_map: &HashMap<EdgeId, FaceList>, edge_id: EdgeId) -> bool {
    edge_face_map
        .get(&edge_id)
        .is_some_and(|faces| faces.len() == 2)
}

/// Builds a map from [`EdgeId`] to the face indices that contain it.
fn build_edge_face_map(shell: &Shell) -> HashMap<EdgeId, FaceList> {
    let mut map: HashMap<EdgeId, FaceList> = HashMap::new();
    shell.iter().enumerate().for_each(|(face_idx, face)| {
        face.edge_iter().for_each(|edge| {
            map.entry(edge.id())
                .and_modify(|v| {
                    if !v.contains(&face_idx) {
                        v.push(face_idx);
                    }
                })
                .or_insert_with(|| smallvec::smallvec![face_idx]);
        });
    });
    map
}

fn sampled_curve_distance_squared(curve: &Curve, point: Point3, sample_count: usize) -> f64 {
    let (t0, t1) = curve.range_tuple();
    (0..=sample_count)
        .map(|i| {
            let t = t0 + (t1 - t0) * (i as f64) / (sample_count as f64);
            squared_distance(curve.subs(t), point)
        })
        .fold(f64::INFINITY, f64::min)
}

fn edge_is_straight(edge: &Edge) -> bool {
    let curve = edge.curve();
    let (t0, t1) = curve.range_tuple();
    let p0 = curve.evaluate(t0);
    let p1 = curve.evaluate(t1);
    let chord = p1 - p0;
    let len = chord.magnitude();
    if !(len.is_finite() && len > 1.0e-12) {
        return false;
    }
    let dir = chord / len;
    (1..8).all(|i| {
        let t = t0 + (t1 - t0) * (i as f64) / 8.0;
        let off = curve.evaluate(t) - p0;
        let perp = off - dir * off.dot(dir);
        perp.magnitude() <= 1.0e-7 * len.max(1.0)
    })
}

fn sampled_variable_radius_upper_bound(radius: &dyn Fn(f64) -> f64, sample_count: usize) -> f64 {
    (0..=sample_count)
        .map(|i| radius(i as f64 / sample_count as f64))
        .fold(f64::NEG_INFINITY, f64::max)
}

fn rematch_selected_edge_id(
    shell: &Shell,
    original_curve: &Curve,
    used_ids: &HashSet<EdgeId>,
) -> Option<EdgeId> {
    let (t0, t1) = original_curve.range_tuple();
    let chord = squared_distance(original_curve.subs(t0), original_curve.subs(t1)).sqrt();
    let tolerance = 1.0e-5 * chord.max(1.0);
    let tolerance_squared = tolerance * tolerance;
    shell
        .edge_iter()
        .filter(|edge| !used_ids.contains(&edge.id()))
        .filter(|edge| {
            let (front, back) = edge.ends();
            sampled_curve_distance_squared(original_curve, front.point(), 24) < tolerance_squared
                && sampled_curve_distance_squared(original_curve, back.point(), 24)
                    < tolerance_squared
        })
        .max_by(|left, right| {
            approximate_edge_length(left, 8).total_cmp(&approximate_edge_length(right, 8))
        })
        .map(|edge| edge.id())
}

/// Public crate-internal wrapper around [`rematch_selected_edge_id`] for
/// multi-chain chamfer dispatching.
pub(super) fn rematch_edge_by_curve(
    shell: &Shell,
    original_curve: &Curve,
    used_ids: &HashSet<EdgeId>,
) -> Option<EdgeId> {
    rematch_selected_edge_id(shell, original_curve, used_ids)
}

/// Groups selected edges into deterministic face-boundary chains `(shared_face_idx, edge_ids)`.
pub(super) fn group_selected_edge_chains(
    shell: &Shell,
    edge_ids: &[EdgeId],
) -> Result<Vec<(usize, Vec<EdgeId>)>> {
    let edge_face_map = build_edge_face_map(shell);
    let chains = group_edges_into_chains(shell, edge_ids, &edge_face_map)?;
    Ok(chains
        .into_iter()
        .map(|chain| (chain.shared_face_idx, chain.edge_ids))
        .collect())
}

fn sampled_curve_surface_max_distance(
    curve: &Curve,
    surface: &NurbsSurface<Vector4>,
    sample_count: usize,
) -> f64 {
    let (t0, t1) = curve.range_tuple();
    (0..=sample_count)
        .map(|i| t0 + (t1 - t0) * (i as f64) / (sample_count as f64))
        .map(|t| curve.evaluate(t))
        .filter_map(|point| {
            surface
                .search_nearest_parameter(point, None, 50)
                .map(|(u, v)| squared_distance(surface.evaluate(u, v), point).sqrt())
        })
        .fold(0.0, f64::max)
}

/// Scans all face boundaries and extracts contiguous runs of selected edges.
///
/// Returns `(face_idx, ordered edge IDs)` for each maximal run.
fn collect_boundary_runs(shell: &Shell, selected: &HashSet<EdgeId>) -> Vec<(usize, Vec<EdgeId>)> {
    let mut candidate_runs = Vec::new();

    for (face_idx, face) in shell.iter().enumerate() {
        for boundary in face.boundary_iters() {
            let boundary_edges: Vec<Edge> = boundary.collect();
            let n = boundary_edges.len();
            if n == 0 {
                continue;
            }

            let is_selected: Vec<bool> = boundary_edges
                .iter()
                .map(|e| selected.contains(&e.id()))
                .collect();

            let boundary_closed =
                n >= 2 && boundary_edges[0].front() == boundary_edges[n - 1].back();

            if boundary_closed {
                // Find a non-selected edge to start from so runs don't
                // get split at the wrap-around seam.
                if let Some(start) = is_selected.iter().position(|&s| !s) {
                    let mut run: Vec<EdgeId> = Vec::new();
                    for offset in 1..=n {
                        let idx = (start + offset) % n;
                        if is_selected[idx] {
                            run.push(boundary_edges[idx].id());
                        } else if !run.is_empty() {
                            candidate_runs.push((face_idx, std::mem::take(&mut run)));
                        }
                    }
                    if !run.is_empty() {
                        candidate_runs.push((face_idx, run));
                    }
                } else {
                    // ALL edges selected -> one closed run covering entire boundary.
                    let ids: Vec<EdgeId> = boundary_edges.iter().map(|e| e.id()).collect();
                    candidate_runs.push((face_idx, ids));
                }
            } else {
                // Open boundary: linear scan, split on non-selected gaps.
                let mut run: Vec<EdgeId> = Vec::new();
                for (i, &sel) in is_selected.iter().enumerate() {
                    if sel {
                        run.push(boundary_edges[i].id());
                    } else if !run.is_empty() {
                        candidate_runs.push((face_idx, std::mem::take(&mut run)));
                    }
                }
                if !run.is_empty() {
                    candidate_runs.push((face_idx, run));
                }
            }
        }
    }

    candidate_runs
}

/// An edge chain: a contiguous run of selected edges on a single face boundary.
///
/// `shared_face_idx` is the face whose boundary contains these edges.
/// The other face index is resolved at processing time (it may shift as
/// earlier chains mutate the shell).
#[derive(Debug)]
struct Chain {
    edge_ids: Vec<EdgeId>,
    shared_face_idx: usize,
}

/// Groups requested edges into chains by finding contiguous runs of selected
/// edges along each face boundary.
///
/// For each face boundary, maximal contiguous runs of selected edges are
/// extracted. Each selected edge appears in exactly two candidate runs (one per
/// adjacent face). The edge is assigned to the longer run (tiebreak: lower face
/// index). Final chains are sorted longest-first for processing stability.
fn group_edges_into_chains(
    shell: &Shell,
    edge_ids: &[EdgeId],
    edge_face_map: &HashMap<EdgeId, FaceList>,
) -> Result<Vec<Chain>> {
    // 1. Validate all edges are manifold.
    for &eid in edge_ids {
        let faces = edge_face_map.get(&eid).ok_or(FilletError::EdgeNotFound)?;
        if faces.len() != 2 {
            return Err(FilletError::NonManifoldEdge(faces.len()));
        }
    }

    let selected: HashSet<EdgeId> = edge_ids.iter().copied().collect();

    // 2. For each face boundary, find contiguous runs of selected edges.
    let candidate_runs = collect_boundary_runs(shell, &selected);

    // 3. Each selected edge appears in exactly 2 candidate runs (one per face).
    //    Assign each edge to its longest run (tiebreak: lower face_idx).
    let mut edge_best_run: HashMap<EdgeId, usize> = HashMap::new();
    for (run_idx, (face_idx, run_edges)) in candidate_runs.iter().enumerate() {
        for &eid in run_edges {
            let replace = match edge_best_run.get(&eid) {
                None => true,
                Some(&prev_idx) => {
                    let prev_len = candidate_runs[prev_idx].1.len();
                    let this_len = run_edges.len();
                    this_len > prev_len
                        || (this_len == prev_len && *face_idx < candidate_runs[prev_idx].0)
                }
            };
            if replace {
                edge_best_run.insert(eid, run_idx);
            }
        }
    }

    // 4. Collect final chains: process runs longest-first, claiming unclaimed
    //    edges and splitting on gaps where edges were already claimed.
    let mut run_order: Vec<usize> = (0..candidate_runs.len()).collect();
    run_order.sort_by(|&a, &b| {
        candidate_runs[b]
            .1
            .len()
            .cmp(&candidate_runs[a].1.len())
            .then(candidate_runs[a].0.cmp(&candidate_runs[b].0))
    });

    let mut globally_claimed: HashSet<EdgeId> = HashSet::default();
    let mut chains: Vec<Chain> = Vec::new();

    for run_idx in run_order {
        let (face_idx, ref run_edges) = candidate_runs[run_idx];
        // Split this run on already-claimed edges, producing sub-chains.
        let mut current_run: Vec<EdgeId> = Vec::new();
        for &eid in run_edges {
            if globally_claimed.contains(&eid) {
                if !current_run.is_empty() {
                    chains.push(Chain {
                        edge_ids: std::mem::take(&mut current_run),
                        shared_face_idx: face_idx,
                    });
                }
            } else {
                current_run.push(eid);
            }
        }
        if !current_run.is_empty() {
            chains.push(Chain {
                edge_ids: current_run,
                shared_face_idx: face_idx,
            });
        }
        // Mark all original run edges as globally claimed.
        globally_claimed.extend(run_edges);
    }

    // 5. Sort final chains: longest first, then shared_face_idx for determinism.
    chains.sort_by(|a, b| {
        b.edge_ids
            .len()
            .cmp(&a.edge_ids.len())
            .then(a.shared_face_idx.cmp(&b.shared_face_idx))
    });

    Ok(chains)
}

/// Finds the side face adjacent to a given vertex in a chain, if any.
///
/// A side face is one that shares the vertex and an edge with one of the two
/// main faces but is not itself one of the main faces.
fn find_side_face(
    shell: &Shell,
    face_a_idx: usize,
    face_b_idx: usize,
    vertex_id: VertexId,
    edge_face_map: &HashMap<EdgeId, FaceList>,
) -> Option<usize> {
    // Find edges incident to vertex_id in face_a or face_b.
    [face_a_idx, face_b_idx]
        .iter()
        .flat_map(|&fi| {
            shell[fi].edge_iter().filter_map(move |edge| {
                let (front, back) = edge.ends();
                if front.id() == vertex_id || back.id() == vertex_id {
                    edge_face_map.get(&edge.id()).and_then(|faces| {
                        faces
                            .iter()
                            .find(|&&f| f != face_a_idx && f != face_b_idx)
                            .copied()
                    })
                } else {
                    None
                }
            })
        })
        .next()
}

fn apply_single_edge_fillet(
    shell: &mut Shell,
    edge_id: EdgeId,
    preferred_shared_face_idx: Option<usize>,
    options: &FilletOptions,
) -> Result<()> {
    let edge_face_map = build_edge_face_map(shell);
    let faces = edge_face_map
        .get(&edge_id)
        .ok_or(FilletError::EdgeNotFound)?;
    if faces.len() != 2 {
        return Err(FilletError::NonManifoldEdge(faces.len()));
    }

    let face_a_idx = preferred_shared_face_idx
        .filter(|idx| faces.contains(idx))
        .unwrap_or(faces[0]);
    let face_b_idx = *faces
        .iter()
        .find(|&&f| f != face_a_idx)
        .ok_or(FilletError::EdgeNotFound)?;

    let face_a = shell[face_a_idx].clone();
    let face_b = shell[face_b_idx].clone();
    let edge = face_a
        .edge_iter()
        .find(|edge| edge.id() == edge_id)
        .ok_or(FilletError::EdgeNotFound)?;
    let (front_vertex_id, back_vertex_id) = {
        let (front, back) = edge.ends();
        (front.id(), back.id())
    };

    let side0_idx = find_side_face(
        shell,
        face_a_idx,
        face_b_idx,
        front_vertex_id,
        &edge_face_map,
    );
    let side1_idx = find_side_face(
        shell,
        face_a_idx,
        face_b_idx,
        back_vertex_id,
        &edge_face_map,
    );

    let side0 = side0_idx.map(|idx| shell[idx].clone());
    let side1 = side1_idx.map(|idx| shell[idx].clone());

    let fillet_result = ops::fillet_with_side(
        &face_a,
        &face_b,
        edge_id,
        side0.as_ref(),
        side1.as_ref(),
        options,
    );
    let (new_face_a, new_face_b, fillet, new_side0, new_side1) = match fillet_result {
        Ok(result) => result,
        Err(error) => {
            if env::var_os("MT_FILLET_DEBUG").is_some() {
                let curve = edge.oriented_curve();
                let surface_a = face_a.oriented_surface();
                let surface_b = face_b.oriented_surface();
                let drift_a = sampled_curve_surface_max_distance(&curve, &surface_a, 16);
                let drift_b = sampled_curve_surface_max_distance(&curve, &surface_b, 16);
                eprintln!(
                    "debug fillet edge {:?}: drift_a={:.3e}, drift_b={:.3e}, error={error}",
                    edge_id, drift_a, drift_b
                );
            }
            return Err(error);
        }
    };

    if side0_idx.is_some() && new_side0.is_none() {
        return Err(FilletError::GeometryFailed {
            context: "update side0 face",
        });
    }
    if side1_idx.is_some() && new_side1.is_none() {
        return Err(FilletError::GeometryFailed {
            context: "update side1 face",
        });
    }
    shell[face_a_idx] = new_face_a;
    shell[face_b_idx] = new_face_b;
    if let Some(new_side) = new_side0
        && let Some(idx) = side0_idx
    {
        shell[idx] = new_side;
    }
    if let Some(new_side) = new_side1
        && let Some(idx) = side1_idx
    {
        shell[idx] = new_side;
    }
    shell.push(fillet);
    Ok(())
}

/// Whether the face's underlying surface is a planar patch: the sampled
/// normal stays constant and every sample lies in the tangent plane.
fn face_is_planar(face: &Face) -> bool {
    let surface = face.oriented_surface();
    let (u0, u1) = surface.range_tuple().0;
    let (v0, v1) = surface.range_tuple().1;
    let center_u = (u0 + u1) * 0.5;
    let center_v = (v0 + v1) * 0.5;
    let origin = surface.subs(center_u, center_v);
    let du = surface.derivative_u(center_u, center_v);
    let dv = surface.derivative_v(center_u, center_v);
    let normal = [
        du.y * dv.z - du.z * dv.y,
        du.z * dv.x - du.x * dv.z,
        du.x * dv.y - du.y * dv.x,
    ];
    let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
    if !(length.is_finite() && length > 1.0e-9) {
        return false;
    }
    let normal = [normal[0] / length, normal[1] / length, normal[2] / length];
    let origin_norm = (origin.x * origin.x + origin.y * origin.y + origin.z * origin.z).sqrt();
    let scale = (u1 - u0)
        .abs()
        .max((v1 - v0).abs())
        .max(origin_norm)
        .max(1.0);
    for iu in 0..=4 {
        for iv in 0..=4 {
            let u = u0 + (u1 - u0) * iu as f64 / 4.0;
            let v = v0 + (v1 - v0) * iv as f64 / 4.0;
            let point = surface.subs(u, v);
            let offset = point - origin;
            let height = normal[0] * offset.x + normal[1] * offset.y + normal[2] * offset.z;
            if height.abs() > 1.0e-5 * scale {
                return false;
            }
        }
    }
    true
}

/// Fillets the specified edges of a shell.
///
/// Resolves face adjacency automatically and dispatches to
/// [`fillet`](super::fillet)/[`fillet_with_side`](super::fillet_with_side)
/// for single edges or [`fillet_along_wire`](super::fillet_along_wire) for multi-edge chains.
pub fn fillet_edges(
    shell: &mut Shell,
    edge_ids: &[EdgeId],
    params: Option<&FilletOptions>,
) -> Result<()> {
    let default_options = FilletOptions::default();
    let options = params.unwrap_or(&default_options);
    if edge_ids.is_empty() {
        return Err(FilletError::NoFilletApplied);
    }

    // Validate all requested edges exist and are manifold up-front.
    {
        let edge_face_map = build_edge_face_map(shell);
        for &eid in edge_ids {
            let faces = edge_face_map.get(&eid).ok_or(FilletError::EdgeNotFound)?;
            if faces.len() != 2 {
                return Err(FilletError::NonManifoldEdge(faces.len()));
            }
        }
    }

    // Dispatch exact analytic curved-face fillets (coaxial circular rims,
    // cylinder-rim-to-dome, hole-waist, thin-slab full-round consumption, and
    // closed Steinmetz tee cylinder-cylinder intersections) before the planar
    // carrier check.
    if matches!(options.profile, super::params::FilletProfile::Round)
        && let RadiusSpec::Constant(radius) = options.radius
    {
        if super::curved_fillet::try_fillet_coaxial_circular_rim(shell, edge_ids, radius)? {
            return Ok(());
        }
        if super::curved_fillet::try_fillet_slab_full_round(shell, edge_ids, radius)? {
            return Ok(());
        }
        if super::curved_fillet::try_fillet_steinmetz_tee(shell, edge_ids, radius)? {
            return Ok(());
        }
    }

    // Refuse open non-planar curved intersections up front (`curved_nonplanar_intersection_fails_closed`).
    // Closed shells with non-planar ruled/curved faces (such as twisted loft lateral edges in
    // `Chain B`) proceed through the NURBS rolling-ball engine and stay fail-closed via post-fillet
    // watertightness and geometric-consistency guards.
    // INVARIANT (WHY): Open two-face curved intersections have no closed boundary to validate
    // against and must keep failing closed with `VertexBlendUnsupported`, while closed shells with
    // ruled/curved faces should use the general rolling-ball NURBS solver. Guarded by
    // `curved_nonplanar_intersection_fails_closed` and
    // `stage2g_2b_fillet_chamfer_roots::twisted_loft_nonplanar_edge_fillet_matrix`.
    let shell_is_closed = shell.shell_condition() == ShellCondition::Closed;
    {
        let edge_face_map = build_edge_face_map(shell);
        for &eid in edge_ids {
            let faces = edge_face_map.get(&eid).ok_or(FilletError::EdgeNotFound)?;
            if !faces.iter().any(|&index| face_is_planar(&shell[index])) {
                let is_straight = shell
                    .edge_iter()
                    .find(|e| e.id() == eid)
                    .is_some_and(|e| edge_is_straight(&e));
                if !shell_is_closed || (!is_straight && !options.allow_curve_approximation) {
                    return Err(FilletError::VertexBlendUnsupported);
                }
            }
        }
    }

    // Validate per-edge radius count before dispatching a vertex blend.
    if let RadiusSpec::PerEdge(ref radii) = options.radius
        && radii.len() != edge_ids.len()
    {
        return Err(FilletError::PerEdgeRadiusMismatch {
            given: radii.len(),
            expected: edge_ids.len(),
        });
    }

    {
        let selected: HashSet<EdgeId> = edge_ids.iter().copied().collect();
        let mut visited = HashSet::<EdgeId>::default();
        let mut selected_per_vertex: HashMap<VertexId, usize> = HashMap::new();
        shell
            .edge_iter()
            .filter(|edge| selected.contains(&edge.id()) && visited.insert(edge.id()))
            .for_each(|edge| {
                let (front, back) = edge.ends();
                *selected_per_vertex.entry(front.id()).or_default() += 1;
                *selected_per_vertex.entry(back.id()).or_default() += 1;
            });
        if selected_per_vertex.values().any(|&count| count >= 3) {
            let entries: Vec<(EdgeId, f64)> = edge_ids
                .iter()
                .enumerate()
                .map(|(index, &edge_id)| {
                    let radius = match &options.radius {
                        RadiusSpec::Constant(radius) => *radius,
                        RadiusSpec::Variable(_) => return Err(FilletError::VertexBlendUnsupported),
                        RadiusSpec::PerEdge(radii) => radii[index],
                    };
                    Ok((edge_id, radius))
                })
                .collect::<Result<Vec<_>>>()?;
            match super::vertex_blend::try_fillet_vertex_blend(shell, &entries, options) {
                Ok(true) => {
                    validate_closed_fillet_result(shell, shell_is_closed)?;
                    return Ok(());
                }
                Ok(false) | Err(FilletError::VertexBlendUnsupported) => {
                    // INVARIANT (WHY): Valence >= 4 and mixed convex-concave vertex blends are
                    // routed ONLY when `options.allow_vertex_blends == true` so default
                    // `fillet_edges` calls stay fail-closed (`degree_four_vertex_stays_fail_closed`
                    // and `fillet_lshape_mixed_convex_concave`). Guarded by
                    // `stage2g_2b_fillet_chamfer_roots::unified_vertex_blend_dispatch_matrix`.
                    let uniform_radius = match &options.radius {
                        RadiusSpec::Constant(radius) => Some(*radius),
                        RadiusSpec::PerEdge(radii) if !radii.is_empty() => {
                            let first = radii[0];
                            radii
                                .iter()
                                .all(|&r| {
                                    (r - first).abs() <= truck_craft_geometry::prelude::TOLERANCE
                                })
                                .then_some(first)
                        }
                        _ => None,
                    };
                    if options.allow_vertex_blends {
                        let checkpoint = shell.clone();
                        if let Some(radius) = uniform_radius {
                            // Collect deterministic per-vertex incident edge clusters sorted by vertex coordinates.
                            let mut seen_vids: Vec<VertexId> = Vec::new();
                            for &eid in edge_ids {
                                if let Some(edge) = shell.edge_iter().find(|e| e.id() == eid) {
                                    let (f, b) = edge.ends();
                                    for vid in [f.id(), b.id()] {
                                        if selected_per_vertex.get(&vid).copied().unwrap_or(0) >= 3
                                            && !seen_vids.contains(&vid)
                                        {
                                            seen_vids.push(vid);
                                        }
                                    }
                                }
                            }
                            let mut vertex_clusters: Vec<([u64; 3], VertexId, Vec<EdgeId>)> =
                                Vec::new();
                            for vid in seen_vids {
                                let mut cluster_edges: Vec<EdgeId> = Vec::new();
                                let mut v_pt = Point3::new(0.0, 0.0, 0.0);
                                for &eid in edge_ids {
                                    if let Some(edge) = shell.edge_iter().find(|e| e.id() == eid) {
                                        let (f, b) = edge.ends();
                                        if f.id() == vid {
                                            v_pt = f.point();
                                            if !cluster_edges.contains(&eid) {
                                                cluster_edges.push(eid);
                                            }
                                        } else if b.id() == vid {
                                            v_pt = b.point();
                                            if !cluster_edges.contains(&eid) {
                                                cluster_edges.push(eid);
                                            }
                                        }
                                    }
                                }
                                vertex_clusters.push((
                                    [v_pt.x.to_bits(), v_pt.y.to_bits(), v_pt.z.to_bits()],
                                    vid,
                                    cluster_edges,
                                ));
                            }
                            vertex_clusters.sort_by_key(|(key, _, _)| *key);

                            let mut handled_edges: HashSet<EdgeId> = HashSet::default();
                            let mut all_clusters_ok = !vertex_clusters.is_empty();
                            for (_, _, cluster) in &vertex_clusters {
                                let res = if cluster.len() >= 4 {
                                    super::vertex_blend::valence_n::fillet_valence_n_vertex_internal(
                                        shell, cluster, radius,
                                    )
                                } else {
                                    super::vertex_blend::mixed::fillet_mixed_convex_concave_corner_internal(
                                        shell, cluster, radius,
                                    )
                                };
                                match res {
                                    Ok(()) => {
                                        handled_edges.extend(cluster.iter().copied());
                                    }
                                    Err(FilletError::VertexBlendUnsupported) => {
                                        all_clusters_ok = false;
                                        break;
                                    }
                                    Err(err) => {
                                        *shell = checkpoint;
                                        return Err(err);
                                    }
                                }
                            }
                            if all_clusters_ok
                                && handled_edges.len() == selected.len()
                                && validate_closed_fillet_result(shell, shell_is_closed).is_ok()
                            {
                                return Ok(());
                            }
                            *shell = checkpoint.clone();
                        }

                        // INVARIANT (WHY): When 3+ selected edges meet at a vertex
                        // adjacent to a curved face (sphere/cylinder/ruled loft,
                        // `acid-9` st.4) and `allow_vertex_blends == true`, planar
                        // vertex-blend builders return `VertexBlendUnsupported`.
                        // Staged curved-junction decomposition fillets branch edges
                        // into the curved face first (forming smooth G1 arcs on the
                        // curved carrier) and then fillets the closed curved loop,
                        // validating full closedness and geometric consistency.
                        // Guarded by
                        // `stage3a_fillet_acid::sphere_junction_vertex_blend_consistent`.
                        if try_staged_curved_vertex_blend(
                            shell,
                            &entries,
                            options,
                            shell_is_closed,
                        )? {
                            return Ok(());
                        }
                        *shell = checkpoint;
                    }
                    return Err(FilletError::VertexBlendUnsupported);
                }
                Err(err) => return Err(err),
            }
        }
    }

    // Reject edges too short for the requested fillet radius.
    // On open shells (without `allow_edge_consumption`), preserve the strict
    // `length < factor * r` contract (`fillet_rejects_degenerate_edge`,
    // `per_edge_radius_degenerate`). On closed shells, the rolling-ball setback
    // trims adjacent edges rather than the selected edge itself, so allow short
    // edges (`length > TOLERANCE`) to proceed to geometric trimming and
    // edge-consumption checks (`acid-1` st.4) while still failing closed on
    // true geometric overflow.
    {
        let variable_radius_upper_bound = if let RadiusSpec::Variable(f) = &options.radius {
            sampled_variable_radius_upper_bound(f.as_ref(), 32)
        } else {
            0.0
        };
        for (i, &eid) in edge_ids.iter().enumerate() {
            let effective_radius = match &options.radius {
                RadiusSpec::Constant(r) => *r,
                RadiusSpec::Variable(_) => variable_radius_upper_bound,
                RadiusSpec::PerEdge(radii) => radii[i],
            };
            let edge = shell
                .edge_iter()
                .find(|e| e.id() == eid)
                .ok_or(FilletError::EdgeNotFound)?;
            let length = approximate_edge_length(&edge, 16);
            if length <= truck_craft_geometry::prelude::TOLERANCE {
                return Err(FilletError::DegenerateEdge);
            }
            if !shell_is_closed && !options.allow_edge_consumption {
                let factor = if edge_is_straight(&edge) { 2.0 } else { 1.5 };
                if length < factor * effective_radius {
                    return Err(FilletError::DegenerateEdge);
                }
            }
        }
    }

    // Group edges into chains (by face pair topology). Chain stores only edge IDs.
    let chains = {
        let edge_face_map = build_edge_face_map(shell);
        group_edges_into_chains(shell, edge_ids, &edge_face_map)?
    };

    // Build EdgeId->index map for PerEdge radius lookup.
    let edge_id_to_idx: HashMap<EdgeId, usize> = edge_ids
        .iter()
        .enumerate()
        .map(|(i, &eid)| (eid, i))
        .collect();
    let original_edge_curves: HashMap<EdgeId, Curve> = edge_ids
        .iter()
        .copied()
        .map(|eid| {
            shell
                .edge_iter()
                .find(|edge| edge.id() == eid)
                .map(|edge| (eid, edge.oriented_curve()))
                .ok_or(FilletError::EdgeNotFound)
        })
        .collect::<Result<_>>()?;

    let original_shell = shell.clone();
    let input_was_closed = shell.shell_condition() == ShellCondition::Closed;
    // Process each chain with a fresh edge-face map, so that mutations from
    // earlier chains don't cause stale face indices.
    for chain in &chains {
        let shell_checkpoint = shell.clone();
        let edge_face_map = build_edge_face_map(shell);
        let mut used_ids = HashSet::<EdgeId>::default();
        let mut resolved_pairs: Vec<(EdgeId, EdgeId)> = Vec::new();
        for original_eid in chain.edge_ids.iter().copied() {
            let resolved_eid = if is_manifold_edge(&edge_face_map, original_eid)
                && !used_ids.contains(&original_eid)
            {
                Some(original_eid)
            } else {
                original_edge_curves
                    .get(&original_eid)
                    .and_then(|original_curve| {
                        rematch_selected_edge_id(shell, original_curve, &used_ids)
                    })
            };
            if let Some(resolved_eid) = resolved_eid {
                used_ids.insert(resolved_eid);
                resolved_pairs.push((original_eid, resolved_eid));
            } else {
                if env::var_os("MT_FILLET_DEBUG").is_some() {
                    eprintln!(
                        "debug fillet chain {:?}: unresolved edge {:?}.",
                        chain.edge_ids, original_eid
                    );
                }
                *shell = shell_checkpoint;
                return Err(FilletError::NoFilletApplied);
            }
        }
        if resolved_pairs.is_empty() {
            *shell = shell_checkpoint;
            return Err(FilletError::NoFilletApplied);
        }
        let resolved_edge_ids: Vec<EdgeId> = resolved_pairs
            .iter()
            .map(|(_, resolved_eid)| *resolved_eid)
            .collect();
        let resolved_to_original: HashMap<EdgeId, EdgeId> = resolved_pairs
            .iter()
            .map(|(original_eid, resolved_eid)| (*resolved_eid, *original_eid))
            .collect();

        // Resolve face_a (shared face from grouping) and face_b from current map.
        let Some(first_eid) = resolved_edge_ids.first().copied() else {
            *shell = shell_checkpoint;
            return Err(FilletError::NoFilletApplied);
        };
        let Some(faces) = edge_face_map.get(&first_eid) else {
            if env::var_os("MT_FILLET_DEBUG").is_some() {
                eprintln!(
                    "debug fillet chain {:?}: missing seed edge {:?}.",
                    chain.edge_ids, first_eid
                );
            }
            *shell = shell_checkpoint;
            return Err(FilletError::NoFilletApplied);
        };
        if faces.len() != 2 {
            *shell = shell_checkpoint;
            return Err(FilletError::NonManifoldEdge(faces.len()));
        }
        // face_a is the shared face from boundary-run grouping; face_b is the other.
        let face_a_idx = if faces.contains(&chain.shared_face_idx) {
            chain.shared_face_idx
        } else {
            faces[0]
        };

        if chain.edge_ids.len() == 1 {
            let chain_opts;
            let opts = if let RadiusSpec::PerEdge(radii) = &options.radius {
                let original_eid = chain.edge_ids[0];
                chain_opts = FilletOptions {
                    radius: RadiusSpec::Constant(radii[edge_id_to_idx[&original_eid]]),
                    divisions: options.divisions,
                    profile: options.profile.clone(),
                    allow_vertex_blends: options.allow_vertex_blends,
                    allow_curve_approximation: options.allow_curve_approximation,
                    allow_edge_consumption: options.allow_edge_consumption,
                };
                &chain_opts
            } else {
                options
            };

            match apply_single_edge_fillet(shell, first_eid, Some(face_a_idx), opts) {
                Ok(()) => {}
                Err(error) => {
                    *shell = shell_checkpoint.clone();
                    if opts.allow_edge_consumption
                        && let RadiusSpec::Constant(radius) = opts.radius
                    {
                        match super::edge_consumption::fillet_with_edge_consumption_internal(
                            shell,
                            first_eid,
                            radius,
                            Some(opts),
                        ) {
                            Ok(()) => {}
                            Err(cons_err) => {
                                *shell = shell_checkpoint;
                                return Err(cons_err);
                            }
                        }
                    } else {
                        return Err(error);
                    }
                }
            }
        } else {
            // Multi-edge chain: build a Wire from the shared face's boundary
            // to get edges in the correct orientation for that face.
            let chain_id_set: HashSet<EdgeId> = resolved_edge_ids.iter().copied().collect();
            let Some(wire): Option<Wire> =
                shell[face_a_idx]
                    .boundary_iters()
                    .into_iter()
                    .find_map(|boundary| {
                        let mut edges = boundary
                            .filter(|edge| chain_id_set.contains(&edge.id()))
                            .collect::<Vec<_>>();
                        if edges.len() != resolved_edge_ids.len() {
                            return None;
                        }
                        // The boundary is a cycle: when the chain wraps around
                        // its start, the filtered edges are in cyclic order but
                        // not in chain order. Rotate to the first ordering that
                        // is continuous, instead of refusing the whole chain.
                        let len = edges.len();
                        let continuous_from = |start: usize| {
                            (0..len - 1).all(|k| {
                                squared_distance(
                                    edges[(start + k) % len].back().point(),
                                    edges[(start + k + 1) % len].front().point(),
                                ) <= 1.0e-8
                            })
                        };
                        let start = (0..len).find(|&start| continuous_from(start))?;
                        edges.rotate_left(start);
                        Some(edges.into())
                    })
            else {
                if env::var_os("MT_FILLET_DEBUG").is_some() {
                    eprintln!(
                        "debug fillet chain {:?}: failed to construct wire.",
                        chain.edge_ids
                    );
                }
                *shell = shell_checkpoint;
                return Err(FilletError::NoFilletApplied);
            };

            let chain_opts;
            let opts = if let RadiusSpec::PerEdge(radii) = &options.radius {
                let chain_radii: Vec<f64> = wire
                    .edge_iter()
                    .map(|edge| {
                        resolved_to_original
                            .get(&edge.id())
                            .copied()
                            .ok_or(FilletError::EdgeNotFound)
                            .map(|eid| radii[edge_id_to_idx[&eid]])
                    })
                    .collect::<Result<_>>()?;
                chain_opts = FilletOptions {
                    radius: RadiusSpec::PerEdge(chain_radii),
                    divisions: options.divisions,
                    profile: options.profile.clone(),
                    allow_vertex_blends: options.allow_vertex_blends,
                    allow_curve_approximation: options.allow_curve_approximation,
                    allow_edge_consumption: options.allow_edge_consumption,
                };
                &chain_opts
            } else {
                options
            };

            let wire_fillet_failed = match ops::fillet_along_wire(shell, &wire, opts) {
                Ok(()) => false,
                Err(
                    error @ (FilletError::FilletSurfaceComputationFailed
                    | FilletError::GeometryFailed { .. }
                    | FilletError::SharedFaceNotFound
                    | FilletError::AdjacentFacesNotFound
                    | FilletError::DiscontinuousWire),
                ) => {
                    if env::var_os("MT_FILLET_DEBUG").is_some() {
                        eprintln!(
                            "debug fillet chain {:?}: wire fillet failed ({error}), falling back per edge.",
                            chain.edge_ids
                        );
                    }
                    true
                }
                Err(error) => return Err(error),
            };

            if wire_fillet_failed {
                let original_to_resolved: HashMap<EdgeId, EdgeId> =
                    resolved_pairs.iter().copied().collect();
                let mut fallback_used_ids = HashSet::<EdgeId>::default();
                let mut chain_failed = false;
                for original_eid in chain.edge_ids.iter().copied() {
                    let edge_face_map = build_edge_face_map(shell);
                    let initial_eid = original_to_resolved
                        .get(&original_eid)
                        .copied()
                        .unwrap_or(original_eid);
                    let resolved_eid = if is_manifold_edge(&edge_face_map, initial_eid)
                        && !fallback_used_ids.contains(&initial_eid)
                    {
                        initial_eid
                    } else {
                        let Some(original_curve) = original_edge_curves.get(&original_eid) else {
                            chain_failed = true;
                            break;
                        };
                        let Some(rematched) =
                            rematch_selected_edge_id(shell, original_curve, &fallback_used_ids)
                        else {
                            chain_failed = true;
                            break;
                        };
                        rematched
                    };
                    fallback_used_ids.insert(resolved_eid);

                    let single_edge_opts;
                    let opts = if let RadiusSpec::PerEdge(radii) = &options.radius {
                        single_edge_opts = FilletOptions {
                            radius: RadiusSpec::Constant(radii[edge_id_to_idx[&original_eid]]),
                            divisions: options.divisions,
                            profile: options.profile.clone(),
                            allow_vertex_blends: options.allow_vertex_blends,
                            allow_curve_approximation: options.allow_curve_approximation,
                            allow_edge_consumption: options.allow_edge_consumption,
                        };
                        &single_edge_opts
                    } else {
                        options
                    };
                    match apply_single_edge_fillet(
                        shell,
                        resolved_eid,
                        Some(chain.shared_face_idx),
                        opts,
                    ) {
                        Ok(()) => {}
                        Err(FilletError::GeometryFailed { .. }) => {
                            // INVARIANT (WHY): Multi-edge chains on solids with short
                            // or consumed adjacent edges (`acid-1` st.4) fall back
                            // per edge when `fillet_along_wire` fails. Invoking
                            // `fillet_with_edge_consumption_internal` when
                            // `allow_edge_consumption == true` prevents silently
                            // returning `NoFilletApplied` on consumable edges. Guarded
                            // by `stage3a_fillet_acid::edge_consumption_short_curved_edge_and_full_round`.
                            if opts.allow_edge_consumption
                                && let RadiusSpec::Constant(radius) = opts.radius
                                && super::edge_consumption::fillet_with_edge_consumption_internal(
                                    shell,
                                    resolved_eid,
                                    radius,
                                    Some(opts),
                                )
                                .is_ok()
                            {
                                continue;
                            }
                            chain_failed = true;
                            break;
                        }
                        Err(error) => return Err(error),
                    }
                }
                if chain_failed {
                    *shell = shell_checkpoint;
                    return Err(FilletError::NoFilletApplied);
                }
            }
        }
        if input_was_closed && shell.shell_condition() != ShellCondition::Closed {
            *shell = original_shell;
            return Err(FilletError::VertexBlendUnsupported);
        }
        if let Err(error) = validate_closed_fillet_result(shell, input_was_closed) {
            *shell = original_shell;
            return Err(error);
        }
    }
    Ok(())
}

/// Fillets the specified edges of a shell with arbitrary curve/surface types.
///
/// Converts the shell to internal NURBS types, runs [`fillet_edges`], and
/// converts back. This is the main entry point for external callers whose
/// shells use types like `truck_craft_modeling::Curve` / `truck_craft_modeling::Surface`.
pub fn fillet_edges_generic<C, S>(
    shell: &mut truck_craft_topology::Shell<Point3, C, S>,
    edges: &[truck_craft_topology::Edge<Point3, C>],
    params: Option<&FilletOptions>,
) -> Result<()>
where
    C: FilletableCurve,
    S: FilletableSurface,
{
    let default_options = FilletOptions::default();
    let options = params.unwrap_or(&default_options);
    fillet_edges_with_options(shell, edges, options)
}

/// Fillets the specified edges of a shell with explicit [`FilletOptions`].
///
/// Enables chained fillet conversion (exact line/arc detection and `1e-9`
/// accurate cubic B-spline approximation for `ParameterCurve` /
/// `IntersectionCurve` edges on closed shells or when
/// [`FilletOptions::allow_curve_approximation`] is set) and extended
/// vertex-blend routing when [`FilletOptions::allow_vertex_blends`] is set.
pub fn fillet_edges_with_options<C, S>(
    shell: &mut truck_craft_topology::Shell<Point3, C, S>,
    edges: &[truck_craft_topology::Edge<Point3, C>],
    options: &FilletOptions,
) -> Result<()>
where
    C: FilletableCurve,
    S: FilletableSurface,
{
    let (mut internal_shell, internal_edge_ids, originals) =
        convert_shell_in_with_options(shell, edges, options.allow_curve_approximation)?;
    fillet_edges(&mut internal_shell, &internal_edge_ids, Some(options))?;
    // INVARIANT (WHY): Intersection edges whose leader is a parameter curve
    // must leave the fillet as NURBS curves; external modeling surfaces such
    // as planes reject parameter-curve intersection leaders in
    // `IncludeCurve` even when the edge lies on the carrier, so returning one
    // would leak a shell failing `is_geometric_consistent`. Guarded by
    // `stage2g_3_chaining_acid_audit::chain_b_twisted_loft_drill_fillet_consistent`.
    normalize_exit_intersection_curves(&mut internal_shell)?;
    *shell = convert_shell_out(&internal_shell, &originals)?;
    Ok(())
}

/// Interpolates a smooth intersection edge at uniform source parameters.
// INVARIANT (WHY): Uniform source-parameter cubic interpolation keeps every
// span inside the external surface tolerance while avoiding the chord-length
// reparameterization error that breaks dense `IncludeCurve` validation at
// large model scales. Guarded by
// `stage2g_2b_fillet_chamfer_roots::twisted_loft_nonplanar_edge_fillet_matrix`
// and
// `stage2g_3_chaining_acid_audit::chain_b_twisted_loft_drill_fillet_consistent`.
fn interpolate_exit_intersection_curve(
    curve: &super::convert::FilletIntersectionCurve,
) -> Option<NurbsCurve<Vector4>> {
    const SEGMENTS: usize = 2048;
    if let Some(exact) = approximate_curve_to_nurbs(curve, 1.0e-9)
        && exact.control_points().len() <= 32
    {
        return Some(exact);
    }
    let (t0, t1) = curve.range_tuple();
    if !(t0.is_finite() && t1.is_finite() && (t1 - t0).abs() > 1.0e-15) {
        return None;
    }
    let points: Vec<Point3> = (0..=SEGMENTS)
        .map(|index| {
            let ratio = index as f64 / SEGMENTS as f64;
            let mut point = curve.evaluate(t0 + (t1 - t0) * ratio);
            let mut hint0 = None;
            let mut hint1 = None;
            for _ in 0..4 {
                if let Some((u, v)) = curve.surface0().search_nearest_parameter(point, hint0, 16) {
                    point = curve.surface0().evaluate(u, v);
                    hint0 = Some((u, v));
                }
                if let Some((u, v)) = curve.surface1().search_nearest_parameter(point, hint1, 16) {
                    point = curve.surface1().evaluate(u, v);
                    hint1 = Some((u, v));
                }
            }
            point
        })
        .collect();
    if points
        .iter()
        .any(|point| !(point.x.is_finite() && point.y.is_finite() && point.z.is_finite()))
    {
        return None;
    }
    let params: Vec<f64> = (0..=SEGMENTS)
        .map(|index| index as f64 / SEGMENTS as f64)
        .collect();
    let degree = 3usize;
    let interior = points.len() - 1 - degree;
    let mut knots = vec![0.0_f64; degree + 1];
    knots.extend((1..=interior).map(|index| {
        let sum: f64 = params[index..index + degree].iter().sum();
        sum / degree as f64
    }));
    knots.extend(vec![1.0_f64; degree + 1]);
    let knot_vector = KnotVector::try_from(knots).ok()?;
    let parameter_points: Vec<(f64, Point3)> =
        params.into_iter().zip(points.iter().copied()).collect();
    BsplineCurve::try_interpolate(knot_vector, parameter_points)
        .ok()
        .map(NurbsCurve::from)
}

/// Returns the geometric plane of a coplanar bilinear NURBS surface patch.
// INVARIANT (WHY): Only exact 2x2 bilinear planar patches created from source
// planes are treated as planar faces for exit-curve normalization; curved
// fillet or side patches must keep their intersection curves untouched.
// Guarded by
// `stage2g_2b_fillet_chamfer_roots::twisted_loft_nonplanar_edge_fillet_matrix`
// and
// `stage2g_3_chaining_acid_audit::chain_b_twisted_loft_drill_fillet_consistent`.
fn planar_nurbs_surface(surface: &NurbsSurface<Vector4>) -> Option<(Point3, Vector3)> {
    if surface.control_points().len() != 2
        || surface.control_points().iter().any(|row| row.len() != 2)
    {
        return None;
    }
    let points: Vec<Point3> = surface
        .control_points()
        .iter()
        .flatten()
        .filter(|value| value.w.abs() > 1.0e-12)
        .map(|value| Point3::new(value.x / value.w, value.y / value.w, value.z / value.w))
        .collect();
    let origin = *points.first()?;
    let farthest = points
        .iter()
        .max_by(|lhs, rhs| {
            (*lhs - origin)
                .magnitude2()
                .total_cmp(&(*rhs - origin).magnitude2())
        })
        .copied()?;
    let mut normal = Vector3::new(0.0, 0.0, 0.0);
    let mut best_area = 0.0_f64;
    for point in points.iter().skip(1) {
        let candidate = (farthest - origin).cross(*point - origin);
        let area = candidate.magnitude2();
        if area > best_area {
            best_area = area;
            normal = candidate;
        }
    }
    let normal_len = normal.magnitude();
    if !normal_len.is_finite() || normal_len <= 1.0e-12 {
        return None;
    }
    let bounds: BoundingBox<Point3> = points.iter().copied().collect();
    let extent = bounds.diameter().max(1.0);
    let tolerance = 1.0e-11 * normal_len * extent;
    points
        .iter()
        .all(|point| (*point - origin).dot(normal).abs() <= tolerance)
        .then_some((origin, normal))
}

/// Keeps a planar intersection approximation's control points on its plane so
/// exact planar `IncludeCurve` checks remain satisfied at every model scale.
// INVARIANT (WHY): Interpolated NURBS control points carry rounding drift off
// a support plane; projecting them onto the exact support plane preserves the
// curve within `1e-10` while keeping planar control-point inclusion exact.
// Guarded by
// `stage2g_2b_fillet_chamfer_roots::twisted_loft_nonplanar_edge_fillet_matrix`
// and
// `stage2g_3_chaining_acid_audit::chain_b_twisted_loft_drill_fillet_consistent`.
fn project_planar_curve_control_points(
    curve: &mut NurbsCurve<Vector4>,
    origin: Point3,
    normal: Vector3,
) {
    let axis = if normal.x.abs() >= normal.y.abs() && normal.x.abs() >= normal.z.abs() {
        0usize
    } else if normal.y.abs() >= normal.z.abs() {
        1usize
    } else {
        2usize
    };
    let component = match axis {
        0 => normal.x,
        1 => normal.y,
        _ => normal.z,
    };
    if component.abs() <= 1.0e-12 {
        return;
    }
    for value in curve.control_points_mut() {
        if value.w.abs() <= 1.0e-12 {
            continue;
        }
        let mut point = Point3::new(value.x / value.w, value.y / value.w, value.z / value.w);
        for _ in 0..2 {
            let residual = (point - origin).dot(normal);
            match axis {
                0 => point.x -= residual / component,
                1 => point.y -= residual / component,
                _ => point.z -= residual / component,
            }
        }
        value.x = point.x * value.w;
        value.y = point.y * value.w;
        value.z = point.z * value.w;
    }
}

/// Attempts staged curved-surface vertex blending when `allow_vertex_blends`
/// is enabled and 3+ selected edges meet on a curved face (sphere/cylinder/loft).
///
/// Partitions selected edges into a loop lying on a curved face and branch edges
/// meeting that loop at degree-3+ vertices. Fillets the branch edges first (so
/// their rolling-ball cylinders intersect the curved face in smooth G1 arcs),
/// then fillets the resulting closed loop on the curved face (including the new
/// G1 transition arcs). Fails closed and restores `shell` if the result is not
/// closed or geometrically consistent.
fn try_staged_curved_vertex_blend(
    shell: &mut Shell,
    entries: &[(EdgeId, f64)],
    options: &FilletOptions,
    input_was_closed: bool,
) -> Result<bool> {
    let selected: HashSet<EdgeId> = entries.iter().map(|&(eid, _)| eid).collect();

    // Find a curved face whose boundary contains a maximal run of >= 2 selected edges.
    let mut candidate_curved_faces: Vec<(usize, usize)> = Vec::new();
    for (face_idx, face) in shell.iter().enumerate() {
        if face_is_planar(face) {
            continue;
        }
        let count = face
            .edge_iter()
            .filter(|e| selected.contains(&e.id()))
            .count();
        if count >= 2 {
            candidate_curved_faces.push((face_idx, count));
        }
    }
    candidate_curved_faces.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));

    let Some(&(curved_face_idx, _)) = candidate_curved_faces.first() else {
        return Ok(false);
    };

    let curved_loop_set: HashSet<EdgeId> = shell[curved_face_idx]
        .edge_iter()
        .filter(|e| selected.contains(&e.id()))
        .map(|e| e.id())
        .collect();
    let branch_entries: Vec<(EdgeId, f64)> = entries
        .iter()
        .copied()
        .filter(|(eid, _)| !curved_loop_set.contains(eid))
        .collect();
    let loop_radii: Vec<f64> = entries
        .iter()
        .copied()
        .filter(|(eid, _)| curved_loop_set.contains(eid))
        .map(|(_, r)| r)
        .collect();
    if branch_entries.is_empty() || loop_radii.is_empty() {
        return Ok(false);
    }
    let loop_radius = loop_radii[0];
    if !loop_radii
        .iter()
        .all(|&r| (r - loop_radius).abs() <= truck_craft_geometry::prelude::TOLERANCE)
    {
        return Ok(false);
    }
    let branch_ids: Vec<EdgeId> = branch_entries.iter().map(|&(eid, _)| eid).collect();
    let branch_radii: Vec<f64> = branch_entries.iter().map(|&(_, r)| r).collect();

    // Check that branch edges do not themselves form degree-3+ vertices.
    let mut branch_vertex_counts: HashMap<VertexId, usize> = HashMap::new();
    for &eid in &branch_ids {
        if let Some(edge) = shell.edge_iter().find(|e| e.id() == eid) {
            let (f, b) = edge.ends();
            *branch_vertex_counts.entry(f.id()).or_default() += 1;
            *branch_vertex_counts.entry(b.id()).or_default() += 1;
        }
    }
    if branch_vertex_counts.values().any(|&c| c >= 3) {
        return Ok(false);
    }

    // Identify the boundary wire index on `curved_face_idx` that hosts the curved loop.
    let host_wire_idx = shell[curved_face_idx]
        .boundaries()
        .iter()
        .position(|w| w.edge_iter().any(|e| curved_loop_set.contains(&e.id())));
    let Some(host_wire_idx) = host_wire_idx else {
        return Ok(false);
    };

    let checkpoint = shell.clone();
    let branch_opts = FilletOptions {
        radius: RadiusSpec::PerEdge(branch_radii),
        divisions: options.divisions,
        profile: options.profile.clone(),
        allow_vertex_blends: false,
        allow_curve_approximation: true,
        allow_edge_consumption: options.allow_edge_consumption,
    };
    let loop_opts = FilletOptions {
        radius: RadiusSpec::Constant(loop_radius),
        divisions: options.divisions,
        profile: options.profile.clone(),
        allow_vertex_blends: false,
        allow_curve_approximation: true,
        allow_edge_consumption: options.allow_edge_consumption,
    };

    // Stage 1: fillet the branch edges meeting the curved face, then normalize
    // exit intersection curves so Stage 2 evaluates clean NURBS tangents on the
    // newly created G1 corner arcs.
    if fillet_edges(shell, &branch_ids, Some(&branch_opts)).is_err()
        || normalize_exit_intersection_curves(shell).is_err()
    {
        *shell = checkpoint;
        return Ok(false);
    }

    // Stage 2: collect the updated loop edges on `curved_face_idx` (original
    // curved-loop edges plus any newly inserted G1 transition arcs from Stage 1).
    let Some(updated_wire) = shell[curved_face_idx]
        .boundaries()
        .get(host_wire_idx)
        .cloned()
    else {
        *shell = checkpoint;
        return Ok(false);
    };
    let loop_edge_ids: Vec<EdgeId> = updated_wire.edge_iter().map(|e| e.id()).collect();
    if loop_edge_ids.is_empty() {
        *shell = checkpoint;
        return Ok(false);
    }

    if fillet_edges(shell, &loop_edge_ids, Some(&loop_opts)).is_err()
        || validate_closed_fillet_result(shell, input_was_closed).is_err()
    {
        *shell = checkpoint;
        return Ok(false);
    }
    Ok(true)
}

/// Converts internal intersection and parameter-curve edges to `1e-9`-accurate
/// NURBS curves on the public fillet/chamfer exit path so both planar and curved
/// external surfaces satisfy `IncludeCurve` conformance.
// INVARIANT (WHY): Parameter-curve and intersection-curve edges emitted by
// `create_new_side` or `create_pcurve_edge` can be rejected by external
// `Surface::include` on planar and analytic curved (sphere/cylinder) carriers.
// Converting them to NURBS with planar projection (for planar carriers) or
// dual-surface projection (for curved carriers) preserves geometric accuracy
// while ensuring `shell.is_geometric_consistent() == true` across all surface
// families. Guarded by
// `stage2g_3_chaining_acid_audit::chain_b_twisted_loft_drill_fillet_consistent`
// and `stage3a_fillet_acid::sphere_junction_vertex_blend_consistent`.
pub(super) fn normalize_exit_intersection_curves(shell: &mut Shell) -> Result<()> {
    let mut seen: HashSet<EdgeId> = HashSet::default();
    let edges: Vec<Edge> = shell
        .edge_iter()
        .filter(|edge| seen.insert(edge.id()))
        .collect();
    for edge in edges {
        let curve = edge.curve();
        match curve {
            Curve::IntersectionCurve(intersection) => {
                let mut nurbs = interpolate_exit_intersection_curve(&intersection).ok_or(
                    FilletError::GeometryFailed {
                        context: "could not convert fillet intersection edge to NURBS curve",
                    },
                )?;
                if let Some((origin, normal)) = planar_nurbs_surface(intersection.surface0())
                    .or_else(|| planar_nurbs_surface(intersection.surface1()))
                {
                    project_planar_curve_control_points(&mut nurbs, origin, normal);
                }
                let (front_pt, back_pt) =
                    (edge.absolute_front().point(), edge.absolute_back().point());
                snap_nurbs_curve_endpoints(&mut nurbs, Some(front_pt), Some(back_pt));
                edge.set_curve(Curve::NurbsCurve(nurbs));
            }
            Curve::ParameterCurve(pcurve) => {
                if let Some(mut nurbs) = approximate_curve_to_nurbs(&pcurve, 1.0e-9) {
                    if let Some((origin, normal)) = planar_nurbs_surface(pcurve.surface()) {
                        project_planar_curve_control_points(&mut nurbs, origin, normal);
                    }
                    let (front_pt, back_pt) =
                        (edge.absolute_front().point(), edge.absolute_back().point());
                    snap_nurbs_curve_endpoints(&mut nurbs, Some(front_pt), Some(back_pt));
                    edge.set_curve(Curve::NurbsCurve(nurbs));
                }
            }
            Curve::NurbsCurve(_) => {}
        }
    }
    Ok(())
}
