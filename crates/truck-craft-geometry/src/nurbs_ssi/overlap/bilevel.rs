//! Generic Level-1 -> Level-2 bilevel 4D overlap extraction over [`SurfaceJet2`].

use super::{CellKey, NormalCone, OverlapCellInfo, OverlapCellState};
use crate::nurbs_ssi::bezier::Aabb3;
use crate::nurbs_ssi::{SsiBudget, SsiError, SsiResult, SsiScratch, SurfaceDomain};
use crate::prelude::*;
use crate::ssi_topology::{IntoSsiError, Jet2, OverlapLoop, SsiTopology, SurfaceJet2};
use std::collections::{BTreeMap, BTreeSet};

const CONFIRM_FRACTIONS: [f64; 3] = [0.15, 0.5, 0.85];
const SAMPLE_FRACTIONS: [f64; 3] = [0.0, 0.5, 1.0];
const DEFAULT_TAN_EPS: f64 = 1.0e-3;
const TARGET_GRID_LEVEL: u8 = 4;

struct PatchSummary {
    aabb: Aabb3,
    cone: NormalCone,
}

fn eval_jet<S>(surface: &S, u: f64, v: f64) -> SsiResult<Jet2>
where
    S: SurfaceJet2,
    S::Error: IntoSsiError,
{
    surface
        .eval_jet2(u, v)
        .map_err(IntoSsiError::into_ssi_error)
}

fn aabb_from_points(points: &[Point3]) -> Aabb3 {
    let mut min = Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut max = Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for p in points {
        min.x = min.x.min(p.x);
        min.y = min.y.min(p.y);
        min.z = min.z.min(p.z);
        max.x = max.x.max(p.x);
        max.y = max.y.max(p.y);
        max.z = max.z.max(p.z);
    }
    Aabb3 { min, max }
}

fn inflate_aabb(aabb: Aabb3, margin: f64) -> Aabb3 {
    Aabb3 {
        min: Point3::new(
            aabb.min.x - margin,
            aabb.min.y - margin,
            aabb.min.z - margin,
        ),
        max: Point3::new(
            aabb.max.x + margin,
            aabb.max.y + margin,
            aabb.max.z + margin,
        ),
    }
}

fn sample_patch_summary<S>(surface: &S, domain: SurfaceDomain) -> SsiResult<PatchSummary>
where
    S: SurfaceJet2,
    S::Error: IntoSsiError,
{
    let mut jets: [Jet2; 9] = [Jet2 {
        point: Point3::origin(),
        du: Vector3::zero(),
        dv: Vector3::zero(),
        duu: Vector3::zero(),
        duv: Vector3::zero(),
        dvv: Vector3::zero(),
    }; 9];
    let mut points: [Point3; 9] = [Point3::origin(); 9];
    let mut max_duu = 0.0_f64;
    let mut max_duv = 0.0_f64;
    let mut max_dvv = 0.0_f64;
    let mut avg_normal = Vector3::zero();
    let mut degenerate = false;
    let mut k = 0_usize;
    for &fu in &SAMPLE_FRACTIONS {
        let u = domain.u.0 + (domain.u.1 - domain.u.0) * fu;
        for &fv in &SAMPLE_FRACTIONS {
            let v = domain.v.0 + (domain.v.1 - domain.v.0) * fv;
            let jet = eval_jet(surface, u, v)?;
            if !jet.is_finite() {
                return Err(SsiError::InvalidDomain);
            }
            points[k] = jet.point;
            max_duu = max_duu.max(jet.duu.magnitude());
            max_duv = max_duv.max(jet.duv.magnitude());
            max_dvv = max_dvv.max(jet.dvv.magnitude());
            let n = jet.du.cross(jet.dv);
            let n_len = n.magnitude();
            if !n_len.is_finite() || n_len <= 1.0e-18 {
                degenerate = true;
            } else {
                avg_normal += n / n_len;
            }
            jets[k] = jet;
            k += 1;
        }
    }
    let hu = 0.5 * (domain.u.1 - domain.u.0);
    let hv = 0.5 * (domain.v.1 - domain.v.0);
    let remainder = 0.5 * (max_duu * hu * hu + 2.0 * max_duv * hu * hv + max_dvv * hv * hv);
    let aabb = inflate_aabb(aabb_from_points(&points), remainder * 1.25);

    let cone = if degenerate || avg_normal.magnitude() <= 1.0e-12 {
        NormalCone::full()
    } else {
        let axis = avg_normal.normalize();
        let mut sin_half = 0.0_f64;
        for jet in &jets {
            let n = jet.du.cross(jet.dv).normalize();
            let s = axis.cross(n).magnitude();
            sin_half = sin_half.max(s);
        }
        // Conservative angular inflation for variation between the 3x3 sample nodes.
        let slack = (sin_half * 0.5 + 1.0e-3).min(1.0);
        NormalCone {
            axis,
            sin_half_angle: (sin_half + slack).min(1.0),
            degenerate: false,
        }
    };
    Ok(PatchSummary { aabb, cone })
}

fn project_point_onto_surface<S>(
    surface: &S,
    domain: SurfaceDomain,
    target: Point3,
    start_uv: [f64; 2],
) -> SsiResult<Option<([f64; 2], Jet2, f64)>>
where
    S: SurfaceJet2,
    S::Error: IntoSsiError,
{
    let mut u = start_uv[0].clamp(domain.u.0, domain.u.1);
    let mut v = start_uv[1].clamp(domain.v.0, domain.v.1);
    let mut jet = eval_jet(surface, u, v)?;
    let mut best_dist = jet.point.distance(target);
    let mut best = ([u, v], jet, best_dist);

    for _ in 0..24 {
        let delta = jet.point - target;
        let cost = 0.5 * delta.magnitude2();
        if best_dist <= 1.0e-13 {
            break;
        }
        let g0 = jet.du.dot(delta);
        let g1 = jet.dv.dot(delta);
        let h00 = jet.du.dot(jet.du) + jet.duu.dot(delta);
        let h01 = jet.du.dot(jet.dv) + jet.duv.dot(delta);
        let h11 = jet.dv.dot(jet.dv) + jet.dvv.dot(delta);
        let mut accepted = false;
        for damping in [1.0e-12, 1.0e-8, 1.0e-4, 1.0e-2] {
            let a00 = h00 + damping * h00.abs().max(1.0);
            let a11 = h11 + damping * h11.abs().max(1.0);
            let det = a00 * a11 - h01 * h01;
            if det.abs() <= 1.0e-30 || !det.is_finite() {
                continue;
            }
            let du = (-g0 * a11 + g1 * h01) / det;
            let dv = (-a00 * g1 + h01 * g0) / det;
            if !du.is_finite() || !dv.is_finite() {
                continue;
            }
            let nu = (u + du).clamp(domain.u.0, domain.u.1);
            let nv = (v + dv).clamp(domain.v.0, domain.v.1);
            let next_jet = eval_jet(surface, nu, nv)?;
            let next_delta = next_jet.point - target;
            let next_cost = 0.5 * next_delta.magnitude2();
            if next_cost < cost {
                u = nu;
                v = nv;
                jet = next_jet;
                let dist = next_delta.magnitude();
                if dist < best_dist {
                    best_dist = dist;
                    best = ([u, v], jet, dist);
                }
                accepted = true;
                break;
            }
        }
        if !accepted {
            break;
        }
    }
    Ok(Some(best))
}

fn confirm_overlap_cell<S1, S2>(
    s1: &S1,
    sub_a: SurfaceDomain,
    s2: &S2,
    domain_b: SurfaceDomain,
    sub_b: SurfaceDomain,
    eps_d: f64,
    eps_tan: f64,
) -> SsiResult<Option<OverlapCellInfo>>
where
    S1: SurfaceJet2,
    S2: SurfaceJet2,
    S1::Error: IntoSsiError,
    S2::Error: IntoSsiError,
{
    let mut hint = [0.5 * (sub_b.u.0 + sub_b.u.1), 0.5 * (sub_b.v.0 + sub_b.v.1)];
    let mut sense: Option<bool> = None;
    let mut representative = [
        0.5 * (sub_a.u.0 + sub_a.u.1),
        0.5 * (sub_a.v.0 + sub_a.v.1),
        hint[0],
        hint[1],
    ];
    for &fu in &CONFIRM_FRACTIONS {
        let u1 = sub_a.u.0 + (sub_a.u.1 - sub_a.u.0) * fu;
        for &fv in &CONFIRM_FRACTIONS {
            let v1 = sub_a.v.0 + (sub_a.v.1 - sub_a.v.0) * fv;
            let jet1 = eval_jet(s1, u1, v1)?;
            if !jet1.is_finite() {
                return Err(SsiError::InvalidDomain);
            }
            let Some((uv2, jet2, dist)) =
                project_point_onto_surface(s2, domain_b, jet1.point, hint)?
            else {
                return Ok(None);
            };
            if dist > eps_d {
                return Ok(None);
            }
            let n1 = jet1.du.cross(jet1.dv);
            let n2 = jet2.du.cross(jet2.dv);
            let scale = n1.magnitude() * n2.magnitude();
            if scale <= 1.0e-30 {
                return Ok(None);
            }
            if n1.cross(n2).magnitude() > eps_tan * scale {
                return Ok(None);
            }
            let local_same = n1.dot(n2) > 0.0;
            match sense {
                Some(expected) if expected != local_same => return Ok(None),
                None => sense = Some(local_same),
                _ => {}
            }
            hint = uv2;
            if fu == 0.5 && fv == 0.5 {
                representative = [u1, v1, uv2[0], uv2[1]];
            }
        }
    }
    Ok(sense.map(|same_sense| OverlapCellInfo {
        state: OverlapCellState::Overlap,
        same_sense,
        representative,
    }))
}

fn on_domain_boundary(uv: [f64; 2], domain: SurfaceDomain, eps: f64) -> bool {
    (uv[0] - domain.u.0).abs() <= eps
        || (uv[0] - domain.u.1).abs() <= eps
        || (uv[1] - domain.v.0).abs() <= eps
        || (uv[1] - domain.v.1).abs() <= eps
}

fn grid_uv(index: u32, n: u32, (lo, hi): (f64, f64)) -> f64 {
    if index == 0 {
        lo
    } else if index >= n {
        hi
    } else {
        lo + (hi - lo) * (f64::from(index) / f64::from(n))
    }
}

struct BoundaryParams {
    level: u8,
    eps_d: f64,
    budget: SsiBudget,
}

fn extract_boundary_loops<S1, S2>(
    s1: &S1,
    domain_a: SurfaceDomain,
    s2: &S2,
    domain_b: SurfaceDomain,
    overlap_grid: &BTreeMap<(u32, u32), OverlapCellInfo>,
    params: BoundaryParams,
    boundary_scratch: &mut Vec<[f64; 4]>,
) -> SsiResult<Vec<OverlapLoop>>
where
    S1: SurfaceJet2,
    S2: SurfaceJet2,
    S1::Error: IntoSsiError,
    S2::Error: IntoSsiError,
{
    let BoundaryParams {
        level,
        eps_d,
        budget,
    } = params;
    let n = 1_u32 << level;
    let mut visited: BTreeSet<(u32, u32)> = BTreeSet::new();
    let mut loops = Vec::new();
    let mut steps = 0_usize;

    for &(start_u, start_v) in overlap_grid.keys() {
        if visited.contains(&(start_u, start_v)) {
            continue;
        }
        // BFS connected component in deterministic BTreeSet order.
        let mut comp: BTreeSet<(u32, u32)> = BTreeSet::new();
        let mut queue = vec![(start_u, start_v)];
        visited.insert((start_u, start_v));
        comp.insert((start_u, start_v));
        while let Some((cu, cv)) = queue.pop() {
            let neighbors = [
                cu.checked_sub(1).map(|u| (u, cv)),
                (cu + 1 < n).then_some((cu + 1, cv)),
                cv.checked_sub(1).map(|v| (cu, v)),
                (cv + 1 < n).then_some((cu, cv + 1)),
            ];
            for nb in neighbors.into_iter().flatten() {
                if overlap_grid.contains_key(&nb) && visited.insert(nb) {
                    comp.insert(nb);
                    queue.push(nb);
                }
            }
        }

        // Collect directed boundary edges around `comp` (CCW around interior).
        let mut outgoing: BTreeMap<(u32, u32), Vec<(u32, u32)>> = BTreeMap::new();
        let mut add_edge = |from: (u32, u32), to: (u32, u32)| {
            outgoing.entry(from).or_default().push(to);
        };
        for &(u, v) in &comp {
            if v == 0 || !comp.contains(&(u, v - 1)) {
                add_edge((u, v), (u + 1, v));
            }
            if u + 1 >= n || !comp.contains(&(u + 1, v)) {
                add_edge((u + 1, v), (u + 1, v + 1));
            }
            if v + 1 >= n || !comp.contains(&(u, v + 1)) {
                add_edge((u + 1, v + 1), (u, v + 1));
            }
            if u == 0 || !comp.contains(&(u - 1, v)) {
                add_edge((u, v + 1), (u, v));
            }
        }
        for targets in outgoing.values_mut() {
            targets.sort();
        }

        let mut used: BTreeSet<((u32, u32), (u32, u32))> = BTreeSet::new();
        let mut all_edges: Vec<((u32, u32), (u32, u32))> = Vec::new();
        for (&from, targets) in &outgoing {
            for &to in targets {
                all_edges.push((from, to));
            }
        }
        for (edge_from, edge_to) in all_edges {
            if used.contains(&(edge_from, edge_to)) {
                continue;
            }
            let mut ring: Vec<(u32, u32)> = vec![edge_from];
            let mut cur_from = edge_from;
            let mut cur_to = edge_to;
            used.insert((cur_from, cur_to));
            while cur_to != edge_from {
                steps += 1;
                if steps > budget.max_boundary_steps {
                    return Err(SsiError::BudgetExceeded);
                }
                ring.push(cur_to);
                let Some(targets) = outgoing.get(&cur_to) else {
                    break;
                };
                let next = targets
                    .iter()
                    .copied()
                    .find(|&cand| !used.contains(&(cur_to, cand)));
                let Some(next_to) = next else {
                    break;
                };
                cur_from = cur_to;
                cur_to = next_to;
                used.insert((cur_from, cur_to));
            }
            if ring.len() < 3 {
                continue;
            }
            // Refine each grid vertex onto both surfaces in `boundary_scratch`.
            boundary_scratch.clear();
            for &(gu, gv) in &ring {
                let u1 = grid_uv(gu, n, domain_a.u);
                let v1 = grid_uv(gv, n, domain_a.v);
                let hint = find_neighbor_hint(gu, gv, n, overlap_grid).unwrap_or([
                    0.5 * (domain_b.u.0 + domain_b.u.1),
                    0.5 * (domain_b.v.0 + domain_b.v.1),
                ]);
                let jet1 = eval_jet(s1, u1, v1)?;
                let uv2 = project_point_onto_surface(s2, domain_b, jet1.point, hint)?.map_or(
                    hint,
                    |(uv, _, dist)| if dist <= eps_d * 100.0 { uv } else { hint },
                );
                boundary_scratch.push([u1, v1, uv2[0], uv2[1]]);
            }
            if boundary_scratch.len() < 3 {
                continue;
            }
            let mut points = Vec::with_capacity(boundary_scratch.len() + 1);
            let mut uv_a = Vec::with_capacity(boundary_scratch.len() + 1);
            let mut uv_b = Vec::with_capacity(boundary_scratch.len() + 1);
            for &[u1, v1, u2, v2] in boundary_scratch.iter() {
                let p = eval_jet(s1, u1, v1)?.point;
                points.push(p);
                uv_a.push(Point2::new(u1, v1));
                uv_b.push(Point2::new(u2, v2));
            }
            if let (Some(&p0), Some(&a0), Some(&b0)) = (points.first(), uv_a.first(), uv_b.first())
            {
                points.push(p0);
                uv_a.push(a0);
                uv_b.push(b0);
            }
            loops.push(OverlapLoop { points, uv_a, uv_b });
        }
    }
    let _ = on_domain_boundary;
    Ok(loops)
}

fn find_neighbor_hint(
    gu: u32,
    gv: u32,
    n: u32,
    grid: &BTreeMap<(u32, u32), OverlapCellInfo>,
) -> Option<[f64; 2]> {
    let candidates = [
        (gu > 0 && gv > 0).then(|| (gu - 1, gv - 1)),
        (gu < n && gv > 0).then(|| (gu, gv - 1)),
        (gu > 0 && gv < n).then(|| (gu - 1, gv)),
        (gu < n && gv < n).then_some((gu, gv)),
    ];
    candidates.into_iter().flatten().find_map(|key| {
        grid.get(&key)
            .map(|info| [info.representative[2], info.representative[3]])
    })
}

/// Runs bilevel 4D subdivision and overlap extraction over two surfaces
/// implementing [`SurfaceJet2`].
///
/// A `std::mem::DropGuard` clears `scratch` on every exit path (including
/// [`SsiError::BudgetExceeded`]) while retaining allocated capacity.
///
/// Returns `Ok(Some(SsiTopology::OverlapRegions { .. }))` when a genuine 2D
/// overlap region is confirmed, or `Ok(None)` when no 2D overlap exists (for
/// example disjoint, transverse, or 0D/1D tangent contacts).
pub fn extract_bilevel_overlap<S1, S2>(
    s1: &S1,
    domain_a: SurfaceDomain,
    s2: &S2,
    domain_b: SurfaceDomain,
    tolerance: f64,
    budget: SsiBudget,
    scratch: &mut SsiScratch,
) -> SsiResult<Option<SsiTopology>>
where
    S1: SurfaceJet2,
    S2: SurfaceJet2,
    S1::Error: IntoSsiError,
    S2::Error: IntoSsiError,
{
    let mut scratch = std::mem::DropGuard::new(scratch, |workspace| workspace.clear());
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(SsiError::InvalidTolerance);
    }
    let root_a = sample_patch_summary(s1, domain_a)?;
    let root_b = sample_patch_summary(s2, domain_b)?;
    let scene_scale = root_a.aabb.diagonal().max(root_b.aabb.diagonal()).max(1.0);
    let eps_d = tolerance.max(scene_scale * 1.0e-7);
    let eps_tan = DEFAULT_TAN_EPS;
    let target_level = budget.max_depth.min(TARGET_GRID_LEVEL);

    scratch.coarse_queue.clear();
    scratch.degenerate_cells.clear();
    scratch.overlap_cells.clear();
    scratch.boundary_scratch.clear();
    scratch.coarse_queue.push(CellKey::root());

    let mut processed = 0_usize;
    while let Some(cell) = scratch.coarse_queue.pop() {
        processed += 1;
        if processed > budget.max_subdivision_cells {
            return Err(SsiError::BudgetExceeded);
        }
        let (sub_a, sub_b) = cell.domain_box(domain_a, domain_b)?;
        let summary_a = sample_patch_summary(s1, sub_a)?;
        let summary_b = sample_patch_summary(s2, sub_b)?;
        if summary_a.aabb.distance_to(&summary_b.aabb) > eps_d {
            continue;
        }
        if !summary_a.cone.possibly_parallel(&summary_b.cone, eps_tan) {
            continue;
        }
        if cell.level >= target_level {
            if scratch.degenerate_cells.len() >= budget.max_overlap_cells.saturating_mul(8) {
                return Err(SsiError::BudgetExceeded);
            }
            scratch.degenerate_cells.push(cell);
            continue;
        }
        let u1_mid = 0.5 * (sub_a.u.0 + sub_a.u.1);
        let v1_mid = 0.5 * (sub_a.v.0 + sub_a.v.1);
        let u2_mid = 0.5 * (sub_b.u.0 + sub_b.u.1);
        let v2_mid = 0.5 * (sub_b.v.0 + sub_b.v.1);
        let child_a = [
            (
                0_u32,
                0_u32,
                SurfaceDomain::new(sub_a.u.0, u1_mid, sub_a.v.0, v1_mid)?,
            ),
            (
                1_u32,
                0_u32,
                SurfaceDomain::new(u1_mid, sub_a.u.1, sub_a.v.0, v1_mid)?,
            ),
            (
                0_u32,
                1_u32,
                SurfaceDomain::new(sub_a.u.0, u1_mid, v1_mid, sub_a.v.1)?,
            ),
            (
                1_u32,
                1_u32,
                SurfaceDomain::new(u1_mid, sub_a.u.1, v1_mid, sub_a.v.1)?,
            ),
        ];
        let child_b = [
            (
                0_u32,
                0_u32,
                SurfaceDomain::new(sub_b.u.0, u2_mid, sub_b.v.0, v2_mid)?,
            ),
            (
                1_u32,
                0_u32,
                SurfaceDomain::new(u2_mid, sub_b.u.1, sub_b.v.0, v2_mid)?,
            ),
            (
                0_u32,
                1_u32,
                SurfaceDomain::new(sub_b.u.0, u2_mid, v2_mid, sub_b.v.1)?,
            ),
            (
                1_u32,
                1_u32,
                SurfaceDomain::new(u2_mid, sub_b.u.1, v2_mid, sub_b.v.1)?,
            ),
        ];
        let sum_a: [PatchSummary; 4] = [
            sample_patch_summary(s1, child_a[0].2)?,
            sample_patch_summary(s1, child_a[1].2)?,
            sample_patch_summary(s1, child_a[2].2)?,
            sample_patch_summary(s1, child_a[3].2)?,
        ];
        let sum_b: [PatchSummary; 4] = [
            sample_patch_summary(s2, child_b[0].2)?,
            sample_patch_summary(s2, child_b[1].2)?,
            sample_patch_summary(s2, child_b[2].2)?,
            sample_patch_summary(s2, child_b[3].2)?,
        ];
        for i in (0..4).rev() {
            for j in (0..4).rev() {
                if sum_a[i].aabb.distance_to(&sum_b[j].aabb) > eps_d {
                    continue;
                }
                if !sum_a[i].cone.possibly_parallel(&sum_b[j].cone, eps_tan) {
                    continue;
                }
                if let Some(child_key) =
                    cell.child(child_a[i].0, child_a[i].1, child_b[j].0, child_b[j].1)
                {
                    scratch.coarse_queue.push(child_key);
                }
            }
        }
    }

    if scratch.degenerate_cells.is_empty() {
        return Ok(None);
    }
    scratch.degenerate_cells.sort();
    scratch.degenerate_cells.dedup();

    let mut overlap_grid: BTreeMap<(u32, u32), OverlapCellInfo> = BTreeMap::new();
    let mut confirmed_count = 0_usize;
    let mut global_same_sense: Option<bool> = None;
    for idx in 0..scratch.degenerate_cells.len() {
        let cell = scratch.degenerate_cells[idx];
        let (sub_a, sub_b) = cell.domain_box(domain_a, domain_b)?;
        let maybe_overlap = confirm_overlap_cell(s1, sub_a, s2, domain_b, sub_b, eps_d, eps_tan)?;
        if let Some(info) = maybe_overlap {
            confirmed_count += 1;
            if confirmed_count > budget.max_overlap_cells {
                return Err(SsiError::BudgetExceeded);
            }
            if global_same_sense.is_none() {
                global_same_sense = Some(info.same_sense);
            }
            scratch.overlap_cells.insert(cell, info);
            overlap_grid.entry((cell.u1, cell.v1)).or_insert(info);
        } else {
            scratch.overlap_cells.insert(
                cell,
                OverlapCellInfo {
                    state: OverlapCellState::NonOverlap,
                    same_sense: true,
                    representative: cell.center_params(domain_a, domain_b),
                },
            );
        }
    }
    if overlap_grid.is_empty() {
        return Ok(None);
    }
    let same_sense = global_same_sense.unwrap_or(true);
    let boundary_loops = extract_boundary_loops(
        s1,
        domain_a,
        s2,
        domain_b,
        &overlap_grid,
        BoundaryParams {
            level: target_level,
            eps_d,
            budget,
        },
        &mut scratch.boundary_scratch,
    )?;
    if boundary_loops.is_empty() {
        return Ok(None);
    }
    Ok(Some(SsiTopology::OverlapRegions {
        boundary_loops,
        same_sense,
    }))
}
