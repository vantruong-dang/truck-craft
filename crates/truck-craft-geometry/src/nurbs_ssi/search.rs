//! Adaptive subdivision search for intersection seeds and isolated contacts.

use super::bezier::{Aabb3, BezierPatch};
use super::root::locate_local_root;
use super::{SsiBudget, SsiError, SsiResult, SsiScratch};
use crate::prelude::*;
use crate::spine::{ComputeBudget, ScratchVec, try_reserve_budgeted};

const MAX_DEPTH: usize = 30;

/// A located intersection sample before tracing.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Seed {
    pub(crate) state: [f64; 4],
    pub(crate) point: Point3,
    pub(crate) cell_size: f64,
}

/// Result of the adaptive subdivision stage.
#[derive(Clone, Debug, Default)]
pub(crate) struct SearchResult {
    pub(crate) seeds: Vec<Seed>,
    pub(crate) coincident: bool,
    pub(crate) visited: usize,
    pub(crate) leaves: usize,
    pub(crate) root_attempts: usize,
}

pub(crate) struct SearchOptions {
    pub(crate) tolerance: f64,
    pub(crate) bbox_tolerance: f64,
    pub(crate) stop_diagonal: f64,
    pub(crate) coincident_tolerance: f64,
    pub(crate) budget: SsiBudget,
}

/// One adaptive subdivision cell kept alive across calls by [`SsiScratch`].
#[derive(Clone, Debug)]
pub(crate) struct SearchCell {
    a: BezierPatch,
    b: BezierPatch,
    depth: usize,
}

/// Deterministic sweep-and-prune AABB broadphase over two sets of rational
/// Bezier patches, sorting along the dominant spread axis (e.g. helical pitch
/// axis) so disjoint turns are never paired in O(P_a * P_b).
// INVARIANT (WHY): Multi-turn periodic sweeps yield thousands of Bezier spans
// stacked along the sweep axis; sweep-and-prune along the dominant spread axis
// isolates overlapping turns in O(P log P + K) while preserving deterministic
// `(index_a, index_b)` pair ordering via `f64::total_cmp` and index sort.
// Guarded by `stage2g_4a_acid3_acid6_timeouts::helical_thread_cut_3axis_matrix`.
fn broadphase_patch_pairs(
    patches_a: &[BezierPatch],
    patches_b: &[BezierPatch],
    bbox_tolerance: f64,
    budget: &mut ComputeBudget,
) -> SsiResult<ScratchVec<(usize, usize)>> {
    let mut pairs: ScratchVec<(usize, usize)> = ScratchVec::new();
    if patches_a.is_empty() || patches_b.is_empty() {
        return Ok(pairs);
    }
    let mut union = Aabb3 {
        min: Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
        max: Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
    };
    for patch in patches_a.iter().chain(patches_b.iter()) {
        union.min.x = union.min.x.min(patch.bbox.min.x);
        union.min.y = union.min.y.min(patch.bbox.min.y);
        union.min.z = union.min.z.min(patch.bbox.min.z);
        union.max.x = union.max.x.max(patch.bbox.max.x);
        union.max.y = union.max.y.max(patch.bbox.max.y);
        union.max.z = union.max.z.max(patch.bbox.max.z);
    }
    let extents = [
        union.max.x - union.min.x,
        union.max.y - union.min.y,
        union.max.z - union.min.z,
    ];
    let axis = (0..3)
        .max_by(|&lhs, &rhs| {
            extents[lhs]
                .total_cmp(&extents[rhs])
                .then_with(|| rhs.cmp(&lhs))
        })
        .unwrap_or(0);

    let mut order_a: Vec<(f64, f64, usize)> = patches_a
        .iter()
        .enumerate()
        .map(|(idx, p)| (p.bbox.min[axis], p.bbox.max[axis], idx))
        .collect();
    let mut order_b: Vec<(f64, f64, usize)> = patches_b
        .iter()
        .enumerate()
        .map(|(idx, p)| (p.bbox.min[axis], p.bbox.max[axis], idx))
        .collect();
    let cmp_interval = |lhs: &(f64, f64, usize), rhs: &(f64, f64, usize)| {
        lhs.0
            .total_cmp(&rhs.0)
            .then_with(|| lhs.1.total_cmp(&rhs.1))
            .then_with(|| lhs.2.cmp(&rhs.2))
    };
    order_a.sort_unstable_by(cmp_interval);
    order_b.sort_unstable_by(cmp_interval);

    let mut b_start = 0usize;
    for &(a_min, a_max, idx_a) in &order_a {
        let limit_lo = a_min - bbox_tolerance;
        let limit_hi = a_max + bbox_tolerance;
        while b_start < order_b.len() && order_b[b_start].1 < limit_lo {
            b_start += 1;
        }
        let patch_a = &patches_a[idx_a];
        for &(b_min, _, idx_b) in &order_b[b_start..] {
            if b_min > limit_hi {
                break;
            }
            if patch_a
                .bbox
                .intersects(&patches_b[idx_b].bbox, bbox_tolerance)
            {
                pairs
                    .try_push((idx_a, idx_b), budget)
                    .map_err(|_| SsiError::BudgetExceeded)?;
            }
        }
    }
    pairs.as_vec_mut().sort_unstable();
    Ok(pairs)
}

/// Pre-subdivides coarse Bezier patches down to `target_diagonal` (capped at
/// `max_patches`) when the opposing surface has many fine patches (e.g. a
/// 2-patch cylinder intersecting a 5000-patch multi-turn helical sweep).
///
/// Subdividing the coarse carrier ONCE before sweep-and-prune broadphase gives
/// tight per-band AABBs that prune disjoint turns and opposite-side patches in
/// O(1) instead of re-subdividing the giant carrier patch from scratch for
/// every fine patch.
// INVARIANT (WHY): When a coarse analytic-sized carrier (`len <= 32`) meets a
// high-span multi-turn sweep (`len >= 64`), pre-refining the coarse patches
// along their larger 3D extent ONCE to `stop_diagonal` (budget-capped) reduces
// subdivision work from O(P_fine * 2^d) to O(P_active) with identical roots.
// Guarded by `stage2g_4a_acid3_acid6_timeouts::helical_thread_cut_3axis_matrix`.
fn pre_subdivide_coarse_patches(
    patches: &[BezierPatch],
    other_bbox: &Aabb3,
    target_diagonal: f64,
    bbox_tolerance: f64,
    max_patches: usize,
    budget: &mut ComputeBudget,
) -> SsiResult<Vec<BezierPatch>> {
    let mut stack: Vec<(BezierPatch, usize)> = patches
        .iter()
        .filter(|p| p.bbox.intersects(other_bbox, bbox_tolerance))
        .rev()
        .map(|p| (p.clone(), 0))
        .collect();
    let mut refined = Vec::with_capacity(patches.len().min(max_patches));
    while let Some((patch, depth)) = stack.pop() {
        budget.charge_step().map_err(|_| SsiError::BudgetExceeded)?;
        if !patch.bbox.intersects(other_bbox, bbox_tolerance) {
            continue;
        }
        let can_split = patch.bbox.diagonal() > target_diagonal
            && depth < 8
            && refined.len() + stack.len() + 2 <= max_patches;
        if !can_split {
            refined.push(patch);
            continue;
        }
        // Choose split direction by 3D span across the patch's control grid.
        let p00 = patch.point_at(0.0, 0.0);
        let p10 = patch.point_at(1.0, 0.0);
        let p01 = patch.point_at(0.0, 1.0);
        let p11 = patch.point_at(1.0, 1.0);
        let span_u = p00.distance(p10).max(p01.distance(p11));
        let span_v = p00.distance(p01).max(p10.distance(p11));
        let (left, right) = if span_u >= span_v {
            patch.split_u()
        } else {
            patch.split_v()
        };
        stack.push((right, depth + 1));
        stack.push((left, depth + 1));
    }
    Ok(refined)
}

fn patches_union_aabb(patches: &[BezierPatch]) -> Aabb3 {
    let mut union = Aabb3 {
        min: Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
        max: Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
    };
    for patch in patches {
        union.min.x = union.min.x.min(patch.bbox.min.x);
        union.min.y = union.min.y.min(patch.bbox.min.y);
        union.min.z = union.min.z.min(patch.bbox.min.z);
        union.max.x = union.max.x.max(patch.bbox.max.x);
        union.max.y = union.max.y.max(patch.bbox.max.y);
        union.max.z = union.max.z.max(patch.bbox.max.z);
    }
    union
}

/// Searches all initial patch pairs for roots by adaptive bounding-box subdivision.
// INVARIANT (WHY): Subdivision cell stack and seed buffers are gated by
// `ComputeBudget` / `try_reserve_budgeted` so degenerate NURBS pairs fail
// closed before exhausting heap memory. Guarded by
// `stage2g_2a_ram_and_transversal::se3_rotated_torus_seam_cut_matches_canonical`.
pub(crate) fn search_intersections(
    patches_a: &[BezierPatch],
    patches_b: &[BezierPatch],
    options: &SearchOptions,
    scratch: &mut SsiScratch,
) -> SsiResult<SearchResult> {
    let mut result = SearchResult::default();
    if patches_a.is_empty() || patches_b.is_empty() {
        return Ok(result);
    }
    let max_depth = usize::from(options.budget.max_depth).min(MAX_DEPTH);
    let mut compute_budget = ComputeBudget::new(
        options.budget.max_subdivision_cells,
        options.budget.max_subdivision_cells,
        max_depth.max(1),
        64 * 1024 * 1024,
    );
    let refined_a_owned;
    let refined_b_owned;
    let active_a: &[BezierPatch] = if patches_a.len() <= 32 && patches_b.len() >= 64 {
        let bbox_b = patches_union_aabb(patches_b);
        refined_a_owned = pre_subdivide_coarse_patches(
            patches_a,
            &bbox_b,
            options.stop_diagonal,
            options.bbox_tolerance,
            512,
            &mut compute_budget,
        )?;
        &refined_a_owned
    } else {
        patches_a
    };
    let active_b: &[BezierPatch] = if patches_b.len() <= 32 && patches_a.len() >= 64 {
        let bbox_a = patches_union_aabb(active_a);
        refined_b_owned = pre_subdivide_coarse_patches(
            patches_b,
            &bbox_a,
            options.stop_diagonal,
            options.bbox_tolerance,
            512,
            &mut compute_budget,
        )?;
        &refined_b_owned
    } else {
        patches_b
    };
    let candidate_pairs = broadphase_patch_pairs(
        active_a,
        active_b,
        options.bbox_tolerance,
        &mut compute_budget,
    )?;
    scratch.search_cells.clear();
    for &(idx_a, idx_b) in candidate_pairs.as_slice() {
        let patch_a = &active_a[idx_a];
        let patch_b = &active_b[idx_b];
        scratch.search_cells.clear();
        try_reserve_budgeted(&mut scratch.search_cells, 1, &mut compute_budget)
            .map_err(|_| SsiError::BudgetExceeded)?;
        scratch.search_cells.push(SearchCell {
            a: patch_a.clone(),
            b: patch_b.clone(),
            depth: 0,
        });
        while let Some(SearchCell { a, b, depth }) = scratch.search_cells.pop() {
            result.visited += 1;
            compute_budget
                .charge_step()
                .map_err(|_| SsiError::BudgetExceeded)?;
            if !a.bbox.intersects(&b.bbox, options.bbox_tolerance) {
                continue;
            }
            let diagonal = a.bbox.diagonal().max(b.bbox.diagonal());
            let probe = diagonal <= options.stop_diagonal || depth >= max_depth;
            if probe {
                result.root_attempts += 1;
                let (root_opt, best_residual) = locate_pair_root(&a, &b, options.tolerance);
                if let Some(root) = root_opt {
                    if is_coincident_at_root(&a, &b, root.params, options.coincident_tolerance) {
                        result.coincident = true;
                        continue;
                    }
                    result.leaves += 1;
                    let a_uv = a.local_to_global(root.params[0], root.params[1]);
                    let b_uv = b.local_to_global(root.params[2], root.params[3]);
                    try_reserve_budgeted(&mut result.seeds, 1, &mut compute_budget)
                        .map_err(|_| SsiError::BudgetExceeded)?;
                    result.seeds.push(Seed {
                        state: [a_uv.x, a_uv.y, b_uv.x, b_uv.y],
                        point: root.point,
                        cell_size: diagonal,
                    });
                    continue;
                }
                if best_residual > options.tolerance * 10.0 || depth >= max_depth {
                    continue;
                }
            }
            if depth >= max_depth {
                continue;
            }
            let (children_a, children_b) = a.split_larger(&b);
            try_reserve_budgeted(&mut scratch.search_cells, 2, &mut compute_budget)
                .map_err(|_| SsiError::BudgetExceeded)?;
            scratch.search_cells.push(SearchCell {
                a: children_a[1].clone(),
                b: children_b[1].clone(),
                depth: depth + 1,
            });
            scratch.search_cells.push(SearchCell {
                a: children_a[0].clone(),
                b: children_b[0].clone(),
                depth: depth + 1,
            });
        }
    }
    Ok(result)
}

fn locate_pair_root(
    a: &BezierPatch,
    b: &BezierPatch,
    tolerance: f64,
) -> (Option<super::root::LocalRoot>, f64) {
    let (root, mut best_residual) = locate_local_root(a, b, [0.5; 4], tolerance);
    if root.is_some() {
        return (root, 0.0);
    }
    if best_residual > tolerance * 1_000.0 {
        return (None, best_residual);
    }
    let starts = [
        [0.25, 0.25, 0.25, 0.25],
        [0.75, 0.25, 0.25, 0.25],
        [0.25, 0.75, 0.25, 0.25],
        [0.25, 0.25, 0.75, 0.25],
        [0.25, 0.25, 0.25, 0.75],
        [0.75, 0.75, 0.75, 0.75],
    ];
    for start in starts {
        let (root, residual) = locate_local_root(a, b, start, tolerance);
        if root.is_some() {
            return (root, 0.0);
        }
        best_residual = best_residual.min(residual);
    }
    (None, best_residual)
}

fn is_coincident_at_root(
    a: &BezierPatch,
    b: &BezierPatch,
    params: [f64; 4],
    tolerance: f64,
) -> bool {
    let [sa, ta, sb, tb] = params;
    let jet_a = a.evaluate_first(sa, ta);
    let jet_b = b.evaluate_first(sb, tb);
    let normal_a = jet_a.du.cross(jet_a.dv);
    let normal_b = jet_b.du.cross(jet_b.dv);
    let normal_scale = normal_a.magnitude() * normal_b.magnitude();
    if normal_scale <= 1.0e-30 || normal_a.cross(normal_b).magnitude() > 1.0e-6 * normal_scale {
        return false;
    }
    // WHAT/WHY: A 2D probe neighborhood separates tangential contacts from
    // coincident open regions; this remains a heuristic, not an exact proof.
    let delta = 0.1;
    let mut s_probes = [0.0; 2];
    let mut s_count = 0;
    if sa + delta <= 1.0 {
        s_probes[s_count] = sa + delta;
        s_count += 1;
    }
    if sa - delta >= 0.0 {
        s_probes[s_count] = sa - delta;
        s_count += 1;
    }
    let mut t_probes = [0.0; 2];
    let mut t_count = 0;
    if ta + delta <= 1.0 {
        t_probes[t_count] = ta + delta;
        t_count += 1;
    }
    if ta - delta >= 0.0 {
        t_probes[t_count] = ta - delta;
        t_count += 1;
    }
    if s_count == 0 || t_count == 0 {
        return false;
    }
    s_probes[..s_count].iter().all(|&s| {
        t_probes[..t_count].iter().all(|&t| {
            let target = a.evaluate(s, t).point;
            closest_on_patch(b, target, [sb, tb]).is_some_and(|distance| distance <= tolerance)
        })
    })
}

fn closest_on_patch(patch: &BezierPatch, target: Point3, start: [f64; 2]) -> Option<f64> {
    let mut x = [start[0].clamp(0.0, 1.0), start[1].clamp(0.0, 1.0)];
    let mut best = patch.evaluate(x[0], x[1]).point.distance(target);
    for _ in 0..24 {
        let jet = patch.evaluate_first(x[0], x[1]);
        let delta = jet.point - target;
        let cost = 0.5 * delta.magnitude2();
        if cost <= 1.0e-30 {
            break;
        }
        let j = [
            [jet.du.x, jet.dv.x],
            [jet.du.y, jet.dv.y],
            [jet.du.z, jet.dv.z],
        ];
        let mut normal = [[0.0; 2]; 2];
        let mut rhs = [0.0; 2];
        for col in 0..2 {
            rhs[col] = -(0..3).map(|row| j[row][col] * delta[row]).sum::<f64>();
            for col2 in 0..2 {
                normal[col][col2] = (0..3).map(|row| j[row][col] * j[row][col2]).sum();
            }
        }
        let mut moved = false;
        for damping in [1.0e-12, 1.0e-8, 1.0e-4, 1.0e-2] {
            let m = [
                [normal[0][0] + damping * normal[0][0].max(1.0), normal[0][1]],
                [normal[1][0], normal[1][1] + damping * normal[1][1].max(1.0)],
            ];
            if let Some(delta_x) = solve2(m, rhs) {
                let candidate = [
                    (x[0] + delta_x[0]).clamp(0.0, 1.0),
                    (x[1] + delta_x[1]).clamp(0.0, 1.0),
                ];
                let new_point = patch.point_at(candidate[0], candidate[1]);
                let new_cost = 0.5 * new_point.distance2(target);
                if new_cost < cost {
                    x = candidate;
                    best = best.min(new_point.distance(target));
                    moved = true;
                    break;
                }
            }
        }
        if !moved {
            let step = 0.25;
            let gradient = [
                (0..3).map(|row| j[row][0] * delta[row]).sum::<f64>(),
                (0..3).map(|row| j[row][1] * delta[row]).sum::<f64>(),
            ];
            let candidate = [
                (x[0] - step * gradient[0]).clamp(0.0, 1.0),
                (x[1] - step * gradient[1]).clamp(0.0, 1.0),
            ];
            let new_point = patch.point_at(candidate[0], candidate[1]);
            if 0.5 * new_point.distance2(target) < cost {
                x = candidate;
                best = best.min(new_point.distance(target));
            } else {
                break;
            }
        }
    }
    let final_distance = patch.point_at(x[0], x[1]).distance(target);
    Some(best.min(final_distance))
}

fn solve2(matrix: [[f64; 2]; 2], rhs: [f64; 2]) -> Option<[f64; 2]> {
    let det = matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0];
    if det.abs() <= 1.0e-30 || !det.is_finite() {
        return None;
    }
    let x = (rhs[0] * matrix[1][1] - matrix[0][1] * rhs[1]) / det;
    let y = (matrix[0][0] * rhs[1] - rhs[0] * matrix[1][0]) / det;
    (x.is_finite() && y.is_finite()).then_some([x, y])
}
