//! Adaptive subdivision search for intersection seeds and isolated contacts.

use super::bezier::BezierPatch;
use super::root::locate_local_root;
use super::{SsiBudget, SsiError, SsiResult, SsiScratch};
use crate::prelude::*;
use crate::spine::{ComputeBudget, try_reserve_budgeted};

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
    let max_depth = usize::from(options.budget.max_depth).min(MAX_DEPTH);
    let mut compute_budget = ComputeBudget::new(
        options.budget.max_subdivision_cells,
        options.budget.max_subdivision_cells,
        max_depth.max(1),
        64 * 1024 * 1024,
    );
    scratch.search_cells.clear();
    for patch_a in patches_a {
        for patch_b in patches_b {
            if !patch_a
                .bbox
                .intersects(&patch_b.bbox, options.bbox_tolerance)
            {
                continue;
            }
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
                        if is_coincident_at_root(&a, &b, root.params, options.coincident_tolerance)
                        {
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
