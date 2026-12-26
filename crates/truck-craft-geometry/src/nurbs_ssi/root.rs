//! Four-dimensional root finding and linear algebra for local patch pairs.

use super::bezier::{BezierPatch, SurfaceJet};
use crate::prelude::*;

/// A converged local root of `A(s, t) = B(r, q)`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LocalRoot {
    pub(crate) params: [f64; 4],
    pub(crate) point: Point3,
}

/// Solves a 4x4 linear system with partial pivoting.
#[optimize(speed)]
pub(crate) fn solve4(mut matrix: [[f64; 4]; 4], mut rhs: [f64; 4]) -> Option<[f64; 4]> {
    for column in 0..4 {
        let mut pivot = column;
        let mut best = matrix[column][column].abs();
        for (row, values) in matrix.iter().enumerate().skip(column + 1) {
            let candidate = values[column].abs();
            if candidate > best {
                best = candidate;
                pivot = row;
            }
        }
        if best <= 1.0e-40 || !best.is_finite() {
            return None;
        }
        if pivot != column {
            matrix.swap(column, pivot);
            rhs.swap(column, pivot);
        }
        let diagonal = matrix[column][column];
        for row in (column + 1)..4 {
            let factor = matrix[row][column] / diagonal;
            if factor == 0.0 {
                continue;
            }
            for k in column..4 {
                matrix[row][k] -= factor * matrix[column][k];
            }
            rhs[row] -= factor * rhs[column];
        }
    }
    let mut solution = [0.0; 4];
    for row in (0..4).rev() {
        let mut value = rhs[row];
        for column in (row + 1)..4 {
            value -= matrix[row][column] * solution[column];
        }
        let diagonal = matrix[row][row];
        if diagonal.abs() <= 1.0e-40 || !diagonal.is_finite() {
            return None;
        }
        solution[row] = value / diagonal;
    }
    solution
        .iter()
        .all(|value| value.is_finite())
        .then_some(solution)
}

fn jet_pair(
    patch_a: &BezierPatch,
    patch_b: &BezierPatch,
    x: [f64; 4],
) -> (SurfaceJet, SurfaceJet, Vector3) {
    let a = patch_a.evaluate_first(x[0], x[1]);
    let b = patch_b.evaluate_first(x[2], x[3]);
    let g = a.point - b.point;
    (a, b, g)
}

fn jet_pair_full(
    patch_a: &BezierPatch,
    patch_b: &BezierPatch,
    x: [f64; 4],
) -> (SurfaceJet, SurfaceJet, Vector3) {
    let a = patch_a.evaluate(x[0], x[1]);
    let b = patch_b.evaluate(x[2], x[3]);
    let g = a.point - b.point;
    (a, b, g)
}

fn jacobian(a: &SurfaceJet, b: &SurfaceJet) -> [[f64; 4]; 3] {
    [
        [a.du.x, a.dv.x, -b.du.x, -b.dv.x],
        [a.du.y, a.dv.y, -b.du.y, -b.dv.y],
        [a.du.z, a.dv.z, -b.du.z, -b.dv.z],
    ]
}

fn second_derivative_matrix(a: &SurfaceJet, b: &SurfaceJet, component: usize) -> [[f64; 4]; 4] {
    let a_comp = |v: Vector3| match component {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    };
    let b_comp = |v: Vector3| match component {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    };
    let mut h = [[0.0; 4]; 4];
    h[0][0] = a_comp(a.duu);
    h[0][1] = a_comp(a.duv);
    h[1][0] = h[0][1];
    h[1][1] = a_comp(a.dvv);
    h[2][2] = -b_comp(b.duu);
    h[2][3] = -b_comp(b.duv);
    h[3][2] = h[2][3];
    h[3][3] = -b_comp(b.dvv);
    h
}

fn cost(patch_a: &BezierPatch, patch_b: &BezierPatch, x: [f64; 4]) -> f64 {
    let g = patch_a.point_at(x[0], x[1]) - patch_b.point_at(x[2], x[3]);
    0.5 * g.magnitude2()
}

fn clamp_unit(x: [f64; 4]) -> [f64; 4] {
    x.map(|value| value.clamp(0.0, 1.0))
}

fn free_variables(x: [f64; 4], gradient: [f64; 4], tolerance: f64) -> [bool; 4] {
    std::array::from_fn(|i| {
        let at_lower = x[i] <= tolerance;
        let at_upper = x[i] >= 1.0 - tolerance;
        !((at_lower && gradient[i] > 0.0) || (at_upper && gradient[i] < 0.0))
    })
}

/// Minimizes the squared distance between two local patches over the unit parameter box.
#[optimize(speed)]
pub(crate) fn locate_local_root(
    patch_a: &BezierPatch,
    patch_b: &BezierPatch,
    start: [f64; 4],
    tolerance: f64,
) -> (Option<LocalRoot>, f64) {
    let mut x = clamp_unit(start);
    let target_tolerance = (tolerance * 1.0e-6).max(1.0e-18);
    let target2 = target_tolerance * target_tolerance;
    let mut full_hessian_bias = 0.0_f64;
    for _ in 0..96 {
        let (a, b, g) = jet_pair(patch_a, patch_b, x);
        let residual2 = g.magnitude2();
        if residual2 <= target2 {
            return (
                Some(LocalRoot {
                    params: x,
                    point: a.point,
                }),
                0.0,
            );
        }
        let j = jacobian(&a, &b);
        let mut gradient = [0.0; 4];
        for row in 0..3 {
            for col in 0..4 {
                gradient[col] += j[row][col] * g[row];
            }
        }
        let grad_sq = gradient.iter().map(|v| v * v).sum::<f64>();
        if grad_sq <= f64::MIN_POSITIVE {
            break;
        }
        let free = free_variables(x, gradient, 1.0e-14);
        if !free.iter().any(|value| *value) {
            break;
        }
        let mut accepted = false;
        // Gauss-Newton with Levenberg-Marquardt damping on the free variables.
        let mut m = [[0.0; 4]; 4];
        for row in 0..4 {
            if !free[row] {
                continue;
            }
            for col in 0..4 {
                if !free[col] {
                    continue;
                }
                m[row][col] = (0..3).map(|k| j[k][row] * j[k][col]).sum();
            }
        }
        let trace: f64 = (0..4).filter(|i| free[*i]).map(|i| m[i][i]).sum();
        let mut mu = 1.0e-14 * trace.max(1.0e-30);
        for _ in 0..8 {
            let mut matrix = [[0.0; 4]; 4];
            let mut rhs = [0.0; 4];
            for i in 0..4 {
                if free[i] {
                    for col in 0..4 {
                        matrix[i][col] = m[i][col];
                    }
                    matrix[i][i] += mu;
                    rhs[i] = -gradient[i];
                } else {
                    matrix[i][i] = 1.0;
                }
            }
            if let Some(delta) = solve4(matrix, rhs) {
                let mut alpha = 1.0;
                for _ in 0..8 {
                    let candidate = clamp_unit(std::array::from_fn(|i| x[i] + alpha * delta[i]));
                    let new_cost = cost(patch_a, patch_b, candidate);
                    if new_cost < 0.5 * residual2 || new_cost <= 0.5 * target2 {
                        x = candidate;
                        accepted = true;
                        break;
                    }
                    alpha *= 0.5;
                }
            }
            if accepted {
                full_hessian_bias = (full_hessian_bias * 0.5).max(0.0);
                break;
            }
            mu *= 10.0;
        }
        if accepted {
            continue;
        }
        // Tangential or rank-deficient roots need the second-order term.
        let (a, b, g) = jet_pair_full(patch_a, patch_b, x);
        let j = jacobian(&a, &b);
        let mut gradient = [0.0; 4];
        for row in 0..3 {
            for col in 0..4 {
                gradient[col] += j[row][col] * g[row];
            }
        }
        let mut hessian = [[0.0; 4]; 4];
        for row in 0..4 {
            for col in 0..4 {
                hessian[row][col] = (0..3).map(|k| j[k][row] * j[k][col]).sum();
            }
        }
        let second = [
            second_derivative_matrix(&a, &b, 0),
            second_derivative_matrix(&a, &b, 1),
            second_derivative_matrix(&a, &b, 2),
        ];
        for component in 0..3 {
            let weight = g[component];
            if weight == 0.0 {
                continue;
            }
            for row in 0..4 {
                for col in 0..4 {
                    hessian[row][col] += weight * second[component][row][col];
                }
            }
        }
        let normal_diagonal = (0..4).map(|i| hessian[i][i].abs()).fold(0.0_f64, f64::max);
        let mut lambda = (1.0e-12 * normal_diagonal)
            .max(1.0e-30)
            .max(full_hessian_bias);
        for _ in 0..10 {
            let mut matrix = [[0.0; 4]; 4];
            let mut rhs = [0.0; 4];
            for i in 0..4 {
                if free[i] {
                    for col in 0..4 {
                        matrix[i][col] = hessian[i][col];
                    }
                    matrix[i][i] += lambda;
                    rhs[i] = -gradient[i];
                } else {
                    matrix[i][i] = 1.0;
                }
            }
            if let Some(delta) = solve4(matrix, rhs) {
                let directional = (0..4)
                    .filter(|i| free[*i])
                    .map(|i| gradient[i] * delta[i])
                    .sum::<f64>();
                if directional < 0.0 {
                    let mut alpha = 1.0;
                    for _ in 0..12 {
                        let candidate =
                            clamp_unit(std::array::from_fn(|i| x[i] + alpha * delta[i]));
                        if cost(patch_a, patch_b, candidate) < 0.5 * residual2 {
                            x = candidate;
                            accepted = true;
                            break;
                        }
                        alpha *= 0.5;
                    }
                }
            }
            if accepted {
                full_hessian_bias = (full_hessian_bias * 0.25).max(1.0e-30);
                break;
            }
            lambda *= 10.0;
        }
        if accepted {
            continue;
        }
        // Final steepest-descent fallback.
        let scale = grad_sq.sqrt();
        for exponent in 0..24 {
            let alpha = 1.0e-3 / scale.max(1.0e-30) * 0.5_f64.powi(exponent);
            let candidate = clamp_unit(std::array::from_fn(|i| {
                if free[i] {
                    x[i] - alpha * gradient[i]
                } else {
                    x[i]
                }
            }));
            if cost(patch_a, patch_b, candidate) < 0.5 * residual2 {
                x = candidate;
                accepted = true;
                break;
            }
        }
        if !accepted {
            break;
        }
    }
    let (a, _, g) = jet_pair(patch_a, patch_b, x);
    let residual = g.magnitude();
    let root = (residual <= tolerance).then_some(LocalRoot {
        params: x,
        point: a.point,
    });
    (root, residual)
}

/// Applies a Newton correction for a 4D state with a fixed gauge constraint.
pub(crate) fn solve_gauge_system(
    jacobian: &[[f64; 4]; 3],
    gauge: [f64; 4],
    residual: [f64; 3],
    gauge_residual: f64,
) -> Option<[f64; 4]> {
    let matrix = [jacobian[0], jacobian[1], jacobian[2], gauge];
    solve4(
        matrix,
        [-residual[0], -residual[1], -residual[2], -gauge_residual],
    )
}
