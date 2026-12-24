//! Generic second-order Hessian classification, singular-point Newton
//! convergence, and elliptic small-closed-loop detection over [`SurfaceJet2`].

use super::exact_det::{det2x2_exact, solve_saddle_directions};
use crate::nurbs_ssi::root::solve4;
use crate::nurbs_ssi::{IntersectionBranchKind, SsiBudget, SsiResult, SurfaceDomain};
use crate::prelude::*;
use crate::ssi_topology::{IntoSsiError, Jet2, SingularPoint, SurfaceJet2, TrimmedSsiCurve};

/// Classification of the relative second fundamental form `II_1 - II_2` at a
/// tangential contact point.
#[derive(Clone, Debug, PartialEq)]
pub enum HessianKind {
    /// Indefinite Hessian (`det < 0`): X-crossing or figure-8 singularity with
    /// two distinct tangent directions and four outgoing 4D rays.
    Saddle {
        /// Two unit directions in the common tangent frame `(e1, e2)`.
        directions_2d: [[f64; 2]; 2],
        /// Four outgoing `(delta_state_4d, unit_spatial_dir)` rays.
        rays_4d: [([f64; 4], Vector3); 4],
    },
    /// Definite Hessian (`det > 0`): either an isolated 0D tangency or the
    /// center of a tiny closed intersection loop.
    Elliptic {
        /// Sign of the trace (`+1.0` or `-1.0`).
        curvature_sign: f64,
    },
    /// Semi-definite Hessian (`det == 0, trace != 0`): parabolic tangency.
    Parabolic {
        /// Approximate null direction in 4D parameter space.
        null_dir_4d: ([f64; 4], Vector3),
    },
    /// Higher-order flat degeneracy (`det == 0, trace == 0`).
    FlatDegenerate,
}

/// Full second-order Hessian analysis at a tangential state.
#[derive(Clone, Debug, PartialEq)]
pub struct HessianAnalysis {
    /// Exact determinant `h_11 * h_22 - h_12^2`.
    pub det: f64,
    /// Trace `h_11 + h_22`.
    pub trace: f64,
    /// `(1, 1)` entry in the common tangent frame.
    pub h_11: f64,
    /// `(1, 2)` entry in the common tangent frame.
    pub h_12: f64,
    /// `(2, 2)` entry in the common tangent frame.
    pub h_22: f64,
    /// Classification result.
    pub kind: HessianKind,
}

/// Per-cell classification outcome from the Level-2 singular extractor.
#[derive(Clone, Debug, PartialEq)]
pub enum CellSingularOutcome {
    /// Saddle node (`det(H) < -eps_H`).
    SaddleNode {
        /// Converged singular node.
        node: SingularPoint,
        /// Hessian analysis at `node`.
        analysis: Box<HessianAnalysis>,
    },
    /// Genuine small closed loop discovered around an elliptic extremum.
    SmallClosedLoop(TrimmedSsiCurve),
    /// Isolated 0D tangential contact (no curve branches emitted).
    IsolatedContact(SingularPoint),
    /// Parabolic tangential contact with a single tangent direction.
    ParabolicTangent {
        /// Converged singular node.
        node: SingularPoint,
        /// Unit tangent direction in 4D parameter space.
        direction: ([f64; 4], Vector3),
    },
    /// Cell contains no confirmed singularity or small closed loop.
    NoSingularity,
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

fn clamp_state(state: [f64; 4], d1: SurfaceDomain, d2: SurfaceDomain) -> [f64; 4] {
    [
        state[0].clamp(d1.u.0, d1.u.1),
        state[1].clamp(d1.v.0, d1.v.1),
        state[2].clamp(d2.u.0, d2.u.1),
        state[3].clamp(d2.v.0, d2.v.1),
    ]
}

fn orthonormal_tangent_basis(normal: Vector3) -> (Vector3, Vector3) {
    let helper = if normal.x.abs() < 0.8 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let e1 = normal.cross(helper).normalize();
    let e2 = normal.cross(e1);
    (e1, e2)
}

pub(super) fn jet_tangent_params(jet: &Jet2, w: Vector3) -> Option<[f64; 2]> {
    let g00 = jet.du.dot(jet.du);
    let g01 = jet.du.dot(jet.dv);
    let g11 = jet.dv.dot(jet.dv);
    let det = det2x2_exact(g00, g01, g01, g11);
    let scale = g00.max(g11);
    if !det.is_finite() || det <= 1.0e-24 * scale * scale || det <= 0.0 {
        return None;
    }
    let r0 = w.dot(jet.du);
    let r1 = w.dot(jet.dv);
    let du = (r0 * g11 - g01 * r1) / det;
    let dv = (g00 * r1 - g01 * r0) / det;
    (du.is_finite() && dv.is_finite()).then_some([du, dv])
}

fn lift_direction_4d(jet1: &Jet2, jet2: &Jet2, w: Vector3) -> Option<([f64; 4], Vector3)> {
    let len = w.magnitude();
    if !(len.is_finite() && len > 1.0e-15) {
        return None;
    }
    let unit = w / len;
    let d1 = jet_tangent_params(jet1, unit)?;
    let d2 = jet_tangent_params(jet2, unit)?;
    Some(([d1[0], d1[1], d2[0], d2[1]], unit))
}

fn normal_sin(jet1: &Jet2, jet2: &Jet2) -> f64 {
    let n1 = jet1.du.cross(jet1.dv);
    let n2 = jet2.du.cross(jet2.dv);
    let denom = n1.magnitude() * n2.magnitude();
    if denom <= 1.0e-30 || !denom.is_finite() {
        return 0.0;
    }
    n1.cross(n2).magnitude() / denom
}

/// Converges a candidate state `[u1, v1, u2, v2]` onto a tangential singular
/// point satisfying `S1(u1, v1) == S2(u2, v2)` and `N1 × N2 == 0`.
pub fn converge_singular_point<S1, S2>(
    s1: &S1,
    domain_a: SurfaceDomain,
    s2: &S2,
    domain_b: SurfaceDomain,
    start_state: [f64; 4],
    tol: f64,
    max_iters: usize,
) -> SsiResult<Option<SingularPoint>>
where
    S1: SurfaceJet2,
    S1::Error: IntoSsiError,
    S2: SurfaceJet2,
    S2::Error: IntoSsiError,
{
    let mut state = clamp_state(start_state, domain_a, domain_b);
    let mut damping = 1.0e-10;
    for _ in 0..max_iters {
        let j1 = eval_jet(s1, state[0], state[1])?;
        let j2 = eval_jet(s2, state[2], state[3])?;
        let n1 = j1.du.cross(j1.dv);
        let n2 = j2.du.cross(j2.dv);
        let n1_len = n1.magnitude();
        let n2_len = n2.magnitude();
        if n1_len <= 1.0e-24 || n2_len <= 1.0e-24 {
            return Ok(None);
        }
        let diff = j1.point - j2.point;
        let dist = diff.magnitude();
        let n_cross = n1.cross(n2) / (n1_len * n2_len);
        let sin_n = n_cross.magnitude();
        if dist <= tol && sin_n <= 1.0e-4 {
            return Ok(Some(SingularPoint {
                point: j1.point.midpoint(j2.point),
                uv_a: Point2::new(state[0], state[1]),
                uv_b: Point2::new(state[2], state[3]),
            }));
        }
        let (e1, e2) = orthonormal_tangent_basis(n2 / n2_len);
        let inv_n = 1.0 / (n1_len * n2_len);
        let dn1_du = j1.duu.cross(j1.dv) + j1.du.cross(j1.duv);
        let dn1_dv = j1.duv.cross(j1.dv) + j1.du.cross(j1.dvv);
        let dn2_du = j2.duu.cross(j2.dv) + j2.du.cross(j2.duv);
        let dn2_dv = j2.duv.cross(j2.dv) + j2.du.cross(j2.dvv);
        let dc = [
            dn1_du.cross(n2) * inv_n,
            dn1_dv.cross(n2) * inv_n,
            n1.cross(dn2_du) * inv_n,
            n1.cross(dn2_dv) * inv_n,
        ];
        // 5x4 residual: [diff.x, diff.y, diff.z, n_cross.e1, n_cross.e2].
        let res = [diff.x, diff.y, diff.z, n_cross.dot(e1), n_cross.dot(e2)];
        let jac = [
            [j1.du.x, j1.dv.x, -j2.du.x, -j2.dv.x],
            [j1.du.y, j1.dv.y, -j2.du.y, -j2.dv.y],
            [j1.du.z, j1.dv.z, -j2.du.z, -j2.dv.z],
            [dc[0].dot(e1), dc[1].dot(e1), dc[2].dot(e1), dc[3].dot(e1)],
            [dc[0].dot(e2), dc[1].dot(e2), dc[2].dot(e2), dc[3].dot(e2)],
        ];
        let cost: f64 = res.iter().map(|v| v * v).sum();
        let mut ata = [[0.0; 4]; 4];
        let mut atb = [0.0; 4];
        for c in 0..4 {
            atb[c] = -(0..5).map(|r| jac[r][c] * res[r]).sum::<f64>();
            for c2 in 0..4 {
                ata[c][c2] = (0..5).map(|r| jac[r][c] * jac[r][c2]).sum();
            }
        }
        let mut accepted = false;
        for _ in 0..10 {
            let mut m = ata;
            for i in 0..4 {
                m[i][i] += damping * ata[i][i].max(1.0);
            }
            let Some(step) = solve4(m, atb) else {
                damping *= 10.0;
                continue;
            };
            let cand = clamp_state(
                std::array::from_fn(|i| state[i] + step[i]),
                domain_a,
                domain_b,
            );
            let cj1 = eval_jet(s1, cand[0], cand[1])?;
            let cj2 = eval_jet(s2, cand[2], cand[3])?;
            let cdiff = cj1.point - cj2.point;
            let cn1 = cj1.du.cross(cj1.dv);
            let cn2 = cj2.du.cross(cj2.dv);
            let cdenom = cn1.magnitude() * cn2.magnitude();
            if cdenom <= 1.0e-30 {
                damping *= 10.0;
                continue;
            }
            let cc = cn1.cross(cn2) / cdenom;
            let ccost = cdiff.magnitude2() + cc.dot(e1).powi(2) + cc.dot(e2).powi(2);
            if ccost < cost {
                state = cand;
                damping = (damping * 0.25).max(1.0e-18);
                accepted = true;
                break;
            }
            damping *= 10.0;
        }
        if !accepted {
            break;
        }
    }
    let j1 = eval_jet(s1, state[0], state[1])?;
    let j2 = eval_jet(s2, state[2], state[3])?;
    let dist = j1.point.distance(j2.point);
    if dist <= tol * 10.0 && normal_sin(&j1, &j2) <= 1.0e-3 {
        Ok(Some(SingularPoint {
            point: j1.point.midpoint(j2.point),
            uv_a: Point2::new(state[0], state[1]),
            uv_b: Point2::new(state[2], state[3]),
        }))
    } else {
        Ok(None)
    }
}

/// Evaluates and classifies the relative Hessian `H = II_1 - II_2` at `state`.
pub fn analyze_hessian<S1, S2>(
    s1: &S1,
    s2: &S2,
    state: [f64; 4],
    scale: f64,
) -> SsiResult<Option<HessianAnalysis>>
where
    S1: SurfaceJet2,
    S1::Error: IntoSsiError,
    S2: SurfaceJet2,
    S2::Error: IntoSsiError,
{
    let j1 = eval_jet(s1, state[0], state[1])?;
    let j2 = eval_jet(s2, state[2], state[3])?;
    let n2_raw = j2.du.cross(j2.dv);
    let n2_len = n2_raw.magnitude();
    if !(n2_len.is_finite() && n2_len > 1.0e-24) {
        return Ok(None);
    }
    let n = n2_raw / n2_len;
    let (e1, e2) = orthonormal_tangent_basis(n);
    let quad = |w: Vector3| -> Option<f64> {
        let d1 = jet_tangent_params(&j1, w)?;
        let d2 = jet_tangent_params(&j2, w)?;
        let acc1 =
            j1.duu * (d1[0] * d1[0]) + j1.duv * (2.0 * d1[0] * d1[1]) + j1.dvv * (d1[1] * d1[1]);
        let acc2 =
            j2.duu * (d2[0] * d2[0]) + j2.duv * (2.0 * d2[0] * d2[1]) + j2.dvv * (d2[1] * d2[1]);
        Some(n.dot(acc1 - acc2))
    };
    let (Some(h_11), Some(h_22), Some(q12)) = (quad(e1), quad(e2), quad(e1 + e2)) else {
        return Ok(None);
    };
    let h_12 = 0.5 * (q12 - h_11 - h_22);
    let det = det2x2_exact(h_11, h_12, h_12, h_22);
    let trace = h_11 + h_22;
    let norm_sum = h_11.abs() + h_12.abs() + h_22.abs();
    let eps_h =
        (1.0e-12 * norm_sum * norm_sum).max(1.0e-24 / (scale.max(1.0e-12) * scale.max(1.0e-12)));

    let kind = if det < -eps_h {
        if let Some(directions_2d) = solve_saddle_directions(h_11, h_12, h_22) {
            let w0 = e1 * directions_2d[0][0] + e2 * directions_2d[0][1];
            let w1 = e1 * directions_2d[1][0] + e2 * directions_2d[1][1];
            let (Some((d0, sp0)), Some((d1, sp1))) = (
                lift_direction_4d(&j1, &j2, w0),
                lift_direction_4d(&j1, &j2, w1),
            ) else {
                return Ok(None);
            };
            let neg = |d: [f64; 4]| [-d[0], -d[1], -d[2], -d[3]];
            HessianKind::Saddle {
                directions_2d,
                rays_4d: [(d0, sp0), (neg(d0), -sp0), (d1, sp1), (neg(d1), -sp1)],
            }
        } else {
            HessianKind::FlatDegenerate
        }
    } else if det > eps_h {
        HessianKind::Elliptic {
            curvature_sign: if trace >= 0.0 { 1.0 } else { -1.0 },
        }
    } else if trace.abs() > eps_h.sqrt() {
        let null_2d = if h_11.abs() >= h_22.abs() {
            [-h_12, h_11]
        } else {
            [h_22, -h_12]
        };
        let w = e1 * null_2d[0] + e2 * null_2d[1];
        if let Some(null_dir_4d) = lift_direction_4d(&j1, &j2, w) {
            HessianKind::Parabolic { null_dir_4d }
        } else {
            HessianKind::FlatDegenerate
        }
    } else {
        HessianKind::FlatDegenerate
    };

    Ok(Some(HessianAnalysis {
        det,
        trace,
        h_11,
        h_12,
        h_22,
        kind,
    }))
}

fn project_onto_s2<S2>(
    s2: &S2,
    domain: SurfaceDomain,
    target: Point3,
    hint: [f64; 2],
) -> SsiResult<Option<([f64; 2], Jet2)>>
where
    S2: SurfaceJet2,
    S2::Error: IntoSsiError,
{
    let mut u = hint[0].clamp(domain.u.0, domain.u.1);
    let mut v = hint[1].clamp(domain.v.0, domain.v.1);
    let mut jet = eval_jet(s2, u, v)?;
    let mut best_d2 = jet.point.distance2(target);
    let mut best = ([u, v], jet);
    for _ in 0..16 {
        let delta = jet.point - target;
        let d2 = delta.magnitude2();
        if d2 <= 1.0e-28 {
            break;
        }
        let g0 = jet.du.dot(delta);
        let g1 = jet.dv.dot(delta);
        let h00 = jet.du.dot(jet.du) + jet.duu.dot(delta);
        let h01 = jet.du.dot(jet.dv) + jet.duv.dot(delta);
        let h11 = jet.dv.dot(jet.dv) + jet.dvv.dot(delta);
        let det = det2x2_exact(h00, h01, h01, h11);
        if !det.is_finite() || det.abs() <= 1.0e-30 {
            break;
        }
        let du = (-g0 * h11 + g1 * h01) / det;
        let dv = (-h00 * g1 + h01 * g0) / det;
        if !(du.is_finite() && dv.is_finite()) {
            break;
        }
        let nu = (u + du).clamp(domain.u.0, domain.u.1);
        let nv = (v + dv).clamp(domain.v.0, domain.v.1);
        let njet = eval_jet(s2, nu, nv)?;
        let nd2 = njet.point.distance2(target);
        if nd2 < d2 {
            u = nu;
            v = nv;
            jet = njet;
            if nd2 < best_d2 {
                best_d2 = nd2;
                best = ([u, v], jet);
            }
        } else {
            break;
        }
    }
    Ok(Some(best))
}

fn signed_height<S1, S2>(
    s1: &S1,
    s2: &S2,
    domain_b: SurfaceDomain,
    u1: f64,
    v1: f64,
    hint_b: [f64; 2],
) -> SsiResult<Option<(f64, [f64; 2], Point3)>>
where
    S1: SurfaceJet2,
    S1::Error: IntoSsiError,
    S2: SurfaceJet2,
    S2::Error: IntoSsiError,
{
    let j1 = eval_jet(s1, u1, v1)?;
    let Some((uv2, j2)) = project_onto_s2(s2, domain_b, j1.point, hint_b)? else {
        return Ok(None);
    };
    let n2 = j2.du.cross(j2.dv);
    let n2_len = n2.magnitude();
    if n2_len <= 1.0e-24 {
        return Ok(None);
    }
    let h = (j1.point - j2.point).dot(n2 / n2_len);
    Ok(Some((h, uv2, j1.point)))
}

/// Detects and traces a genuine small closed intersection loop around an
/// elliptic extremum inside `(sub_a, sub_b)` using a Miranda-style sign-change
/// check on the four boundary edges of `sub_a`.
#[allow(clippy::too_many_arguments)]
pub fn detect_small_closed_loop<S1, S2>(
    s1: &S1,
    domain_a: SurfaceDomain,
    sub_a: SurfaceDomain,
    s2: &S2,
    domain_b: SurfaceDomain,
    sub_b: SurfaceDomain,
    extremum: [f64; 4],
    tol: f64,
    budget: SsiBudget,
) -> SsiResult<Option<TrimmedSsiCurve>>
where
    S1: SurfaceJet2,
    S1::Error: IntoSsiError,
    S2: SurfaceJet2,
    S2::Error: IntoSsiError,
{
    let _ = (domain_a, sub_b);
    let Some((g0, hint_b, _)) = signed_height(
        s1,
        s2,
        domain_b,
        extremum[0],
        extremum[1],
        [extremum[2], extremum[3]],
    )?
    else {
        return Ok(None);
    };
    if g0.abs() <= tol * 0.5 {
        return Ok(None);
    }
    let s0 = g0.signum();
    let corners: [[f64; 2]; 4] = [
        [sub_a.u.0, sub_a.v.0],
        [sub_a.u.1, sub_a.v.0],
        [sub_a.u.1, sub_a.v.1],
        [sub_a.u.0, sub_a.v.1],
    ];
    let mut edge_signs = [0.0_f64; 4];
    for (edge, sign_slot) in edge_signs.iter_mut().enumerate() {
        let a = corners[edge];
        let b = corners[(edge + 1) % 4];
        let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
        let Some((gm, _, _)) = signed_height(s1, s2, domain_b, mid[0], mid[1], hint_b)? else {
            return Ok(None);
        };
        *sign_slot = gm.signum();
    }
    if !edge_signs.iter().all(|&sg| sg * s0 < 0.0) {
        return Ok(None);
    }
    // Sample a closed loop around the extremum by bisecting radial rays to g == 0.
    let rad_u = 0.5 * (sub_a.u.1 - sub_a.u.0);
    let rad_v = 0.5 * (sub_a.v.1 - sub_a.v.0);
    let samples = 32_usize.min(budget.max_boundary_steps.max(8));
    let mut points = Vec::with_capacity(samples + 1);
    let mut uv_a = Vec::with_capacity(samples + 1);
    let mut uv_b = Vec::with_capacity(samples + 1);
    for i in 0..samples {
        let theta = std::f64::consts::TAU * (i as f64 / samples as f64);
        let (sin_t, cos_t) = theta.sin_cos();
        let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
        let mut last_b = hint_b;
        let mut last_pt = Point3::origin();
        for _ in 0..40 {
            let mid = 0.5 * (lo + hi);
            let u = (extremum[0] + cos_t * rad_u * mid).clamp(sub_a.u.0, sub_a.u.1);
            let v = (extremum[1] + sin_t * rad_v * mid).clamp(sub_a.v.0, sub_a.v.1);
            let Some((gm, b_uv, pt)) = signed_height(s1, s2, domain_b, u, v, last_b)? else {
                return Ok(None);
            };
            last_b = b_uv;
            last_pt = pt;
            if gm * s0 > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let r = 0.5 * (lo + hi);
        let u = (extremum[0] + cos_t * rad_u * r).clamp(sub_a.u.0, sub_a.u.1);
        let v = (extremum[1] + sin_t * rad_v * r).clamp(sub_a.v.0, sub_a.v.1);
        points.push(last_pt);
        uv_a.push(Point2::new(u, v));
        uv_b.push(Point2::new(last_b[0], last_b[1]));
    }
    if let (Some(&p0), Some(&a0), Some(&b0)) = (points.first(), uv_a.first(), uv_b.first()) {
        points.push(p0);
        uv_a.push(a0);
        uv_b.push(b0);
    }
    Ok(Some(TrimmedSsiCurve {
        points,
        uv_a,
        uv_b,
        closed: true,
        kind: IntersectionBranchKind::Transverse,
    }))
}
