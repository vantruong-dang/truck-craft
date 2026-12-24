//! Second-order Hessian singular branching and small-loop tracing (Yang & Jia, 2025/2026).

mod exact_det;
mod hessian;

pub use exact_det::{det2x2_exact, solve_saddle_directions, split_f64, two_prod, two_sum};
pub use hessian::{
    CellSingularOutcome, HessianAnalysis, HessianKind, analyze_hessian, converge_singular_point,
    detect_small_closed_loop,
};

use super::overlap::CellKey;
use super::{SsiBudget, SsiError, SsiResult, SsiScratch, SurfaceDomain};
use crate::prelude::*;
use crate::ssi_topology::{IntoSsiError, SingularPoint, SsiTopology, SurfaceJet2, TrimmedSsiCurve};

/// Extracts a deterministic [`SsiTopology::SingularGraph`] from Level-2
/// degenerate cells that are not 2D overlap regions.
///
/// Wraps `scratch` in `std::mem::DropGuard` so early `?` returns always clear
/// reusable buffers while retaining capacity.
#[allow(clippy::too_many_arguments)]
pub fn extract_singular_graph<S1, S2>(
    s1: &S1,
    domain_a: SurfaceDomain,
    s2: &S2,
    domain_b: SurfaceDomain,
    degenerate_cells: &[CellKey],
    tol: f64,
    budget: SsiBudget,
    scratch: &mut SsiScratch,
) -> SsiResult<SsiTopology>
where
    S1: SurfaceJet2,
    S1::Error: IntoSsiError,
    S2: SurfaceJet2,
    S2::Error: IntoSsiError,
{
    let _guard = std::mem::DropGuard::new(scratch, |ws| ws.clear());
    let mut cells: Vec<CellKey> = degenerate_cells.to_vec();
    cells.sort_unstable();
    cells.dedup();

    let scale = ((domain_a.u.1 - domain_a.u.0)
        + (domain_a.v.1 - domain_a.v.0)
        + (domain_b.u.1 - domain_b.u.0)
        + (domain_b.v.1 - domain_b.v.0))
        .max(1.0);
    let dedup_tol = (tol * 100.0).max(1.0e-5 * scale);

    let mut singular_nodes: Vec<SingularPoint> = Vec::new();
    let mut branches: Vec<TrimmedSsiCurve> = Vec::new();

    for (idx, cell) in cells.iter().copied().enumerate() {
        if idx >= budget.max_subdivision_cells {
            return Err(SsiError::BudgetExceeded);
        }
        let (sub_a, sub_b) = cell.domain_box(domain_a, domain_b)?;
        let center = cell.center_params(domain_a, domain_b);
        if let Some(node) = converge_singular_point(s1, domain_a, s2, domain_b, center, tol, 32)? {
            if singular_nodes
                .iter()
                .any(|known| known.point.distance(node.point) <= dedup_tol)
            {
                continue;
            }
            let state = [node.uv_a.x, node.uv_a.y, node.uv_b.x, node.uv_b.y];
            if let Some(analysis) = analyze_hessian(s1, s2, state, scale)? {
                match analysis.kind {
                    HessianKind::Saddle { .. } => {
                        singular_nodes.push(node);
                    }
                    HessianKind::Elliptic { .. } => {
                        if let Some(loop_curve) = detect_small_closed_loop(
                            s1, domain_a, sub_a, s2, domain_b, sub_b, state, tol, budget,
                        )? {
                            branches.push(loop_curve);
                        } else {
                            singular_nodes.push(node);
                        }
                    }
                    HessianKind::Parabolic { .. } | HessianKind::FlatDegenerate => {
                        singular_nodes.push(node);
                    }
                }
            } else {
                singular_nodes.push(node);
            }
        } else if let Some(loop_curve) = detect_small_closed_loop(
            s1, domain_a, sub_a, s2, domain_b, sub_b, center, tol, budget,
        )? {
            branches.push(loop_curve);
        }
    }

    singular_nodes.sort_by(|a, b| {
        a.point
            .x
            .total_cmp(&b.point.x)
            .then_with(|| a.point.y.total_cmp(&b.point.y))
            .then_with(|| a.point.z.total_cmp(&b.point.z))
    });

    if !singular_nodes.is_empty() {
        Ok(SsiTopology::SingularGraph {
            singular_nodes,
            branches,
        })
    } else if !branches.is_empty() {
        Ok(SsiTopology::TransverseCurves(branches))
    } else {
        Ok(SsiTopology::Disjoint)
    }
}
