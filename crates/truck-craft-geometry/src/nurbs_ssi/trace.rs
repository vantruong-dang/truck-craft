//! Curve tracing, tangent classification and local correction on NURBS patches.

use super::bezier::SurfaceJet;
use super::eval::PreparedSurface;
use super::root::{solve_gauge_system, solve4};
use crate::prelude::*;

const MAX_TRACE_STEPS: usize = 8_000;
const MAX_ANGLE: f64 = 0.05;
const MAX_STEP_RETRIES: usize = 48;

/// One traced sample in both parameter domains.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TraceNode {
    pub(crate) state: [f64; 4],
    pub(crate) point: Point3,
    pub(crate) uv_a: Point2,
    pub(crate) uv_b: Point2,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum StopKind {
    None,
    Boundary,
    Singular(Point3),
    Stall,
    Budget,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum TangentKind {
    Transverse,
    Tangential,
    Definite,
    Degenerate,
    DegenerateNormal,
}

#[derive(Clone, Debug)]
pub(crate) struct TangentSet {
    pub(crate) kind: TangentKind,
    pub(crate) directions: Vec<([f64; 4], Vector3)>,
}

/// A raw traced branch before topology post-processing.
#[derive(Clone, Debug)]
pub(crate) struct RawBranch {
    pub(crate) nodes: Vec<TraceNode>,
    pub(crate) closed: bool,
    pub(crate) start_stop: StopKind,
    pub(crate) end_stop: StopKind,
    /// Interior singular samples crossed while tracing this branch.
    pub(crate) singular_nodes: Vec<TraceNode>,
}

#[derive(Clone, Debug)]
pub(crate) enum SeedOutcome {
    Branch(RawBranch),
    SingularBranches(Point3, [f64; 4], Vec<RawBranch>),
    Isolated(Point3, [f64; 4]),
    Singular(Point3, [f64; 4]),
    Failed,
}

pub(crate) struct Tracer<'a> {
    pub(crate) surface_a: &'a PreparedSurface,
    pub(crate) surface_b: &'a PreparedSurface,
    pub(crate) tolerance: f64,
    pub(crate) scale: f64,
}

impl<'a> Tracer<'a> {
    pub(crate) fn new(
        surface_a: &'a PreparedSurface,
        surface_b: &'a PreparedSurface,
        tolerance: f64,
        scale: f64,
    ) -> Self {
        Self {
            surface_a,
            surface_b,
            tolerance,
            scale,
        }
    }

    fn normalize_state(&self, state: [f64; 4]) -> [f64; 4] {
        let a = self.surface_a.clamp(Point2::new(state[0], state[1]));
        let b = self.surface_b.clamp(Point2::new(state[2], state[3]));
        [a.x, a.y, b.x, b.y]
    }

    fn eval_pair(&self, state: [f64; 4]) -> (SurfaceJet, SurfaceJet) {
        let state = self.normalize_state(state);
        (
            self.surface_a
                .evaluate_first(Point2::new(state[0], state[1])),
            self.surface_b
                .evaluate_first(Point2::new(state[2], state[3])),
        )
    }

    fn eval_pair_full(&self, state: [f64; 4]) -> (SurfaceJet, SurfaceJet) {
        let state = self.normalize_state(state);
        (
            self.surface_a.evaluate(Point2::new(state[0], state[1])),
            self.surface_b.evaluate(Point2::new(state[2], state[3])),
        )
    }

    fn residual(&self, state: [f64; 4]) -> f64 {
        let state = self.normalize_state(state);
        let a = self.surface_a.point_at(Point2::new(state[0], state[1]));
        let b = self.surface_b.point_at(Point2::new(state[2], state[3]));
        a.distance(b)
    }

    pub(crate) fn normal_sin_at(&self, state: [f64; 4]) -> f64 {
        let (a, b) = self.eval_pair(state);
        let n1 = a.du.cross(a.dv);
        let n2 = b.du.cross(b.dv);
        let scale = n1.magnitude() * n2.magnitude();
        if scale <= 1.0e-30 {
            0.0
        } else {
            n1.cross(n2).magnitude() / scale
        }
    }

    // WHAT/WHY: Probe tangent directions to reject isolated tangential contacts;
    // coincident patches wider than the probe remain a heuristic approximation.
    pub(crate) fn is_coincident_state(&self, state: [f64; 4], tolerance: f64) -> bool {
        let state = self.normalize_state(state);
        let (a, b) = self.eval_pair_full(state);
        let normal_a = a.du.cross(a.dv);
        let normal_b = b.du.cross(b.dv);
        let normal_scale = normal_a.magnitude() * normal_b.magnitude();
        if normal_scale <= 1.0e-30 || normal_a.cross(normal_b).magnitude() > 1.0e-4 * normal_scale {
            return false;
        }
        let normal = normal_a / normal_a.magnitude();
        let helper = if normal.x.abs() < 0.8 {
            Vector3::unit_x()
        } else {
            Vector3::unit_y()
        };
        let e1 = normal.cross(helper).normalize();
        let e2 = normal.cross(e1);
        let diagonal_a = (e1 + e2).normalize();
        let diagonal_b = (e1 - e2).normalize();
        let probe = (self.scale * 1.0e-2).max(1.0e-4);
        let mut validated_directions = 0_usize;
        for direction in [e1, e2, diagonal_a, diagonal_b] {
            let Some(da) = surface_tangent_parameters(&a, direction) else {
                continue;
            };
            let mut tested = false;
            let mut lies_on_b = false;
            let mut rejected_interior = false;
            for sign in [1.0, -1.0] {
                let target_parameter = Point2::new(
                    state[0] + sign * da[0] * probe,
                    state[1] + sign * da[1] * probe,
                );
                let in_domain = (self.surface_a.periodic_u
                    || target_parameter.x >= self.surface_a.domain.u.0
                        && target_parameter.x <= self.surface_a.domain.u.1)
                    && (self.surface_a.periodic_v
                        || target_parameter.y >= self.surface_a.domain.v.0
                            && target_parameter.y <= self.surface_a.domain.v.1);
                if !in_domain {
                    continue;
                }
                tested = true;
                let target = self.surface_a.point_at(target_parameter);
                let (closest, distance) = self
                    .closest_parameter_on_b(target, Point2::new(state[2], state[3]))
                    .unwrap_or((Point2::new(state[2], state[3]), f64::INFINITY));
                if distance <= tolerance {
                    lies_on_b = true;
                    break;
                }
                let boundary_epsilon = 1.0e-9
                    * ((self.surface_b.domain.u.1 - self.surface_b.domain.u.0)
                        + (self.surface_b.domain.v.1 - self.surface_b.domain.v.0))
                        .max(1.0);
                if !self.surface_b.on_boundary(closest, boundary_epsilon) {
                    rejected_interior = true;
                }
            }
            if tested {
                if lies_on_b {
                    validated_directions += 1;
                } else if rejected_interior {
                    return false;
                }
            }
        }
        validated_directions >= 2
    }

    pub(crate) fn refine_state(&self, state: [f64; 4]) -> Option<[f64; 4]> {
        self.minimize_distance(self.normalize_state(state), self.tolerance)
    }

    pub(crate) fn intersection_node(&self, state: [f64; 4]) -> TraceNode {
        self.node(state)
    }

    fn surface_on_trim_boundary(&self, surface: &PreparedSurface, uv: Point2) -> bool {
        let tolerance = 1.0e-5;
        let (u0, u1) = surface.domain.u;
        let (v0, v1) = surface.domain.v;
        if !surface.periodic_u {
            if (uv.x - u0).abs() <= tolerance && !surface.boundary_is_point(true, false) {
                return true;
            }
            if (uv.x - u1).abs() <= tolerance && !surface.boundary_is_point(true, true) {
                return true;
            }
        }
        if !surface.periodic_v {
            if (uv.y - v0).abs() <= tolerance && !surface.boundary_is_point(false, false) {
                return true;
            }
            if (uv.y - v1).abs() <= tolerance && !surface.boundary_is_point(false, true) {
                return true;
            }
        }
        false
    }

    pub(crate) fn node_on_trim_boundary(&self, node: &TraceNode) -> bool {
        self.surface_on_trim_boundary(self.surface_a, node.uv_a)
            || self.surface_on_trim_boundary(self.surface_b, node.uv_b)
    }

    fn surface_on_collapsed_boundary(&self, surface: &PreparedSurface, uv: Point2) -> bool {
        let tolerance = 1.0e-5;
        let (u0, u1) = surface.domain.u;
        let (v0, v1) = surface.domain.v;
        (!surface.periodic_u
            && ((uv.x - u0).abs() <= tolerance && surface.boundary_is_point(true, false)
                || (uv.x - u1).abs() <= tolerance && surface.boundary_is_point(true, true)))
            || (!surface.periodic_v
                && ((uv.y - v0).abs() <= tolerance && surface.boundary_is_point(false, false)
                    || (uv.y - v1).abs() <= tolerance && surface.boundary_is_point(false, true)))
    }

    pub(crate) fn uv_on_collapsed_boundary(&self, uv_a: Point2, uv_b: Point2) -> bool {
        self.surface_on_collapsed_boundary(self.surface_a, uv_a)
            || self.surface_on_collapsed_boundary(self.surface_b, uv_b)
    }

    pub(crate) fn trace_seed(&self, state: [f64; 4], cell_size: f64) -> SeedOutcome {
        let normalized = self.normalize_state(state);
        // Polish seeds that sit above the trace band; tangential contacts
        // otherwise sit on a tolerance contour around the contact.
        let seed_state = if self.residual(normalized) <= self.tolerance {
            normalized
        } else {
            let Some(refined) = self.minimize_distance(normalized, self.tolerance) else {
                return SeedOutcome::Failed;
            };
            refined
        };
        let head = self.tangent_set(seed_state);
        if head.kind == TangentKind::DegenerateNormal {
            return SeedOutcome::Failed;
        }
        let current_state = seed_state;
        let first_direction = if head.directions.len() == 1 {
            Some(head.directions[0])
        } else if head.directions.is_empty() && head.kind == TangentKind::Degenerate {
            self.scan_degenerate_tangent(current_state)
        } else {
            None
        };
        if first_direction.is_none() {
            let a = self.node(current_state);
            if head.directions.len() == 2 {
                let hmax = self.scale / 120.0;
                let min_h = (self.scale * 1.0e-10)
                    .max(self.tolerance * 0.05)
                    .max(1.0e-15);
                let h0 = (cell_size * 0.25).clamp(min_h * 4.0, hmax);
                let mut traced = Vec::with_capacity(4);
                for &(dir, sp) in &head.directions {
                    for sign in [1.0_f64, -1.0_f64] {
                        let d = dir.map(|v| v * sign);
                        let s = sp * sign;
                        if let Some(run) =
                            self.trace_direction(current_state, d, s, h0, min_h, hmax)
                            && run.nodes.len() >= 2
                        {
                            traced.push(RawBranch {
                                nodes: run.nodes,
                                closed: run.closed,
                                start_stop: StopKind::Singular(a.point),
                                end_stop: run.stop,
                                singular_nodes: run.singular_nodes,
                            });
                        }
                    }
                }
                if !traced.is_empty() {
                    return SeedOutcome::SingularBranches(a.point, current_state, traced);
                }
            }
            if head.kind == TangentKind::Definite {
                return SeedOutcome::Isolated(a.point, current_state);
            }
            return SeedOutcome::Singular(a.point, current_state);
        }
        let (direction, spatial) = first_direction.unwrap_or(([0.0; 4], Vector3::zero()));
        let seed_state = current_state;
        let hmax = self.scale / 120.0;
        let min_h = (self.scale * 1.0e-10)
            .max(self.tolerance * 0.05)
            .max(1.0e-15);
        let h0 = (cell_size * 0.25).clamp(min_h * 4.0, hmax);
        let forward = self.trace_direction(seed_state, direction, spatial, h0, min_h, hmax);
        if let Some(forward) = forward.as_ref()
            && forward.closed
        {
            return SeedOutcome::Branch(RawBranch {
                nodes: forward.nodes.clone(),
                closed: true,
                start_stop: StopKind::None,
                end_stop: StopKind::None,
                singular_nodes: forward.singular_nodes.clone(),
            });
        }
        let backward = self.trace_direction(
            seed_state,
            [-direction[0], -direction[1], -direction[2], -direction[3]],
            -spatial,
            h0,
            min_h,
            hmax,
        );
        if let Some(backward) = backward.as_ref()
            && backward.closed
        {
            let nodes = backward.nodes.iter().rev().copied().collect();
            return SeedOutcome::Branch(RawBranch {
                nodes,
                closed: true,
                start_stop: StopKind::None,
                end_stop: StopKind::None,
                singular_nodes: backward.singular_nodes.clone(),
            });
        }
        let (Some(forward), Some(backward)) = (forward, backward) else {
            return SeedOutcome::Failed;
        };
        if forward.nodes.len() <= 1 && backward.nodes.len() <= 1 {
            // A root that cannot advance in either direction is an isolated
            // tangential contact rather than a failed trace.
            let (a, _) = self.eval_pair(seed_state);
            return SeedOutcome::Isolated(a.point, seed_state);
        }
        let mut nodes: Vec<TraceNode> = backward
            .nodes
            .iter()
            .skip(1)
            .rev()
            .copied()
            .chain(forward.nodes.iter().copied())
            .collect();
        if nodes.len() < 2 {
            let (a, _) = self.eval_pair(seed_state);
            return SeedOutcome::Isolated(a.point, seed_state);
        }
        let _ = &mut nodes;
        let mut singular_nodes = forward.singular_nodes;
        singular_nodes.extend(backward.singular_nodes);
        SeedOutcome::Branch(RawBranch {
            nodes,
            closed: false,
            start_stop: backward.stop,
            end_stop: forward.stop,
            singular_nodes,
        })
    }

    fn trace_direction(
        &self,
        seed_state: [f64; 4],
        seed_direction: [f64; 4],
        seed_spatial: Vector3,
        initial_h: f64,
        min_h: f64,
        hmax: f64,
    ) -> Option<DirectionTrace> {
        let mut state = seed_state;
        let mut direction = seed_direction;
        let mut spatial = seed_spatial;
        let mut h = initial_h;
        let mut nodes = vec![self.node(state)];
        let mut singular_nodes = Vec::new();
        let start_state = state;
        let start_point = nodes[0].point;
        loop {
            if nodes.len() >= MAX_TRACE_STEPS {
                return Some(DirectionTrace {
                    nodes,
                    closed: false,
                    stop: StopKind::Budget,
                    singular_nodes,
                });
            }
            let Some(adjusted_direction) = self.grazing_boundary_direction(state, direction) else {
                return Some(DirectionTrace {
                    nodes,
                    closed: false,
                    stop: StopKind::Boundary,
                    singular_nodes,
                });
            };
            let limit = self.boundary_limit(state, adjusted_direction);
            if let Some(limit) = limit
                && limit <= min_h
            {
                return Some(DirectionTrace {
                    nodes,
                    closed: false,
                    stop: StopKind::Boundary,
                    singular_nodes,
                });
            }
            let attempt_limit = limit.map_or(h, |value| value.min(h));
            let mut step_h = attempt_limit.max(min_h);
            if let Some(limit) = limit
                && limit < h * 0.25
                && limit > min_h
            {
                step_h = limit;
            }
            let mut attempts = 0;
            let accepted = loop {
                attempts += 1;
                if attempts > MAX_STEP_RETRIES || step_h < min_h {
                    return Some(DirectionTrace {
                        nodes,
                        closed: false,
                        stop: StopKind::Stall,
                        singular_nodes,
                    });
                }
                let predictor = std::array::from_fn(|i| state[i] + step_h * adjusted_direction[i]);
                let predicted = self.normalize_state(predictor);
                let transverse = self.is_transverse(state);
                let corrected = if transverse {
                    self.correct_transverse(predicted, adjusted_direction)
                        .or_else(|| self.minimize_distance(predicted, self.tolerance))
                } else {
                    self.minimize_distance(predicted, self.tolerance)
                };
                let Some(candidate) = corrected else {
                    step_h *= 0.5;
                    continue;
                };
                if self.residual(candidate) > self.tolerance {
                    step_h *= 0.5;
                    continue;
                }
                let next_tangent = self.tangent_set(candidate);
                let mut crossed_singular = false;
                let next_pair = if next_tangent.directions.len() == 1 {
                    Some(next_tangent.directions[0])
                } else if next_tangent.directions.len() > 1 {
                    // At a tangential node keep the branch tangent closest to
                    // the incoming direction; the node itself is reported as
                    // a singular point while the branch continues smoothly.
                    crossed_singular = true;
                    next_tangent
                        .directions
                        .iter()
                        .copied()
                        .max_by(|left, right| left.1.dot(spatial).total_cmp(&right.1.dot(spatial)))
                } else if next_tangent.kind == TangentKind::DegenerateNormal {
                    // Parameter-degenerate poles continue along the incoming
                    // spatial tangent instead of splitting the branch.
                    Some((direction, spatial))
                } else if next_tangent.kind == TangentKind::Degenerate {
                    self.recover_tangent(candidate, spatial)
                        .or_else(|| self.scan_degenerate_tangent(candidate))
                } else if next_tangent.kind == TangentKind::Tangential {
                    Some((direction, spatial))
                } else {
                    None
                };
                let Some((mut next_direction, mut next_spatial)) = next_pair else {
                    let node = self.node(candidate);
                    nodes.push(node);
                    return Some(DirectionTrace {
                        nodes,
                        closed: false,
                        stop: StopKind::Singular(node.point),
                        singular_nodes,
                    });
                };
                if next_spatial.dot(spatial) < 0.0 {
                    next_direction = next_direction.map(|value| -value);
                    next_spatial = -next_spatial;
                }
                if crossed_singular {
                    singular_nodes.push(self.node(candidate));
                }
                let angle = spatial.dot(next_spatial).clamp(-1.0, 1.0).acos();
                if angle > MAX_ANGLE && step_h > min_h {
                    step_h *= 0.5;
                    continue;
                }
                let moved = self.node(candidate).point.distance(self.node(state).point);
                if moved > step_h.max(self.scale * 0.1) * 4.0 + self.tolerance {
                    step_h *= 0.5;
                    continue;
                }
                break (candidate, next_direction, next_spatial, angle, step_h);
            };
            let (candidate, next_direction, next_spatial, angle, used_h) = accepted;
            let node = self.node(candidate);
            let param_distance = state_distance(start_state, candidate);
            let state_step = used_h
                * direction
                    .iter()
                    .map(|value| value * value)
                    .sum::<f64>()
                    .sqrt()
                    .max(1.0e-12);
            if nodes.len() > 4
                && node.point.distance(start_point) <= (used_h * 0.9).max(self.tolerance * 4.0)
                && param_distance <= state_step * 6.0 + 1.0e-12
                && next_spatial.dot(seed_spatial) > 0.5
            {
                return Some(DirectionTrace {
                    nodes,
                    closed: true,
                    stop: StopKind::None,
                    singular_nodes,
                });
            }
            let boundary_hit =
                self.is_boundary(node.state) && self.points_outward(node.state, adjusted_direction);
            nodes.push(node);
            state = candidate;
            direction = next_direction;
            spatial = next_spatial;
            if boundary_hit {
                return Some(DirectionTrace {
                    nodes,
                    closed: false,
                    stop: StopKind::Boundary,
                    singular_nodes,
                });
            }
            if angle < MAX_ANGLE * 0.25 {
                h = (used_h * 1.45).min(hmax);
            } else if angle > MAX_ANGLE * 0.65 {
                h = (used_h * 0.7).max(min_h);
            } else {
                h = used_h;
            }
        }
    }

    fn node(&self, state: [f64; 4]) -> TraceNode {
        let state = self.normalize_state(state);
        let (a, _) = self.eval_pair(state);
        TraceNode {
            state,
            point: a.point,
            uv_a: Point2::new(state[0], state[1]),
            uv_b: Point2::new(state[2], state[3]),
        }
    }

    fn grazing_boundary_direction(&self, state: [f64; 4], direction: [f64; 4]) -> Option<[f64; 4]> {
        let (a, b) = self.eval_pair(state);
        let speeds = [
            a.du.magnitude(),
            a.dv.magnitude(),
            b.du.magnitude(),
            b.dv.magnitude(),
        ];
        let total_a = (speeds[0] * direction[0]).abs() + (speeds[1] * direction[1]).abs();
        let total_b = (speeds[2] * direction[2]).abs() + (speeds[3] * direction[3]).abs();
        let mut adjusted = direction;
        let tolerance = 1.0e-9;
        for (index, (domain, periodic, total)) in [
            (self.surface_a.domain.u, self.surface_a.periodic_u, total_a),
            (self.surface_a.domain.v, self.surface_a.periodic_v, total_a),
            (self.surface_b.domain.u, self.surface_b.periodic_u, total_b),
            (self.surface_b.domain.v, self.surface_b.periodic_v, total_b),
        ]
        .into_iter()
        .enumerate()
        {
            if periodic {
                continue;
            }
            let value = state[index];
            let outward = (value <= domain.0 + tolerance && direction[index] < 0.0)
                || (value >= domain.1 - tolerance && direction[index] > 0.0);
            if !outward {
                continue;
            }
            let ratio = (speeds[index] * direction[index]).abs() / total.max(1.0e-30);
            if ratio <= 0.05 {
                adjusted[index] = 0.0;
            }
        }
        if adjusted.iter().all(|value| value.abs() <= 1.0e-15) {
            None
        } else {
            Some(adjusted)
        }
    }

    fn boundary_limit(&self, state: [f64; 4], direction: [f64; 4]) -> Option<f64> {
        let mut limit: Option<f64> = None;
        for (index, (domain, periodic)) in [
            (self.surface_a.domain.u, self.surface_a.periodic_u),
            (self.surface_a.domain.v, self.surface_a.periodic_v),
            (self.surface_b.domain.u, self.surface_b.periodic_u),
            (self.surface_b.domain.v, self.surface_b.periodic_v),
        ]
        .into_iter()
        .enumerate()
        {
            if periodic {
                continue;
            }
            let d = direction[index];
            if d > 1.0e-15 {
                let candidate = (domain.1 - state[index]) / d;
                limit = Some(limit.map_or(candidate, |current: f64| current.min(candidate)));
            } else if d < -1.0e-15 {
                let candidate = (domain.0 - state[index]) / d;
                limit = Some(limit.map_or(candidate, |current: f64| current.min(candidate)));
            }
        }
        limit.filter(|value| value.is_finite())
    }

    fn is_boundary(&self, state: [f64; 4]) -> bool {
        let tolerance = 1.0e-10;
        self.surface_a
            .on_boundary(Point2::new(state[0], state[1]), tolerance)
            || self
                .surface_b
                .on_boundary(Point2::new(state[2], state[3]), tolerance)
    }

    fn points_outward(&self, state: [f64; 4], direction: [f64; 4]) -> bool {
        let tolerance = 1.0e-12;
        for (index, (domain, periodic)) in [
            (self.surface_a.domain.u, self.surface_a.periodic_u),
            (self.surface_a.domain.v, self.surface_a.periodic_v),
            (self.surface_b.domain.u, self.surface_b.periodic_u),
            (self.surface_b.domain.v, self.surface_b.periodic_v),
        ]
        .into_iter()
        .enumerate()
        {
            if periodic {
                continue;
            }
            if state[index] <= domain.0 + tolerance && direction[index] < -1.0e-12 {
                return true;
            }
            if state[index] >= domain.1 - tolerance && direction[index] > 1.0e-12 {
                return true;
            }
        }
        false
    }

    fn is_transverse(&self, state: [f64; 4]) -> bool {
        let tangent = self.tangent_set(state);
        tangent.kind == TangentKind::Transverse
    }

    fn correct_transverse(&self, predicted: [f64; 4], gauge: [f64; 4]) -> Option<[f64; 4]> {
        let mut state = predicted;
        let mut previous_cost = self.residual(state);
        let refine_tolerance = (self.tolerance * 1.0e-5).max(1.0e-15);
        for _ in 0..20 {
            let (a, b) = self.eval_pair(state);
            let residual = a.point - b.point;
            let magnitude = residual.magnitude();
            if magnitude <= refine_tolerance {
                return Some(state);
            }
            if magnitude > previous_cost * 1.5 + self.tolerance {
                return None;
            }
            let jacobian = jacobian(&a, &b);
            let delta =
                solve_gauge_system(&jacobian, gauge, [residual.x, residual.y, residual.z], 0.0)?;
            let candidate = self.normalize_state(std::array::from_fn(|i| state[i] + delta[i]));
            let candidate_cost = self.residual(candidate);
            if candidate_cost < magnitude || candidate_cost <= refine_tolerance {
                previous_cost = candidate_cost;
                state = candidate;
            } else {
                let candidate =
                    self.normalize_state(std::array::from_fn(|i| state[i] + 0.5 * delta[i]));
                let candidate_cost = self.residual(candidate);
                if candidate_cost < magnitude {
                    previous_cost = candidate_cost;
                    state = candidate;
                } else {
                    return None;
                }
            }
        }
        (self.residual(state) <= refine_tolerance.max(self.tolerance * 0.01)).then_some(state)
    }

    fn minimize_distance(&self, start: [f64; 4], tolerance: f64) -> Option<[f64; 4]> {
        let mut state = self.normalize_state(start);
        let target_tolerance = (tolerance * 1.0e-5).max(1.0e-16);
        let target2 = target_tolerance * target_tolerance;
        let mut damping = 1.0e-14;
        for _ in 0..96 {
            let (a, b) = self.eval_pair_full(state);
            let residual = a.point - b.point;
            let residual2 = residual.magnitude2();
            if residual2 <= target2 {
                return Some(state);
            }
            let jacobian = jacobian(&a, &b);
            let mut gradient = [0.0; 4];
            for row in 0..3 {
                for col in 0..4 {
                    gradient[col] += jacobian[row][col] * residual[row];
                }
            }
            let grad_sq = gradient.iter().map(|value| value * value).sum::<f64>();
            if grad_sq <= f64::MIN_POSITIVE {
                break;
            }
            let mut hessian = [[0.0; 4]; 4];
            for row in 0..4 {
                for col in 0..4 {
                    hessian[row][col] = (0..3).map(|k| jacobian[k][row] * jacobian[k][col]).sum();
                }
            }
            let normal = hessian;
            let second = [
                second_derivative(&a, &b, 0),
                second_derivative(&a, &b, 1),
                second_derivative(&a, &b, 2),
            ];
            for component in 0..3 {
                let weight = residual[component];
                if weight == 0.0 {
                    continue;
                }
                for row in 0..4 {
                    for col in 0..4 {
                        hessian[row][col] += weight * second[component][row][col];
                    }
                }
            }
            let mut accepted = false;
            for _ in 0..14 {
                let mut matrix = hessian;
                for i in 0..4 {
                    matrix[i][i] += damping + 1.0e-14 * normal[i][i].max(1.0);
                }
                let rhs = gradient.map(|value| -value);
                let Some(delta) = solve4(matrix, rhs) else {
                    damping *= 10.0;
                    continue;
                };
                let directional = (0..4).map(|i| gradient[i] * delta[i]).sum::<f64>();
                if directional >= 0.0 {
                    damping *= 10.0;
                    continue;
                }
                let mut alpha = 1.0;
                let mut found = false;
                for _ in 0..20 {
                    let candidate =
                        self.normalize_state(std::array::from_fn(|i| state[i] + alpha * delta[i]));
                    let candidate_residual = self.residual(candidate);
                    if candidate_residual < residual.magnitude()
                        || candidate_residual <= target_tolerance
                    {
                        state = candidate;
                        found = true;
                        break;
                    }
                    alpha *= 0.5;
                }
                if found {
                    damping = (damping * 0.25).max(1.0e-30);
                    accepted = true;
                    break;
                }
                damping *= 10.0;
            }
            if !accepted {
                let scale = grad_sq.sqrt();
                let mut improved = false;
                for exponent in 0..24 {
                    let alpha = 1.0e-3 / scale.max(1.0e-30) * 0.5_f64.powi(exponent);
                    let candidate = self
                        .normalize_state(std::array::from_fn(|i| state[i] - alpha * gradient[i]));
                    if self.residual(candidate) < residual.magnitude() {
                        state = candidate;
                        improved = true;
                        break;
                    }
                }
                if !improved {
                    break;
                }
            }
        }
        (self.residual(state) <= tolerance).then_some(state)
    }

    pub(crate) fn tangent_set(&self, state: [f64; 4]) -> TangentSet {
        let (a, b) = self.eval_pair(state);
        let n1 = a.du.cross(a.dv);
        let n2 = b.du.cross(b.dv);
        let n1_mag = n1.magnitude();
        let n2_mag = n2.magnitude();
        let a_mag = a.du.magnitude() * a.dv.magnitude();
        let b_mag = b.du.magnitude() * b.dv.magnitude();
        if n1_mag <= 1.0e-12 * a_mag.max(1.0e-30)
            || n2_mag <= 1.0e-12 * b_mag.max(1.0e-30)
            || n1_mag <= 1.0e-24
            || n2_mag <= 1.0e-24
        {
            return TangentSet {
                kind: TangentKind::DegenerateNormal,
                directions: Vec::new(),
            };
        }
        let cross = n1.cross(n2);
        let sin_angle = cross.magnitude() / (n1_mag * n2_mag);
        if sin_angle > 1.0e-10 {
            let target = cross / cross.magnitude();
            let Some(da) = surface_tangent_parameters(&a, target) else {
                return TangentSet {
                    kind: TangentKind::Degenerate,
                    directions: Vec::new(),
                };
            };
            let Some(db) = surface_tangent_parameters(&b, target) else {
                return TangentSet {
                    kind: TangentKind::Degenerate,
                    directions: Vec::new(),
                };
            };
            let raw = [da[0], da[1], db[0], db[1]];
            if let Some((direction, spatial)) = normalize_direction(raw, &a) {
                return TangentSet {
                    kind: TangentKind::Transverse,
                    directions: vec![(direction, spatial)],
                };
            }
            return TangentSet {
                kind: TangentKind::Degenerate,
                directions: Vec::new(),
            };
        }
        let (a, b) = self.eval_pair_full(state);
        let normal = n1 / n1_mag;
        let helper = if normal.x.abs() < 0.8 {
            Vector3::unit_x()
        } else {
            Vector3::unit_y()
        };
        let e1 = normal.cross(helper).normalize();
        let e2 = normal.cross(e1);
        let quadratic = |w: Vector3| -> Option<f64> {
            let da = surface_tangent_parameters(&a, w)?;
            let db = surface_tangent_parameters(&b, w)?;
            let acc_a =
                a.duu * (da[0] * da[0]) + a.duv * (2.0 * da[0] * da[1]) + a.dvv * (da[1] * da[1]);
            let acc_b =
                b.duu * (db[0] * db[0]) + b.duv * (2.0 * db[0] * db[1]) + b.dvv * (db[1] * db[1]);
            Some(normal.dot(acc_a - acc_b))
        };
        let (Some(q1), Some(q2), Some(q12)) = (quadratic(e1), quadratic(e2), quadratic(e1 + e2))
        else {
            return TangentSet {
                kind: TangentKind::Degenerate,
                directions: Vec::new(),
            };
        };
        let aa = q1;
        let cc = q2;
        let bb = 0.5 * (q12 - q1 - q2);
        let q_scale = aa.abs() + bb.abs() + cc.abs();
        let zero_tolerance = 1.0e-7 * q_scale + 1.0e-12 / self.scale;
        if q_scale <= zero_tolerance {
            return TangentSet {
                kind: TangentKind::Degenerate,
                directions: Vec::new(),
            };
        }
        let det_q = super::singular::det2x2_exact(aa, bb, bb, cc);
        let q_scale = aa.abs() + bb.abs() + cc.abs();
        let eps_det = 1.0e-9 * q_scale * q_scale + 1.0e-24 / (self.scale * self.scale);
        if det_q < -eps_det
            && let Some(dirs_2d) = super::singular::solve_saddle_directions(aa, bb, cc)
        {
            let mut directions = Vec::with_capacity(2);
            for d in dirs_2d {
                let w = e1 * d[0] + e2 * d[1];
                if let Some(parsed) = self.direction_from_spatial(w, &a, &b, &normal, &normal) {
                    directions.push(parsed);
                }
            }
            if !directions.is_empty() {
                return TangentSet {
                    kind: TangentKind::Tangential,
                    directions,
                };
            }
        }
        let theta = 0.5 * (2.0 * bb).atan2(aa - cc);
        let (sin, cos) = theta.sin_cos();
        let v1 = e1 * cos + e2 * sin;
        let v2 = -e1 * sin + e2 * cos;
        let lambda1 = aa * cos * cos + 2.0 * bb * cos * sin + cc * sin * sin;
        let lambda2 = aa * sin * sin - 2.0 * bb * sin * cos + cc * cos * cos;
        let (high, v_high, low, v_low) = if lambda1 >= lambda2 {
            (lambda1, v1, lambda2, v2)
        } else {
            (lambda2, v2, lambda1, v1)
        };
        let eigen_tolerance = 1.0e-7 * (high.abs() + low.abs()).max(1.0e-30) + 1.0e-12 / self.scale;
        if low > eigen_tolerance || high < -eigen_tolerance {
            return TangentSet {
                kind: TangentKind::Definite,
                directions: Vec::new(),
            };
        }
        let mut directions = Vec::new();
        if high > eigen_tolerance && low < -eigen_tolerance {
            let a_coeff = (-low).sqrt();
            let b_coeff = high.sqrt();
            for sign in [1.0, -1.0] {
                let w = v_high * a_coeff + v_low * (b_coeff * sign);
                if let Some(parsed) = self.direction_from_spatial(w, &a, &b, &normal, &normal) {
                    directions.push(parsed);
                }
            }
        } else if high > eigen_tolerance && low.abs() <= eigen_tolerance {
            if let Some(parsed) = self.direction_from_spatial(v_low, &a, &b, &normal, &normal) {
                directions.push(parsed);
            }
        } else if low < -eigen_tolerance && high.abs() <= eigen_tolerance {
            if let Some(parsed) = self.direction_from_spatial(v_high, &a, &b, &normal, &normal) {
                directions.push(parsed);
            }
        } else if high.abs() <= eigen_tolerance && low.abs() <= eigen_tolerance {
            return TangentSet {
                kind: TangentKind::Degenerate,
                directions: Vec::new(),
            };
        }
        if directions.is_empty() {
            TangentSet {
                kind: TangentKind::Degenerate,
                directions: Vec::new(),
            }
        } else {
            TangentSet {
                kind: TangentKind::Tangential,
                directions,
            }
        }
    }

    fn direction_from_spatial(
        &self,
        w: Vector3,
        a: &SurfaceJet,
        b: &SurfaceJet,
        _normal_a: &Vector3,
        _normal_b: &Vector3,
    ) -> Option<([f64; 4], Vector3)> {
        let length = w.magnitude();
        if length <= 1.0e-15 {
            return None;
        }
        let unit = w / length;
        let da = surface_tangent_parameters(a, unit)?;
        let db = surface_tangent_parameters(b, unit)?;
        let raw = [da[0], da[1], db[0], db[1]];
        normalize_direction(raw, a)
    }

    fn recover_tangent(
        &self,
        state: [f64; 4],
        previous_spatial: Vector3,
    ) -> Option<([f64; 4], Vector3)> {
        let (a, b) = self.eval_pair_full(state);
        let normal = a.du.cross(a.dv);
        if normal.magnitude2() <= 1.0e-30 {
            return None;
        }
        let normal = normal.normalize();
        let projected = previous_spatial - normal * previous_spatial.dot(normal);
        if projected.magnitude2() <= 1.0e-30 {
            return None;
        }
        self.direction_from_spatial(projected, &a, &b, &normal, &normal)
    }

    fn scan_degenerate_tangent(&self, state: [f64; 4]) -> Option<([f64; 4], Vector3)> {
        let (a0, _) = self.eval_pair_full(state);
        let normal = a0.du.cross(a0.dv);
        if normal.magnitude2() <= 1.0e-30 {
            return None;
        }
        let normal = normal.normalize();
        let helper = if normal.x.abs() < 0.8 {
            Vector3::unit_x()
        } else {
            Vector3::unit_y()
        };
        let e1 = normal.cross(helper).normalize();
        let e2 = normal.cross(e1);
        let delta = self.scale * 0.01;
        let residual_at = |angle: f64| -> f64 {
            let w = e1 * angle.cos() + e2 * angle.sin();
            self.directional_separation(state, w, delta)
                .unwrap_or(f64::INFINITY)
        };
        let sample_count = 48;
        let mut best_index = 0;
        let mut best_value = f64::INFINITY;
        let mut max_value = 0.0_f64;
        for index in 0..sample_count {
            let angle = std::f64::consts::TAU * index as f64 / sample_count as f64;
            let value = residual_at(angle);
            if value < best_value {
                best_value = value;
                best_index = index;
            }
            if value.is_finite() {
                max_value = max_value.max(value);
            }
        }
        if !best_value.is_finite() || max_value <= self.tolerance * 100.0 {
            return None;
        }
        if best_value > max_value * 0.1 && best_value > self.tolerance * 100.0 {
            return None;
        }
        let step = std::f64::consts::TAU / sample_count as f64;
        let mut lo = std::f64::consts::TAU * best_index as f64 / sample_count as f64 - step;
        let mut hi = lo + 2.0 * step;
        for _ in 0..28 {
            let m1 = lo + (hi - lo) / 3.0;
            let m2 = hi - (hi - lo) / 3.0;
            if residual_at(m1) <= residual_at(m2) {
                hi = m2;
            } else {
                lo = m1;
            }
        }
        let angle = 0.5 * (lo + hi);
        let w = e1 * angle.cos() + e2 * angle.sin();
        let (a, b) = self.eval_pair_full(state);
        self.direction_from_spatial(w, &a, &b, &normal, &normal)
    }

    fn directional_separation(&self, state: [f64; 4], w: Vector3, delta: f64) -> Option<f64> {
        let (a, b) = self.eval_pair_full(state);
        let da = surface_tangent_parameters(&a, w)?;
        let db = surface_tangent_parameters(&b, w)?;
        let pa = Point2::new(state[0] + da[0] * delta, state[1] + da[1] * delta);
        let pb = Point2::new(state[2] + db[0] * delta, state[3] + db[1] * delta);
        let target = self.surface_a.point_at(pa);
        let (_, distance) = self.closest_parameter_on_b(target, pb)?;
        Some(distance)
    }

    fn closest_parameter_on_b(&self, target: Point3, start: Point2) -> Option<(Point2, f64)> {
        let mut x = self.surface_b.clamp(start);
        let mut best = self.surface_b.point_at(x).distance(target);
        for _ in 0..20 {
            let jet = self.surface_b.evaluate_first(x);
            let delta = jet.point - target;
            let distance = delta.magnitude();
            if distance <= 1.0e-15 {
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
            let det = normal[0][0] * normal[1][1] - normal[0][1] * normal[1][0];
            let scale = normal[0][0].max(normal[1][1]).max(1.0e-30);
            if det <= 1.0e-20 * scale * scale {
                break;
            }
            let step = [
                (rhs[0] * normal[1][1] - normal[0][1] * rhs[1]) / det,
                (normal[0][0] * rhs[1] - rhs[0] * normal[1][0]) / det,
            ];
            let candidate = self
                .surface_b
                .clamp(Point2::new(x.x + step[0], x.y + step[1]));
            let candidate_distance = self.surface_b.point_at(candidate).distance(target);
            if candidate_distance < distance {
                x = candidate;
                best = best.min(candidate_distance);
            } else {
                break;
            }
        }
        let final_distance = self.surface_b.point_at(x).distance(target);
        Some((x, best.min(final_distance)))
    }
}

#[derive(Clone, Debug)]
struct DirectionTrace {
    nodes: Vec<TraceNode>,
    closed: bool,
    stop: StopKind,
    singular_nodes: Vec<TraceNode>,
}

fn state_distance(a: [f64; 4], b: [f64; 4]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

fn jacobian(a: &SurfaceJet, b: &SurfaceJet) -> [[f64; 4]; 3] {
    [
        [a.du.x, a.dv.x, -b.du.x, -b.dv.x],
        [a.du.y, a.dv.y, -b.du.y, -b.dv.y],
        [a.du.z, a.dv.z, -b.du.z, -b.dv.z],
    ]
}

fn second_derivative(a: &SurfaceJet, b: &SurfaceJet, component: usize) -> [[f64; 4]; 4] {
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

fn surface_tangent_parameters(jet: &SurfaceJet, w: Vector3) -> Option<[f64; 2]> {
    let g00 = jet.du.dot(jet.du);
    let g01 = jet.du.dot(jet.dv);
    let g11 = jet.dv.dot(jet.dv);
    let det = g00 * g11 - g01 * g01;
    let scale = g00.max(g11);
    if det <= 1.0e-24 * scale * scale || det <= 0.0 {
        return None;
    }
    let r0 = w.dot(jet.du);
    let r1 = w.dot(jet.dv);
    let du = (r0 * g11 - g01 * r1) / det;
    let dv = (g00 * r1 - g01 * r0) / det;
    (du.is_finite() && dv.is_finite()).then_some([du, dv])
}

fn normalize_direction(raw: [f64; 4], a: &SurfaceJet) -> Option<([f64; 4], Vector3)> {
    let spatial = a.du * raw[0] + a.dv * raw[1];
    let length = spatial.magnitude();
    if length <= 1.0e-14 || !length.is_finite() {
        return None;
    }
    let direction = raw.map(|value| value / length);
    Some((direction, spatial / length))
}
