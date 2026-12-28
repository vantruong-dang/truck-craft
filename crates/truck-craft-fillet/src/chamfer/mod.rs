//! General chamfer engine supporting symmetric, two-distance, and distance-angle chamfers.
//!
//! Dispatches purely from local surface geometry without shape hardcoding:
//! - Straight edge between two planar faces: exact analytic planar chamfer face.
//! - Coaxial circular edge between two surfaces of revolution: exact analytic
//!   conical frustum obtained by meridian arc-length trimming and meridian SSI.
//! - General curved edge: ruled surface between offset contact curves (with
//!   normal-angle ray-surface SSI for `DistanceAngle`).
//!
//! Multiple edges meeting at a convex degree-three corner are resolved
//! simultaneously by intersecting the three chamfer planes.

mod analytic;
mod corner;

use truck_craft_geometry::prelude::{EuclideanSpace, InnerSpace, Point3, Vector4};
use truck_craft_topology::shell::ShellCondition;

use crate::HashSet;
use crate::convert::{FilletableCurve, FilletableSurface, convert_shell_in, convert_shell_out};
use crate::error::FilletError;
use crate::types::{EdgeId, Shell, VertexId};

/// Specification for a chamfer operation on selected edges.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ChamferSpec {
    /// Symmetric chamfer with equal setback distance `d` on both adjacent faces.
    Symmetric(f64),
    /// Two-distance chamfer with setback `d1` on the first adjacent face and `d2` on the second.
    TwoDistances {
        /// Setback distance along the first adjacent face.
        d1: f64,
        /// Setback distance along the second adjacent face.
        d2: f64,
    },
    /// Distance-angle chamfer trimming `distance` along the first adjacent face
    /// and slanting at `angle_rad` relative to the first face's tangent plane
    /// until intersecting the second adjacent face.
    DistanceAngle {
        /// Setback distance along the first adjacent face.
        distance: f64,
        /// Chamfer angle in radians measured from the first face's tangent plane, in `(0, pi/2)`.
        angle_rad: f64,
    },
}

impl ChamferSpec {
    /// Validates that distances are finite and positive and angles are in `(0, pi/2)`.
    pub(crate) fn validate(self) -> Result<(), FilletError> {
        match self {
            Self::Symmetric(d) => {
                if !d.is_finite() || d <= 0.0 {
                    return Err(FilletError::GeometryFailed {
                        context: "chamfer distance must be finite and positive",
                    });
                }
            }
            Self::TwoDistances { d1, d2 } => {
                if !d1.is_finite() || d1 <= 0.0 || !d2.is_finite() || d2 <= 0.0 {
                    return Err(FilletError::GeometryFailed {
                        context: "chamfer distances must be finite and positive",
                    });
                }
            }
            Self::DistanceAngle {
                distance,
                angle_rad,
            } => {
                if !distance.is_finite() || distance <= 0.0 {
                    return Err(FilletError::GeometryFailed {
                        context: "chamfer distance must be finite and positive",
                    });
                }
                if !angle_rad.is_finite()
                    || angle_rad <= 0.0
                    || angle_rad >= std::f64::consts::FRAC_PI_2
                {
                    return Err(FilletError::GeometryFailed {
                        context: "chamfer angle must be strictly between 0 and pi/2 radians",
                    });
                }
            }
        }
        Ok(())
    }

    /// Returns `(d1, d2)` for symmetric/two-distance specs, or `None` for distance-angle.
    #[allow(dead_code)]
    pub(crate) fn distances(self) -> Option<(f64, f64)> {
        match self {
            Self::Symmetric(d) => Some((d, d)),
            Self::TwoDistances { d1, d2 } => Some((d1, d2)),
            Self::DistanceAngle { .. } => None,
        }
    }
}

/// Applies a chamfer specification to the selected edges of an internal NURBS [`Shell`].
///
/// Fails closed if any edge is non-manifold, the chamfer exceeds local face or
/// edge extents, or the resulting shell is not closed when the input was closed.
pub fn chamfer_shell(
    shell: &mut Shell,
    edge_ids: &[EdgeId],
    spec: ChamferSpec,
) -> Result<(), FilletError> {
    spec.validate()?;
    if edge_ids.is_empty() {
        return Err(FilletError::NoFilletApplied);
    }

    let original_shell = shell.clone();
    let input_was_closed = shell.shell_condition() == ShellCondition::Closed;
    let (input_open, _) = shell_edge_incidence(shell);

    // Validate edges exist and are manifold.
    let edge_face_map = build_edge_face_map(shell);
    for &eid in edge_ids {
        let faces = edge_face_map.get(&eid).ok_or(FilletError::EdgeNotFound)?;
        if faces.len() != 2 {
            return Err(FilletError::NonManifoldEdge(faces.len()));
        }
    }

    // Check if 3+ selected edges meet at any vertex (chamfer corner surgery).
    let selected: HashSet<EdgeId> = edge_ids.iter().copied().collect();
    let mut visited = HashSet::<EdgeId>::default();
    let mut per_vertex: rustc_hash::FxHashMap<VertexId, usize> = rustc_hash::FxHashMap::default();
    shell
        .edge_iter()
        .filter(|edge| selected.contains(&edge.id()) && visited.insert(edge.id()))
        .for_each(|edge| {
            let (front, back) = edge.ends();
            *per_vertex.entry(front.id()).or_default() += 1;
            *per_vertex.entry(back.id()).or_default() += 1;
        });

    if per_vertex.values().any(|&count| count >= 3) {
        corner::chamfer_corner_clusters(shell, edge_ids, spec)?;
    } else if analytic::try_chamfer_coaxial_rim_loop(shell, edge_ids, spec)? {
        // Coaxial circular rim loop (2+ arc edges forming a full 360-degree rim)
        // was chamfered analytically in one closed revolution surgery.
    } else if edge_ids.len() == 1 {
        analytic::chamfer_single_edge(shell, edge_ids[0], spec)?;
    } else {
        // Sequential chamfering for non-corner multi-edge chains.
        // Deduplicate preserving deterministic input order.
        let mut seen = HashSet::<EdgeId>::default();
        let ordered: Vec<EdgeId> = edge_ids
            .iter()
            .copied()
            .filter(|eid| seen.insert(*eid))
            .collect();
        for eid in ordered {
            analytic::chamfer_single_edge(shell, eid, spec)?;
        }
    }

    // INVARIANT (WHY): A chamfer result must never leak open boundaries,
    // non-manifold edges, or geometrically inconsistent curves as a silent
    // wrong shell; this mirrors the kernel-spine strict audit inside
    // `truck-craft-fillet` without a circular dependency.
    // Guarded by `stage2b_fillet_chamfer`, `stage2e_curved_fillet`,
    // `stage2g_2b_fillet_chamfer_roots::chamfer_cone_sphere_rim_matrix`, and
    // `stage2g_a2_fillet_perf_and_seal::chained_and_twisted_fillet_seals_silent_wrong`.
    let (result_open, result_non_manifold) = shell_edge_incidence(shell);
    if result_non_manifold > 0
        || (result_open > 0 && (input_was_closed || result_open > input_open))
        || (input_was_closed && shell.shell_condition() != ShellCondition::Closed)
        || !crate::types::shell_is_geometrically_consistent(shell)
    {
        *shell = original_shell;
        return Err(FilletError::GeometryFailed {
            context: "chamfer produced an open, non-manifold, or inconsistent shell",
        });
    }
    Ok(())
}

fn shell_edge_incidence(shell: &Shell) -> (usize, usize) {
    let mut incidences: rustc_hash::FxHashMap<EdgeId, (usize, usize)> =
        rustc_hash::FxHashMap::default();
    for edge in shell.edge_iter() {
        let slot = incidences.entry(edge.id()).or_default();
        if edge.orientation() {
            slot.0 += 1;
        } else {
            slot.1 += 1;
        }
    }
    let mut open = 0_usize;
    let mut non_manifold = 0_usize;
    for &(forward, backward) in incidences.values() {
        let total = forward + backward;
        if total == 1 {
            open += 1;
        } else if total > 2 || (total == 2 && (forward == 0 || backward == 0)) {
            non_manifold += 1;
        }
    }
    (open, non_manifold)
}

/// Chamfers the specified edges of a generic [`truck_craft_topology::Solid`].
///
/// Converts the outer boundary shell to internal NURBS representation, runs
/// [`chamfer_shell`], and converts the result back into a [`Solid`](truck_craft_topology::Solid).
pub fn chamfer_edges<C, S>(
    solid: &truck_craft_topology::Solid<Point3, C, S>,
    edges: &[truck_craft_topology::Edge<Point3, C>],
    spec: ChamferSpec,
) -> Result<truck_craft_topology::Solid<Point3, C, S>, FilletError>
where
    C: FilletableCurve,
    S: FilletableSurface,
{
    spec.validate()?;
    let mut boundaries = solid.boundaries().to_vec();
    let Some(outer_shell) = boundaries.first_mut() else {
        return Err(FilletError::NoFilletApplied);
    };
    let (mut internal_shell, internal_edge_ids, originals) = convert_shell_in(outer_shell, edges)?;
    chamfer_shell(&mut internal_shell, &internal_edge_ids, spec)?;
    *outer_shell = convert_shell_out(&internal_shell, &originals)?;
    truck_craft_topology::Solid::try_new(boundaries).map_err(|_| FilletError::GeometryFailed {
        context: "chamfered solid boundary is invalid",
    })
}

/// Chamfers the specified edges of a generic [`truck_craft_topology::Shell`] in place.
pub fn chamfer_edges_shell<C, S>(
    shell: &mut truck_craft_topology::Shell<Point3, C, S>,
    edges: &[truck_craft_topology::Edge<Point3, C>],
    spec: ChamferSpec,
) -> Result<(), FilletError>
where
    C: FilletableCurve,
    S: FilletableSurface,
{
    spec.validate()?;
    let (mut internal_shell, internal_edge_ids, originals) = convert_shell_in(shell, edges)?;
    chamfer_shell(&mut internal_shell, &internal_edge_ids, spec)?;
    *shell = convert_shell_out(&internal_shell, &originals)?;
    Ok(())
}

/// Builds a deterministic map from [`EdgeId`] to incident face indices.
pub(crate) fn build_edge_face_map(
    shell: &Shell,
) -> rustc_hash::FxHashMap<EdgeId, smallvec::SmallVec<[usize; 2]>> {
    let mut map: rustc_hash::FxHashMap<EdgeId, smallvec::SmallVec<[usize; 2]>> =
        rustc_hash::FxHashMap::default();
    for (face_idx, face) in shell.iter().enumerate() {
        for edge in face.edge_iter() {
            let entry = map.entry(edge.id()).or_default();
            if !entry.contains(&face_idx) {
                entry.push(face_idx);
            }
        }
    }
    map
}

/// Checks whether a face's underlying surface is planar within tolerance and
/// returns its unit outward normal if so.
pub(crate) fn planar_face_normal(
    face: &crate::types::Face,
) -> Option<(Point3, truck_craft_geometry::prelude::Vector3)> {
    use truck_craft_traits::{BoundedSurface, ParametricSurface};
    let surface = face.oriented_surface();
    let (u0, u1) = surface.range_tuple().0;
    let (v0, v1) = surface.range_tuple().1;
    let cu = (u0 + u1) * 0.5;
    let cv = (v0 + v1) * 0.5;
    let origin = surface.subs(cu, cv);
    let du = surface.derivative_u(cu, cv);
    let dv = surface.derivative_v(cu, cv);
    let n = du.cross(dv);
    let len = n.magnitude();
    if !(len.is_finite() && len > 1.0e-9) {
        return None;
    }
    let normal = n / len;
    let scale = (u1 - u0)
        .abs()
        .max((v1 - v0).abs())
        .max(origin.to_vec().magnitude())
        .max(1.0);
    for iu in 0..=4 {
        for iv in 0..=4 {
            let u = u0 + (u1 - u0) * iu as f64 / 4.0;
            let v = v0 + (v1 - v0) * iv as f64 / 4.0;
            let pt = surface.subs(u, v);
            let h = normal.dot(pt - origin);
            if h.abs() > 1.0e-5 * scale {
                return None;
            }
        }
    }
    Some((origin, normal))
}

/// Helper for constructing a degree-1 line NURBS curve between two points.
pub(crate) fn line_nurbs_curve(
    a: Point3,
    b: Point3,
) -> truck_craft_geometry::prelude::NurbsCurve<Vector4> {
    use truck_craft_geometry::prelude::{BsplineCurve, KnotVector, NurbsCurve};
    NurbsCurve::new(BsplineCurve::new(
        KnotVector::bezier_knot(1),
        vec![
            Vector4::new(a.x, a.y, a.z, 1.0),
            Vector4::new(b.x, b.y, b.z, 1.0),
        ],
    ))
}

/// Helper for constructing a planar NURBS quad surface from four corners.
pub(crate) fn quad_nurbs_surface(
    p00: Point3,
    p10: Point3,
    p11: Point3,
    p01: Point3,
) -> truck_craft_geometry::prelude::NurbsSurface<Vector4> {
    use truck_craft_geometry::prelude::{BsplineSurface, KnotVector, NurbsSurface};
    let kv = KnotVector::bezier_knot(1);
    NurbsSurface::from(BsplineSurface::new(
        (kv.clone(), kv),
        vec![vec![p00, p01], vec![p10, p11]],
    ))
}
