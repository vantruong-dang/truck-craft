//! Unified analytic offset, thickening and shelling engine.
//!
//! The module provides a single signed-offset core in front of the existing
//! analytic carriers: planes translate, cylinders/spheres/tori change radius,
//! cones shift their apex, and NURBS carriers are refitted from normal-offset
//! samples. Vanishing radii are represented explicitly by
//! [`OffsetSurface::Vanished`], never by inverted surfaces.

use rustc_hash::FxHashMap as HashMap;
use thiserror::Error as ThisError;
use truck_craft_core::tolerance::TOLERANCE;
use truck_craft_geometry::prelude::*;
use truck_craft_geometry::spine::{ComputeBudget, ScratchVec, try_reserve_budgeted};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::{Curve as ModelCurve, Surface as ModelSurface};
use truck_craft_topology::{shell::ShellCondition, *};

use crate::ShellError;
use crate::post_audit::{
    AuditFailure, AuditPolicy, UnauditedSolid, signed_volume_from_triangulated,
    surface_area_from_triangulated, winding_field_defect_from_triangulated,
};
use crate::shelling_rim::{
    SplitChains, SplitMap, build_planar_rim_faces, build_split_chains, detect_rim_crossing,
    expand_wire,
};

// INVARIANT (WHY): Every offset/thickening result must be sealed with the
// strict kernel-spine audit so open boundaries, non-manifold edges,
// T-junctions, geometric inconsistency, or non-positive volume can never leak
// to callers as a silent wrong solid. Guarded by
// `stage2g_1b_audit_and_draft::*` and `post_audit_seal::*`.
fn seal_offset_solid(solid: MSolid) -> OffsetResult<MSolid> {
    UnauditedSolid::new(solid)
        .audit_and_seal(&AuditPolicy::strict())
        .map_err(|failure| {
            OffsetError::InvalidOutput(match failure {
                AuditFailure::OpenBoundary(_) => "offset output has open boundary edges",
                AuditFailure::NonManifold(_) => "offset output has non-manifold edges",
                AuditFailure::TJunction(_) => "offset output has T-junction defects",
                AuditFailure::GeometricInconsistent => {
                    "offset output is not geometrically consistent"
                }
                // INVARIANT (WHY): Edge-surface drift from an offset output
                // must map to a typed invalid-output error instead of leaking
                // as a silent wrong solid. Guarded by
                // `stage2g_3_chaining_acid_audit::chaining_memory_stays_bounded`.
                AuditFailure::EdgeSurfaceDeviation { .. } => {
                    "offset output edge deviates from adjacent face carriers"
                }
                AuditFailure::NonPositiveVolume(_) => {
                    "offset output has non-positive signed volume"
                }
            })
        })
}

fn seal_shell_solid(solid: MSolid) -> ShellResult<MSolid> {
    UnauditedSolid::new(solid)
        .audit_and_seal(&AuditPolicy::strict())
        .map_err(|failure| {
            ShellError::InvalidOutput(match failure {
                AuditFailure::OpenBoundary(_) => "shell output has open boundary edges",
                AuditFailure::NonManifold(_) => "shell output has non-manifold edges",
                AuditFailure::TJunction(_) => "shell output has T-junction defects",
                AuditFailure::GeometricInconsistent => {
                    "shell output is not geometrically consistent"
                }
                // INVARIANT (WHY): Edge-surface drift from a shell output must
                // map to a typed invalid-output error instead of leaking as a
                // silent wrong solid. Guarded by
                // `stage2g_3_chaining_acid_audit::chain_c_spline_draft_shell_generalized_3axis`.
                AuditFailure::EdgeSurfaceDeviation { .. } => {
                    "shell output edge deviates from adjacent face carriers"
                }
                AuditFailure::NonPositiveVolume(_) => "shell output has non-positive signed volume",
            })
        })
}
use truck_craft_modeling::builder;

type MSolid = Solid<Point3, ModelCurve, ModelSurface>;
type MShell = Shell<Point3, ModelCurve, ModelSurface>;
type MFace = Face<Point3, ModelCurve, ModelSurface>;
type MWire = Wire<Point3, ModelCurve>;
type MEdge = Edge<Point3, ModelCurve>;

/// The result of a signed analytic surface offset.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum OffsetSurface {
    /// A still-exact analytic carrier surface.
    Analytic(ModelSurface),
    /// A refitted rational B-spline carrier for a non-analytic source.
    Nurbs(NurbsSurface<Vector4>),
    /// The offset collapsed the carrier to zero or negative size.
    Vanished,
}

/// Side of the source surface on which a thickening or shell wall is built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OffsetSide {
    /// Material grows opposite to the face outward normal.
    Inward,
    /// Material grows along the face outward normal.
    Outward,
    /// Material straddles the source surface symmetrically.
    Centered,
}

/// Compatibility alias used by shelling entry points.
pub use OffsetSide as ShellSide;

/// Fail-closed errors for the offset and thickening engine.
#[derive(Clone, Debug, PartialEq, Eq, ThisError)]
pub enum OffsetError {
    /// The signed distance was non-finite.
    #[error("offset distance must be finite.")]
    InvalidDistance,
    /// The offset surface would fold through its own medial axis.
    #[error("the offset surface self-intersects or inverts its normal.")]
    SelfIntersectingOffset,
    /// Removing vanished faces left no valid closed topology.
    #[error("the offset topology collapsed.")]
    TopologyCollapsed,
    /// The input surface or face arrangement is not supported.
    #[error("the offset input is not supported.")]
    UnsupportedSurface,
    /// The produced solid failed a closedness, volume or winding audit.
    #[error("offset produced an invalid solid: {0}")]
    InvalidOutput(&'static str),
}

#[derive(Clone)]
struct OffsetTarget {
    surface: ModelSurface,
    constraint: Constraint,
    representation: OffsetSurface,
}

enum CarrierOutcome {
    Vanished,
    Target(Box<OffsetTarget>),
}

fn target_outcome(
    surface: ModelSurface,
    constraint: Constraint,
    representation: OffsetSurface,
) -> CarrierOutcome {
    CarrierOutcome::Target(Box::new(OffsetTarget {
        surface,
        constraint,
        representation,
    }))
}

/// Offsets one surface by the signed distance along its natural normal.
pub fn offset_surface(source: &ModelSurface, distance: f64) -> OffsetResult<OffsetSurface> {
    match offset_carrier(source, distance)? {
        CarrierOutcome::Vanished => Ok(OffsetSurface::Vanished),
        CarrierOutcome::Target(target) => Ok(target.representation),
    }
}

/// Offsets one surface by the signed distance along its natural normal.
///
/// A positive distance moves along the carrier normal, a negative distance
/// moves against it. Analytic carriers stay analytic; non-analytic carriers
/// become rational B-spline surfaces; vanishing carriers return
/// [`OffsetSurface::Vanished`].
pub fn offset_analytic_surface(
    surface: &ModelSurface,
    distance: f64,
) -> OffsetResult<OffsetSurface> {
    offset_surface(surface, distance)
}

fn offset_carrier(source: &ModelSurface, distance: f64) -> OffsetResult<CarrierOutcome> {
    if !distance.is_finite() {
        return Err(OffsetError::InvalidDistance);
    }
    match source {
        ModelSurface::Plane(plane) => {
            let translation = plane.normal() * distance;
            let origin = plane.origin() + translation;
            let offset = Plane::new(origin, origin + plane.axis_u(), origin + plane.axis_v());
            let surface = ModelSurface::Plane(offset);
            let constraint = Constraint::Plane {
                origin,
                normal: plane.normal().normalize(),
            };
            Ok(target_outcome(
                surface.clone(),
                constraint,
                OffsetSurface::Analytic(surface),
            ))
        }
        _ => offset_recognized_carrier(source, distance),
    }
}

fn offset_recognized_carrier(source: &ModelSurface, distance: f64) -> OffsetResult<CarrierOutcome> {
    if let Some(canonical) = CanonicalSurface::recognize(source) {
        match canonical {
            CanonicalSurface::Plane(plane) => {
                let translation = plane.normal() * distance;
                let origin = plane.origin() + translation;
                let offset = Plane::new(origin, origin + plane.axis_u(), origin + plane.axis_v());
                let surface = ModelSurface::Plane(offset);
                let constraint = Constraint::Plane {
                    origin,
                    normal: plane.normal().normalize(),
                };
                Ok(target_outcome(
                    surface.clone(),
                    constraint,
                    OffsetSurface::Analytic(surface),
                ))
            }
            CanonicalSurface::Cylinder(cylinder) => {
                let (point, normal) = sample_surface(source)?;
                let origin = cylinder.origin();
                let axis = cylinder.axis().normalize();
                let offset = point - origin;
                let radial = offset - axis * offset.dot(axis);
                if radial.magnitude() <= TOLERANCE {
                    return Err(OffsetError::UnsupportedSurface);
                }
                let sign = if normal.dot(radial) >= 0.0 { 1.0 } else { -1.0 };
                let radius = cylinder.radius() + sign * distance;
                if !radius.is_finite() || radius <= TOLERANCE {
                    return Ok(CarrierOutcome::Vanished);
                }
                let radial_unit = radial.normalize();
                let foot = origin + axis * offset.dot(axis);
                let profile_point = foot + radial_unit * radius;
                let profile_direction = if sign > 0.0 { -axis } else { axis };
                let profile_curve: ModelCurve =
                    Line(profile_point, profile_point + profile_direction).into();
                let revolution = RevolutionSurface::by_revolution(profile_curve, origin, axis);
                let surface = ModelSurface::RevolutionSurface(Processor::new(revolution));
                Ok(target_outcome(
                    surface.clone(),
                    Constraint::Cylinder {
                        origin,
                        axis,
                        radius,
                    },
                    OffsetSurface::Analytic(surface),
                ))
            }
            CanonicalSurface::Sphere(sphere) => {
                let center = sphere.center();
                let (sample, normal) = sample_surface(source)?;
                let radius = sphere.radius();
                let radial = sample - center;
                if radial.magnitude() <= TOLERANCE {
                    return Err(OffsetError::UnsupportedSurface);
                }
                let sign = if normal.dot(radial) >= 0.0 { 1.0 } else { -1.0 };
                let new_radius = radius + sign * distance;
                if !new_radius.is_finite() || new_radius <= TOLERANCE {
                    return Ok(CarrierOutcome::Vanished);
                }
                let mut processor = Processor::new(Sphere::new(center, new_radius));
                if sign < 0.0 {
                    processor.invert();
                }
                let surface = ModelSurface::SphericalSurface(processor);
                Ok(target_outcome(
                    surface.clone(),
                    Constraint::Sphere {
                        center,
                        radius: new_radius,
                    },
                    OffsetSurface::Analytic(surface),
                ))
            }
            CanonicalSurface::Cone(cone) => {
                let (sample, normal) = sample_surface(source)?;
                let axis = cone.axis().normalize();
                let apex = cone.apex();
                let offset = sample - apex;
                let radial = offset - axis * offset.dot(axis);
                if radial.magnitude() <= TOLERANCE {
                    return Err(OffsetError::UnsupportedSurface);
                }
                let radial_unit = radial.normalize();
                let half_angle = cone.half_angle();
                let outward = radial_unit * half_angle.cos() - axis * half_angle.sin();
                let sign = if normal.dot(outward) >= 0.0 {
                    1.0
                } else {
                    -1.0
                };
                let shift = -sign * distance / half_angle.sin();
                let new_apex = apex + axis * shift;
                let (height_min, height_max) = cone.height_range().unwrap_or((0.0, 1.0));
                let new_min = height_min - shift;
                let new_max = height_max - shift;
                if !shift.is_finite()
                    || !new_max.is_finite()
                    || new_max <= TOLERANCE
                    || new_max - new_min <= TOLERANCE
                {
                    return Ok(CarrierOutcome::Vanished);
                }
                let low = new_min.max(TOLERANCE * 1.0e3);
                let high = new_max;
                if low >= high - TOLERANCE {
                    return Ok(CarrierOutcome::Vanished);
                }
                let radius_low = low * half_angle.tan();
                let radius_high = high * half_angle.tan();
                let p_low = new_apex + axis * low + radial_unit * radius_low;
                let p_high = new_apex + axis * high + radial_unit * radius_high;
                let (start, end) = if sign > 0.0 {
                    (p_high, p_low)
                } else {
                    (p_low, p_high)
                };
                let curve: ModelCurve = Line(start, end).into();
                let revolution = RevolutionSurface::by_revolution(curve, new_apex, axis);
                let surface = ModelSurface::RevolutionSurface(Processor::new(revolution));
                Ok(target_outcome(
                    surface.clone(),
                    Constraint::Cone {
                        apex: new_apex,
                        axis,
                        half_angle,
                    },
                    OffsetSurface::Analytic(surface),
                ))
            }
            CanonicalSurface::Torus(torus) => {
                let center = torus.center();
                let axis = torus.axis().normalize();
                let (sample, normal) = sample_surface(source)?;
                let offset = sample - center;
                let radial = offset - axis * offset.dot(axis);
                if radial.magnitude() <= TOLERANCE {
                    return Err(OffsetError::UnsupportedSurface);
                }
                let radial_unit = radial.normalize();
                let major_point = center + radial_unit * torus.major_radius();
                let tube = sample - major_point;
                if tube.magnitude() <= TOLERANCE {
                    return Err(OffsetError::UnsupportedSurface);
                }
                let outward = tube.normalize();
                let sign = if normal.dot(outward) >= 0.0 {
                    1.0
                } else {
                    -1.0
                };
                let major = torus.major_radius();
                let minor = torus.minor_radius() + sign * distance;
                if !minor.is_finite() || minor <= TOLERANCE {
                    return Ok(CarrierOutcome::Vanished);
                }
                if minor >= major - TOLERANCE {
                    return Err(OffsetError::SelfIntersectingOffset);
                }
                let reference = if axis.x.abs() < 0.9 {
                    Vector3::unit_x()
                } else {
                    Vector3::unit_y()
                };
                let x = if radial_unit.cross(axis).magnitude() > 0.5 {
                    radial_unit
                } else {
                    axis.cross(reference).normalize()
                };
                let y = axis.cross(x).normalize();
                let transform = Matrix4::from_cols(
                    x.extend(0.0),
                    y.extend(0.0),
                    axis.extend(0.0),
                    center.to_homogeneous(),
                );
                let mut processor = Processor::with_transform(
                    Torus::new(Point3::origin(), major, minor),
                    transform,
                );
                if sign < 0.0 {
                    processor.invert();
                }
                let surface = ModelSurface::ToroidalSurface(processor);
                Ok(target_outcome(
                    surface.clone(),
                    Constraint::Torus {
                        center,
                        axis,
                        major,
                        minor,
                    },
                    OffsetSurface::Analytic(surface),
                ))
            }
        }
    } else if let Some((center, axis, major, minor, sign)) = detect_toroidal_patch(source)? {
        let new_minor = minor + sign * distance;
        if !new_minor.is_finite() || new_minor <= TOLERANCE {
            return Ok(CarrierOutcome::Vanished);
        }
        if new_minor >= major - TOLERANCE {
            return Err(OffsetError::SelfIntersectingOffset);
        }
        let reference = if axis.x.abs() < 0.9 {
            Vector3::unit_x()
        } else {
            Vector3::unit_y()
        };
        let x = axis.cross(reference).normalize();
        let y = axis.cross(x).normalize();
        let transform = Matrix4::from_cols(
            x.extend(0.0),
            y.extend(0.0),
            axis.extend(0.0),
            center.to_homogeneous(),
        );
        let mut processor =
            Processor::with_transform(Torus::new(Point3::origin(), major, new_minor), transform);
        if sign < 0.0 {
            processor.invert();
        }
        let surface = ModelSurface::ToroidalSurface(processor);
        Ok(target_outcome(
            surface.clone(),
            Constraint::Torus {
                center,
                axis,
                major,
                minor: new_minor,
            },
            OffsetSurface::Analytic(surface),
        ))
    } else if let Some(sphere) = detect_spherical_patch(source)? {
        let (center, radius, sign) = sphere;
        let new_radius = radius + sign * distance;
        if new_radius <= TOLERANCE {
            return Ok(CarrierOutcome::Vanished);
        }
        let mut processor = Processor::new(Sphere::new(center, new_radius));
        if sign < 0.0 {
            processor.invert();
        }
        let surface = ModelSurface::SphericalSurface(processor);
        Ok(target_outcome(
            surface.clone(),
            Constraint::Sphere {
                center,
                radius: new_radius,
            },
            OffsetSurface::Analytic(surface),
        ))
    } else {
        let mut budget = ComputeBudget::meshing_default();
        let fitted = fit_refined_offset_surface(source, distance, &mut budget)?;
        let surface = ModelSurface::NurbsSurface(fitted.clone());
        Ok(target_outcome(
            surface,
            Constraint::Generic {
                surface: Box::new(ModelSurface::NurbsSurface(fitted.clone())),
            },
            OffsetSurface::Nurbs(fitted),
        ))
    }
}

// INVARIANT (WHY): Coarse 13x13 B-spline offset fitting exceeds 1e-6 relative
// volume error on curved quadratic/freeform patches such as parabolic troughs.
// Two-tier adaptive least-squares fitting under `ComputeBudget` + `BudgetGuard`
// achieves < 1e-7 relative error without unbounded knot blowup. Guarded by
// `thicken_surface_generalized_3axis`.
fn fit_refined_offset_surface(
    source: &ModelSurface,
    distance: f64,
    budget: &mut ComputeBudget,
) -> OffsetResult<NurbsSurface<Vector4>> {
    let mut guard = budget
        .enter_depth()
        .map_err(|_| OffsetError::InvalidOutput("offset surface fitting depth budget exceeded"))?;
    let (u_range, v_range) = source.try_range_tuple();
    let ((u0, u1), (v0, v1)) = match (u_range, v_range) {
        (Some(u_range), Some(v_range)) => (u_range, v_range),
        _ => return Err(OffsetError::UnsupportedSurface),
    };
    let degree = 3usize;
    let mut best_surface: Option<NurbsSurface<Vector4>> = None;
    for &(controls, sample_grid) in &[(25usize, 49usize), (41usize, 81usize)] {
        let knot_u = KnotVector::uniform_knot(degree, controls - degree);
        let knot_v = KnotVector::uniform_knot(degree, controls - degree);
        let mut samples = Vec::new();
        try_reserve_budgeted(&mut samples, sample_grid * sample_grid, &mut guard)
            .map_err(|_| OffsetError::InvalidOutput("offset surface fitting exceeded budget"))?;
        let mut bounds_min = Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut bounds_max = Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for i in 0..sample_grid {
            let u_fraction = i as f64 / (sample_grid - 1) as f64;
            let u = u0 + (u1 - u0) * u_fraction;
            for j in 0..sample_grid {
                let v_fraction = j as f64 / (sample_grid - 1) as f64;
                let v = v0 + (v1 - v0) * v_fraction;
                let point = source.evaluate(u, v);
                let normal = source.normal(u, v);
                if !point.x.is_finite()
                    || !point.y.is_finite()
                    || !point.z.is_finite()
                    || !normal.x.is_finite()
                    || !normal.y.is_finite()
                    || !normal.z.is_finite()
                    || normal.magnitude() <= 0.5
                {
                    return Err(OffsetError::UnsupportedSurface);
                }
                let offset_point = point + normal.normalize() * distance;
                bounds_min.x = bounds_min.x.min(offset_point.x);
                bounds_min.y = bounds_min.y.min(offset_point.y);
                bounds_min.z = bounds_min.z.min(offset_point.z);
                bounds_max.x = bounds_max.x.max(offset_point.x);
                bounds_max.y = bounds_max.y.max(offset_point.y);
                bounds_max.z = bounds_max.z.max(offset_point.z);
                samples.push(((u_fraction, v_fraction), offset_point));
            }
        }
        let scale = bounds_min.distance(bounds_max).max(1.0);
        let fitted = BsplineSurface::least_square((knot_u, knot_v), (degree, degree), &samples)
            .map_err(|_| OffsetError::UnsupportedSurface)?;
        let homogeneous = fitted
            .try_into_homogeneous_bspline_surface()
            .ok_or(OffsetError::UnsupportedSurface)?;
        let nurbs = NurbsSurface::new(homogeneous);
        let max_err = samples
            .iter()
            .map(|&((uf, vf), target)| nurbs.evaluate(uf, vf).distance(target))
            .fold(0.0_f64, f64::max);
        let tol = (scale * 1.0e-8).max(TOLERANCE * 1.0e-2);
        best_surface = Some(nurbs);
        if max_err <= tol {
            break;
        }
    }
    best_surface.ok_or(OffsetError::UnsupportedSurface)
}

type ToroidalPatch = (Point3, Vector3, f64, f64, f64);

fn detect_toroidal_patch(surface: &ModelSurface) -> OffsetResult<Option<ToroidalPatch>> {
    let ModelSurface::RevolutionSurface(proc) = surface else {
        return Ok(None);
    };
    let rev = proc.entity();
    let xform = *proc.transform();
    let curve = rev.entity_curve();
    let (t0, t1) = curve.range_tuple();
    if !(t0.is_finite() && t1.is_finite()) || (t1 - t0).abs() <= TOLERANCE {
        return Ok(None);
    }
    let axis_origin = xform.transform_point(rev.origin());
    let axis_vec = xform.transform_vector(rev.axis());
    if !axis_vec.magnitude().is_finite() || axis_vec.magnitude() <= TOLERANCE {
        return Ok(None);
    }
    let axis = axis_vec.normalize();
    let pts: Vec<Point3> = (0..=8)
        .map(|k| {
            let t = t0 + (t1 - t0) * (k as f64 / 8.0);
            xform.transform_point(curve.evaluate(t))
        })
        .collect();
    let p0 = pts[0];
    let p_mid = pts[4];
    let p_end = pts[8];
    let v0 = p_mid - p0;
    let v1 = p_end - p0;
    let normal = v0.cross(v1);
    let det_normal = normal.magnitude2();
    let bounds: BoundingBox<Point3> = pts.iter().copied().collect();
    let scale = bounds.diameter().max(1.0);
    if !det_normal.is_finite() || det_normal <= 1.0e-20 * scale.powi(4) {
        return Ok(None);
    }
    let a2 = v0.magnitude2();
    let ab = v0.dot(v1);
    let b2 = v1.magnitude2();
    let alpha = b2 * (a2 - ab) / (2.0 * det_normal);
    let beta = a2 * (b2 - ab) / (2.0 * det_normal);
    let circle_center = p0 + v0 * alpha + v1 * beta;
    let minor = circle_center.distance(p0);
    if !minor.is_finite() || minor <= TOLERANCE {
        return Ok(None);
    }
    let plane_normal = normal / normal.magnitude();
    let tol = 1.0e-6 * scale;
    // All profile points must lie on the circle in the meridian plane.
    if pts.iter().any(|&p| {
        let offset = p - circle_center;
        (offset.magnitude() - minor).abs() > tol || offset.dot(plane_normal).abs() > tol
    }) {
        return Ok(None);
    }
    // The meridian plane must contain the revolution axis.
    if axis.dot(plane_normal).abs() > 1.0e-6
        || (circle_center - axis_origin).dot(plane_normal).abs() > tol
    {
        return Ok(None);
    }
    let axial = (circle_center - axis_origin).dot(axis);
    let center = axis_origin + axis * axial;
    let major = circle_center.distance(center);
    if !major.is_finite() || major <= TOLERANCE {
        return Ok(None);
    }
    let (sample, surf_normal) = sample_surface(surface)?;
    let offset = sample - center;
    let radial = offset - axis * offset.dot(axis);
    if radial.magnitude() <= TOLERANCE {
        return Ok(None);
    }
    let major_point = center + radial.normalize() * major;
    let tube = sample - major_point;
    if tube.magnitude() <= TOLERANCE {
        return Ok(None);
    }
    let sign = if surf_normal.dot(tube.normalize()) >= 0.0 {
        1.0
    } else {
        -1.0
    };
    Ok(Some((center, axis, major, minor, sign)))
}

fn detect_spherical_patch(surface: &ModelSurface) -> OffsetResult<Option<(Point3, f64, f64)>> {
    let (u_range, v_range) = sample_ranges(surface)?;
    let samples: Vec<(Point3, Vector3)> = (0..=4)
        .flat_map(|i| {
            (0..=4).map(move |j| {
                let u = u_range.0 + (u_range.1 - u_range.0) * i as f64 / 4.0;
                let v = v_range.0 + (v_range.1 - v_range.0) * j as f64 / 4.0;
                (u, v)
            })
        })
        .filter_map(|(u, v)| {
            let point = surface.evaluate(u, v);
            let normal = surface.normal(u, v);
            (normal.magnitude() > 0.5).then_some((point, normal.normalize()))
        })
        .collect();
    if samples.len() < 6 {
        return Ok(None);
    }
    let Some((center, radius, sign)) = fit_sphere_for_samples(&samples) else {
        return Ok(None);
    };
    Ok(Some((center, radius, sign)))
}

fn fit_sphere_for_samples(samples: &[(Point3, Vector3)]) -> Option<(Point3, f64, f64)> {
    let bounds: BoundingBox<Point3> = samples.iter().map(|(point, _)| *point).collect();
    let tolerance = 1.0e-5 * bounds.diameter().max(1.0);
    for index in 0..samples.len() {
        let p0 = samples[index].0;
        for second in index + 1..samples.len() {
            for third in second + 1..samples.len() {
                for fourth in third + 1..samples.len() {
                    let p1 = samples[second].0;
                    let p2 = samples[third].0;
                    let p3 = samples[fourth].0;
                    let Some(center) = circumsphere(p0, p1, p2, p3) else {
                        continue;
                    };
                    let radius = center.distance(p0);
                    if !radius.is_finite() || radius <= TOLERANCE {
                        continue;
                    }
                    let mut sign: Option<f64> = None;
                    let mut valid = true;
                    for (point, normal) in samples {
                        let radial = *point - center;
                        let length = radial.magnitude();
                        if length <= TOLERANCE || (length - radius).abs() > tolerance {
                            valid = false;
                            break;
                        }
                        let alignment = normal.dot(radial / length);
                        if alignment.abs() < 0.9999 {
                            valid = false;
                            break;
                        }
                        let current = if alignment >= 0.0 { 1.0 } else { -1.0 };
                        if let Some(previous) = sign {
                            if previous != current {
                                valid = false;
                                break;
                            }
                        } else {
                            sign = Some(current);
                        }
                    }
                    if valid && let Some(sign) = sign {
                        return Some((center, radius, sign));
                    }
                }
            }
        }
    }
    None
}

fn circumsphere(p0: Point3, p1: Point3, p2: Point3, p3: Point3) -> Option<Point3> {
    let a = p1 - p0;
    let b = p2 - p0;
    let c = p3 - p0;
    let rhs = Vector3::new(
        0.5 * (a.magnitude2()),
        0.5 * (b.magnitude2()),
        0.5 * (c.magnitude2()),
    );
    // Solve A * center_offset = rhs where rows are a, b, c.
    let det = a.dot(b.cross(c));
    if !det.is_finite() || det.abs() <= 1.0e-18 {
        return None;
    }
    let center_offset = (b.cross(c) * rhs.x + c.cross(a) * rhs.y + a.cross(b) * rhs.z) / det;
    let center = p0 + center_offset;
    center
        .x
        .is_finite()
        .then_some(center)
        .filter(|_| center.y.is_finite() && center.z.is_finite())
}

fn sample_ranges(surface: &ModelSurface) -> OffsetResult<((f64, f64), (f64, f64))> {
    let (u, v) = surface.try_range_tuple();
    match (u, v) {
        (Some(u), Some(v)) => Ok((u, v)),
        _ => Ok(((0.0, 1.0), (0.0, 1.0))),
    }
}

fn sample_node(ranges: ((f64, f64), (f64, f64))) -> (f64, f64) {
    let ((u0, u1), (v0, v1)) = ranges;
    (0.5 * (u0 + u1), 0.5 * (v0 + v1))
}

fn sample_surface(surface: &ModelSurface) -> OffsetResult<(Point3, Vector3)> {
    let ranges = sample_ranges(surface)?;
    let (u, v) = sample_node(ranges);
    Ok((surface.evaluate(u, v), sample_normal(surface, u, v)?))
}

fn sample_normal(surface: &ModelSurface, u: f64, v: f64) -> OffsetResult<Vector3> {
    let normal = surface.normal(u, v);
    if !normal.magnitude().is_finite() || normal.magnitude() <= 0.5 {
        return Err(OffsetError::InvalidOutput("degenerate offset normal"));
    }
    Ok(normal.normalize())
}

#[derive(Clone)]
enum Constraint {
    Plane {
        origin: Point3,
        normal: Vector3,
    },
    Cylinder {
        origin: Point3,
        axis: Vector3,
        radius: f64,
    },
    Sphere {
        center: Point3,
        radius: f64,
    },
    Torus {
        center: Point3,
        axis: Vector3,
        major: f64,
        minor: f64,
    },
    Cone {
        apex: Point3,
        axis: Vector3,
        half_angle: f64,
    },
    Generic {
        surface: Box<ModelSurface>,
    },
}

fn same_constraint(first: &Constraint, second: &Constraint) -> bool {
    let scale = |point: Point3| point.to_vec().magnitude().max(1.0);
    match (first, second) {
        (
            Constraint::Plane {
                origin: o0,
                normal: n0,
            },
            Constraint::Plane {
                origin: o1,
                normal: n1,
            },
        ) => {
            n0.dot(*n1).abs() >= 1.0 - 1.0e-9
                && n0.dot(*o0 - *o1).abs() <= 1.0e-9 * scale(*o0).max(scale(*o1))
        }
        (
            Constraint::Cylinder {
                origin: o0,
                axis: a0,
                radius: r0,
            },
            Constraint::Cylinder {
                origin: o1,
                axis: a1,
                radius: r1,
            },
        ) => {
            a0.dot(*a1).abs() >= 1.0 - 1.0e-9
                && (r0 - r1).abs() <= 1.0e-9 * scale(*o0).max(scale(*o1))
                && {
                    let delta = *o1 - *o0;
                    let radial = delta - *a0 * delta.dot(*a0);
                    radial.magnitude() <= 1.0e-9 * scale(*o0).max(scale(*o1))
                }
        }
        (
            Constraint::Sphere {
                center: c0,
                radius: r0,
            },
            Constraint::Sphere {
                center: c1,
                radius: r1,
            },
        ) => {
            c0.distance(*c1) <= 1.0e-9 * scale(*c0).max(scale(*c1))
                && (r0 - r1).abs() <= 1.0e-9 * scale(*c0).max(scale(*c1))
        }
        (
            Constraint::Torus {
                center: c0,
                axis: a0,
                major: m0,
                minor: n0,
            },
            Constraint::Torus {
                center: c1,
                axis: a1,
                major: m1,
                minor: n1,
            },
        ) => {
            c0.distance(*c1) <= 1.0e-9 * scale(*c0).max(scale(*c1))
                && a0.dot(*a1).abs() >= 1.0 - 1.0e-9
                && (m0 - m1).abs() <= 1.0e-9 * scale(*c0).max(scale(*c1))
                && (n0 - n1).abs() <= 1.0e-9 * scale(*c0).max(scale(*c1))
        }
        (
            Constraint::Cone {
                apex: a0,
                axis: x0,
                half_angle: h0,
            },
            Constraint::Cone {
                apex: a1,
                axis: x1,
                half_angle: h1,
            },
        ) => {
            a0.distance(*a1) <= 1.0e-9 * scale(*a0).max(scale(*a1))
                && x0.dot(*x1).abs() >= 1.0 - 1.0e-9
                && (h0 - h1).abs() <= 1.0e-9
        }
        _ => false,
    }
}

impl Constraint {
    fn value_and_gradient(
        &self,
        point: Point3,
        hint: &mut Option<(f64, f64)>,
    ) -> OffsetResult<(f64, Vector3)> {
        match self {
            Self::Plane { origin, normal } => Ok((normal.dot(point - *origin), *normal)),
            Self::Cylinder {
                origin,
                axis,
                radius,
            } => {
                let offset = point - *origin;
                let axial = (*axis) * offset.dot(*axis);
                let radial = offset - axial;
                let length = radial.magnitude();
                if !length.is_finite() || length <= TOLERANCE {
                    return Err(OffsetError::TopologyCollapsed);
                }
                Ok((length - *radius, radial / length))
            }
            Self::Sphere { center, radius } => {
                let delta = point - *center;
                let length = delta.magnitude();
                if !length.is_finite() || length <= TOLERANCE {
                    return Err(OffsetError::TopologyCollapsed);
                }
                Ok((length - *radius, delta / length))
            }
            Self::Torus {
                center,
                axis,
                major,
                minor,
            } => {
                let delta = point - *center;
                let axial = (*axis) * delta.dot(*axis);
                let radial = delta - axial;
                let planar = radial.magnitude();
                if !planar.is_finite() || planar <= TOLERANCE {
                    return Err(OffsetError::TopologyCollapsed);
                }
                let radial_unit = radial / planar;
                let tube_center = *center + radial_unit * *major;
                let tube = point - tube_center;
                let length = tube.magnitude();
                if !length.is_finite() || length <= TOLERANCE {
                    return Err(OffsetError::TopologyCollapsed);
                }
                Ok((length - *minor, tube / length))
            }
            Self::Cone {
                apex,
                axis,
                half_angle,
            } => {
                let delta = point - *apex;
                let axial = delta.dot(*axis);
                let radial = delta - *axis * axial;
                let length = radial.magnitude();
                let tan = half_angle.tan();
                if !length.is_finite() || !tan.is_finite() {
                    return Err(OffsetError::TopologyCollapsed);
                }
                if length <= TOLERANCE {
                    return Ok((-axial * tan, -*axis * tan));
                }
                let radial_unit = radial / length;
                Ok((length - axial * tan, radial_unit - *axis * tan))
            }
            Self::Generic { surface } => {
                let (u, v) = generic_nearest_parameter(surface, point, *hint)?;
                hint.replace((u, v));
                let foot = surface.evaluate(u, v);
                let normal = surface.normal(u, v);
                if !normal.magnitude().is_finite() || normal.magnitude() <= 0.5 {
                    return Err(OffsetError::InvalidOutput("degenerate offset normal"));
                }
                let normal = normal.normalize();
                Ok((normal.dot(point - foot), normal))
            }
        }
    }
}

fn generic_nearest_parameter(
    surface: &ModelSurface,
    point: Point3,
    hint: Option<(f64, f64)>,
) -> OffsetResult<(f64, f64)> {
    if let Some(hint) = hint
        && let Some(found) = surface.search_nearest_parameter(point, hint, 8)
    {
        return Ok(found);
    }
    let ranges = sample_ranges(surface)?;
    let ((u0, u1), (v0, v1)) = ranges;
    let mut best = (u0, v0);
    let mut best_distance = f64::INFINITY;
    for i in 0..=8 {
        let u = u0 + (u1 - u0) * i as f64 / 8.0;
        for j in 0..=8 {
            let v = v0 + (v1 - v0) * j as f64 / 8.0;
            let distance = surface.evaluate(u, v).distance2(point);
            if distance < best_distance {
                best_distance = distance;
                best = (u, v);
            }
        }
    }
    surface
        .search_nearest_parameter(point, best, 16)
        .or_else(|| surface.search_nearest_parameter(point, None, 32))
        .ok_or(OffsetError::UnsupportedSurface)
}

fn solve_point(constraints: &[&Constraint], guess: Point3, scale: f64) -> OffsetResult<Point3> {
    if constraints.is_empty() {
        return Ok(guess);
    }
    let mut point = guess;
    let tolerance = 1.0e-9 * scale.max(1.0);
    let mut hints = vec![None; constraints.len()];
    for _iteration in 0..48 {
        let count = constraints.len();
        let mut residuals = Vec::with_capacity(count);
        let mut gradients = Vec::with_capacity(count);
        let mut max_residual = 0.0_f64;
        for (slot, constraint) in constraints.iter().enumerate() {
            let hint = hints
                .get_mut(slot)
                .ok_or(OffsetError::InvalidOutput("constraint hint missing"))?;
            let (value, gradient) = constraint.value_and_gradient(point, hint)?;
            if !value.is_finite() || !gradient.magnitude().is_finite() {
                return Err(OffsetError::TopologyCollapsed);
            }
            max_residual = max_residual.max(value.abs());
            residuals.push(value);
            gradients.push(gradient);
        }
        if max_residual <= tolerance {
            return Ok(point);
        }
        let mut matrix = vec![vec![0.0; count + 1]; count];
        let mut max_diagonal = 1.0_f64;
        for row in 0..count {
            for column in 0..count {
                let value = gradients[row].dot(gradients[column]);
                matrix[row][column] = value;
                if row == column {
                    max_diagonal = max_diagonal.max(value);
                }
            }
            matrix[row][count] = -residuals[row];
            matrix[row][row] += 1.0e-12 * max_diagonal;
        }
        gaussian_solve(&mut matrix)?;
        let multipliers: Vec<f64> = matrix.iter().map(|row| row[count]).collect();
        let mut step = Vector3::zero();
        for (gradient, multiplier) in gradients.iter().zip(multipliers.iter()) {
            step += *gradient * *multiplier;
        }
        if !step.x.is_finite() || !step.y.is_finite() || !step.z.is_finite() {
            return Err(OffsetError::TopologyCollapsed);
        }
        let length = step.magnitude();
        let max_step = scale.max(1.0) * 0.5;
        let step = if length > max_step {
            step * (max_step / length)
        } else {
            step
        };
        point += step;
        if point.x.is_infinite() || point.y.is_infinite() || point.z.is_infinite() {
            return Err(OffsetError::TopologyCollapsed);
        }
    }
    let mut residual = 0.0_f64;
    let mut hints = vec![None; constraints.len()];
    for (slot, constraint) in constraints.iter().enumerate() {
        if let Some(hint) = hints.get_mut(slot) {
            let (value, _) = constraint.value_and_gradient(point, hint)?;
            residual = residual.max(value.abs());
        }
    }
    if residual <= tolerance * 1024.0 {
        Ok(point)
    } else {
        Err(OffsetError::TopologyCollapsed)
    }
}

fn matrix_value(matrix: &[Vec<f64>], row: usize, column: usize) -> OffsetResult<f64> {
    match matrix.get(row).and_then(|line| line.get(column)) {
        Some(value) => Ok(value),
        None => Err(OffsetError::TopologyCollapsed),
    }
}

fn matrix_set(matrix: &mut [Vec<f64>], row: usize, column: usize, value: f64) -> OffsetResult<()> {
    matrix
        .get_mut(row)
        .and_then(|line| line.get_mut(column))
        .map(|entry| *entry = value)
        .ok_or(OffsetError::TopologyCollapsed)
}

fn gaussian_solve(matrix: &mut [Vec<f64>]) -> OffsetResult<()> {
    let size = matrix.len();
    for column in 0..size {
        let mut pivot_row = column;
        let mut pivot_abs = 0.0_f64;
        for row in column..size {
            let value = matrix_value(matrix, row, column)?.abs();
            if value > pivot_abs {
                pivot_abs = value;
                pivot_row = row;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs <= f64::MIN_POSITIVE {
            return Err(OffsetError::TopologyCollapsed);
        }
        if pivot_row != column {
            matrix.swap(column, pivot_row);
        }
        let pivot = matrix_value(matrix, column, column)?;
        for row in column + 1..size {
            let factor = matrix_value(matrix, row, column)? / pivot;
            for entry in column..=size {
                let upper = matrix_value(matrix, column, entry)?;
                let current = matrix_value(matrix, row, entry)?;
                matrix_set(matrix, row, entry, current - factor * upper)?;
            }
        }
    }
    for row in (0..size).rev() {
        let mut value = matrix_value(matrix, row, size)?;
        for column in row + 1..size {
            let coefficient = matrix_value(matrix, row, column)?;
            let solution = matrix_value(matrix, column, size).unwrap_or(0.0);
            value -= coefficient * solution;
        }
        let diagonal = matrix_value(matrix, row, row)?;
        if diagonal.abs() <= f64::MIN_POSITIVE {
            return Err(OffsetError::TopologyCollapsed);
        }
        matrix_set(matrix, row, size, value / diagonal)?;
    }
    Ok(())
}

#[derive(Clone)]
struct EdgeRecord {
    canonical: MEdge,
    orientation: bool,
    faces: Vec<usize>,
}

struct MappedLayer {
    edges: HashMap<EdgeId<ModelCurve>, (bool, MEdge)>,
}

fn solid_scale(shell: &MShell) -> f64 {
    let mut min = Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut max = Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for vertex in shell.vertex_iter() {
        let point = vertex.point();
        min.x = min.x.min(point.x);
        min.y = min.y.min(point.y);
        min.z = min.z.min(point.z);
        max.x = max.x.max(point.x);
        max.y = max.y.max(point.y);
        max.z = max.z.max(point.z);
    }
    if !(min.x.is_finite() && max.x.is_finite()) {
        return 1.0;
    }
    (max - min).magnitude().max(1.0)
}

fn collect_edge_records(faces: &[MFace]) -> (Vec<EdgeRecord>, HashMap<EdgeId<ModelCurve>, usize>) {
    let mut records: Vec<EdgeRecord> = Vec::new();
    let mut lookup: HashMap<EdgeId<ModelCurve>, usize> = HashMap::default();
    for (face_idx, face) in faces.iter().enumerate() {
        for wire in face.absolute_boundaries() {
            for edge in wire.iter() {
                let idx = match lookup.get(&edge.id()) {
                    Some(index) => *index,
                    None => {
                        let index = records.len();
                        lookup.insert(edge.id(), index);
                        records.push(EdgeRecord {
                            canonical: edge.clone(),
                            orientation: edge.orientation(),
                            faces: Vec::new(),
                        });
                        index
                    }
                };
                if let Some(record) = records.get_mut(idx)
                    && !record.faces.contains(&face_idx)
                {
                    record.faces.push(face_idx);
                }
            }
        }
    }
    (records, lookup)
}

fn collect_vertex_incidence(faces: &[MFace]) -> Vec<(Vertex<Point3>, Vec<usize>)> {
    let mut order: Vec<Vertex<Point3>> = Vec::new();
    let mut incident: Vec<Vec<usize>> = Vec::new();
    let mut lookup: HashMap<VertexId<Point3>, usize> = HashMap::default();
    for (face_idx, face) in faces.iter().enumerate() {
        for wire in face.absolute_boundaries() {
            for edge in wire.iter() {
                for vertex in [edge.front(), edge.back()] {
                    let idx = match lookup.get(&vertex.id()) {
                        Some(index) => *index,
                        None => {
                            let index = order.len();
                            lookup.insert(vertex.id(), index);
                            order.push(vertex.clone());
                            incident.push(Vec::new());
                            index
                        }
                    };
                    if let Some(list) = incident.get_mut(idx)
                        && !list.contains(&face_idx)
                    {
                        list.push(face_idx);
                    }
                }
            }
        }
    }
    order.into_iter().zip(incident).collect()
}

fn gather_constraints<'a>(
    indices: &[usize],
    constraints: &'a [Option<Constraint>],
    optional: &[bool],
    include_optional: bool,
) -> Vec<&'a Constraint> {
    let mut selected: Vec<&Constraint> = Vec::new();
    for face_idx in indices {
        if !include_optional && optional.get(*face_idx).copied().unwrap_or(false) {
            continue;
        }
        let Some(constraint) = constraints.get(*face_idx).and_then(|c| c.as_ref()) else {
            continue;
        };
        if selected
            .iter()
            .any(|existing| same_constraint(existing, constraint))
        {
            continue;
        }
        selected.push(constraint);
    }
    selected
}

fn solve_with_optional(
    indices: &[usize],
    constraints: &[Option<Constraint>],
    optional: &[bool],
    guess: Point3,
    scale: f64,
) -> OffsetResult<Point3> {
    let has_optional = indices
        .iter()
        .any(|face_idx| optional.get(*face_idx).copied().unwrap_or(false));
    let full = gather_constraints(indices, constraints, optional, true);
    match solve_point(&full, guess, scale) {
        Ok(point) => Ok(point),
        Err(error) if has_optional => {
            let reduced = gather_constraints(indices, constraints, optional, false);
            solve_point(&reduced, guess, scale).map_err(|_| error)
        }
        Err(error) => Err(error),
    }
}

fn build_identity_layer(faces: &[MFace]) -> MappedLayer {
    let (records, _) = collect_edge_records(faces);
    let mut edges: HashMap<EdgeId<ModelCurve>, (bool, MEdge)> = HashMap::default();
    for record in records {
        edges.insert(
            record.canonical.id(),
            (record.orientation, record.canonical.clone()),
        );
    }
    MappedLayer { edges }
}

fn build_layer(
    faces: &[MFace],
    constraints: Vec<Option<Constraint>>,
    optional: Vec<bool>,
    scale: f64,
) -> OffsetResult<MappedLayer> {
    let (edge_records, _) = collect_edge_records(faces);
    let vertex_incidence = collect_vertex_incidence(faces);
    let mut mapped_vertices: HashMap<VertexId<Point3>, Vertex<Point3>> = HashMap::default();
    for (vertex, incidence) in &vertex_incidence {
        let point = solve_with_optional(incidence, &constraints, &optional, vertex.point(), scale)?;
        mapped_vertices.insert(vertex.id(), Vertex::new(point));
    }
    let mut mapped_edges: HashMap<EdgeId<ModelCurve>, (bool, MEdge)> = HashMap::default();
    let mut curve_scratch: ScratchVec<Point3> = ScratchVec::new();
    let mut budget = ComputeBudget::meshing_default();
    for record in &edge_records {
        let active = gather_constraints(&record.faces, &constraints, &optional, true);
        let reduced = gather_constraints(&record.faces, &constraints, &optional, false);
        let edge = &record.canonical;
        let start_vertex = mapped_vertices
            .get(&edge.front().id())
            .ok_or(OffsetError::InvalidOutput("mapped edge vertex missing"))?
            .clone();
        let back_vertex = mapped_vertices
            .get(&edge.back().id())
            .ok_or(OffsetError::InvalidOutput("mapped edge vertex missing"))?
            .clone();
        let ordered_curve = edge.oriented_curve();
        let endpoints_satisfy = |constraints: &[&Constraint]| -> bool {
            let tolerance = 1.0e-7 * scale.max(1.0);
            [start_vertex.point(), back_vertex.point()]
                .into_iter()
                .all(|point| {
                    constraints.iter().all(|constraint| {
                        let mut hint = None;
                        constraint
                            .value_and_gradient(point, &mut hint)
                            .is_ok_and(|(value, _)| value.abs() <= tolerance)
                    })
                })
        };
        // INVARIANT (WHY): Edge interior samples must satisfy the same
        // constraint subset as the already-solved endpoints; mixing active
        // optional open-face constraints with endpoints that fell back to the
        // reduced solver creates a boundary-layer jump and pathological
        // rim-surface tessellation. Guarded by
        // `stage2g_3_chaining_acid_audit::chain_c_spline_draft_shell_generalized_3axis`
        // and `shell_acid_fillet_3edge::acid_fillet_3edge_shell`.
        let mapped_curve = if endpoints_satisfy(&active) {
            match map_edge_curve_with_scratch(
                &ordered_curve,
                &active,
                start_vertex.point(),
                back_vertex.point(),
                scale,
                &mut curve_scratch,
                &mut budget,
            ) {
                Ok(curve) => curve,
                Err(error) => map_edge_curve_with_scratch(
                    &ordered_curve,
                    &reduced,
                    start_vertex.point(),
                    back_vertex.point(),
                    scale,
                    &mut curve_scratch,
                    &mut budget,
                )
                .map_err(|_| error)?,
            }
        } else {
            map_edge_curve_with_scratch(
                &ordered_curve,
                &reduced,
                start_vertex.point(),
                back_vertex.point(),
                scale,
                &mut curve_scratch,
                &mut budget,
            )
            .map_err(|_| OffsetError::TopologyCollapsed)?
        };
        let mapped_edge = Edge::new_unchecked(&start_vertex, &back_vertex, mapped_curve);
        mapped_edges.insert(edge.id(), (record.orientation, mapped_edge));
    }
    Ok(MappedLayer {
        edges: mapped_edges,
    })
}

fn map_edge_curve(
    curve: &ModelCurve,
    active: &[&Constraint],
    start: Point3,
    end: Point3,
    scale: f64,
) -> OffsetResult<ModelCurve> {
    let mut scratch = ScratchVec::new();
    let mut budget = ComputeBudget::meshing_default();
    map_edge_curve_with_scratch(curve, active, start, end, scale, &mut scratch, &mut budget)
}

fn map_edge_curve_with_scratch(
    curve: &ModelCurve,
    active: &[&Constraint],
    start: Point3,
    end: Point3,
    scale: f64,
    points: &mut ScratchVec<Point3>,
    budget: &mut ComputeBudget,
) -> OffsetResult<ModelCurve> {
    const SAMPLES: usize = 65;
    let line = if let ModelCurve::Line(line) = curve {
        Some(*line)
    } else {
        let (t0, t1) = curve.range_tuple();
        if !(t0.is_finite() && t1.is_finite()) || (t1 - t0).abs() <= f64::EPSILON {
            return Err(OffsetError::UnsupportedSurface);
        }
        let probes: Vec<Point3> = [0.0, 0.25, 0.5, 0.75, 1.0]
            .into_iter()
            .map(|fraction| curve.evaluate(t0 + (t1 - t0) * fraction))
            .collect();
        let bounds: BoundingBox<Point3> = probes.iter().copied().collect();
        let line_scale = bounds.diameter().max(1.0);
        points_are_collinear(&probes, line_scale).then(|| {
            Line(
                *probes.first().unwrap_or(&probes[0]),
                *probes.last().unwrap_or(&probes[0]),
            )
        })
    };
    let range = if line.is_none() {
        let (t0, t1) = curve.range_tuple();
        if !(t0.is_finite() && t1.is_finite()) || (t1 - t0).abs() <= f64::EPSILON {
            return Err(OffsetError::UnsupportedSurface);
        }
        Some((t0, t1))
    } else {
        None
    };
    let evaluate = |fraction: f64| match line {
        Some(line) => line.0 + (line.1 - line.0) * fraction,
        None => {
            let (t0, t1) = range.unwrap_or((0.0, 1.0));
            curve.evaluate(t0 + (t1 - t0) * fraction)
        }
    };
    if active.is_empty() && line.is_some() {
        if start.distance(end) <= TOLERANCE {
            return Err(OffsetError::TopologyCollapsed);
        }
        return Ok(ModelCurve::Line(Line(start, end)));
    }
    if line.is_some()
        && active
            .iter()
            .all(|constraint| !matches!(constraint, Constraint::Generic { .. }))
    {
        if start.distance(end) <= TOLERANCE {
            return Err(OffsetError::TopologyCollapsed);
        }
        return Ok(ModelCurve::Line(Line(start, end)));
    }
    points.clear();
    points
        .try_reserve(SAMPLES, budget)
        .map_err(|_| OffsetError::InvalidOutput("edge sampling exceeded memory budget"))?;
    points.push(start);
    for sample in 1..SAMPLES - 1 {
        let fraction = sample as f64 / (SAMPLES - 1) as f64;
        // INVARIANT (WHY): On a single-face boundary (`active.len() == 1`, e.g.
        // `thicken_surface`), `chord` flattens planar circular holes into lines
        // and turns spherical/toroidal small-circle boundaries into great-circle
        // or inner-tube arcs. Starting Newton from `original` projects each
        // sample orthogonally onto the offset carrier. For multi-face
        // intersections (`active.len() > 1`), `chord` keeps Newton on the
        // intersection branch inside `[start, end]`. Guarded by
        // `thicken_surface_generalized_3axis` and
        // `stage2g_3_chaining_acid_audit::chain_c_spline_draft_shell_generalized_3axis`.
        let chord = start + (end - start) * fraction;
        let original = evaluate(fraction);
        let point = if active.len() == 1 {
            solve_point(active, original, scale).or_else(|_| solve_point(active, chord, scale))?
        } else {
            solve_point(active, chord, scale).or_else(|_| solve_point(active, original, scale))?
        };
        if points
            .as_slice()
            .last()
            .is_none_or(|last| last.distance(point) > 1.0e-12 * scale.max(1.0))
        {
            points.push(point);
        }
    }
    if points
        .as_slice()
        .last()
        .is_none_or(|last| last.distance(end) > 1.0e-12 * scale.max(1.0))
    {
        points.push(end);
    } else if let Some(last) = points.as_mut_slice().last_mut() {
        *last = end;
    }
    let slice = points.as_slice();
    if slice.len() == 2 || points_are_collinear(slice, scale) {
        return Ok(ModelCurve::Line(Line(
            slice[0],
            *slice
                .last()
                .ok_or(OffsetError::InvalidOutput("empty mapped edge"))?,
        )));
    }
    if let Some(circle) = exact_circle_arc_from_samples(slice, scale) {
        return Ok(circle);
    }
    let curve = interpolate_points(slice)?;
    Ok(ModelCurve::NurbsCurve(curve))
}

fn exact_circle_arc_from_samples(points: &[Point3], scale: f64) -> Option<ModelCurve> {
    if points.len() < 3 {
        return None;
    }
    let start = points[0];
    let end = *points.last()?;
    if start.distance(end) <= TOLERANCE {
        return exact_full_circle_from_samples(points, scale);
    }
    let middle = points[points.len() / 2];
    let v0 = middle - start;
    let v1 = end - start;
    let normal = v0.cross(v1);
    let det_normal = normal.magnitude2();
    if !det_normal.is_finite() || det_normal <= 1.0e-24 * scale.max(1.0).powi(4) {
        return None;
    }
    let a2 = v0.magnitude2();
    let ab = v0.dot(v1);
    let b2 = v1.magnitude2();
    let alpha = b2 * (a2 - ab) / (2.0 * det_normal);
    let beta = a2 * (b2 - ab) / (2.0 * det_normal);
    let center = start + v0 * alpha + v1 * beta;
    let radius = center.distance(start);
    if !radius.is_finite() || radius <= TOLERANCE {
        return None;
    }
    let tolerance = 1.0e-8 * scale.max(1.0);
    let normal = normal / normal.magnitude();
    if points.iter().any(|point| {
        let offset = *point - center;
        (offset.magnitude() - radius).abs() > tolerance || offset.dot(normal).abs() > tolerance
    }) {
        return None;
    }
    let u = (start - center) / radius;
    let mut axis = normal;
    let v_mid = axis.cross(u);
    let mid_angle = {
        let offset = middle - center;
        offset.dot(v_mid).atan2(offset.dot(u))
    };
    if mid_angle < 0.0 {
        axis = -axis;
    }
    let v = axis.cross(u);
    let angle_of = |point: Point3| {
        let offset = point - center;
        let mut angle = offset.dot(v).atan2(offset.dot(u));
        if angle < 0.0 {
            angle += std::f64::consts::TAU;
        }
        angle
    };
    let mid_angle = angle_of(middle);
    let end_angle = angle_of(end);
    if end_angle <= TOLERANCE || mid_angle <= TOLERANCE || mid_angle >= end_angle + TOLERANCE {
        return None;
    }
    let curve = truck_craft_modeling::ellipse_arc(center, u, v, radius, radius, 0.0, end_angle);
    let (curve_start, curve_mid) = (curve.evaluate(0.0), curve.evaluate(0.5));
    if curve_start.distance(start) <= tolerance * 32.0
        && curve_mid.distance(middle) <= tolerance * 32.0
    {
        Some(curve)
    } else {
        None
    }
}

fn exact_full_circle_from_samples(points: &[Point3], scale: f64) -> Option<ModelCurve> {
    if points.len() < 5 {
        return None;
    }
    let start = points[0];
    let third = points[points.len() / 3];
    let two_thirds = points[(2 * points.len()) / 3];
    let v0 = third - start;
    let v1 = two_thirds - start;
    let normal = v0.cross(v1);
    let det_normal = normal.magnitude2();
    if !det_normal.is_finite() || det_normal <= 1.0e-24 * scale.max(1.0).powi(4) {
        return None;
    }
    let a2 = v0.magnitude2();
    let ab = v0.dot(v1);
    let b2 = v1.magnitude2();
    let alpha = b2 * (a2 - ab) / (2.0 * det_normal);
    let beta = a2 * (b2 - ab) / (2.0 * det_normal);
    let center = start + v0 * alpha + v1 * beta;
    let radius = center.distance(start);
    if !radius.is_finite() || radius <= TOLERANCE {
        return None;
    }
    let tolerance = 1.0e-8 * scale.max(1.0);
    let axis = normal / normal.magnitude();
    if points.iter().any(|point| {
        let offset = *point - center;
        (offset.magnitude() - radius).abs() > tolerance || offset.dot(axis).abs() > tolerance
    }) {
        return None;
    }
    let u = (start - center) / radius;
    let mut v = axis.cross(u);
    let third_angle = (third - center).dot(v).atan2((third - center).dot(u));
    if third_angle < 0.0 {
        v = -v;
    }
    let curve =
        truck_craft_modeling::ellipse_arc(center, u, v, radius, radius, 0.0, std::f64::consts::TAU);
    let middle = points[points.len() / 2];
    if curve.evaluate(0.0).distance(start) <= tolerance * 32.0
        && curve.evaluate(0.5).distance(middle) <= tolerance * 32.0
    {
        Some(curve)
    } else {
        None
    }
}

fn points_are_collinear(points: &[Point3], scale: f64) -> bool {
    let Some(first) = points.first().copied() else {
        return false;
    };
    let Some(last) = points.last().copied() else {
        return false;
    };
    let chord = last - first;
    let length = chord.magnitude();
    if !length.is_finite() || length <= TOLERANCE {
        return false;
    }
    let direction = chord / length;
    let tolerance = 1.0e-7 * scale.max(1.0);
    points.iter().all(|point| {
        let relative = *point - first;
        let perpendicular = relative - direction * relative.dot(direction);
        perpendicular.magnitude() <= tolerance
    })
}

fn interpolate_points(points: &[Point3]) -> OffsetResult<NurbsCurve<Vector4>> {
    let count = points.len();
    if count < 2 {
        return Err(OffsetError::InvalidOutput("degenerate mapped curve"));
    }
    let degree = 3usize.min(count - 1);
    let lengths: Vec<f64> = points
        .windows(2)
        .map(|window| window[0].distance(window[1]))
        .collect();
    let total: f64 = lengths.iter().sum();
    let parameters: Vec<f64> = if total.is_finite() && total > TOLERANCE {
        std::iter::once(0.0)
            .chain(lengths.iter().scan(0.0, |run, length| {
                *run += length / total;
                Some(*run)
            }))
            .collect()
    } else {
        (0..count)
            .map(|index| index as f64 / (count - 1) as f64)
            .collect()
    };
    let knots: Vec<f64> = std::iter::repeat_n(0.0, degree + 1)
        .chain(
            (1..count - degree)
                .map(|index| parameters[index..index + degree].iter().sum::<f64>() / degree as f64),
        )
        .chain(std::iter::repeat_n(1.0, degree + 1))
        .collect();
    let parameter_points: Vec<(f64, Point3)> =
        parameters.into_iter().zip(points.iter().copied()).collect();
    let interpolated = BsplineCurve::try_interpolate(KnotVector::from(knots), parameter_points)
        .map_err(|_| OffsetError::InvalidOutput("curve interpolation failed"))?;
    let homogeneous: BsplineCurve<Vector4> = BsplineCurve::lift_up(interpolated);
    Ok(NurbsCurve::new(homogeneous))
}

fn mapped_wire(
    wire: &MWire,
    edges: &HashMap<EdgeId<ModelCurve>, (bool, MEdge)>,
) -> OffsetResult<MWire> {
    let mut result = Vec::with_capacity(wire.len());
    for edge in wire.iter() {
        let (first_orientation, mapped) = edges
            .get(&edge.id())
            .ok_or(OffsetError::InvalidOutput("mapped edge missing"))?;
        let mapped = if edge.orientation() == *first_orientation {
            mapped.clone()
        } else {
            mapped.inverse()
        };
        result.push(mapped);
    }
    Ok(Wire::from(result))
}

fn build_layer_face(
    face: &MFace,
    target_surface: &ModelSurface,
    layer: &MappedLayer,
    face_orientation: bool,
) -> OffsetResult<MFace> {
    let wires: Vec<MWire> = face
        .absolute_boundaries()
        .iter()
        .map(|wire| mapped_wire(wire, &layer.edges))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let mut built = Face::new_unchecked(wires, target_surface.clone());
    if !face_orientation {
        built.invert();
    }
    Ok(built)
}

fn build_layer_face_with_chains(
    face: &MFace,
    target_surface: &ModelSurface,
    layer: &MappedLayer,
    face_orientation: bool,
    split_chains: &SplitChains<ModelCurve>,
) -> OffsetResult<MFace> {
    let wires: Vec<MWire> = face
        .absolute_boundaries()
        .iter()
        .map(|wire| {
            let mapped = mapped_wire(wire, &layer.edges)?;
            if split_chains.is_empty() {
                Ok(mapped)
            } else {
                Ok(MWire::from(expand_wire(&mapped, split_chains)))
            }
        })
        .collect::<OffsetResult<Vec<_>>>()?;
    let mut built = Face::new_unchecked(wires, target_surface.clone());
    if !face_orientation {
        built.invert();
    }
    Ok(built)
}

/// Input accepted by [`thicken_surface`].
pub trait ThickenInput {
    /// Returns the faces forming the surface patch to thicken.
    fn thicken_faces(&self) -> OffsetResult<Vec<MFace>>;
}

impl ThickenInput for MFace {
    fn thicken_faces(&self) -> OffsetResult<Vec<MFace>> {
        Ok(vec![self.clone()])
    }
}

impl ThickenInput for MShell {
    fn thicken_faces(&self) -> OffsetResult<Vec<MFace>> {
        Ok(self.face_iter().cloned().collect())
    }
}

impl ThickenInput for MSolid {
    fn thicken_faces(&self) -> OffsetResult<Vec<MFace>> {
        let faces: Vec<MFace> = self.face_iter().cloned().collect();
        (faces.len() == 1)
            .then_some(faces)
            .ok_or(OffsetError::UnsupportedSurface)
    }
}

impl ThickenInput for [MFace] {
    fn thicken_faces(&self) -> OffsetResult<Vec<MFace>> {
        Ok(self.to_vec())
    }
}

impl ThickenInput for Vec<MFace> {
    fn thicken_faces(&self) -> OffsetResult<Vec<MFace>> {
        Ok(self.clone())
    }
}

fn effective_offsets(thickness: f64, side: OffsetSide) -> (f64, f64) {
    match side {
        OffsetSide::Inward => (-thickness, 0.0),
        OffsetSide::Outward => (0.0, thickness),
        OffsetSide::Centered => (-0.5 * thickness, 0.5 * thickness),
    }
}

fn build_single_face_layer(
    face: &MFace,
    effective_distance: f64,
    scale: f64,
) -> OffsetResult<(MappedLayer, Option<MFace>, Option<ModelSurface>, bool)> {
    let orientation_sign = if face.orientation() { 1.0 } else { -1.0 };
    let carrier_distance = effective_distance * orientation_sign;
    if carrier_distance.abs() <= f64::EPSILON {
        // Build an exact unshifted layer so zero-distance sides retain the
        // source geometry and parameterization.
        let surface = face.surface();
        let mut edges: HashMap<EdgeId<ModelCurve>, (bool, MEdge)> = HashMap::default();
        for wire in face.absolute_boundaries() {
            for edge in wire.iter() {
                edges
                    .entry(edge.id())
                    .or_insert_with(|| (edge.orientation(), edge.clone()));
            }
        }
        let layer = MappedLayer { edges };
        let face_copy = face.clone();
        return Ok((layer, Some(face_copy), Some(surface), false));
    }
    let outcome = offset_carrier(&face.surface(), carrier_distance)?;
    let CarrierOutcome::Target(target) = outcome else {
        return Ok((
            MappedLayer {
                edges: HashMap::default(),
            },
            None,
            None,
            true,
        ));
    };
    let OffsetTarget {
        surface: target_surface,
        constraint,
        representation: _,
    } = *target;
    let layer = build_layer(
        std::slice::from_ref(face),
        vec![Some(constraint)],
        vec![false],
        scale,
    )?;
    Ok((layer, None, Some(target_surface), false))
}

/// Thickens an open surface patch or a closed single-face carrier into a solid.
///
/// `Inward` grows opposite to the face outward normal, `Outward` grows along
/// it, and `Centered` straddles the source face symmetrically. Open patches
/// receive ruled rim faces; a closed carrier with no boundary wires becomes a
/// two-shell hollow body (outer plus inverted inner shell).
pub fn thicken_surface<P: ThickenInput + ?Sized>(
    profile: &P,
    thickness: f64,
    side: OffsetSide,
) -> OffsetResult<MSolid> {
    let solid = thicken_surface_impl(profile, thickness, side)?;
    seal_offset_solid(solid)
}

fn thicken_surface_impl<P: ThickenInput + ?Sized>(
    profile: &P,
    thickness: f64,
    side: OffsetSide,
) -> OffsetResult<MSolid> {
    if !thickness.is_finite() || thickness <= TOLERANCE {
        return Err(OffsetError::InvalidDistance);
    }
    let faces = profile.thicken_faces()?;
    if faces.len() != 1 {
        return Err(OffsetError::UnsupportedSurface);
    }
    let face = &faces[0];
    let scale = {
        let bounds: BoundingBox<Point3> = face.vertex_iter().map(|vertex| vertex.point()).collect();
        if bounds.is_empty() {
            1.0
        } else {
            bounds.diameter().max(1.0)
        }
    };
    let (d_low, d_high) = effective_offsets(thickness, side);
    let (low_layer, low_copy, low_surface, low_vanished) =
        build_single_face_layer(face, d_low, scale)?;
    let (high_layer, high_copy, high_surface, high_vanished) =
        build_single_face_layer(face, d_high, scale)?;
    if low_vanished || high_vanished {
        return Err(OffsetError::TopologyCollapsed);
    }
    let low_surface = match low_surface {
        Some(surface) => surface,
        None => return Err(OffsetError::TopologyCollapsed),
    };
    let high_surface = match high_surface {
        Some(surface) => surface,
        None => return Err(OffsetError::TopologyCollapsed),
    };
    let high_face = match high_copy {
        Some(face_copy) => {
            let original_orientation = face_copy.orientation();
            let mut result = face_copy;
            if result.orientation() != original_orientation {
                result.invert();
            }
            result
        }
        None => build_layer_face(face, &high_surface, &high_layer, face.orientation())?,
    };
    let low_face = match low_copy {
        Some(face_copy) => {
            let mut result = face_copy;
            if result.orientation() == face.orientation() {
                result.invert();
            }
            result
        }
        None => build_layer_face(face, &low_surface, &low_layer, !face.orientation())?,
    };
    if face.boundaries().is_empty() {
        let outer_shell = MShell::from(vec![high_face]);
        let inner_shell = MShell::from(vec![low_face]);
        let solid = MSolid::new_unchecked(vec![outer_shell, inner_shell]);
        validate_output_solid(&solid, scale, None)?;
        return Ok(solid);
    }
    // INVARIANT (WHY): Every boundary loop (outer perimeter and all inner
    // holes) of the source face must produce a closed ruled rim wall so inner
    // holes are never dropped or left open before `audit_and_seal`. Guarded by
    // `thicken_surface_generalized_3axis`.
    let expected_loops = face.boundaries().len();
    let mut faces_out = vec![high_face, low_face];
    let mut rim_loops_built = 0usize;
    for wire in face.boundaries() {
        let high_wire = mapped_wire(&wire, &high_layer.edges)?;
        let low_wire = mapped_wire(&wire, &low_layer.edges)?;
        let skin = builder::try_skin_wires::<ModelCurve, ModelSurface>(&[low_wire, high_wire])
            .map_err(|_| OffsetError::InvalidOutput("rim skin failed"))?;
        faces_out.extend(skin);
        rim_loops_built += 1;
    }
    if rim_loops_built != expected_loops {
        return Err(OffsetError::InvalidOutput(
            "thickened rim loop count mismatch",
        ));
    }
    let shell = MShell::from(faces_out);
    if shell.shell_condition() != ShellCondition::Closed {
        return Err(OffsetError::InvalidOutput("thickened shell is not closed"));
    }
    let solid = MSolid::new_unchecked(vec![shell]);
    validate_output_solid(&solid, scale, None)?;
    Ok(solid)
}

fn check_opposing_closed_planes(
    faces: &[MFace],
    open_set: &HashMap<FaceId<ModelSurface>, ()>,
    inward_distance: f64,
    scale: f64,
) -> ShellResult<()> {
    let tol = (scale * 1.0e-6).max(TOLERANCE);
    let planes: Vec<(Point3, Vector3)> = faces
        .iter()
        .filter(|face| !open_set.contains_key(&face.id()))
        .filter_map(|face| match face.oriented_surface() {
            ModelSurface::Plane(plane) => {
                let n = plane.normal().normalize();
                if n.magnitude().is_finite() && n.magnitude() > 0.5 {
                    let p = face
                        .vertex_iter()
                        .next()
                        .map(|v| v.point())
                        .unwrap_or_else(|| plane.origin());
                    Some((p, n))
                } else {
                    None
                }
            }
            _ => None,
        })
        .collect();
    for i in 0..planes.len() {
        for j in (i + 1)..planes.len() {
            let (pi, ni) = planes[i];
            let (pj, nj) = planes[j];
            if ni.dot(nj) >= -0.9999 {
                continue;
            }
            let gap = (pj - pi).dot(nj);
            if gap > tol && 2.0 * inward_distance >= gap - tol {
                return Err(ShellError::WallTooThick);
            }
        }
    }
    Ok(())
}

fn validate_output_solid(solid: &MSolid, scale: f64, max_volume: Option<f64>) -> OffsetResult<()> {
    if solid.boundaries().is_empty() {
        return Err(OffsetError::InvalidOutput("no boundary shells"));
    }
    for shell in solid.boundaries() {
        if shell.shell_condition() != ShellCondition::Closed {
            return Err(OffsetError::InvalidOutput("shell is not closed"));
        }
    }
    // INVARIANT (WHY): Scaling the validation tessellation tolerance directly
    // with `scale` without a hard `1e-2` upper clamp prevents quadratic
    // triangle and RAM blowups (`157 MiB` on `scale = 100x` spherical
    // thickening) while maintaining uniform relative accuracy across scales.
    // Guarded by
    // `stage2g_2a_ram_and_transversal::thicken_surface_multiscale_and_rotated_bounded`.
    let validate_tol = (scale * 2.0e-3).max(1.0e-5);
    let triangulated = solid.triangulation_with_options(TessellationOptions {
        tolerance: validate_tol,
        repair_collapsed_poles: false,
        ..Default::default()
    });
    let volume = signed_volume_from_triangulated(&triangulated);
    if !volume.is_finite() || volume <= TOLERANCE {
        return Err(OffsetError::InvalidOutput("non-positive volume"));
    }
    if let Some(orig) = max_volume
        && volume >= orig
    {
        return Err(OffsetError::InvalidOutput(
            "shelled volume exceeds input volume",
        ));
    }
    let area = surface_area_from_triangulated(&triangulated);
    if !area.is_finite() || area <= TOLERANCE {
        return Err(OffsetError::InvalidOutput(
            "non-finite or degenerate surface area",
        ));
    }
    let out_bounds: BoundingBox<Point3> =
        solid.vertex_iter().map(|vertex| vertex.point()).collect();
    let extent = if out_bounds.is_empty() {
        1.0e-9
    } else {
        out_bounds.diameter().max(1.0e-9)
    };
    if let Some(defect) = winding_field_defect_from_triangulated(&triangulated, false, extent) {
        return Err(OffsetError::InvalidOutput(match defect {
            crate::post_audit::WindingFieldDefect::DoubleCoverOverlap => {
                "double-cover winding overlap"
            }
            crate::post_audit::WindingFieldDefect::InvertedShell => "inverted winding shell",
        }));
    }
    Ok(())
}

/// Offsets all faces of a closed solid by a signed distance.
///
/// Positive distance expands the solid along outward face normals, negative
/// distance shrinks it into the material. Analytic carriers stay analytic. A
/// vanishing face is fail-closed [`OffsetError::TopologyCollapsed`] when the
/// remaining faces cannot form a valid shell.
pub fn offset_solid(solid: &MSolid, distance: f64) -> OffsetResult<MSolid> {
    let result = offset_solid_impl(solid, distance)?;
    seal_offset_solid(result)
}

fn planar_face_twice_signed_area(face: &MFace) -> Option<f64> {
    let ModelSurface::Plane(plane) = face.oriented_surface() else {
        return None;
    };
    let normal = plane.normal();
    let norm_len = normal.magnitude();
    if !norm_len.is_finite() || norm_len <= 1.0e-12 {
        return None;
    }
    let unit = normal / norm_len;
    let origin = plane.origin();
    let mut twice_area = 0.0_f64;
    for wire in face.boundaries() {
        for edge in wire.edge_iter() {
            let curve = edge.oriented_curve();
            match curve {
                ModelCurve::Line(line) => {
                    twice_area += (line.0 - origin).cross(line.1 - origin).dot(unit);
                }
                _ => {
                    let (t0, t1) = curve.range_tuple();
                    if !(t0.is_finite() && t1.is_finite()) {
                        return None;
                    }
                    const SAMPLES: usize = 16;
                    let mut prev = curve.evaluate(t0);
                    for step in 1..=SAMPLES {
                        let t = t0 + (t1 - t0) * (step as f64 / SAMPLES as f64);
                        let curr = curve.evaluate(t);
                        twice_area += (prev - origin).cross(curr - origin).dot(unit);
                        prev = curr;
                    }
                }
            }
        }
    }
    Some(twice_area)
}

/// Rejects topology-preserving offsets that collapsed or reversed any linear
/// edge or inverted any planar face past the medial axis.
// INVARIANT (WHY): Double-axis inward inversion (e.g. `4 < |d| < 5` on a
// `10x8x6` cuboid, or an over-offset triangular prism with no opposing
// parallel walls) preserves positive 3D signed volume (`(+)(-)(-) > 0`) while
// inverting individual face wires and normals (`WINDING_JUMP_BROKEN`). Every
// surviving linear edge must keep positive forward projection and every
// surviving planar face must keep strictly positive signed 2D area along its
// outward normal. Guarded by
// `stage2g_2a_ram_and_transversal::offset_vanished_inward_sweep_never_inverts_winding`.
fn validate_layer_non_inversion(
    original_faces: &[MFace],
    mapped_faces: &[MFace],
    layer: &MappedLayer,
    scale: f64,
) -> OffsetResult<()> {
    let edge_tol = (scale * 1.0e-7).max(TOLERANCE);
    let area_tol = edge_tol * edge_tol;
    let (records, _) = collect_edge_records(original_faces);
    for record in &records {
        let orig = &record.canonical;
        let orig_chord = orig.back().point() - orig.front().point();
        let orig_len = orig_chord.magnitude();
        if !orig_len.is_finite() || orig_len <= edge_tol {
            continue;
        }
        let Some((first_orientation, mapped)) = layer.edges.get(&orig.id()) else {
            return Err(OffsetError::InvalidOutput("mapped edge missing"));
        };
        let mapped_aligned = if orig.orientation() == *first_orientation {
            mapped.clone()
        } else {
            mapped.inverse()
        };
        let mapped_chord = mapped_aligned.back().point() - mapped_aligned.front().point();
        let mapped_len = mapped_chord.magnitude();
        if !mapped_len.is_finite() || mapped_len <= edge_tol {
            return Err(OffsetError::TopologyCollapsed);
        }
        let is_linear = matches!(orig.oriented_curve(), ModelCurve::Line(_))
            || matches!(mapped_aligned.oriented_curve(), ModelCurve::Line(_));
        if is_linear && orig_chord.dot(mapped_chord) <= 0.0 {
            return Err(OffsetError::TopologyCollapsed);
        }
    }
    for (orig_face, mapped_face) in original_faces.iter().zip(mapped_faces.iter()) {
        if let (Some(orig_area), Some(mapped_area)) = (
            planar_face_twice_signed_area(orig_face),
            planar_face_twice_signed_area(mapped_face),
        ) && (!mapped_area.is_finite()
            || mapped_area.abs() <= area_tol
            || orig_area * mapped_area <= 0.0)
        {
            return Err(OffsetError::TopologyCollapsed);
        }
    }
    Ok(())
}

fn offset_solid_impl(solid: &MSolid, distance: f64) -> OffsetResult<MSolid> {
    if !distance.is_finite() {
        return Err(OffsetError::InvalidDistance);
    }
    if solid.boundaries().len() != 1 {
        return Err(OffsetError::UnsupportedSurface);
    }
    let shell = &solid.boundaries()[0];
    if shell.shell_condition() != ShellCondition::Closed {
        return Err(OffsetError::InvalidOutput("input shell is not closed"));
    }
    let faces: Vec<MFace> = shell.face_iter().cloned().collect();
    if faces.is_empty() {
        return Err(OffsetError::UnsupportedSurface);
    }
    let scale = solid_scale(shell);
    if distance < 0.0 {
        check_opposing_closed_planes(&faces, &HashMap::default(), -distance, scale)
            .map_err(|_| OffsetError::TopologyCollapsed)?;
    }
    let mut constraints = Vec::with_capacity(faces.len());
    let mut targets = Vec::with_capacity(faces.len());
    let mut vanished = Vec::with_capacity(faces.len());
    for face in &faces {
        let orientation_sign = if face.orientation() { 1.0 } else { -1.0 };
        let carrier_distance = distance * orientation_sign;
        match offset_carrier(&face.surface(), carrier_distance)? {
            CarrierOutcome::Vanished => {
                constraints.push(None);
                targets.push(None);
                vanished.push(true);
            }
            CarrierOutcome::Target(target) => {
                let OffsetTarget {
                    surface,
                    constraint,
                    representation: _,
                } = *target;
                constraints.push(Some(constraint));
                targets.push(Some(surface));
                vanished.push(false);
            }
        }
    }
    if vanished.iter().all(|flag| *flag) {
        return Err(OffsetError::TopologyCollapsed);
    }
    if vanished.iter().any(|flag| *flag) {
        return collapse_vanished_offset_solid(&faces, &constraints, &targets, &vanished, scale);
    }
    let optional = vec![false; faces.len()];
    let layer = build_layer(&faces, constraints, optional, scale)?;
    let mut new_faces = Vec::with_capacity(faces.len());
    for (face_idx, face) in faces.iter().enumerate() {
        let surface = targets
            .get(face_idx)
            .and_then(|s| s.as_ref())
            .ok_or(OffsetError::TopologyCollapsed)?;
        new_faces.push(build_layer_face(face, surface, &layer, face.orientation())?);
    }
    validate_layer_non_inversion(&faces, &new_faces, &layer, scale)?;
    let new_shell = MShell::from(new_faces);
    if new_shell.shell_condition() != ShellCondition::Closed {
        return Err(OffsetError::InvalidOutput("offset shell is not closed"));
    }
    let result = MSolid::new_unchecked(vec![new_shell]);
    validate_output_solid(&result, scale, None)?;
    Ok(result)
}

fn collapse_vanished_offset_solid(
    faces: &[MFace],
    constraints: &[Option<Constraint>],
    targets: &[Option<ModelSurface>],
    vanished: &[bool],
    scale: f64,
) -> OffsetResult<MSolid> {
    let open_set: HashMap<FaceId<ModelSurface>, ()> = HashMap::default();
    match pre_check_planar_targets(faces, &open_set, targets, vanished, false) {
        Ok(clips) => {
            let polyhedron = build_convex_polyhedron(&clips, scale)?;
            let shell = MShell::from(polyhedron.faces);
            if shell.shell_condition() != ShellCondition::Closed {
                return Err(OffsetError::InvalidOutput("collapsed shell is not closed"));
            }
            let result = MSolid::try_new(vec![shell])
                .map_err(|_| OffsetError::InvalidOutput("collapsed solid is invalid"))?;
            validate_output_solid(&result, scale, None)?;
            Ok(result)
        }
        Err(OffsetError::UnsupportedSurface) => {
            collapse_general_vanished_solid(faces, constraints, targets, vanished, scale)
        }
        Err(error) => Err(error),
    }
}

#[derive(Clone, Copy)]
enum VanishedProjector {
    Point(Point3),
    Axis {
        origin: Point3,
        axis: Vector3,
    },
    Circle {
        center: Point3,
        axis: Vector3,
        major_radius: f64,
    },
}

impl VanishedProjector {
    fn project(self, point: Point3) -> Option<Point3> {
        match self {
            Self::Point(center) => Some(center),
            Self::Axis { origin, axis } => Some(origin + axis * (point - origin).dot(axis)),
            Self::Circle {
                center,
                axis,
                major_radius,
            } => {
                let delta = point - center;
                let radial = delta - axis * delta.dot(axis);
                let length = radial.magnitude();
                (length.is_finite() && length > TOLERANCE)
                    .then(|| center + (radial / length) * major_radius)
            }
        }
    }
}

fn vanished_projector(surface: &ModelSurface) -> OffsetResult<VanishedProjector> {
    if let Some(canonical) = CanonicalSurface::recognize(surface) {
        match canonical {
            CanonicalSurface::Sphere(sphere) => Ok(VanishedProjector::Point(sphere.center())),
            CanonicalSurface::Cone(cone) => Ok(VanishedProjector::Point(cone.apex())),
            CanonicalSurface::Cylinder(cylinder) => Ok(VanishedProjector::Axis {
                origin: cylinder.origin(),
                axis: cylinder.axis().normalize(),
            }),
            CanonicalSurface::Torus(torus) => Ok(VanishedProjector::Circle {
                center: torus.center(),
                axis: torus.axis().normalize(),
                major_radius: torus.major_radius(),
            }),
            CanonicalSurface::Plane(_) => Err(OffsetError::TopologyCollapsed),
        }
    } else if let Some((center, axis, major_radius, _, _)) = detect_toroidal_patch(surface)? {
        Ok(VanishedProjector::Circle {
            center,
            axis,
            major_radius,
        })
    } else if let Some((center, _, _)) = detect_spherical_patch(surface)? {
        Ok(VanishedProjector::Point(center))
    } else {
        Err(OffsetError::TopologyCollapsed)
    }
}

fn uf_find(parent: &mut [usize], mut index: usize) -> usize {
    while parent[index] != index {
        let next = parent[index];
        parent[index] = parent[next];
        index = next;
    }
    index
}

fn uf_union(parent: &mut [usize], a: usize, b: usize) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra != rb {
        if ra < rb {
            parent[rb] = ra;
        } else {
            parent[ra] = rb;
        }
    }
}

fn curve_midpoint_and_tangent(curve: &ModelCurve) -> OffsetResult<(Point3, Vector3)> {
    let (t0, t1) = curve.range_tuple();
    if !(t0.is_finite() && t1.is_finite()) || (t1 - t0).abs() <= f64::EPSILON {
        return Err(OffsetError::UnsupportedSurface);
    }
    let mid_t = 0.5 * (t0 + t1);
    let mid = curve.evaluate(mid_t);
    let tangent = curve.derivative(mid_t);
    Ok((mid, tangent))
}

/// Collapses vanished analytic faces on a general (possibly curved) solid by
/// unifying vertices along each vanished face's medial axis and stitching the
/// surviving neighbor surfaces directly along their intersection edges.
fn collapse_general_vanished_solid(
    faces: &[MFace],
    constraints: &[Option<Constraint>],
    targets: &[Option<ModelSurface>],
    vanished: &[bool],
    scale: f64,
) -> OffsetResult<MSolid> {
    let collapse_tol = (1.0e-5 * scale.max(1.0)).max(TOLERANCE * 100.0);
    let mut projectors: Vec<Option<VanishedProjector>> = vec![None; faces.len()];
    for (face_idx, face) in faces.iter().enumerate() {
        if vanished[face_idx] {
            projectors[face_idx] = Some(vanished_projector(&face.surface())?);
        }
    }

    // Collect all vertices deterministically in face/wire traversal order.
    let mut vertex_list: Vec<Vertex<Point3>> = Vec::new();
    let mut vertex_lookup: HashMap<VertexId<Point3>, usize> = HashMap::default();
    for face in faces {
        for wire in face.absolute_boundaries() {
            for edge in wire.iter() {
                for vertex in [edge.front(), edge.back()] {
                    vertex_lookup.entry(vertex.id()).or_insert_with(|| {
                        let idx = vertex_list.len();
                        vertex_list.push(vertex.clone());
                        idx
                    });
                }
            }
        }
    }

    let mut parent: Vec<usize> = (0..vertex_list.len()).collect();
    for (face_idx, face) in faces.iter().enumerate() {
        let Some(projector) = projectors[face_idx] else {
            continue;
        };
        let mut face_vertices: Vec<usize> = Vec::new();
        for wire in face.absolute_boundaries() {
            for edge in wire.iter() {
                for vertex in [edge.front(), edge.back()] {
                    if let Some(&idx) = vertex_lookup.get(&vertex.id())
                        && !face_vertices.contains(&idx)
                    {
                        face_vertices.push(idx);
                    }
                }
            }
        }
        let projected: Vec<Option<Point3>> = face_vertices
            .iter()
            .map(|&idx| projector.project(vertex_list[idx].point()))
            .collect();
        for a in 0..face_vertices.len() {
            let Some(pa) = projected[a] else {
                continue;
            };
            for b in (a + 1)..face_vertices.len() {
                let Some(pb) = projected[b] else {
                    continue;
                };
                if pa.distance(pb) <= collapse_tol {
                    uf_union(&mut parent, face_vertices[a], face_vertices[b]);
                }
            }
        }
    }

    // Compress all union-find roots.
    let roots: Vec<usize> = (0..vertex_list.len())
        .map(|idx| uf_find(&mut parent, idx))
        .collect();

    // Gather surviving-face incidence and original vertex positions per root.
    let mut root_faces: std::collections::BTreeMap<usize, Vec<usize>> =
        std::collections::BTreeMap::new();
    let mut root_vertices: std::collections::BTreeMap<usize, Vec<usize>> =
        std::collections::BTreeMap::new();
    for (face_idx, face) in faces.iter().enumerate() {
        if vanished[face_idx] {
            continue;
        }
        for wire in face.absolute_boundaries() {
            for edge in wire.iter() {
                for vertex in [edge.front(), edge.back()] {
                    if let Some(&idx) = vertex_lookup.get(&vertex.id()) {
                        let root = roots[idx];
                        let f_list = root_faces.entry(root).or_default();
                        if !f_list.contains(&face_idx) {
                            f_list.push(face_idx);
                        }
                        let v_list = root_vertices.entry(root).or_default();
                        if !v_list.contains(&idx) {
                            v_list.push(idx);
                        }
                    }
                }
            }
        }
    }

    let optional = vec![false; faces.len()];
    let mut mapped_vertices: HashMap<usize, Vertex<Point3>> = HashMap::default();
    for (&root, f_list) in &root_faces {
        let v_list = root_vertices
            .get(&root)
            .ok_or(OffsetError::TopologyCollapsed)?;
        let sum = v_list.iter().fold(Vector3::zero(), |acc, &idx| {
            acc + vertex_list[idx].point().to_vec()
        });
        let guess = Point3::from_vec(sum / v_list.len() as f64);
        let active = gather_constraints(f_list, constraints, &optional, true);
        let solved = solve_point(&active, guess, scale)?;
        mapped_vertices.insert(root, Vertex::new(solved));
    }

    let (edge_records, _) = collect_edge_records(faces);
    let mut collapsed_edges: HashMap<EdgeId<ModelCurve>, ()> = HashMap::default();
    let mut mapped_edges: HashMap<EdgeId<ModelCurve>, (bool, MEdge)> = HashMap::default();

    struct BoundaryStub {
        record_idx: usize,
        u: usize,
        w: usize,
        surv_faces: Vec<usize>,
        proj_mid: Option<Point3>,
        tangent: Vector3,
    }
    let mut stubs: Vec<BoundaryStub> = Vec::new();

    for (record_idx, record) in edge_records.iter().enumerate() {
        let surv_faces: Vec<usize> = record
            .faces
            .iter()
            .copied()
            .filter(|&fi| !vanished[fi])
            .collect();
        if surv_faces.is_empty() {
            continue;
        }
        let van_faces: Vec<usize> = record
            .faces
            .iter()
            .copied()
            .filter(|&fi| vanished[fi])
            .collect();
        let edge = &record.canonical;
        let &u_orig = vertex_lookup
            .get(&edge.front().id())
            .ok_or(OffsetError::InvalidOutput("edge front vertex missing"))?;
        let &w_orig = vertex_lookup
            .get(&edge.back().id())
            .ok_or(OffsetError::InvalidOutput("edge back vertex missing"))?;
        let u = roots[u_orig];
        let w = roots[w_orig];

        let ordered_curve = edge.oriented_curve();
        let (mid, tangent) = curve_midpoint_and_tangent(&ordered_curve)?;

        // Check whether this edge collapsed to a single point.
        if u == w {
            if u_orig != w_orig {
                collapsed_edges.insert(edge.id(), ());
                continue;
            }
            // Originally closed edge: check whether it collapsed under an adjacent vanished face.
            let closed_collapsed = van_faces.iter().any(|&fi| {
                projectors[fi].is_some_and(|proj| {
                    matches!(
                        (proj.project(edge.front().point()), proj.project(mid)),
                        (Some(pf), Some(pm)) if pf.distance(pm) <= collapse_tol
                    )
                })
            });
            if closed_collapsed {
                collapsed_edges.insert(edge.id(), ());
                continue;
            }
        }

        if van_faces.is_empty() {
            let active = gather_constraints(&surv_faces, constraints, &optional, true);
            let start_v = mapped_vertices
                .get(&u)
                .ok_or(OffsetError::InvalidOutput("mapped start vertex missing"))?;
            let end_v = mapped_vertices
                .get(&w)
                .ok_or(OffsetError::InvalidOutput("mapped end vertex missing"))?;
            let mapped_curve = map_edge_curve(
                &ordered_curve,
                &active,
                start_v.point(),
                end_v.point(),
                scale,
            )?;
            let mapped_edge = Edge::new_unchecked(start_v, end_v, mapped_curve);
            mapped_edges.insert(edge.id(), (record.orientation, mapped_edge));
        } else {
            let proj_mid = van_faces
                .iter()
                .find_map(|&fi| projectors[fi].and_then(|proj| proj.project(mid)));
            stubs.push(BoundaryStub {
                record_idx,
                u,
                w,
                surv_faces,
                proj_mid,
                tangent,
            });
        }
    }

    // Pair surviving boundary edges across vanished faces to stitch surviving neighbors directly.
    let mut paired = vec![false; stubs.len()];
    for i in 0..stubs.len() {
        if paired[i] {
            continue;
        }
        let key_i = (stubs[i].u.min(stubs[i].w), stubs[i].u.max(stubs[i].w));
        let mut best_match: Option<(usize, f64)> = None;
        for j in (i + 1)..stubs.len() {
            if paired[j] {
                continue;
            }
            let key_j = (stubs[j].u.min(stubs[j].w), stubs[j].u.max(stubs[j].w));
            if key_i != key_j {
                continue;
            }
            let dist = match (stubs[i].proj_mid, stubs[j].proj_mid) {
                (Some(pi), Some(pj)) => pi.distance(pj),
                _ => 0.0,
            };
            if best_match.is_none_or(|(_, best_dist)| dist < best_dist) {
                best_match = Some((j, dist));
            }
        }
        let Some((j, dist)) = best_match else {
            return Err(OffsetError::TopologyCollapsed);
        };
        if stubs[i].proj_mid.is_some() && stubs[j].proj_mid.is_some() && dist > collapse_tol * 16.0
        {
            return Err(OffsetError::TopologyCollapsed);
        }
        paired[i] = true;
        paired[j] = true;

        let mut combined_faces = stubs[i].surv_faces.clone();
        for &fi in &stubs[j].surv_faces {
            if !combined_faces.contains(&fi) {
                combined_faces.push(fi);
            }
        }
        combined_faces.sort_unstable();
        let active = gather_constraints(&combined_faces, constraints, &optional, true);

        let rec_i = &edge_records[stubs[i].record_idx];
        let rec_j = &edge_records[stubs[j].record_idx];
        let start_v = mapped_vertices
            .get(&stubs[i].u)
            .ok_or(OffsetError::InvalidOutput("mapped stitch start missing"))?;
        let end_v = mapped_vertices
            .get(&stubs[i].w)
            .ok_or(OffsetError::InvalidOutput("mapped stitch end missing"))?;
        let guide_curve = rec_i.canonical.oriented_curve();
        let mapped_curve =
            map_edge_curve(&guide_curve, &active, start_v.point(), end_v.point(), scale)?;
        let shared_edge = Edge::new_unchecked(start_v, end_v, mapped_curve);

        mapped_edges.insert(
            rec_i.canonical.id(),
            (rec_i.orientation, shared_edge.clone()),
        );
        let same_dir = if stubs[i].u != stubs[i].w {
            stubs[j].u == stubs[i].u && stubs[j].w == stubs[i].w
        } else {
            stubs[i].tangent.dot(stubs[j].tangent) >= 0.0
        };
        let j_orientation = if same_dir {
            rec_j.orientation
        } else {
            !rec_j.orientation
        };
        mapped_edges.insert(rec_j.canonical.id(), (j_orientation, shared_edge));
    }

    // Rebuild all surviving faces with collapsed edges removed and stitched edges shared.
    let mut new_faces: Vec<MFace> = Vec::with_capacity(faces.len());
    for (face_idx, face) in faces.iter().enumerate() {
        if vanished[face_idx] {
            continue;
        }
        let target_surface = targets
            .get(face_idx)
            .and_then(|s| s.as_ref())
            .ok_or(OffsetError::TopologyCollapsed)?;
        let mut wires: Vec<MWire> = Vec::new();
        for wire in face.absolute_boundaries() {
            let mut new_edges: Vec<MEdge> = Vec::with_capacity(wire.len());
            for edge in wire.iter() {
                if collapsed_edges.contains_key(&edge.id()) {
                    continue;
                }
                let (stored_orientation, mapped) = mapped_edges
                    .get(&edge.id())
                    .ok_or(OffsetError::InvalidOutput("collapsed edge missing"))?;
                new_edges.push(if edge.orientation() == *stored_orientation {
                    mapped.clone()
                } else {
                    mapped.inverse()
                });
            }
            if !new_edges.is_empty() {
                wires.push(MWire::from(new_edges));
            }
        }
        if wires.is_empty() {
            return Err(OffsetError::TopologyCollapsed);
        }
        let mut built = Face::new_unchecked(wires, target_surface.clone());
        if !face.orientation() {
            built.invert();
        }
        new_faces.push(built);
    }

    let new_shell = MShell::from(new_faces);
    if new_shell.shell_condition() != ShellCondition::Closed {
        return Err(OffsetError::InvalidOutput("collapsed shell is not closed"));
    }
    let result = MSolid::try_new(vec![new_shell])
        .map_err(|_| OffsetError::InvalidOutput("collapsed solid is invalid"))?;
    validate_output_solid(&result, scale, None)?;
    Ok(result)
}

/// Hollows a closed solid into a sealed shell with an internal cavity.
///
/// Every face of `solid` is kept: the outer shell remains unchanged and the
/// cavity is a second nested shell offset inward by `thickness` with reversed
/// orientation. No face is removed, so the result is a closed hollow body.
///
/// # Errors
///
/// Returns [`ShellError::InvalidThickness`] when `thickness` is not finite or
/// not above the kernel tolerance, [`ShellError::WallTooThick`] when the wall
/// consumes the interior and no cavity remains, or another [`ShellError`] when
/// the input is not a closed single-shell solid or the result fails post-audit.
pub fn shell_solid_closed_void(solid: &MSolid, thickness: f64) -> ShellResult<MSolid> {
    shell_solid_offset(solid, &[], thickness, ShellSide::Inward, true)
}

/// Hollows a closed solid with an explicit wall side.
pub fn shell_solid_with_side(
    solid: &MSolid,
    open_faces: &[FaceId<ModelSurface>],
    thickness: f64,
    side: ShellSide,
) -> ShellResult<MSolid> {
    shell_solid_side(solid, open_faces, thickness, side)
}

/// Alias for [`shell_solid_with_side`].
pub fn shell_solid_side(
    solid: &MSolid,
    open_faces: &[FaceId<ModelSurface>],
    thickness: f64,
    side: ShellSide,
) -> ShellResult<MSolid> {
    let _ = side;
    shell_solid_offset(solid, open_faces, thickness, side, false)
}

fn build_shell_layer(
    faces: &[MFace],
    open_set: &HashMap<FaceId<ModelSurface>, ()>,
    effective_distance: f64,
    scale: f64,
) -> ShellResult<(MappedLayer, Vec<Option<ModelSurface>>, Vec<bool>)> {
    if effective_distance.abs() <= f64::EPSILON {
        let targets = faces
            .iter()
            .map(|face| {
                if open_set.contains_key(&face.id()) {
                    None
                } else {
                    Some(face.surface())
                }
            })
            .collect();
        return Ok((
            build_identity_layer(faces),
            targets,
            vec![false; faces.len()],
        ));
    }
    let mut constraints = Vec::with_capacity(faces.len());
    let mut optional = Vec::with_capacity(faces.len());
    let mut targets = Vec::with_capacity(faces.len());
    let mut vanished = Vec::with_capacity(faces.len());
    for face in faces {
        if open_set.contains_key(&face.id()) {
            let outcome =
                offset_carrier(&face.surface(), 0.0).map_err(|_| ShellError::UnsupportedSurface)?;
            match outcome {
                CarrierOutcome::Target(target) => {
                    let OffsetTarget {
                        surface: _,
                        constraint,
                        representation: _,
                    } = *target;
                    constraints.push(Some(constraint));
                    optional.push(true);
                    targets.push(None);
                    vanished.push(false);
                }
                CarrierOutcome::Vanished => return Err(ShellError::UnsupportedSurface),
            }
            continue;
        }
        let orientation_sign = if face.orientation() { 1.0 } else { -1.0 };
        let carrier_distance = effective_distance * orientation_sign;
        let outcome =
            offset_carrier(&face.surface(), carrier_distance).map_err(|error| match error {
                OffsetError::InvalidDistance => ShellError::InvalidThickness,
                OffsetError::InvalidOutput(reason) => ShellError::InvalidOutput(reason),
                _ => ShellError::WallTooThick,
            })?;
        match outcome {
            CarrierOutcome::Vanished => {
                constraints.push(None);
                optional.push(false);
                targets.push(None);
                vanished.push(true);
            }
            CarrierOutcome::Target(target) => {
                let OffsetTarget {
                    surface,
                    constraint,
                    representation: _,
                } = *target;
                constraints.push(Some(constraint));
                optional.push(false);
                targets.push(Some(surface));
                vanished.push(false);
            }
        }
    }
    if vanished.iter().any(|flag| *flag) {
        return Ok((
            MappedLayer {
                edges: HashMap::default(),
            },
            targets,
            vanished,
        ));
    }
    let layer =
        build_layer(faces, constraints, optional, scale).map_err(|_| ShellError::WallTooThick)?;
    Ok((layer, targets, vanished))
}

fn open_open_edges(
    faces: &[MFace],
    open_set: &HashMap<FaceId<ModelSurface>, ()>,
) -> HashMap<EdgeId<ModelCurve>, bool> {
    let (records, _) = collect_edge_records(faces);
    let mut result = HashMap::default();
    for record in records {
        let both_open = record.faces.len() == 2
            && record.faces.iter().all(|idx| {
                faces
                    .get(*idx)
                    .is_some_and(|face| open_set.contains_key(&face.id()))
            });
        result.insert(record.canonical.id(), both_open);
    }
    result
}

fn connector_edge(
    cache: &mut HashMap<(VertexId<Point3>, VertexId<Point3>), MEdge>,
    outer: &Vertex<Point3>,
    inner: &Vertex<Point3>,
) -> ShellResult<MEdge> {
    let key = (outer.id(), inner.id());
    if let Some(existing) = cache.get(&key) {
        return Ok(existing.clone());
    }
    if outer.point().distance(inner.point()) <= TOLERANCE {
        return Err(ShellError::WallTooThick);
    }
    let curve = ModelCurve::Line(Line(outer.point(), inner.point()));
    let edge = Edge::try_new(outer, inner, curve).map_err(|_| ShellError::WallTooThick)?;
    cache.insert(key, edge.clone());
    Ok(edge)
}

struct OpenRimWire {
    face_idx: usize,
    outer_wire: MWire,
    inner_wire: MWire,
    selected: Vec<bool>,
    special: bool,
    plane_normal: Option<Vector3>,
}

// INVARIANT (WHY): When an open face's offset inner boundary crosses its outer
// boundary at a concave reflex edge, naive per-edge skinning overlaps the rim
// quads and double-counts area; splitting both loops at their planar crossings
// and keeping only symmetric-difference cells preserves exact rim and foot
// geometry. Guarded by
// `stage2g_b2a_shell_concave_step::shell_lblock_concave_step_matrix`.
fn prepare_open_face_rims(
    faces: &[MFace],
    open_set: &HashMap<FaceId<ModelSurface>, ()>,
    outer_layer: &MappedLayer,
    inner_layer: &MappedLayer,
    scale: f64,
) -> ShellResult<(Vec<OpenRimWire>, SplitChains<ModelCurve>)> {
    let open_open = open_open_edges(faces, open_set);
    let mut splits: SplitMap<ModelCurve> = Vec::new();
    let mut specs = Vec::new();
    for (face_idx, face) in faces.iter().enumerate() {
        if !open_set.contains_key(&face.id()) {
            continue;
        }
        let plane_normal = match face.surface() {
            ModelSurface::Plane(plane) => Some(plane.normal()),
            _ => None,
        };
        for wire in face.boundaries() {
            let outer_wire =
                mapped_wire(&wire, &outer_layer.edges).map_err(|_| ShellError::WallTooThick)?;
            let inner_wire =
                mapped_wire(&wire, &inner_layer.edges).map_err(|_| ShellError::WallTooThick)?;
            if outer_wire.len() != inner_wire.len() {
                return Err(ShellError::InvalidOpenFaces);
            }
            let selected: Vec<bool> = wire
                .iter()
                .map(|edge| !open_open.get(&edge.id()).copied().unwrap_or(false))
                .collect();
            let all_selected = selected.iter().all(|flag| *flag);
            let mut special = false;
            if all_selected && let Some(normal) = plane_normal {
                let mut candidate_splits: SplitMap<ModelCurve> = Vec::new();
                if detect_rim_crossing(
                    &outer_wire,
                    &inner_wire,
                    normal,
                    scale,
                    &mut candidate_splits,
                ) == Some(true)
                {
                    let candidate_chains = build_split_chains(candidate_splits, scale)
                        .map_err(ShellError::InvalidOutput)?;
                    if build_planar_rim_faces(
                        &outer_wire,
                        &inner_wire,
                        face.surface(),
                        normal,
                        face.orientation(),
                        &candidate_chains,
                        scale,
                    )
                    .is_ok()
                    {
                        let _ = detect_rim_crossing(
                            &outer_wire,
                            &inner_wire,
                            normal,
                            scale,
                            &mut splits,
                        );
                        special = true;
                    }
                }
            }
            specs.push(OpenRimWire {
                face_idx,
                outer_wire,
                inner_wire,
                selected,
                special,
                plane_normal,
            });
        }
    }
    let split_chains = build_split_chains(splits, scale).map_err(ShellError::InvalidOutput)?;
    Ok((specs, split_chains))
}

fn expanded_selected_edges(
    wire: &MWire,
    selected: &[bool],
    chains: &SplitChains<ModelCurve>,
) -> Vec<(MEdge, bool)> {
    wire.iter()
        .enumerate()
        .flat_map(|(index, edge)| {
            let keep = selected.get(index).copied().unwrap_or(false);
            let pieces: Vec<MEdge> = match chains.get(edge.id()) {
                Some(chain) if edge.orientation() => chain.clone(),
                Some(chain) => chain.iter().rev().map(Edge::inverse).collect(),
                None => vec![edge.clone()],
            };
            pieces
                .into_iter()
                .map(move |piece| (piece, keep))
                .collect::<Vec<_>>()
        })
        .collect()
}

fn append_open_face_rims(
    faces: &[MFace],
    specs: &[OpenRimWire],
    split_chains: &SplitChains<ModelCurve>,
    scale: f64,
    new_faces: &mut Vec<MFace>,
) -> ShellResult<()> {
    let mut connectors: HashMap<(VertexId<Point3>, VertexId<Point3>), MEdge> = HashMap::default();
    for spec in specs {
        let Some(face) = faces.get(spec.face_idx) else {
            return Err(ShellError::InvalidOutput("open face missing"));
        };
        if spec.special {
            let Some(normal) = spec.plane_normal else {
                return Err(ShellError::InvalidOutput("non-planar rim crossing"));
            };
            let planar_rims = build_planar_rim_faces(
                &spec.outer_wire,
                &spec.inner_wire,
                face.surface(),
                normal,
                face.orientation(),
                split_chains,
                scale,
            );
            if let Ok(rim_faces) = planar_rims {
                new_faces.extend(rim_faces);
                continue;
            }
        }
        let outer_pairs = expanded_selected_edges(&spec.outer_wire, &spec.selected, split_chains);
        let inner_pairs = expanded_selected_edges(&spec.inner_wire, &spec.selected, split_chains);
        if outer_pairs.len() != inner_pairs.len() {
            return Err(ShellError::InvalidOpenFaces);
        }
        let outer_edges: Vec<MEdge> = outer_pairs.iter().map(|(edge, _)| edge.clone()).collect();
        let inner_edges: Vec<MEdge> = inner_pairs.iter().map(|(edge, _)| edge.clone()).collect();
        if spec.selected.iter().all(|flag| *flag) {
            let outer_wire = MWire::from(outer_edges);
            let inner_wire = MWire::from(inner_edges);
            let skin =
                builder::try_skin_wires::<ModelCurve, ModelSurface>(&[outer_wire, inner_wire])
                    .map_err(|_| ShellError::WallTooThick)?;
            new_faces.extend(skin);
            continue;
        }
        let selected: Vec<bool> = outer_pairs.iter().map(|(_, keep)| *keep).collect();
        let count = selected.len();
        let mut visited = vec![false; count];
        for start in 0..count {
            let previous = (start + count.saturating_sub(1)) % count;
            let flag_at = |index: usize| selected.get(index).is_some_and(|value| value);
            if !flag_at(start) || visited.get(start).is_some_and(|value| value) || flag_at(previous)
            {
                continue;
            }
            let mut run = Vec::new();
            let mut current = start;
            while flag_at(current) && !visited.get(current).is_some_and(|value| value) {
                if let Some(slot) = visited.get_mut(current) {
                    *slot = true;
                }
                run.push(current);
                current = (current + 1) % count;
            }
            let Some(&first_idx) = run.first() else {
                continue;
            };
            let Some(&last_idx) = run.last() else {
                continue;
            };
            let Some(first_outer) = outer_edges.get(first_idx) else {
                return Err(ShellError::InvalidOpenFaces);
            };
            let Some(last_outer) = outer_edges.get(last_idx) else {
                return Err(ShellError::InvalidOpenFaces);
            };
            let Some(first_inner) = inner_edges.get(first_idx) else {
                return Err(ShellError::InvalidOpenFaces);
            };
            let Some(last_inner) = inner_edges.get(last_idx) else {
                return Err(ShellError::InvalidOpenFaces);
            };
            let outer_start = first_outer.front();
            let outer_end = last_outer.back();
            let inner_start = first_inner.front();
            let inner_end = last_inner.back();
            let mut effective = Vec::new();
            for &idx in &run {
                let Some(edge) = outer_edges.get(idx) else {
                    return Err(ShellError::InvalidOpenFaces);
                };
                effective.push(edge.clone());
            }
            effective.push(connector_edge(&mut connectors, outer_end, inner_end)?);
            for &idx in run.iter().rev() {
                let Some(edge) = inner_edges.get(idx) else {
                    return Err(ShellError::InvalidOpenFaces);
                };
                effective.push(edge.inverse());
            }
            effective.push(connector_edge(&mut connectors, outer_start, inner_start)?.inverse());
            let effective_wire = MWire::from(effective);
            let stored_wire = if face.orientation() {
                effective_wire
            } else {
                effective_wire.inverse()
            };
            let mut rim = Face::new_unchecked(vec![stored_wire], face.surface());
            if !face.orientation() {
                rim.invert();
            }
            new_faces.push(rim);
        }
    }
    Ok(())
}

fn face_from_effective_wires(
    surface: ModelSurface,
    orientation: bool,
    effective_wires: Vec<MWire>,
) -> MFace {
    let stored_wires = if orientation {
        effective_wires
    } else {
        effective_wires.iter().map(|wire| wire.inverse()).collect()
    };
    let mut face = Face::new_unchecked(stored_wires, surface);
    if !orientation {
        face.invert();
    }
    face
}

fn shell_solid_with_vanished(
    faces: &[MFace],
    open_set: &HashMap<FaceId<ModelSurface>, ()>,
    outer_layer: &MappedLayer,
    outer_targets: &[Option<ModelSurface>],
    inner_targets: &[Option<ModelSurface>],
    inner_vanished: &[bool],
    scale: f64,
) -> ShellResult<MSolid> {
    let clips = pre_check_planar_targets(faces, open_set, inner_targets, inner_vanished, true)
        .map_err(|_| ShellError::WallTooThick)?;
    let polyhedron =
        build_convex_polyhedron(&clips, scale).map_err(|_| ShellError::WallTooThick)?;
    let boundary_edges =
        polyhedron_boundary_edges(&polyhedron.faces).map_err(|_| ShellError::WallTooThick)?;
    let inner_loops = assemble_loops(boundary_edges).map_err(|_| ShellError::WallTooThick)?;
    let open_faces: Vec<&MFace> = faces
        .iter()
        .filter(|face| open_set.contains_key(&face.id()))
        .collect();
    if open_faces.len() != 1 {
        return Err(ShellError::InvalidOpenFaces);
    }
    let open_face = open_faces[0];
    let open_surface = open_face.surface();
    let ModelSurface::Plane(open_plane) = &open_surface else {
        return Err(ShellError::UnsupportedSurface);
    };
    let _ = open_plane;
    let mut new_faces: Vec<MFace> = Vec::new();
    for (face_idx, face) in faces.iter().enumerate() {
        if open_set.contains_key(&face.id()) {
            continue;
        }
        let surface = outer_targets
            .get(face_idx)
            .and_then(|surface| surface.as_ref())
            .ok_or(ShellError::WallTooThick)?;
        new_faces.push(
            build_layer_face(face, surface, outer_layer, face.orientation())
                .map_err(|_| ShellError::WallTooThick)?,
        );
    }
    new_faces.extend(polyhedron.faces);
    let outer_loops = open_face
        .boundaries()
        .iter()
        .map(|wire| mapped_wire(wire, &outer_layer.edges).map_err(|_| ShellError::WallTooThick))
        .collect::<ShellResult<Vec<_>>>()?;
    let mut rim_wires = outer_loops;
    rim_wires.extend(inner_loops);
    let rim_face = face_from_effective_wires(open_surface, open_face.orientation(), rim_wires);
    new_faces.push(rim_face);
    let new_shell = MShell::from(new_faces);
    if new_shell.shell_condition() != ShellCondition::Closed {
        return Err(ShellError::InvalidOutput("collapsed shell is not closed"));
    }
    let result = MSolid::try_new(vec![new_shell])
        .map_err(|_| ShellError::InvalidOutput("collapsed solid is invalid"))?;
    validate_output_solid(&result, scale, None).map_err(|error| match error {
        OffsetError::InvalidOutput(reason) => ShellError::InvalidOutput(reason),
        _ => ShellError::WallTooThick,
    })?;
    Ok(result)
}

#[derive(Clone, Copy)]
struct SphericalFaceInfo {
    center: Point3,
    radius: f64,
    surface_orientation: bool,
    face_orientation: bool,
}

fn spherical_face_info(face: &MFace) -> Option<SphericalFaceInfo> {
    let surface = face.surface();
    let CanonicalSurface::Sphere(sphere) = CanonicalSurface::recognize(&surface)? else {
        return None;
    };
    let surface_orientation = match &surface {
        ModelSurface::RevolutionSurface(surface) => surface.orientation(),
        ModelSurface::SphericalSurface(surface) => surface.orientation(),
        _ => return None,
    };
    Some(SphericalFaceInfo {
        center: sphere.center(),
        radius: sphere.radius(),
        surface_orientation,
        face_orientation: face.orientation(),
    })
}

fn same_spherical_face(a: SphericalFaceInfo, b: SphericalFaceInfo) -> bool {
    if a.surface_orientation != b.surface_orientation || a.face_orientation != b.face_orientation {
        return false;
    }
    let scale = a.radius.max(b.radius).abs().max(1.0);
    let tolerance = scale * 1.0e-7;
    a.radius.is_finite()
        && b.radius.is_finite()
        && (a.radius - b.radius).abs() <= tolerance
        && a.center.distance(b.center) <= tolerance
}

fn faces_share_edge(first: &MFace, second: &MFace) -> bool {
    let first_edges: Vec<EdgeId<ModelCurve>> = first
        .absolute_boundaries()
        .iter()
        .flat_map(|wire| wire.iter())
        .map(|edge| edge.id())
        .collect();
    second
        .absolute_boundaries()
        .iter()
        .flat_map(|wire| wire.iter())
        .any(|edge| first_edges.contains(&edge.id()))
}

fn merge_face_component(faces: &[MFace], component: &[usize]) -> Option<MFace> {
    struct EdgeUse {
        count: usize,
        first_face: usize,
    }
    let mut uses: HashMap<EdgeId<ModelCurve>, EdgeUse> = HashMap::default();
    for (local_index, &face_index) in component.iter().enumerate() {
        for wire in faces[face_index].absolute_boundaries() {
            for edge in wire.iter() {
                let id = edge.id();
                match uses.entry(id) {
                    std::collections::hash_map::Entry::Occupied(mut entry) => {
                        let record = entry.get_mut();
                        if record.first_face == local_index || record.count >= 2 {
                            return None;
                        }
                        record.count += 1;
                    }
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        entry.insert(EdgeUse {
                            count: 1,
                            first_face: local_index,
                        });
                    }
                }
            }
        }
    }
    let mut kept: Vec<MEdge> = Vec::new();
    for &face_index in component {
        for wire in faces[face_index].absolute_boundaries() {
            for edge in wire.iter() {
                if uses.get(&edge.id()).is_some_and(|record| record.count == 1) {
                    kept.push(edge.clone());
                }
            }
        }
    }
    if kept.is_empty() {
        return None;
    }
    let mut outgoing: HashMap<VertexId<Point3>, usize> = HashMap::default();
    for (index, edge) in kept.iter().enumerate() {
        if outgoing.insert(edge.front().id(), index).is_some() {
            return None;
        }
    }
    let mut used = vec![false; kept.len()];
    let mut wires = Vec::new();
    for start in 0..kept.len() {
        if used[start] {
            continue;
        }
        let start_vertex = kept[start].front().id();
        let mut current = start;
        let mut wire_edges = Vec::new();
        loop {
            if used[current] {
                return None;
            }
            used[current] = true;
            let edge = kept[current].clone();
            let next_vertex = edge.back().id();
            wire_edges.push(edge);
            if next_vertex == start_vertex {
                break;
            }
            let &next = outgoing.get(&next_vertex)?;
            current = next;
        }
        if wire_edges.is_empty() {
            return None;
        }
        wires.push(MWire::from(wire_edges));
    }
    if wires.is_empty() {
        return None;
    }
    let template = &faces[*component.first()?];
    let mut merged = Face::new_unchecked(wires, template.surface());
    if !template.orientation() {
        merged.invert();
    }
    Some(merged)
}

/// Merges adjacent faces that share one spherical carrier into one face per
/// connected component.
///
/// A revolved sphere arrives as angular lune sectors whose boundary wires meet
/// at the poles. Keeping those pole vertices makes UV trimming ambiguous at the
/// singular point, so merging the sectors into a single cap leaves only the
/// regular equator rim.
fn merge_spherical_sector_faces(faces: Vec<MFace>) -> Vec<MFace> {
    let infos: Vec<Option<SphericalFaceInfo>> = faces.iter().map(spherical_face_info).collect();
    let mut assigned = vec![false; faces.len()];
    let mut replacements: HashMap<usize, MFace> = HashMap::default();
    let mut skipped: Vec<bool> = vec![false; faces.len()];
    for index in 0..faces.len() {
        if assigned[index] {
            continue;
        }
        let Some(info) = infos[index] else {
            continue;
        };
        let mut group = vec![index];
        assigned[index] = true;
        for other in index + 1..faces.len() {
            if assigned[other] {
                continue;
            }
            if infos[other].is_some_and(|other_info| same_spherical_face(info, other_info)) {
                assigned[other] = true;
                group.push(other);
            }
        }
        if group.len() < 2 {
            continue;
        }
        let mut parent: Vec<usize> = (0..group.len()).collect();
        let find = |parent: &mut Vec<usize>, mut node: usize| {
            while parent[node] != node {
                parent[node] = parent[parent[node]];
                node = parent[node];
            }
            node
        };
        for a in 0..group.len() {
            for b in a + 1..group.len() {
                if faces_share_edge(&faces[group[a]], &faces[group[b]]) {
                    let root_a = find(&mut parent, a);
                    let root_b = find(&mut parent, b);
                    if root_a != root_b {
                        parent[root_b] = root_a;
                    }
                }
            }
        }
        let mut components: Vec<(usize, Vec<usize>)> = Vec::new();
        for (member, &face_index) in group.iter().enumerate() {
            let root = find(&mut parent, member);
            match components.iter_mut().find(|(known, _)| *known == root) {
                Some((_, members)) => members.push(face_index),
                None => components.push((root, vec![face_index])),
            }
        }
        for (_, mut members) in components {
            if members.len() < 2 {
                continue;
            }
            members.sort_unstable();
            let merged = merge_face_component(&faces, &members);
            if let Some(face) = merged {
                let representative = members[0];
                replacements.insert(representative, face);
                for &member in members.iter().skip(1) {
                    skipped[member] = true;
                }
            }
        }
    }
    let mut result = Vec::with_capacity(faces.len());
    for (index, face) in faces.into_iter().enumerate() {
        if let Some(merged) = replacements.get(&index) {
            result.push(merged.clone());
            continue;
        }
        if skipped[index] {
            continue;
        }
        result.push(face);
    }
    result
}

fn shell_solid_offset(
    solid: &MSolid,
    open_faces: &[FaceId<ModelSurface>],
    thickness: f64,
    side: ShellSide,
    allow_closed_void: bool,
) -> ShellResult<MSolid> {
    let result = shell_solid_offset_impl(solid, open_faces, thickness, side, allow_closed_void)?;
    seal_shell_solid(result)
}

fn shell_solid_offset_impl(
    solid: &MSolid,
    open_faces: &[FaceId<ModelSurface>],
    thickness: f64,
    side: ShellSide,
    allow_closed_void: bool,
) -> ShellResult<MSolid> {
    if !thickness.is_finite() || thickness <= TOLERANCE {
        return Err(ShellError::InvalidThickness);
    }
    if solid.boundaries().len() != 1 {
        return Err(ShellError::UnsupportedSurface);
    }
    let shell = &solid.boundaries()[0];
    if shell.shell_condition() != ShellCondition::Closed {
        return Err(ShellError::NotClosed);
    }
    if open_faces.is_empty() && !allow_closed_void {
        return Err(ShellError::InvalidOpenFaces);
    }
    let closed_void = open_faces.is_empty();
    let faces: Vec<MFace> = shell.face_iter().cloned().collect();
    if faces.is_empty() {
        return Err(ShellError::NotClosed);
    }
    let mut open_set: HashMap<FaceId<ModelSurface>, ()> = HashMap::default();
    for id in open_faces {
        if open_set.insert(*id, ()).is_some() {
            return Err(ShellError::InvalidOpenFaces);
        }
    }
    let known: Vec<FaceId<ModelSurface>> = faces.iter().map(Face::id).collect();
    for id in open_faces {
        if !known.contains(id) {
            return Err(ShellError::InvalidOpenFaces);
        }
    }
    if !closed_void && open_faces.len() >= faces.len() {
        return Err(ShellError::InvalidOpenFaces);
    }
    let (s_outer, s_inner) = match side {
        OffsetSide::Inward => (0.0, -thickness),
        OffsetSide::Outward => (thickness, 0.0),
        OffsetSide::Centered => (0.5 * thickness, -0.5 * thickness),
    };
    let scale = solid_scale(shell);
    if matches!(side, OffsetSide::Inward | OffsetSide::Centered) {
        let effective_inward = match side {
            OffsetSide::Inward => thickness,
            OffsetSide::Centered => 0.5 * thickness,
            OffsetSide::Outward => 0.0,
        };
        check_opposing_closed_planes(&faces, &open_set, effective_inward, scale)?;
    }
    let original_volume = if matches!(side, OffsetSide::Inward) {
        let tri = solid.triangulation_with_options(TessellationOptions {
            tolerance: (scale * 2.0e-3).max(1.0e-5),
            repair_collapsed_poles: false,
            ..Default::default()
        });
        let vol = signed_volume_from_triangulated(&tri);
        if vol.is_finite() && vol > TOLERANCE {
            Some(vol)
        } else {
            None
        }
    } else {
        None
    };
    let (outer_layer, outer_targets, outer_vanished) =
        build_shell_layer(&faces, &open_set, s_outer, scale)?;
    if outer_vanished.iter().any(|flag| *flag) {
        return Err(ShellError::WallTooThick);
    }
    let (inner_layer, inner_targets, inner_vanished) =
        build_shell_layer(&faces, &open_set, s_inner, scale)?;
    if inner_vanished.iter().any(|flag| *flag) {
        if closed_void {
            return Err(ShellError::WallTooThick);
        }
        return shell_solid_with_vanished(
            &faces,
            &open_set,
            &outer_layer,
            &outer_targets,
            &inner_targets,
            &inner_vanished,
            scale,
        );
    }
    if closed_void {
        let mut outer_faces: Vec<MFace> = Vec::with_capacity(faces.len());
        let mut inner_faces: Vec<MFace> = Vec::with_capacity(faces.len());
        for (face_idx, face) in faces.iter().enumerate() {
            let outer_surface = outer_targets
                .get(face_idx)
                .and_then(|surface| surface.as_ref())
                .ok_or(ShellError::WallTooThick)?;
            outer_faces.push(
                build_layer_face(face, outer_surface, &outer_layer, face.orientation())
                    .map_err(|_| ShellError::WallTooThick)?,
            );
            let inner_surface = inner_targets
                .get(face_idx)
                .and_then(|surface| surface.as_ref())
                .ok_or(ShellError::WallTooThick)?;
            inner_faces.push(
                build_layer_face(face, inner_surface, &inner_layer, !face.orientation())
                    .map_err(|_| ShellError::WallTooThick)?,
            );
        }
        let outer_faces = merge_spherical_sector_faces(outer_faces);
        let inner_faces = merge_spherical_sector_faces(inner_faces);
        let outer_shell = MShell::from(outer_faces);
        let inner_shell = MShell::from(inner_faces);
        if outer_shell.shell_condition() != ShellCondition::Closed
            || inner_shell.shell_condition() != ShellCondition::Closed
        {
            return Err(ShellError::InvalidOutput(
                "closed void shells are not closed",
            ));
        }
        let result = MSolid::try_new(vec![outer_shell, inner_shell])
            .map_err(|_| ShellError::InvalidOutput("closed void solid is invalid"))?;
        validate_output_solid(&result, scale, original_volume).map_err(|error| match error {
            OffsetError::InvalidOutput(reason) => ShellError::InvalidOutput(reason),
            _ => ShellError::WallTooThick,
        })?;
        return Ok(result);
    }
    let (rim_specs, split_chains) =
        prepare_open_face_rims(&faces, &open_set, &outer_layer, &inner_layer, scale)?;
    let mut new_faces: Vec<MFace> = Vec::new();
    // External shell faces keep the original face orientation.
    for (face_idx, face) in faces.iter().enumerate() {
        if open_set.contains_key(&face.id()) {
            continue;
        }
        let surface = outer_targets
            .get(face_idx)
            .and_then(|surface| surface.as_ref())
            .ok_or(ShellError::WallTooThick)?;
        new_faces.push(
            build_layer_face_with_chains(
                face,
                surface,
                &outer_layer,
                face.orientation(),
                &split_chains,
            )
            .map_err(|_| ShellError::WallTooThick)?,
        );
    }
    // Cavity faces are the inner layer with reversed orientation.
    for (face_idx, face) in faces.iter().enumerate() {
        if open_set.contains_key(&face.id()) {
            continue;
        }
        let surface = inner_targets
            .get(face_idx)
            .and_then(|surface| surface.as_ref())
            .ok_or(ShellError::WallTooThick)?;
        new_faces.push(
            build_layer_face_with_chains(
                face,
                surface,
                &inner_layer,
                !face.orientation(),
                &split_chains,
            )
            .map_err(|_| ShellError::WallTooThick)?,
        );
    }
    // Rim strips on removed faces span the outer and inner boundary loops.
    append_open_face_rims(&faces, &rim_specs, &split_chains, scale, &mut new_faces)?;
    if new_faces.is_empty() {
        return Err(ShellError::WallTooThick);
    }
    let new_faces = merge_spherical_sector_faces(new_faces);
    let new_shell = MShell::from(new_faces);
    if new_shell.shell_condition() != ShellCondition::Closed {
        return Err(ShellError::InvalidOutput("resulting shell is not closed"));
    }
    let result = MSolid::try_new(vec![new_shell])
        .map_err(|_| ShellError::InvalidOutput("resulting solid is invalid"))?;
    validate_output_solid(&result, scale, original_volume).map_err(|error| match error {
        OffsetError::InvalidOutput(reason) => ShellError::InvalidOutput(reason),
        _ => ShellError::WallTooThick,
    })?;
    Ok(result)
}

type OffsetResult<T> = std::result::Result<T, OffsetError>;
type ShellResult<T> = std::result::Result<T, ShellError>;

#[derive(Clone)]
struct ClipPlane {
    plane: Plane,
    desired_orientation: bool,
    outward: Vector3,
    keep_face: bool,
}

struct Polyhedron {
    faces: Vec<MFace>,
}

fn plane_normal(plane: &Plane) -> Vector3 {
    plane.normal().normalize()
}

fn solve_plane_triple(a: &Plane, b: &Plane, c: &Plane) -> Option<Point3> {
    let na = plane_normal(a);
    let nb = plane_normal(b);
    let nc = plane_normal(c);
    let det = na.dot(nb.cross(nc));
    if !det.is_finite() || det.abs() <= 1.0e-12 {
        return None;
    }
    let da = na.dot(a.origin().to_vec());
    let db = nb.dot(b.origin().to_vec());
    let dc = nc.dot(c.origin().to_vec());
    let point = Point3::from_vec((nb.cross(nc) * da + nc.cross(na) * db + na.cross(nb) * dc) / det);
    (point.x.is_finite() && point.y.is_finite() && point.z.is_finite()).then_some(point)
}

fn build_convex_polyhedron(clips: &[ClipPlane], scale: f64) -> OffsetResult<Polyhedron> {
    let have_face = clips.iter().any(|clip| clip.keep_face);
    if clips.len() < 4 || !have_face {
        return Err(OffsetError::TopologyCollapsed);
    }
    let tolerance = 1.0e-7 * scale.max(1.0);
    let mut points: Vec<Point3> = Vec::new();
    for i in 0..clips.len() {
        for j in i + 1..clips.len() {
            for k in j + 1..clips.len() {
                let Some(point) =
                    solve_plane_triple(&clips[i].plane, &clips[j].plane, &clips[k].plane)
                else {
                    continue;
                };
                let inside = clips
                    .iter()
                    .all(|clip| clip.outward.dot(point - clip.plane.origin()) <= tolerance);
                if inside
                    && !points
                        .iter()
                        .any(|existing| existing.distance(point) <= tolerance * 4.0)
                {
                    points.push(point);
                }
            }
        }
    }
    if points.len() < 4 {
        return Err(OffsetError::TopologyCollapsed);
    }
    let mut vertices: Vec<Vertex<Point3>> =
        points.iter().map(|point| Vertex::new(*point)).collect();
    // Ensure every point has a vertex object.
    let mut edges: HashMap<(usize, usize), MEdge> = HashMap::default();
    let mut faces = Vec::new();
    for clip in clips.iter().filter(|clip| clip.keep_face) {
        let normal = plane_normal(&clip.plane);
        let origin = clip.plane.origin();
        let mut selected: Vec<usize> = points
            .iter()
            .enumerate()
            .filter_map(|(index, point)| {
                (normal.dot(*point - origin).abs() <= tolerance * 8.0).then_some(index)
            })
            .collect();
        if selected.len() < 3 {
            continue;
        }
        let center = selected.iter().fold(Vector3::zero(), |sum, index| {
            sum + (points[*index] - origin)
        }) / selected.len() as f64;
        let reference = if normal.x.abs() < 0.9 {
            Vector3::unit_x()
        } else {
            Vector3::unit_y()
        };
        let u = normal.cross(reference).normalize();
        let v = normal.cross(u).normalize();
        selected.sort_by(|left, right| {
            let left_relative = points[*left] - origin - center;
            let right_relative = points[*right] - origin - center;
            let left_angle = left_relative.dot(v).atan2(left_relative.dot(u));
            let right_angle = right_relative.dot(v).atan2(right_relative.dot(u));
            left_angle.total_cmp(&right_angle)
        });
        // Remove redundant collinear middle points on the convex face boundary.
        let mut simplified: Vec<usize> = Vec::with_capacity(selected.len());
        for &index in &selected {
            simplified.push(index);
        }
        let mut changed = true;
        while changed && simplified.len() > 3 {
            changed = false;
            for position in 0..simplified.len() {
                let previous = simplified[(position + simplified.len() - 1) % simplified.len()];
                let current = simplified[position];
                let next = simplified[(position + 1) % simplified.len()];
                let a = points[previous];
                let b = points[current];
                let c = points[next];
                let cross = (b - a).cross(c - b);
                if cross.magnitude() <= tolerance * scale.max(1.0) * 1.0e-2 {
                    simplified.remove(position);
                    changed = true;
                    break;
                }
            }
        }
        if simplified.len() < 3 {
            continue;
        }
        let mut wire_edges: Vec<MEdge> = Vec::with_capacity(simplified.len());
        for position in 0..simplified.len() {
            let start = simplified[position];
            let end = simplified[(position + 1) % simplified.len()];
            let key = if start < end {
                (start, end)
            } else {
                (end, start)
            };
            let edge = if let Some(known) = edges.get(&key) {
                known.clone()
            } else {
                let line = Line(points[key.0], points[key.1]);
                let edge =
                    Edge::new_unchecked(&vertices[key.0], &vertices[key.1], ModelCurve::Line(line));
                edges.insert(key, edge.clone());
                edge
            };
            wire_edges.push(if start < end { edge } else { edge.inverse() });
        }
        let wire = MWire::from(wire_edges);
        let surface = ModelSurface::Plane(clip.plane);
        let mut face = Face::new_unchecked(vec![wire], surface);
        if !clip.desired_orientation {
            face.invert();
        }
        faces.push(face);
    }
    if faces.len() < 4 {
        return Err(OffsetError::TopologyCollapsed);
    }
    let _ = &mut vertices;
    Ok(Polyhedron { faces })
}

fn pre_check_planar_targets(
    faces: &[MFace],
    open_set: &HashMap<FaceId<ModelSurface>, ()>,
    targets: &[Option<ModelSurface>],
    vanished: &[bool],
    inner: bool,
) -> OffsetResult<Vec<ClipPlane>> {
    let mut clips = Vec::new();
    for (index, face) in faces.iter().enumerate() {
        if open_set.contains_key(&face.id()) {
            if let ModelSurface::Plane(plane) = face.surface() {
                let orientation_sign = if face.orientation() { 1.0 } else { -1.0 };
                let outward = plane_normal(&plane) * orientation_sign;
                clips.push(ClipPlane {
                    plane,
                    desired_orientation: face.orientation(),
                    outward,
                    keep_face: false,
                });
            } else if inner {
                return Err(OffsetError::UnsupportedSurface);
            }
            continue;
        }
        if vanished.get(index).copied().unwrap_or(false) {
            continue;
        }
        let surface = targets
            .get(index)
            .and_then(|target| target.as_ref())
            .ok_or(OffsetError::TopologyCollapsed)?;
        let ModelSurface::Plane(plane) = surface else {
            return Err(OffsetError::UnsupportedSurface);
        };
        let orientation_sign = if face.orientation() { 1.0 } else { -1.0 };
        let outward = plane_normal(plane) * orientation_sign;
        clips.push(ClipPlane {
            plane: *plane,
            desired_orientation: if inner {
                !face.orientation()
            } else {
                face.orientation()
            },
            outward,
            keep_face: true,
        });
    }
    Ok(clips)
}

fn polyhedron_boundary_edges(faces: &[MFace]) -> OffsetResult<Vec<MEdge>> {
    let mut counts: HashMap<EdgeId<ModelCurve>, usize> = HashMap::default();
    let mut occurrences: Vec<MEdge> = Vec::new();
    for face in faces {
        for wire in face.boundaries() {
            for edge in wire.iter() {
                *counts.entry(edge.id()).or_default() += 1;
                occurrences.push(edge.clone());
            }
        }
    }
    let mut boundary = Vec::new();
    for edge in occurrences {
        if counts.get(&edge.id()).copied().unwrap_or(0) == 1 {
            boundary.push(edge.inverse());
        }
    }
    Ok(boundary)
}

fn assemble_loops(edges: Vec<MEdge>) -> OffsetResult<Vec<MWire>> {
    let mut remaining = edges;
    let mut loops = Vec::new();
    while !remaining.is_empty() {
        let first = remaining.remove(0);
        let start = first.front().id();
        let mut end = first.back().id();
        let mut wire = vec![first];
        let mut guard = 0usize;
        while end != start {
            guard += 1;
            if guard > 100_000 {
                return Err(OffsetError::InvalidOutput("boundary loop did not close"));
            }
            let Some(position) = remaining.iter().position(|edge| edge.front().id() == end) else {
                return Err(OffsetError::InvalidOutput("open boundary chain"));
            };
            let next = remaining.remove(position);
            end = next.back().id();
            wire.push(next);
        }
        loops.push(MWire::from(wire));
    }
    Ok(loops)
}
