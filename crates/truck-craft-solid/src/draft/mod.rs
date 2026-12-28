//! General B-rep face drafting (`draft_faces`).
//!
//! Tilts selected planar, coaxial cylindrical, and pull-parallel ruled faces
//! around their intersection with a neutral plane along a pull direction by
//! `angle_rad`. Planar normals rotate analytically around `L = F ∩ neutral_plane`
//! to machine precision (`~1e-15`). Coaxial cylindrical faces are replaced by
//! exact [`RevolutionSurface`](truck_craft_geometry::prelude::RevolutionSurface)
//! cones passing through the intersection circle on `neutral_plane`. Ruled
//! spline/extruded faces whose rulings are parallel to `pull_dir` are replaced
//! by ruled B-spline surfaces pivoted where each ruling meets `neutral_plane`.

mod extrusion;

pub use crate::offset::shell_solid_closed_void;

use std::f64::consts::FRAC_PI_2;

use truck_craft_geometry::prelude::*;
use truck_craft_modeling::{
    AnalyticSurfaceKind, Curve as ModelCurve, Face as ModelFace, Solid as ModelSolid,
    Surface as ModelSurface, face_analytic_carrier,
};

use crate::direct_edit::SolidError;
use crate::direct_edit::adjacency::{ModelFaceId, ShellTopology};
use crate::direct_edit::geometry::{
    SurfaceConstraint, plane_from_origin_and_normal, rebuild_shell_with_targets,
};
use crate::direct_edit::{require_closed_solid, validate_solid};

type SolidResult<T> = std::result::Result<T, SolidError>;

/// Drafts `faces` relative to `neutral_plane` along `pull_dir` by `angle_rad`.
///
/// Positive `angle_rad` tapers outer walls inward as the coordinate along
/// `pull_dir` increases above `neutral_plane` (standard mold-release draft),
/// and expands walls below `neutral_plane`. Inner cylindrical holes expand
/// going up along `pull_dir` so a core pin can withdraw cleanly.
///
/// # Errors
///
/// Returns [`SolidError`] if the solid is not closed, the face selection is
/// empty/invalid, `pull_dir` or `angle_rad` is degenerate, a drafted face has
/// an unsupported surface type or is perpendicular to `pull_dir`, surface
/// intersection fails, or the resulting solid fails post-verification.
pub fn draft_faces(
    solid: &ModelSolid,
    faces: &[ModelFaceId],
    pull_dir: Vector3,
    neutral_plane: Plane,
    angle_rad: f64,
) -> SolidResult<ModelSolid> {
    require_closed_solid(solid)?;
    if solid.boundaries().len() != 1 {
        return Err(SolidError::UnsupportedSurface(
            "draft_faces requires a single-shell solid",
        ));
    }
    if !pull_dir.x.is_finite() || !pull_dir.y.is_finite() || !pull_dir.z.is_finite() {
        return Err(SolidError::InvalidParameter(
            "pull direction must have finite components",
        ));
    }
    let pull_mag = pull_dir.magnitude();
    if pull_mag <= 1.0e-12 {
        return Err(SolidError::InvalidParameter(
            "pull direction must be non-zero",
        ));
    }
    let pull_unit = pull_dir / pull_mag;
    if !angle_rad.is_finite() || angle_rad.abs() >= FRAC_PI_2 - 1.0e-6 {
        return Err(SolidError::InvalidParameter(
            "draft angle must be finite and strictly within (-pi/2, pi/2)",
        ));
    }

    let shell = &solid.boundaries()[0];
    let topo = ShellTopology::from_shell(shell);
    let scale = topo.bounding_scale();
    let selected_indices = topo.resolve_selection(faces)?;
    if angle_rad.abs() <= 1.0e-15 {
        validate_solid(solid, scale)?;
        return Ok(solid.clone());
    }
    let selected = topo.selection_mask(&selected_indices);

    let mut np_normal = neutral_plane.normal().normalize();
    if np_normal.dot(pull_unit) < 0.0 {
        np_normal = -np_normal;
    }
    let np_origin = neutral_plane.origin();

    let mut target_surfaces = Vec::with_capacity(topo.faces.len());
    let mut constraints = Vec::with_capacity(topo.faces.len());

    for (idx, face) in topo.faces.iter().enumerate() {
        if !selected[idx] {
            let surf = face.surface();
            constraints.push(SurfaceConstraint::from_surface(&surf));
            target_surfaces.push(surf);
            continue;
        }
        let (surf, constraint) =
            draft_single_face(face, pull_unit, np_origin, np_normal, angle_rad, scale)?;
        target_surfaces.push(surf);
        constraints.push(constraint);
    }

    let new_shell = rebuild_shell_with_targets(
        &topo,
        &target_surfaces,
        &constraints,
        None,
        Vector3::zero(),
        scale,
    )?;
    let result = ModelSolid::try_new(vec![new_shell])
        .map_err(|_| SolidError::InvalidOutput("failed to assemble drafted solid"))?;
    validate_solid(&result, scale)?;
    Ok(result)
}

fn draft_single_face(
    face: &ModelFace,
    pull_unit: Vector3,
    np_origin: Point3,
    np_normal: Vector3,
    angle_rad: f64,
    scale: f64,
) -> SolidResult<(ModelSurface, SurfaceConstraint)> {
    let Some(carrier) = face_analytic_carrier(face) else {
        let surface = face.surface();
        return match &surface {
            ModelSurface::BsplineSurface(_) | ModelSurface::NurbsSurface(_) => {
                extrusion::draft_extrusion_face(
                    face, pull_unit, np_origin, np_normal, angle_rad, scale,
                )
            }
            _ => Err(SolidError::UnsupportedSurface(
                "draft_faces supports planar, coaxial cylindrical and pull-parallel ruled faces",
            )),
        };
    };
    match carrier {
        AnalyticSurfaceKind::Plane(plane) => {
            draft_plane_face(face, &plane, pull_unit, np_origin, np_normal, angle_rad)
        }
        AnalyticSurfaceKind::Cylindrical(cyl) => draft_cylinder_face(
            face, &cyl, pull_unit, np_origin, np_normal, angle_rad, scale,
        ),
        AnalyticSurfaceKind::HomogeneousExtrusion(_) => {
            extrusion::draft_extrusion_face(face, pull_unit, np_origin, np_normal, angle_rad, scale)
        }
        _ => Err(SolidError::UnsupportedSurface(
            "draft_faces supports planar, coaxial cylindrical and pull-parallel ruled faces",
        )),
    }
}

/// Rotates a planar face normal by `angle_rad` around `L = F ∩ neutral_plane`.
fn draft_plane_face(
    face: &ModelFace,
    plane: &Plane,
    pull_unit: Vector3,
    np_origin: Point3,
    np_normal: Vector3,
    angle_rad: f64,
) -> SolidResult<(ModelSurface, SurfaceConstraint)> {
    // Outward unit normal of the face.
    let mut n_out = plane.normal().normalize();
    if !face.orientation() {
        n_out = -n_out;
    }
    let p_face = plane.origin();

    // Direction of the hinge line L = F ∩ neutral_plane.
    let raw_d = n_out.cross(np_normal);
    let d_mag = raw_d.magnitude();
    if d_mag <= 1.0e-12 {
        return Err(SolidError::InvalidParameter(
            "cannot draft a planar face parallel to the neutral plane",
        ));
    }
    let mut d = raw_d / d_mag;
    // Ensure t_up = d × n_out points along +pull_unit.
    let mut t_up = d.cross(n_out);
    if t_up.dot(pull_unit) < 0.0 {
        d = -d;
        t_up = -t_up;
    }

    // Solve point q ∈ F ∩ neutral_plane moving inside F perpendicular to L.
    let v_in_face = n_out.cross(d);
    let denom = v_in_face.dot(np_normal);
    if denom.abs() <= 1.0e-15 {
        return Err(SolidError::InvalidParameter(
            "cannot intersect planar face with neutral plane",
        ));
    }
    let t = (np_origin - p_face).dot(np_normal) / denom;
    let q = p_face + v_in_face * t;

    // Exact rotation of n_out around d by angle_rad.
    let n_draft_out = (n_out * angle_rad.cos() + t_up * angle_rad.sin()).normalize();
    let carrier_normal = if face.orientation() {
        n_draft_out
    } else {
        -n_draft_out
    };
    let drafted_plane = plane_from_origin_and_normal(q, carrier_normal);
    let constraint = SurfaceConstraint::Plane {
        origin: q,
        normal: n_draft_out,
    };
    Ok((ModelSurface::Plane(drafted_plane), constraint))
}

/// Replaces a cylindrical face coaxial with `pull_unit` by a conical surface
/// passing through the intersection circle on `neutral_plane` with half-angle
/// `|angle_rad|`.
fn draft_cylinder_face(
    face: &ModelFace,
    cyl: &Cylinder,
    pull_unit: Vector3,
    np_origin: Point3,
    np_normal: Vector3,
    angle_rad: f64,
    scale: f64,
) -> SolidResult<(ModelSurface, SurfaceConstraint)> {
    let cyl_axis = cyl.axis().normalize();
    if cyl_axis.cross(pull_unit).magnitude() > 1.0e-5 {
        return Err(SolidError::InvalidParameter(
            "cylindrical face must be coaxial with pull_dir to be drafted",
        ));
    }
    let denom = cyl_axis.dot(np_normal);
    if denom.abs() <= 1.0e-12 {
        return Err(SolidError::InvalidParameter(
            "cylinder axis is parallel to neutral plane",
        ));
    }
    let t_n = (np_origin - cyl.origin()).dot(np_normal) / denom;
    let c_n = cyl.origin() + cyl_axis * t_n;
    let r_n = cyl.radius();
    if r_n <= 1.0e-12 {
        return Err(SolidError::InvalidParameter(
            "cylindrical face has degenerate radius",
        ));
    }

    // Determine whether this face is an outer boss cylinder or an inner hole wall
    // by comparing its outward normal with the radial vector at a boundary point.
    let sample_pt = face
        .boundaries()
        .first()
        .and_then(|w| w.edge_iter().next())
        .map(|e| {
            let (t0, t1) = e.curve().range_tuple();
            e.curve().subs(0.5 * (t0 + t1))
        })
        .unwrap_or(cyl.origin());
    let rel_sample = sample_pt - cyl.origin();
    let radial_sample = rel_sample - cyl_axis * rel_sample.dot(cyl_axis);
    let is_outer = if radial_sample.magnitude() > 1.0e-12 {
        let radial_unit = radial_sample.normalize();
        let surf = face.surface();
        let normal_sign = surf
            .search_nearest_parameter(sample_pt, None, 32)
            .map(|(u, v)| {
                let mut n = surf.normal(u, v);
                if !face.orientation() {
                    n = -n;
                }
                n.dot(radial_unit)
            })
            .unwrap_or(1.0);
        normal_sign >= 0.0
    } else {
        true
    };

    // Slope dr/ds along +pull_unit: outer tapers inward (-tan(a)), inner expands (+tan(a)).
    let tan_a = angle_rad.tan();
    let slope = if is_outer { -tan_a } else { tan_a };

    // Verify the radius remains strictly positive across the face's axial range.
    let mut s_min = f64::INFINITY;
    let mut s_max = f64::NEG_INFINITY;
    for wire in face.boundaries() {
        for edge in wire.edge_iter() {
            for p in [edge.front().point(), edge.back().point()] {
                let s = (p - c_n).dot(pull_unit);
                s_min = s_min.min(s);
                s_max = s_max.max(s);
            }
        }
    }
    let min_r = (r_n + slope * s_min).min(r_n + slope * s_max);
    if min_r <= (scale * 1.0e-6).max(1.0e-7) {
        return Err(SolidError::InvalidParameter(
            "draft angle collapses cylindrical face to or past its apex",
        ));
    }

    // Build exact generator line for RevolutionSurface around (c_n, pull_unit).
    let ref_v = if pull_unit.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let radial_dir = ref_v.cross(pull_unit).normalize();
    let p_low = c_n + pull_unit * s_min + radial_dir * (r_n + slope * s_min);
    let p_high = c_n + pull_unit * s_max + radial_dir * (r_n + slope * s_max);
    let gen_line = ModelCurve::Line(Line(p_low, p_high));
    let mut rev = RevolutionSurface::by_revolution(gen_line, c_n, pull_unit);

    // Align the surface natural normal with the desired face outward normal.
    let mid_r = r_n + slope * 0.5 * (s_min + s_max);
    let test_pt = c_n + pull_unit * (0.5 * (s_min + s_max)) + radial_dir * mid_r;
    if let Some((u, v)) = rev.search_nearest_parameter(test_pt, None, 32) {
        let mut n = rev.normal(u, v);
        if !face.orientation() {
            n = -n;
        }
        let expected_dot = if is_outer { 1.0 } else { -1.0 };
        if n.dot(radial_dir) * expected_dot < 0.0 {
            rev.invert();
        }
    }

    let cone_surf = ModelSurface::RevolutionSurface(Processor::new(rev));

    // Exact canonical cone constraint: apex where r = 0.
    let apex_s = -r_n / slope;
    let apex = c_n + pull_unit * apex_s;
    let cone_axis = if slope > 0.0 { pull_unit } else { -pull_unit };
    let constraint = SurfaceConstraint::Cone {
        apex,
        axis: cone_axis,
        half_angle: angle_rad.abs(),
    };

    Ok((cone_surf, constraint))
}
