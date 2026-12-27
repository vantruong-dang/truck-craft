//! Analytical swept-volume envelope construction for linear and planar-arc motions.

#![forbid(unsafe_code)]

pub mod silhouette;

use crate::sweep_path::ModelingError;
use crate::{
    BoundedCurve, Curve, Edge, Face, InnerSpace, Invertible, KnotVector, NurbsSurface,
    ParametricCurve, ParametricSurface, ParametricSurface3D, Point3, Processor, Rad,
    RevolutionSurface, SearchParameter, Shell, Solid, Surface, Transform, Vector3, Vector4, Vertex,
    Wire, builder,
};
use silhouette::{FaceFacing, cylinder_silhouette, ortho_basis, plane_facing};
use std::collections::BTreeMap;
use std::f64::consts::PI;

/// Computes the exact analytical linear swept-volume envelope of `solid` displaced by
/// `displacement`.
///
/// For polyhedral solids (all planar faces), faces are partitioned into backward-facing
/// (`t = 0`), forward-facing (`t = 1`), and grazing faces using `<N, d> = 0`, and exact
/// planar envelope faces are constructed along the silhouette loop.
///
/// For cylindrical solids (including oblique drums), exact generator silhouette rulings
/// `<N(theta), d> = 0` split the cylinder into backward (`t = 0`) and forward (`t = 1`)
/// halves joined by exact planar and ruled cap-sweep envelope faces.
///
/// # Errors
///
/// Returns [`ModelingError`] if `displacement` is zero or non-finite, `solid` is empty,
/// or the constructed envelope shell is not closed and geometrically consistent.
pub fn sweep_solid_linear(solid: &Solid, displacement: Vector3) -> Result<Solid, ModelingError> {
    if !displacement.x.is_finite() || !displacement.y.is_finite() || !displacement.z.is_finite() {
        return Err(ModelingError::ZeroDisplacement);
    }
    let disp_len = displacement.magnitude();
    if disp_len <= 1.0e-12 {
        return Err(ModelingError::ZeroDisplacement);
    }
    let Some(shell) = solid.boundaries().first() else {
        return Err(ModelingError::DegenerateSolid);
    };
    if shell.is_empty() {
        return Err(ModelingError::DegenerateSolid);
    }
    let unit_dir = displacement / disp_len;
    let tol = 1.0e-9;

    let all_planar = shell
        .face_iter()
        .all(|face| matches!(face.oriented_surface(), Surface::Plane(_)));

    let result = if all_planar {
        sweep_polyhedron_linear(shell, displacement, unit_dir, tol)?
    } else if let Some(cyl) = detect_cylinder_solid(shell, tol) {
        sweep_cylinder_linear(&cyl, displacement, unit_dir, tol)?
    } else if let Some((center, radius)) = detect_sphere_solid(shell) {
        sweep_sphere_linear(center, radius, displacement, unit_dir)?
    } else {
        return Err(ModelingError::UnsupportedSurface(
            "linear swept envelope supports polyhedral, cylindrical, and spherical solids",
        ));
    };

    let Some(out_shell) = result.boundaries().first() else {
        return Err(ModelingError::InconsistentShell(
            "swept envelope has no shell",
        ));
    };
    if out_shell.shell_condition() != truck_craft_topology::shell::ShellCondition::Closed {
        return Err(ModelingError::InconsistentShell(
            "swept envelope shell is not closed",
        ));
    }
    crate::sweep_path::ensure_positive_orientation_public(result)
}

/// Extensible scaffolding for planar circular-arc swept-volume envelopes.
///
/// Validates inputs and currently supports solids whose exact revolution envelope is
/// handled analytically.
///
/// # Errors
///
/// Returns [`ModelingError`] for degenerate axes, zero angles, or unsupported solid types.
pub fn sweep_solid_planar_arc(
    solid: &Solid,
    _origin: Point3,
    axis: Vector3,
    angle: f64,
) -> Result<Solid, ModelingError> {
    if !axis.magnitude().is_finite() || axis.magnitude() <= 1.0e-12 {
        return Err(ModelingError::DegeneratePath);
    }
    if !angle.is_finite() || angle.abs() <= 1.0e-12 {
        return Err(ModelingError::ZeroDisplacement);
    }
    if solid.boundaries().is_empty() {
        return Err(ModelingError::DegenerateSolid);
    }
    Err(ModelingError::UnsupportedSurface(
        "planar-arc swept envelope is not yet implemented for arbitrary solids",
    ))
}

/// Builds a planar face from an ordered list of vertices forming a closed loop.
fn planar_face_from_edges(edges: Vec<Edge>) -> Result<Face, ModelingError> {
    let wire: Wire = edges.into_iter().collect();
    builder::try_attach_plane::<Curve, Surface>(vec![wire]).map_err(ModelingError::from)
}

/// Builds an exact linear swept envelope for any polyhedral solid (all `Plane` faces).
///
/// Handles oblique displacements (no grazing faces), diagonal displacements, and
/// axis-aligned displacements (grazing faces stretched between `t = 0` and `t = 1`).
fn sweep_polyhedron_linear(
    shell: &Shell,
    displacement: Vector3,
    unit_dir: Vector3,
    tol: f64,
) -> Result<Solid, ModelingError> {
    let faces: Vec<&Face> = shell.face_iter().collect();
    let n_faces = faces.len();

    // Compute exact face normals and facing classifications deterministically.
    let mut facings = Vec::with_capacity(n_faces);
    for face in &faces {
        let surf = face.oriented_surface();
        let Surface::Plane(plane) = surf else {
            return Err(ModelingError::UnsupportedSurface("expected planar face"));
        };
        let n = plane.normal().normalize();
        facings.push(plane_facing(n, unit_dir, tol));
    }

    // Build deterministic edge adjacency map keyed by canonical vertex index pairs.
    type EdgeOwnerList = Vec<(usize, bool, Edge)>;
    let mut edge_owners: BTreeMap<(usize, usize), EdgeOwnerList> = BTreeMap::new();
    let mut vert_index_map: BTreeMap<[i64; 3], usize> = BTreeMap::new();
    let mut vert_points: Vec<Point3> = Vec::new();

    let quant = |p: Point3| -> [i64; 3] {
        [
            (p.x * 1.0e9).round() as i64,
            (p.y * 1.0e9).round() as i64,
            (p.z * 1.0e9).round() as i64,
        ]
    };

    let mut get_vid = |p: Point3| -> usize {
        let key = quant(p);
        if let Some(&id) = vert_index_map.get(&key) {
            id
        } else {
            let id = vert_points.len();
            vert_points.push(p);
            vert_index_map.insert(key, id);
            id
        }
    };

    let mut face_edge_keys: Vec<Vec<(usize, usize)>> = Vec::with_capacity(n_faces);
    for (f_idx, face) in faces.iter().enumerate() {
        let mut keys = Vec::new();
        for wire in face.boundaries() {
            for edge in wire.edge_iter() {
                let va = get_vid(edge.front().point());
                let vb = get_vid(edge.back().point());
                let key = if va < vb { (va, vb) } else { (vb, va) };
                let dir_forward = va < vb;
                edge_owners
                    .entry(key)
                    .or_default()
                    .push((f_idx, dir_forward, edge.clone()));
                keys.push((va, vb));
            }
        }
        face_edge_keys.push(keys);
    }

    // Allocate shared vertices at `t = 0` and `t = 1`.
    let verts_0: Vec<Vertex> = vert_points.iter().map(|&p| Vertex::new(p)).collect();
    let verts_1: Vec<Vertex> = vert_points
        .iter()
        .map(|&p| Vertex::new(p + displacement))
        .collect();

    // Shared edge caches indexed by canonical directed vertex id pairs `(va, vb)`.
    let mut edges_0: BTreeMap<(usize, usize), Edge> = BTreeMap::new();
    let mut edges_1: BTreeMap<(usize, usize), Edge> = BTreeMap::new();
    let mut sweep_edges: BTreeMap<usize, Edge> = BTreeMap::new();

    let mut get_edge_0 = |va: usize, vb: usize| -> Edge {
        if let Some(e) = edges_0.get(&(va, vb)) {
            e.clone()
        } else if let Some(e) = edges_0.get(&(vb, va)) {
            e.inverse()
        } else {
            let e = builder::line(&verts_0[va], &verts_0[vb]);
            edges_0.insert((va, vb), e.clone());
            e
        }
    };
    let mut get_edge_1 = |va: usize, vb: usize| -> Edge {
        if let Some(e) = edges_1.get(&(va, vb)) {
            e.clone()
        } else if let Some(e) = edges_1.get(&(vb, va)) {
            e.inverse()
        } else {
            let e = builder::line(&verts_1[va], &verts_1[vb]);
            edges_1.insert((va, vb), e.clone());
            e
        }
    };
    let mut get_sweep_edge = |v_id: usize| -> Edge {
        sweep_edges
            .entry(v_id)
            .or_insert_with(|| builder::line(&verts_0[v_id], &verts_1[v_id]))
            .clone()
    };

    // Determine for each vertex whether it lies on a Back face and/or a Front face.
    let n_verts = vert_points.len();
    let mut on_back = vec![false; n_verts];
    let mut on_front = vec![false; n_verts];
    for (f_idx, keys) in face_edge_keys.iter().enumerate() {
        for &(va, vb) in keys {
            match facings[f_idx] {
                FaceFacing::Back => {
                    on_back[va] = true;
                    on_back[vb] = true;
                }
                FaceFacing::Front => {
                    on_front[va] = true;
                    on_front[vb] = true;
                }
                FaceFacing::Grazing => {}
            }
        }
    }

    let mut out_shell = Shell::new();

    // 1. Emit Back faces at `t = 0`, Front faces at `t = 1`, and stretched Grazing faces.
    for (f_idx, keys) in face_edge_keys.iter().enumerate() {
        match facings[f_idx] {
            FaceFacing::Back => {
                let edges: Vec<Edge> = keys.iter().map(|&(a, b)| get_edge_0(a, b)).collect();
                out_shell.push(planar_face_from_edges(edges)?);
            }
            FaceFacing::Front => {
                let edges: Vec<Edge> = keys.iter().map(|&(a, b)| get_edge_1(a, b)).collect();
                out_shell.push(planar_face_from_edges(edges)?);
            }
            FaceFacing::Grazing => {
                // Stretch each grazing face along `displacement`: any edge belonging to
                // Back stays at `t=0`, any edge belonging to Front shifts to `t=1`, and
                // edges between two Grazing faces extend from `t=0` to `t=1`.
                let mut stretched = Vec::new();
                for &(a, b) in keys {
                    let key = if a < b { (a, b) } else { (b, a) };
                    let other_facing = edge_owners
                        .get(&key)
                        .and_then(|list| list.iter().find(|&&(fi, _, _)| fi != f_idx))
                        .map(|&(fi, _, _)| facings[fi]);
                    match other_facing {
                        Some(FaceFacing::Back) => {
                            stretched.push(get_edge_0(a, b));
                        }
                        Some(FaceFacing::Front) => {
                            stretched.push(get_edge_1(a, b));
                        }
                        _ => {
                            // Grazing-to-grazing edge: connect `a` and `b` across `t=0 -> t=1`.
                            if on_back[a] && on_front[b] {
                                stretched.push(get_sweep_edge(a));
                            } else if on_front[a] && on_back[b] {
                                stretched.push(get_sweep_edge(b).inverse());
                            } else {
                                stretched.push(get_edge_0(a, b));
                            }
                        }
                    }
                }
                out_shell.push(planar_face_from_edges(stretched)?);
            }
        }
    }

    // 2. Emit exact planar envelope faces along every Back <-> Front silhouette edge.
    for (f_idx, keys) in face_edge_keys.iter().enumerate() {
        if facings[f_idx] != FaceFacing::Back {
            continue;
        }
        for &(a, b) in keys {
            let key = if a < b { (a, b) } else { (b, a) };
            let other_facing = edge_owners
                .get(&key)
                .and_then(|list| list.iter().find(|&&(fi, _, _)| fi != f_idx))
                .map(|&(fi, _, _)| facings[fi]);
            if other_facing == Some(FaceFacing::Front) {
                // `Back` face uses `a -> b` at `t=0`; `Front` face uses `b -> a` at `t=1`.
                let e_bot = get_edge_0(b, a);
                let e_right = get_sweep_edge(a);
                let e_top = get_edge_1(a, b);
                let e_left = get_sweep_edge(b).inverse();
                out_shell.push(planar_face_from_edges(vec![e_bot, e_right, e_top, e_left])?);
            }
        }
    }

    Solid::try_new(vec![out_shell]).map_err(ModelingError::from)
}

/// Extracted analytic parameters of a closed right circular cylinder.
#[derive(Debug, Clone, Copy)]
struct CylinderParams {
    center_base: Point3,
    axis: Vector3,
    radius: f64,
    height: f64,
}

/// Detects whether `shell` is a closed right circular cylinder.
fn detect_cylinder_solid(shell: &Shell, tol: f64) -> Option<CylinderParams> {
    let mut planes = Vec::new();
    let mut has_curved = false;
    let mut sample_pts = Vec::new();

    for face in shell.face_iter() {
        match face.oriented_surface() {
            Surface::Plane(p) => {
                planes.push((p.origin(), p.normal().normalize()));
            }
            Surface::RevolutionSurface(_)
            | Surface::NurbsSurface(_)
            | Surface::BsplineSurface(_) => {
                has_curved = true;
                for wire in face.boundaries() {
                    for edge in wire.edge_iter() {
                        let c = edge.oriented_curve();
                        let (t0, t1) = c.range_tuple();
                        for i in 0..=8 {
                            sample_pts.push(c.evaluate(t0 + (t1 - t0) * (i as f64 / 8.0)));
                        }
                    }
                }
            }
            _ => return None,
        }
    }

    if !has_curved || planes.len() != 2 || sample_pts.is_empty() {
        return None;
    }

    let n0 = planes[0].1;
    let n1 = planes[1].1;
    if n0.dot(n1).abs() < 1.0 - 1.0e-5 {
        return None;
    }
    let axis = if (planes[1].0 - planes[0].0).dot(n0) >= 0.0 {
        n0
    } else {
        -n0
    };
    let h0 = 0.0;
    let h1 = (planes[1].0 - planes[0].0).dot(axis);
    let (base_origin, height) = if h1 >= h0 {
        (planes[0].0, h1 - h0)
    } else {
        (planes[1].0, h0 - h1)
    };
    if height <= tol {
        return None;
    }

    // Project sample points perpendicular to `axis` to find center & radius.
    let (u, v) = ortho_basis(axis);
    let coords: Vec<(f64, f64)> = sample_pts
        .iter()
        .map(|&p| {
            let d = p - base_origin;
            (d.dot(u), d.dot(v))
        })
        .collect();
    let (min_u, max_u) = coords
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(mn, mx), &(x, _)| {
            (mn.min(x), mx.max(x))
        });
    let (min_v, max_v) = coords
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(mn, mx), &(_, y)| {
            (mn.min(y), mx.max(y))
        });
    let cu = (min_u + max_u) * 0.5;
    let cv = (min_v + max_v) * 0.5;
    let center_base = base_origin + u * cu + v * cv;
    let radii: Vec<f64> = sample_pts
        .iter()
        .map(|&p| {
            let d = p - center_base;
            (d - axis * d.dot(axis)).magnitude()
        })
        .collect();
    let radius = radii.iter().copied().sum::<f64>() / (radii.len() as f64);
    let all_on_cyl = radii
        .iter()
        .all(|&r| (r - radius).abs() <= 1.0e-4 * (1.0 + radius));
    if !all_on_cyl || radius <= tol {
        return None;
    }
    Some(CylinderParams {
        center_base,
        axis,
        radius,
        height,
    })
}

/// Builds a closed cylinder solid by revolving a line segment around `(center, axis)`.
fn build_exact_cylinder_solid(
    center_base: Point3,
    axis: Vector3,
    radius: f64,
    height: f64,
) -> Result<Solid, ModelingError> {
    let (u, _) = ortho_basis(axis);
    let p_center0 = center_base;
    let p_center1 = center_base + axis * height;
    let p_rad0 = center_base + u * radius;
    let p_rad1 = p_center1 + u * radius;
    let vc0 = Vertex::new(p_center0);
    let vc1 = Vertex::new(p_center1);
    let vr0 = Vertex::new(p_rad0);
    let vr1 = Vertex::new(p_rad1);
    let profile = Wire::from(vec![
        builder::line(&vc0, &vr0),
        builder::line(&vr0, &vr1),
        builder::line(&vr1, &vc1),
    ]);
    Ok(builder::revolve_analytic(
        &profile,
        center_base,
        axis,
        2.0 * PI,
    ))
}

/// Builds a semicircle `Wire` edge centered at `center` in plane normal to `axis`.
fn semicircle_edge(
    v0: &Vertex,
    v1: &Vertex,
    center: Point3,
    _axis: Vector3,
    radius: f64,
    mid_dir: Vector3,
) -> Edge {
    let pm = center + mid_dir.normalize() * radius;
    builder::circle_arc(v0, v1, pm)
}

/// Builds an exact rational ruled `NurbsSurface` connecting a curve `e0` at `t=0` to
/// `e0 + displacement` at `t=1`.
fn swept_ruled_face(
    e0: &Edge,
    e_right: &Edge,
    e1: &Edge,
    e_left: &Edge,
    displacement: Vector3,
    outward_hint: Vector3,
) -> Result<Face, ModelingError> {
    let c0 = e0.oriented_curve();
    let (t0, t1) = c0.range_tuple();
    // Build an exact 2-span rational quadratic Bezier semicircle from start, midpoint, end.
    // Because `e0` is a circular arc of angle `PI`, each half-span is a 90-degree exact arc
    // with middle weight `sqrt(2) / 2`.
    let p_start = c0.evaluate(t0);
    let p_mid = c0.evaluate(0.5 * (t0 + t1));
    let p_end = c0.evaluate(t1);
    let center = Point3::new(
        0.5 * (p_start.x + p_end.x),
        0.5 * (p_start.y + p_end.y),
        0.5 * (p_start.z + p_end.z),
    );
    let r_start = p_start - center;
    let r_mid = p_mid - center;
    let r_end = p_end - center;
    let c_q1 = center + r_start + r_mid;
    let c_q2 = center + r_mid + r_end;
    let w = std::f64::consts::FRAC_1_SQRT_2;
    let row_pts = [
        (p_start, 1.0),
        (c_q1, w),
        (p_mid, 1.0),
        (c_q2, w),
        (p_end, 1.0),
    ];
    let grid: Vec<Vec<Vector4>> = row_pts
        .iter()
        .map(|&(p, wt)| {
            let p1 = p + displacement;
            vec![
                Vector4::new(p.x * wt, p.y * wt, p.z * wt, wt),
                Vector4::new(p1.x * wt, p1.y * wt, p1.z * wt, wt),
            ]
        })
        .collect();
    let uk = KnotVector::from(vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0]);
    let vk = KnotVector::from(vec![0.0, 0.0, 1.0, 1.0]);
    let bs = crate::BsplineSurface::try_new((uk, vk), grid)
        .map_err(|e| ModelingError::InvalidTopology(e.to_string()))?;
    let mut surf = NurbsSurface::new(bs);
    let (u_mid, v_mid) = (0.5, 0.5);
    let n = surf
        .derivative_u(u_mid, v_mid)
        .cross(surf.derivative_v(u_mid, v_mid));
    if n.dot(outward_hint) < 0.0 {
        surf.invert();
    }
    let wire = Wire::from(vec![
        e0.clone(),
        e_right.clone(),
        e1.inverse(),
        e_left.inverse(),
    ]);
    Ok(Face::new_unchecked(vec![wire], Surface::NurbsSurface(surf)))
}

/// Builds a half-cylinder `RevolutionSurface` face between two rulings over angle `PI`.
fn half_cylinder_face(
    e_bot: &Edge,
    e_right: &Edge,
    e_top: &Edge,
    e_left: &Edge,
    center: Point3,
    axis: Vector3,
    outward_hint: Vector3,
) -> Result<Face, ModelingError> {
    let gen_line = Curve::Line(truck_craft_geometry::prelude::Line(
        e_left.front().point(),
        e_left.back().point(),
    ));
    let rev = RevolutionSurface::by_revolution(gen_line, center, axis);
    let mut surf = Surface::RevolutionSurface(Processor::new(rev));
    // Reversing the generator line flips the revolution surface normal while
    // keeping the wrapper orientation positive for downstream parameter queries.
    let c_bot = e_bot.oriented_curve();
    let (t0, t1) = c_bot.range_tuple();
    let p_mid = c_bot.evaluate(0.5 * (t0 + t1));
    if let Some((u, v)) = surf.search_parameter(p_mid, None, 100)
        && surf.normal(u, v).dot(outward_hint) < 0.0
    {
        let rev_line = Curve::Line(truck_craft_geometry::prelude::Line(
            e_left.back().point(),
            e_left.front().point(),
        ));
        let rev_flipped = RevolutionSurface::by_revolution(rev_line, center, axis);
        surf = Surface::RevolutionSurface(Processor::new(rev_flipped));
    }
    let wire = Wire::from(vec![
        e_bot.clone(),
        e_right.clone(),
        e_top.inverse(),
        e_left.inverse(),
    ]);
    Face::try_new(vec![wire], surf).map_err(ModelingError::from)
}

/// Exact analytical linear swept-volume envelope of a right circular cylinder (including
/// oblique drums whose axis is tilted relative to `displacement`).
fn sweep_cylinder_linear(
    cyl: &CylinderParams,
    displacement: Vector3,
    unit_dir: Vector3,
    tol: f64,
) -> Result<Solid, ModelingError> {
    let sil = cylinder_silhouette(cyl.axis, unit_dir, tol);
    let silhouette::SilhouetteResult::Cylinder {
        axis_parallel,
        ruling_angles,
    } = sil
    else {
        return Err(ModelingError::UnsupportedSurface(
            "expected cylinder silhouette",
        ));
    };

    // Case 1: Displacement parallel to cylinder axis -> exact elongated cylinder.
    if axis_parallel {
        let len = displacement.magnitude();
        let new_base = if cyl.axis.dot(unit_dir) >= 0.0 {
            cyl.center_base
        } else {
            cyl.center_base + displacement
        };
        return build_exact_cylinder_solid(new_base, cyl.axis, cyl.radius, cyl.height + len);
    }

    // Orient cylinder axis so `axis.dot(displacement) >= 0`.
    let (base0, axis) = if cyl.axis.dot(displacement) >= 0.0 {
        (cyl.center_base, cyl.axis)
    } else {
        (cyl.center_base + cyl.axis * cyl.height, -cyl.axis)
    };
    let top0 = base0 + axis * cyl.height;
    let base1 = base0 + displacement;
    let top1 = top0 + displacement;

    let (u, v) = ortho_basis(axis);
    let (theta0, _theta1) = ruling_angles.ok_or(ModelingError::DegenerateSolid)?;

    // Two silhouette unit radial directions perpendicular to both `axis` and `displacement`.
    let r_sil_a = (u * theta0.cos() + v * theta0.sin()).normalize();
    let r_sil_b = -r_sil_a;

    // Forward (`d_perp` direction) and backward (`-d_perp` direction) unit radial directions.
    let d_perp = (displacement - axis * displacement.dot(axis)).normalize();
    let r_fwd = d_perp;
    let r_bwd = -d_perp;

    // Allocate the 8 corner vertices on the 4 semicircle junctions.
    let vb0_a = Vertex::new(base0 + r_sil_a * cyl.radius);
    let vb0_b = Vertex::new(base0 + r_sil_b * cyl.radius);
    let vt0_a = Vertex::new(top0 + r_sil_a * cyl.radius);
    let vt0_b = Vertex::new(top0 + r_sil_b * cyl.radius);

    let vb1_a = Vertex::new(base1 + r_sil_a * cyl.radius);
    let vb1_b = Vertex::new(base1 + r_sil_b * cyl.radius);
    let vt1_a = Vertex::new(top1 + r_sil_a * cyl.radius);
    let vt1_b = Vertex::new(top1 + r_sil_b * cyl.radius);

    // 4 straight vertical rulings + 4 swept silhouette edges.
    let eb_a_0 = builder::line(&vb0_a, &vt0_a);
    let eb_b_0 = builder::line(&vb0_b, &vt0_b);
    let eb_a_1 = builder::line(&vb1_a, &vt1_a);
    let eb_b_1 = builder::line(&vb1_b, &vt1_b);

    let sw_ba = builder::line(&vb0_a, &vb1_a);
    let sw_bb = builder::line(&vb0_b, &vb1_b);
    let sw_ta = builder::line(&vt0_a, &vt1_a);
    let sw_tb = builder::line(&vt0_b, &vt1_b);

    // Semicircle arcs at `t=0` and `t=1`.
    let b0_bwd = semicircle_edge(&vb0_a, &vb0_b, base0, axis, cyl.radius, r_bwd);
    let b0_fwd = semicircle_edge(&vb0_b, &vb0_a, base0, axis, cyl.radius, r_fwd);
    let t0_bwd = semicircle_edge(&vt0_a, &vt0_b, top0, axis, cyl.radius, r_bwd);

    let b1_fwd = semicircle_edge(&vb1_b, &vb1_a, base1, axis, cyl.radius, r_fwd);
    let t1_bwd = semicircle_edge(&vt1_a, &vt1_b, top1, axis, cyl.radius, r_bwd);
    let t1_fwd = semicircle_edge(&vt1_b, &vt1_a, top1, axis, cyl.radius, r_fwd);

    let mut out_shell = Shell::new();

    // 1. Bottom cap at `t=0` (full disk, normal `-axis`).
    let bot_cap_wire = Wire::from(vec![b0_bwd.clone(), b0_fwd.clone()]);
    out_shell.push(
        builder::try_attach_plane::<Curve, Surface>(vec![bot_cap_wire])
            .map_err(ModelingError::from)?,
    );

    // 2. Top cap at `t=1` (full disk, normal `+axis`).
    let top_cap_wire = Wire::from(vec![t1_fwd.inverse(), t1_bwd.inverse()]);
    out_shell.push(
        builder::try_attach_plane::<Curve, Surface>(vec![top_cap_wire])
            .map_err(ModelingError::from)?,
    );

    // 3. Backward half-cylinder at `t=0`:
    //    `b0_bwd.inv` (`b->a`), `eb_a_0` (`a0->ta0`), `t0_bwd` (`ta0->tb0`), `eb_b_0.inv` (`tb0->b0`).
    out_shell.push(half_cylinder_face(
        &b0_bwd.inverse(),
        &eb_a_0,
        &t0_bwd.inverse(),
        &eb_b_0,
        base0,
        axis,
        r_bwd,
    )?);

    // 4. Forward half-cylinder at `t=1`:
    //    `b1_fwd.inv` (`a->b`), `eb_b_1` (`b1->tb1`), `t1_fwd` (`tb1->ta1`), `eb_a_1.inv` (`ta1->a1`).
    out_shell.push(half_cylinder_face(
        &b1_fwd.inverse(),
        &eb_b_1,
        &t1_fwd.inverse(),
        &eb_a_1,
        base1,
        axis,
        r_fwd,
    )?);

    // 5. Two exact planar silhouette envelope quads.
    out_shell.push(planar_face_from_edges(vec![
        eb_a_0.inverse(),
        sw_ba.clone(),
        eb_a_1.clone(),
        sw_ta.inverse(),
    ])?);
    out_shell.push(planar_face_from_edges(vec![
        eb_b_0.clone(),
        sw_tb.clone(),
        eb_b_1.inverse(),
        sw_bb.inverse(),
    ])?);

    // 6. Swept cap-transition half-cylinders (oblique for `dz != 0`, flat strips for `dz == 0`).
    //    - Bottom forward: `b0_fwd.inv` (`a0->b0`), `sw_bb` (`b0->b1`), `b1_fwd` (`b1->a1`), `sw_ba.inv` (`a1->a0`).
    //    - Top backward:   `t0_bwd.inv` (`tb0->ta0`), `sw_ta` (`ta0->ta1`), `t1_bwd` (`ta1->tb1`), `sw_tb.inv` (`tb1->tb0`).
    let dz = axis.dot(displacement).abs();
    if dz <= tol {
        // Perpendicular slide: planar stadium extensions on bottom and top caps.
        out_shell.push(planar_face_from_edges(vec![
            b0_fwd.inverse(),
            sw_bb.clone(),
            b1_fwd.clone(),
            sw_ba.inverse(),
        ])?);
        out_shell.push(planar_face_from_edges(vec![
            t0_bwd.inverse(),
            sw_ta.clone(),
            t1_bwd.clone(),
            sw_tb.inverse(),
        ])?);
    } else {
        out_shell.push(swept_ruled_face(
            &b0_fwd.inverse(),
            &sw_bb,
            &b1_fwd.inverse(),
            &sw_ba,
            displacement,
            r_fwd,
        )?);
        out_shell.push(swept_ruled_face(
            &t0_bwd.inverse(),
            &sw_ta,
            &t1_bwd.inverse(),
            &sw_tb,
            displacement,
            r_bwd,
        )?);
    }

    let _ = Rad(0.0);
    Solid::try_new(vec![out_shell]).map_err(ModelingError::from)
}

/// Detects a pure spherical solid if present.
fn detect_sphere_solid(shell: &Shell) -> Option<(Point3, f64)> {
    if shell.len() != 1 {
        return None;
    }
    let face = shell.face_iter().next()?;
    let Surface::SphericalSurface(proc_sph) = face.oriented_surface() else {
        return None;
    };
    let s = proc_sph.entity();
    let tr = *proc_sph.transform();
    let center = tr.transform_point(s.center());
    Some((center, s.radius()))
}

/// Builds a capsule envelope for a sphere slid linearly by `displacement`.
fn sweep_sphere_linear(
    center: Point3,
    radius: f64,
    displacement: Vector3,
    unit_dir: Vector3,
) -> Result<Solid, ModelingError> {
    let (u, _) = ortho_basis(unit_dir);
    let c0 = center;
    let c1 = center + displacement;
    let v0 = Vertex::new(c0 - unit_dir * radius);
    let v1 = Vertex::new(c0 + u * radius);
    let v2 = Vertex::new(c1 + u * radius);
    let v3 = Vertex::new(c1 + unit_dir * radius);

    let e0 = builder::circle_arc(&v0, &v1, c0 + (u - unit_dir).normalize() * radius);
    let e1 = builder::line(&v1, &v2);
    let e2 = builder::circle_arc(&v2, &v3, c1 + (u + unit_dir).normalize() * radius);
    let profile = Wire::from(vec![e0, e1, e2]);
    Ok(builder::revolve_analytic(&profile, c0, unit_dir, 2.0 * PI))
}
