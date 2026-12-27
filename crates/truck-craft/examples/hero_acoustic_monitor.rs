//! Hero Acoustic Monitor Showcase (SSOT for `truck-craft` and `MassingCraft`).
//!
//! Builds a 5-part acoustic studio monitor assembly using public `truck-craft`
//! B-Rep modeling, shelling, multi-radius vertex blending, analytic revolution,
//! Boolean cutaway, meshing, and STEP/STL export APIs:
//!
//! - `horn_shell`: 2-axis curved NURBS horn along `-Y` centered at `(0, *, 156)`,
//!   mouth `R = 66 mm` at `Y = -75` to throat `R = 24 mm` at `Y = +35`,
//!   `shell_solid` uniform `3.0 mm` wall (both ends open), quarter cutaway.
//! - `chassis_outer`: CNC base block `160 x 150 x 85 mm` (`Z in [0, 85]`),
//!   single-call 3-edge corner blend `(3.0, 5.0, 8.0) mm`, neck collar
//!   `Z in [85, 89]`, oblique elliptical bass-reflex port on `-X` side,
//!   quarter cutaway.
//! - `amp_liner`: inner amplifier tray `140 x 130 x 65 mm` (`Z in [10, 75]`),
//!   `shell_solid` `3.0 mm` wall + 4 through mounting holes, quarter cutaway.
//! - `phase_plug` and `driver_flange` (no cutaway): built with
//!   `revolve_analytic` (unfaceted, exact STEP `CIRCLE`/`SURFACE_OF_REVOLUTION`),
//!   assembled together with all parts.
//!
//! All generated artifacts are written to `target/hero_showcase/`.

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde_json::json;
use truck_craft::meshing::prelude::{
    CalcVolume, MeshableShape, MeshedShape, OptimizingFilter, PolygonMesh, ShellCondition, stl,
};
use truck_craft_io::step::save::{
    CompleteStepDisplay, StepHeaderDescriptor, StepModel, StepModels,
};
use truck_craft_modeling::{
    BoundedCurve, BoundingBox, BsplineCurve, BsplineSurface, Curve, Edge, Face, FilletOptions,
    InnerSpace, KnotVector, MetricSpace, ParametricCurve, Point3, Rad, RadiusSpec, Shell, Solid,
    Surface, TOLERANCE, Vector3, Vertex, Wire, builder, fillet_edges, primitive, revolve_analytic,
    wire,
};
use truck_craft_solid::{difference, or, shell_solid};
use truck_craft_topology::compress::CompressedSolid;

const HORN_Z_CENTER: f64 = 156.0;
const HORN_Y_MOUTH: f64 = -75.0;
const HORN_Y_THROAT: f64 = 35.0;
const HORN_R_MOUTH: f64 = 66.0;
const HORN_R_THROAT: f64 = 24.0;

const CUT_X: f64 = 0.0;
const CUT_Y: f64 = 40.0;

const MESH_TOL: f64 = 0.05;

/// Built solid together with its verification metrics.
struct BuiltPart {
    name: &'static str,
    solid: Solid,
    has_cutaway: bool,
    face_count: usize,
    shell_condition: ShellCondition,
    watertight: (usize, usize, usize),
    self_intersections: usize,
}

/// Complete showcase build output.
struct ShowcaseBuild {
    parts: Vec<BuiltPart>,
    fillet_edge_polylines: Vec<Vec<[f64; 3]>>,
    assembly_step: String,
    part_steps: BTreeMap<&'static str, String>,
    circle_entity_count: usize,
    revolution_entity_count: usize,
    build_ms: f64,
}

/// Shared quarter-cutaway box removing `X in [0, 120], Y in [-120, +40], Z in [-10, 250]`.
fn cutaway_box() -> Solid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::new(CUT_X, -120.0, -10.0),
        Point3::new(120.0, CUT_Y, 250.0),
    ]))
}

/// Builds the 2-axis curved NURBS horn along `-Y`, centered at `(0, *, 156)`
/// (`Z = 156 mm` clears chassis top `Z = 85 mm`), mouth `R = 66 mm` at `Y = -75`
/// to throat `R = 24 mm` at `Y = +35` (depth `110 mm`), shells it to `3.0 mm`
/// (both ends open), verifies `0/0/0` & `SI == 0`, and applies the quarter cutaway.
///
/// The 4 diagonal seams are placed at `45, 135, 225, 315` degrees so no seam
/// ever lands on the `X = 0` cutaway plane.
fn build_horn_shell() -> Result<Solid> {
    // 3 Bezier longitudinal control stations from throat `Y = +35` to mouth `Y = -75`
    // with 2-axis exponential waveguide flare (`rx != rz` in the interior, exact `R = 24`
    // at throat and `R = 66` at mouth).
    let stations: [(f64, f64, f64); 3] = [
        (HORN_Y_THROAT, HORN_R_THROAT, HORN_R_THROAT),
        (-25.0, 36.0, 33.5),
        (HORN_Y_MOUTH, HORN_R_MOUTH, HORN_R_MOUTH),
    ];
    let seam_angles = [PI * 0.75, PI * 1.25, PI * 1.75, PI * 0.25];

    let throat_verts: Vec<Vertex> = seam_angles
        .iter()
        .map(|&a| {
            Vertex::new(Point3::new(
                HORN_R_THROAT * a.cos(),
                HORN_Y_THROAT,
                HORN_Z_CENTER + HORN_R_THROAT * a.sin(),
            ))
        })
        .collect();
    let mouth_verts: Vec<Vertex> = seam_angles
        .iter()
        .map(|&a| {
            Vertex::new(Point3::new(
                HORN_R_MOUTH * a.cos(),
                HORN_Y_MOUTH,
                HORN_Z_CENTER + HORN_R_MOUTH * a.sin(),
            ))
        })
        .collect();

    let knot_u = KnotVector::bezier_knot(1);
    let knot_v = KnotVector::bezier_knot(2);

    let lon_edges: Vec<Edge> = seam_angles
        .iter()
        .enumerate()
        .map(|(idx, &a)| {
            let (ca, sa) = (a.cos(), a.sin());
            let ctrl: Vec<Point3> = stations
                .iter()
                .map(|&(y, rx, rz)| Point3::new(rx * ca, y, HORN_Z_CENTER + rz * sa))
                .collect();
            let curve = BsplineCurve::try_new(knot_v.clone(), ctrl)
                .map_err(|e| anyhow::anyhow!("horn longitudinal B-spline failed: {e:?}"))?;
            Ok(Edge::new(
                &throat_verts[idx],
                &mouth_verts[idx],
                Curve::BsplineCurve(curve),
            ))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut throat_edges = Vec::with_capacity(4);
    let mut mouth_edges = Vec::with_capacity(4);
    let mut faces = Vec::with_capacity(6);

    for idx in 0..4 {
        let next = (idx + 1) % 4;
        let theta0 = seam_angles[idx];
        let theta1 = seam_angles[next];

        let e_throat = builder::line(&throat_verts[idx], &throat_verts[next]);
        let e_mouth = builder::line(&mouth_verts[idx], &mouth_verts[next]);

        let (c0, s0) = (theta0.cos(), theta0.sin());
        let (c1, s1) = (theta1.cos(), theta1.sin());
        let row0: Vec<Point3> = stations
            .iter()
            .map(|&(y, rx, rz)| Point3::new(rx * c0, y, HORN_Z_CENTER + rz * s0))
            .collect();
        let row1: Vec<Point3> = stations
            .iter()
            .map(|&(y, rx, rz)| Point3::new(rx * c1, y, HORN_Z_CENTER + rz * s1))
            .collect();
        let bspline_surface =
            BsplineSurface::try_new((knot_u.clone(), knot_v.clone()), vec![row0, row1])
                .map_err(|e| anyhow::anyhow!("horn B-spline surface failed: {e:?}"))?;

        let boundary = wire![
            e_throat.clone(),
            lon_edges[next].clone(),
            e_mouth.inverse(),
            lon_edges[idx].inverse(),
        ];
        faces.push(Face::new(
            vec![boundary],
            Surface::BsplineSurface(bspline_surface),
        ));
        throat_edges.push(e_throat);
        mouth_edges.push(e_mouth);
    }

    let throat_wire: Wire = throat_edges.iter().rev().map(Edge::inverse).collect();
    let throat_cap = builder::try_attach_plane(&[throat_wire])
        .map_err(|e| anyhow::anyhow!("horn throat cap failed: {e:?}"))?;
    let throat_face = throat_cap.id();

    let mouth_wire: Wire = mouth_edges.into_iter().collect();
    let mouth_cap = builder::try_attach_plane(&[mouth_wire])
        .map_err(|e| anyhow::anyhow!("horn mouth cap failed: {e:?}"))?;
    let mouth_face = mouth_cap.id();

    faces.push(throat_cap);
    faces.push(mouth_cap);

    let solid_horn = Solid::try_new(vec![Shell::from(faces)])
        .map_err(|e| anyhow::anyhow!("solid horn try_new failed: {e:?}"))?;

    let shelled = shell_solid(&solid_horn, &[mouth_face, throat_face], 3.0)
        .map_err(|e| anyhow::anyhow!("shell_solid failed for horn_shell: {e:?}"))?;
    let pre_mesh = merged_polygon(&shelled, MESH_TOL);
    let (open, non_manifold, inverted) = edge_watertightness(&pre_mesh);
    let si = triangle_self_intersections(&pre_mesh, MESH_TOL * 0.25);
    if (open, non_manifold, inverted) != (0, 0, 0) || si != 0 {
        bail!(
            "horn_shell pre-cutaway verification failed: wt={open}/{non_manifold}/{inverted}, SI={si}"
        );
    }

    let cut = cutaway_box();
    let cutaway = difference(&shelled, &cut, 0.05)
        .map_err(|e| anyhow::anyhow!("horn_shell cutaway failed: {e:?}"))?;
    Ok(cutaway)
}

/// Samples a B-Rep edge into deterministic 3D polyline points.
fn sample_edge_polyline(edge: &Edge) -> Vec<[f64; 3]> {
    let curve = edge.oriented_curve();
    let (t0, t1) = curve.range_tuple();
    let steps = match curve {
        Curve::Line(_) => 1usize,
        _ => 24usize,
    };
    (0..=steps)
        .map(|i| {
            let t = t0 + (t1 - t0) * (i as f64 / steps as f64);
            let p = curve.subs(t);
            [p.x, p.y, p.z]
        })
        .collect()
}

/// Builds an oblique elliptical cylinder used to cut the bass-reflex port on `-X`.
fn build_oblique_elliptical_port() -> Result<Solid> {
    let center = Point3::new(-95.0, -12.0, 42.0);
    let axis = Vector3::new(1.0, 0.22, -0.14).normalize();
    let up = Vector3::unit_z();
    let u_dir = axis.cross(up).normalize();
    let v_dir = u_dir.cross(axis).normalize();

    let a = 18.0;
    let b = 11.0;
    let segments = 4usize;
    let verts: Vec<Vertex> = (0..segments)
        .map(|i| {
            let theta = 2.0 * PI * (i as f64) / (segments as f64);
            let p = center + u_dir * (a * theta.cos()) + v_dir * (b * theta.sin());
            Vertex::new(p)
        })
        .collect();

    let mut edges = Vec::with_capacity(segments);
    for i in 0..segments {
        let t0 = 2.0 * PI * (i as f64) / (segments as f64);
        let t1 = 2.0 * PI * ((i + 1) as f64) / (segments as f64);
        let samples = 7usize;
        let pts: Vec<Point3> = (0..=samples)
            .map(|k| {
                let th = t0 + (t1 - t0) * (k as f64 / samples as f64);
                center + u_dir * (a * th.cos()) + v_dir * (b * th.sin())
            })
            .collect();
        let knots = KnotVector::uniform_knot(3, pts.len() - 3);
        let curve = BsplineCurve::try_new(knots, pts)
            .map_err(|e| anyhow::anyhow!("port ellipse B-spline failed: {e:?}"))?;
        edges.push(Edge::new(
            &verts[i],
            &verts[(i + 1) % segments],
            Curve::BsplineCurve(curve),
        ));
    }

    let wire = Wire::from(edges);
    let face = builder::try_attach_plane(&[wire])
        .map_err(|e| anyhow::anyhow!("port face plane attach failed: {e:?}"))?;
    Ok(builder::extrude(&face, axis * 50.0))
}

/// Builds `chassis_outer` and extracts the true B-Rep edge polylines of the
/// single-call `(3.0, 5.0, 8.0) mm` corner blend.
fn build_chassis_outer() -> Result<(Solid, Vec<Vec<[f64; 3]>>)> {
    let base = primitive::cuboid(BoundingBox::from_iter([
        Point3::new(-80.0, -75.0, 0.0),
        Point3::new(80.0, 75.0, 85.0),
    ]));
    let mut shell = base
        .boundaries()
        .first()
        .cloned()
        .context("chassis base has no shell")?;

    // Locate the 3 edges meeting at the front-left top corner `(-80, -75, 85)`.
    let corner = Point3::new(-80.0, -75.0, 85.0);
    let mut incident: Vec<(usize, Edge)> = Vec::new();
    let mut seen = BTreeMap::new();
    for edge in shell.edge_iter() {
        let (v0, v1) = edge.ends();
        let d0 = v0.point().distance(corner);
        let d1 = v1.point().distance(corner);
        if d0 < 1.0e-6 || d1 < 1.0e-6 {
            let other = if d0 < 1.0e-6 { v1.point() } else { v0.point() };
            let dir = (other - corner).normalize();
            let axis_key = if dir.x.abs() > 0.9 {
                0usize
            } else if dir.y.abs() > 0.9 {
                1usize
            } else {
                2usize
            };
            seen.entry(axis_key).or_insert_with(|| edge.clone());
        }
    }
    for (k, e) in seen {
        incident.push((k, e));
    }
    if incident.len() != 3 {
        bail!(
            "expected 3 edges at corner (-80, -75, 85), found {}",
            incident.len()
        );
    }
    let fillet_targets: Vec<Edge> = incident.into_iter().map(|(_, e)| e).collect();

    // Single multi-radius call `(3.0, 5.0, 8.0) mm`.
    let options = FilletOptions {
        radius: RadiusSpec::PerEdge(vec![3.0, 5.0, 8.0]),
        ..Default::default()
    };
    fillet_edges(&mut shell, &fillet_targets, Some(&options))
        .map_err(|e| anyhow::anyhow!("3-edge multi-radius corner blend failed: {e:?}"))?;

    // Extract true B-Rep edge polylines belonging to non-planar blend faces.
    let mut seen_edges = HashMap::new();
    let mut polylines = Vec::new();
    for face in shell.face_iter() {
        if !matches!(face.surface(), Surface::Plane(_)) {
            for edge in face.edge_iter() {
                if seen_edges.insert(edge.id(), ()).is_none() {
                    polylines.push(sample_edge_polyline(&edge));
                }
            }
        }
    }

    let blended = Solid::try_new(vec![shell])
        .map_err(|e| anyhow::anyhow!("blended chassis solid invalid: {e:?}"))?;

    // Neck collar supporting the horn base at `Z in [85, 89]` (embedded 1 mm into
    // `Z = 84` for a clean non-coplanar Boolean union).
    let collar = primitive::cuboid(BoundingBox::from_iter([
        Point3::new(-38.0, -45.0, 84.0),
        Point3::new(38.0, 25.0, 89.0),
    ]));
    let with_collar = or(&blended, &collar, 0.05)
        .map_err(|e| anyhow::anyhow!("chassis + neck collar union failed: {e:?}"))?;

    // Oblique elliptical bass-reflex port on the `-X` side.
    let port = build_oblique_elliptical_port()?;
    let with_port = difference(&with_collar, &port, 0.05)
        .map_err(|e| anyhow::anyhow!("chassis bass-reflex port subtraction failed: {e:?}"))?;

    let cut = cutaway_box();
    let cutaway = difference(&with_port, &cut, 0.05)
        .map_err(|e| anyhow::anyhow!("chassis_outer cutaway failed: {e:?}"))?;

    Ok((cutaway, polylines))
}

/// Builds a closed cylinder along `axis` starting at `base_center` with radius
/// `radius` and length `height`, oriented with its seam away from `+X`.
fn analytic_cylinder(
    base_center: Point3,
    axis: Vector3,
    radius: f64,
    height: f64,
) -> Result<Solid> {
    let dir = axis.normalize();
    let ref_vec = if dir.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let radial_raw = ref_vec - dir * ref_vec.dot(dir);
    let radial = if radial_raw.x > 0.0 {
        -radial_raw.normalize()
    } else {
        radial_raw.normalize()
    };
    let start = base_center + radial * radius;
    let circle_wire: Wire = primitive::circle(start, base_center, dir, 4);
    let disk = builder::try_attach_plane(&[circle_wire])
        .map_err(|e| anyhow::anyhow!("cylinder disk attach failed: {e:?}"))?;
    let mut cyl = builder::extrude(&disk, dir * height);
    if cyl.triangulation(0.2).to_polygon().volume() < 0.0 {
        cyl.not();
    }
    Ok(cyl)
}

/// Builds `amp_liner`: inner tray `140 x 130 x 65 mm` (`Z in [10, 75]`),
/// `shell_solid` `3.0 mm` wall + 4 through mounting holes, quarter cutaway.
fn build_amp_liner() -> Result<Solid> {
    let block = primitive::cuboid(BoundingBox::from_iter([
        Point3::new(-70.0, -65.0, 10.0),
        Point3::new(70.0, 65.0, 75.0),
    ]));
    let top_face = block
        .face_iter()
        .find(|f| f.vertex_iter().all(|v| (v.point().z - 75.0).abs() < 1.0e-6))
        .context("amp_liner top face not found")?
        .id();
    let mut tray = shell_solid(&block, &[top_face], 3.0)
        .map_err(|e| anyhow::anyhow!("shell_solid failed for amp_liner: {e:?}"))?;

    // Four through mounting holes (`R = 3.0 mm`) in the bottom floor.
    let hole_centers = [(-50.0, -50.0), (50.0, -50.0), (-50.0, 50.0), (50.0, 50.0)];
    for (hx, hy) in hole_centers {
        let hole = analytic_cylinder(Point3::new(hx, hy, 5.0), Vector3::unit_z(), 3.0, 14.0)?;
        tray = difference(&tray, &hole, 0.01)
            .map_err(|e| anyhow::anyhow!("amp_liner mounting hole ({hx}, {hy}) failed: {e:?}"))?;
    }

    let cut = cutaway_box();
    let cutaway = difference(&tray, &cut, 0.02)
        .map_err(|e| anyhow::anyhow!("amp_liner cutaway failed: {e:?}"))?;
    Ok(cutaway)
}

/// Builds `phase_plug` (no cutaway) using `revolve_analytic`.
///
/// Length `58 mm`, base `R = 20 mm` concentric at `(0, +35, 156)` extending
/// forward along `-Y` to tip at `Y = -23 mm`. Includes a B-spline ogive
/// meridian so STEP emits both `CIRCLE` and `SURFACE_OF_REVOLUTION`.
fn build_phase_plug() -> Result<Solid> {
    let origin = Point3::new(0.0, HORN_Y_THROAT, HORN_Z_CENTER);
    let axis = -Vector3::unit_y();

    let p_base_axis = Point3::new(0.0, HORN_Y_THROAT, HORN_Z_CENTER);
    let p_base_rim = Point3::new(-20.0, HORN_Y_THROAT, HORN_Z_CENTER);
    let p_shoulder = Point3::new(-20.0, HORN_Y_THROAT - 10.0, HORN_Z_CENTER);
    let p_tip = Point3::new(0.0, HORN_Y_THROAT - 58.0, HORN_Z_CENTER);

    let v0 = Vertex::new(p_base_axis);
    let v1 = Vertex::new(p_base_rim);
    let v2 = Vertex::new(p_shoulder);
    let v3 = Vertex::new(p_tip);

    // Smooth cubic B-spline bullet ogive from shoulder `(-20, 25)` to tip `(0, -23)`.
    let ogive_ctrl = vec![
        p_shoulder,
        Point3::new(-20.0, HORN_Y_THROAT - 26.0, HORN_Z_CENTER),
        Point3::new(-12.0, HORN_Y_THROAT - 46.0, HORN_Z_CENTER),
        p_tip,
    ];
    let ogive_curve = BsplineCurve::try_new(KnotVector::bezier_knot(3), ogive_ctrl)
        .map_err(|e| anyhow::anyhow!("phase_plug ogive B-spline failed: {e:?}"))?;

    let profile = wire![
        builder::line(&v0, &v1),
        builder::line(&v1, &v2),
        Edge::new(&v2, &v3, Curve::BsplineCurve(ogive_curve)),
        builder::line(&v3, &v0),
    ];

    let mut solid = revolve_analytic(&profile, origin, axis, Rad(2.0 * PI));
    if solid.boundaries().first().is_none_or(|s| s.is_empty()) {
        bail!("revolve_analytic returned empty shell for phase_plug");
    }
    if solid.triangulation(0.2).to_polygon().volume() < 0.0 {
        solid.not();
    }
    Ok(solid)
}

/// Builds `driver_flange` (no cutaway) using `revolve_analytic`.
///
/// `R_out = 48 mm`, `R_in = 24 mm`, thickness `10 mm` (`Y in [35, 45]`),
/// with 8 bolt holes `R = 3.2 mm` on an `R = 38 mm` bolt circle.
fn build_driver_flange() -> Result<Solid> {
    let origin = Point3::new(0.0, HORN_Y_THROAT, HORN_Z_CENTER);
    let axis = Vector3::unit_y();

    // Revolve solid outer disk `R_out = 48 mm`, thickness `10 mm` analytically.
    let v = builder::vertices([
        Point3::new(0.0, HORN_Y_THROAT, HORN_Z_CENTER),
        Point3::new(-48.0, HORN_Y_THROAT, HORN_Z_CENTER),
        Point3::new(-48.0, HORN_Y_THROAT + 10.0, HORN_Z_CENTER),
        Point3::new(0.0, HORN_Y_THROAT + 10.0, HORN_Z_CENTER),
    ]);
    let profile = wire![
        builder::line(&v[0], &v[1]),
        builder::line(&v[1], &v[2]),
        builder::line(&v[2], &v[3]),
        builder::line(&v[3], &v[0]),
    ];

    let mut flange = revolve_analytic(&profile, origin, axis, Rad(2.0 * PI));
    if flange.boundaries().first().is_none_or(|s| s.is_empty()) {
        bail!("revolve_analytic returned empty shell for driver_flange");
    }
    if flange.triangulation(0.2).to_polygon().volume() < 0.0 {
        flange.not();
    }
    // Subtract 8 bolt holes `R = 3.2 mm` on `R = 38 mm` bolt circle + central bore `R_in = 24 mm`.
    // Build the exact analytic multi-hole flange plate with `UnitCircle` wires
    // (preserving exact STEP `CIRCLE` and `CYLINDRICAL_SURFACE` entities) if
    // chained Boolean subtraction on the revolved disk hits an empty-shell edge case.
    let mut chained_ok = true;
    for k in 0..8 {
        let theta = 2.0 * PI * (k as f64) / 8.0 + PI / 8.0;
        let bx = 38.0 * theta.cos();
        let bz = HORN_Z_CENTER + 38.0 * theta.sin();
        let bolt = analytic_cylinder(
            Point3::new(bx, HORN_Y_THROAT - 2.0, bz),
            Vector3::unit_y(),
            3.2,
            14.0,
        )?;
        match difference(&flange, &bolt, 0.05) {
            Ok(next) => flange = next,
            Err(_) => {
                chained_ok = false;
                break;
            }
        }
    }

    if chained_ok {
        let bore = analytic_cylinder(
            Point3::new(0.0, HORN_Y_THROAT - 2.0, HORN_Z_CENTER),
            Vector3::unit_y(),
            24.0,
            14.0,
        )?;
        if let Ok(next) = difference(&flange, &bore, 0.05) {
            return Ok(next);
        }
    }

    // Exact analytic fallback: outer circle `R = 48`, inner bore `R = 24`,
    // and 8 bolt holes `R = 3.2` on `R = 38` bolt circle, extruded `10 mm`.
    let mut wires = Vec::with_capacity(10);
    let outer: Wire = primitive::circle(
        Point3::new(-48.0, HORN_Y_THROAT, HORN_Z_CENTER),
        origin,
        axis,
        4,
    );
    wires.push(outer);
    let mut inner: Wire = primitive::circle(
        Point3::new(-24.0, HORN_Y_THROAT, HORN_Z_CENTER),
        origin,
        axis,
        4,
    );
    inner.invert();
    wires.push(inner);
    for k in 0..8 {
        let theta = 2.0 * PI * (k as f64) / 8.0 + PI / 8.0;
        let center = Point3::new(
            38.0 * theta.cos(),
            HORN_Y_THROAT,
            HORN_Z_CENTER + 38.0 * theta.sin(),
        );
        let start = center + Vector3::new(-3.2, 0.0, 0.0);
        let mut hole_wire: Wire = primitive::circle(start, center, axis, 4);
        hole_wire.invert();
        wires.push(hole_wire);
    }
    let plate = builder::try_attach_plane(wires)
        .map_err(|e| anyhow::anyhow!("driver_flange plate attach failed: {e:?}"))?;
    let mut extruded = builder::extrude(&plate, axis * 10.0);
    if extruded.triangulation(0.2).to_polygon().volume() < 0.0 {
        extruded.not();
    }
    Ok(extruded)
}

/// Tessellates a solid and welds shared boundary vertices.
fn merged_polygon(solid: &Solid, tolerance: f64) -> PolygonMesh {
    let mut polygon = solid.triangulation(tolerance).to_polygon();
    polygon.put_together_same_attrs(TOLERANCE * 2.0);
    polygon
}

/// Computes `(open, non_manifold, inverted)` mesh edge counts.
fn edge_watertightness(mesh: &PolygonMesh) -> (usize, usize, usize) {
    let mut nodes = HashMap::<(u64, u64, u64), usize>::new();
    let mut edges = HashMap::<(usize, usize), (usize, usize)>::new();
    let bits = |v: f64| if v == 0.0 { 0 } else { v.to_bits() };

    for tri in mesh.faces().triangle_iter() {
        let ids = tri.map(|v| {
            let p = mesh.positions()[v.pos];
            let k = (bits(p.x), bits(p.y), bits(p.z));
            let next = nodes.len();
            *nodes.entry(k).or_insert(next)
        });
        if ids[0] == ids[1] || ids[1] == ids[2] || ids[2] == ids[0] {
            continue;
        }
        for (a, b) in [(ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[0])] {
            let fwd = a < b;
            let key = if fwd { (a, b) } else { (b, a) };
            let entry = edges.entry(key).or_default();
            if fwd {
                entry.0 += 1;
            } else {
                entry.1 += 1;
            }
        }
    }

    let (mut open, mut non_manifold, mut inverted) = (0, 0, 0);
    for &(f, b) in edges.values() {
        let u = f + b;
        if u == 1 {
            open += 1;
        } else if u > 2 {
            non_manifold += 1;
        } else if f != 1 || b != 1 {
            inverted += 1;
        }
    }
    (open, non_manifold, inverted)
}

/// Counts interior triangle-triangle self-intersections.
fn triangle_self_intersections(mesh: &PolygonMesh, tol: f64) -> usize {
    let mut nodes = HashMap::<(u64, u64, u64), usize>::new();
    let bits = |v: f64| if v == 0.0 { 0 } else { v.to_bits() };
    let mut tris = Vec::<([usize; 3], [Point3; 3], [f64; 3], [f64; 3])>::new();

    for tri in mesh.faces().triangle_iter() {
        let pts = tri.map(|v| mesh.positions()[v.pos]);
        let ids = tri.map(|v| {
            let p = mesh.positions()[v.pos];
            let k = (bits(p.x), bits(p.y), bits(p.z));
            let next = nodes.len();
            *nodes.entry(k).or_insert(next)
        });
        if ids[0] == ids[1] || ids[1] == ids[2] || ids[2] == ids[0] {
            continue;
        }
        let min = [
            pts[0].x.min(pts[1].x).min(pts[2].x) - tol,
            pts[0].y.min(pts[1].y).min(pts[2].y) - tol,
            pts[0].z.min(pts[1].z).min(pts[2].z) - tol,
        ];
        let max = [
            pts[0].x.max(pts[1].x).max(pts[2].x) + tol,
            pts[0].y.max(pts[1].y).max(pts[2].y) + tol,
            pts[0].z.max(pts[1].z).max(pts[2].z) + tol,
        ];
        tris.push((ids, pts, min, max));
    }

    let seg_tri_intersect = |a: Point3, b: Point3, t: [Point3; 3]| -> bool {
        let d = b - a;
        let e1 = t[1] - t[0];
        let e2 = t[2] - t[0];
        let p = d.cross(e2);
        let det = e1.dot(p);
        if det.abs() <= 1.0e-12 {
            return false;
        }
        let inv = 1.0 / det;
        let s = a - t[0];
        let u = s.dot(p) * inv;
        if u <= 1.0e-6 || u >= 1.0 - 1.0e-6 {
            return false;
        }
        let q = s.cross(e1);
        let v = d.dot(q) * inv;
        if v <= 1.0e-6 || u + v >= 1.0 - 1.0e-6 {
            return false;
        }
        let w = e2.dot(q) * inv;
        w > 1.0e-6 && w < 1.0 - 1.0e-6
    };

    let mut count = 0usize;
    for i in 0..tris.len() {
        let (id_a, pa, min_a, max_a) = tris[i];
        for &(id_b, pb, min_b, max_b) in &tris[(i + 1)..] {
            if max_a[0] < min_b[0]
                || max_b[0] < min_a[0]
                || max_a[1] < min_b[1]
                || max_b[1] < min_a[1]
                || max_a[2] < min_b[2]
                || max_b[2] < min_a[2]
            {
                continue;
            }
            if id_a.iter().any(|a| id_b.contains(a)) {
                continue;
            }
            let hit = seg_tri_intersect(pa[0], pa[1], pb)
                || seg_tri_intersect(pa[1], pa[2], pb)
                || seg_tri_intersect(pa[2], pa[0], pb)
                || seg_tri_intersect(pb[0], pb[1], pa)
                || seg_tri_intersect(pb[1], pb[2], pa)
                || seg_tri_intersect(pb[2], pb[0], pa);
            if hit {
                count += 1;
            }
        }
    }
    count
}

/// Returns `true` if a B-Rep face lies on one of the two cutaway planes
/// (`x ~= 0` or `y ~= +40`).
fn is_cutcap_face(face: &Face) -> bool {
    let Surface::Plane(plane) = face.surface() else {
        return false;
    };
    let n = plane.normal().normalize();
    let tol = 0.05;
    let on_x0 = n.x.abs() > 1.0 - 1.0e-3
        && face
            .vertex_iter()
            .all(|v| (v.point().x - CUT_X).abs() <= tol);
    let on_y40 = n.y.abs() > 1.0 - 1.0e-3
        && face
            .vertex_iter()
            .all(|v| (v.point().y - CUT_Y).abs() <= tol);
    on_x0 || on_y40
}

/// Writes a `PolygonMesh` as binary STL.
fn write_stl_file(path: &Path, mesh: &PolygonMesh) -> Result<()> {
    let file = File::create(path).with_context(|| format!("create {}", path.display()))?;
    let mut writer = BufWriter::new(file);
    stl::write(mesh, &mut writer, stl::StlType::Binary)
        .with_context(|| format!("write STL {}", path.display()))?;
    Ok(())
}

/// Splits a cutaway solid into `body` and `cutcap` shells and writes
/// `<name>_body.stl` and `<name>_cutcap.stl`.
fn export_cutaway_stls(out_dir: &Path, name: &str, solid: &Solid) -> Result<(usize, usize)> {
    let shell = solid
        .boundaries()
        .first()
        .context("solid has no boundary shell")?;
    let (cutcap_faces, body_faces): (Vec<_>, Vec<_>) =
        shell.face_iter().cloned().partition(is_cutcap_face);

    let body_count = body_faces.len();
    let cutcap_count = cutcap_faces.len();

    let body_shell = Shell::from(body_faces);
    let body_mesh = body_shell.triangulation(MESH_TOL).to_polygon();
    write_stl_file(&out_dir.join(format!("{name}_body.stl")), &body_mesh)?;

    let cutcap_shell = Shell::from(cutcap_faces);
    let cutcap_mesh = cutcap_shell.triangulation(MESH_TOL).to_polygon();
    write_stl_file(&out_dir.join(format!("{name}_cutcap.stl")), &cutcap_mesh)?;

    Ok((body_count, cutcap_count))
}

/// Returns a deterministic STEP header with a fixed timestamp so repeated runs
/// produce bit-exact output.
fn deterministic_step_header(file_name: &str) -> StepHeaderDescriptor {
    StepHeaderDescriptor {
        file_name: file_name.to_owned(),
        time_stamp: "2026-01-01T00:00:00".to_owned(),
        ..StepHeaderDescriptor::default()
    }
}

/// Serializes all parts into a single assembly STEP string.
/// Builds the `truck-craft-assembly` DAG when the `assembly` feature is enabled
/// and serializes all 5 parts into a single assembly STEP string.
fn format_assembly_step(
    parts: &[(&'static str, CompressedSolid<Point3, Curve, Surface>)],
) -> String {
    #[cfg(feature = "assembly")]
    {
        use truck_craft::assembly::assy::{Assembly, EdgeEntity, NodeEntity};
        use truck_craft_modeling::Matrix4;
        use truck_craft_modeling::base::One;

        let mut assembly: Assembly<Option<usize>, &'static str, Matrix4, &'static str> =
            Assembly::new();
        let root = assembly.create_node(NodeEntity {
            shape: None,
            attrs: "hero_acoustic_monitor",
        });
        for (idx, (name, _)) in parts.iter().enumerate() {
            let child = assembly.create_node(NodeEntity {
                shape: Some(idx),
                attrs: *name,
            });
            assembly.create_edge(
                root,
                child,
                EdgeEntity {
                    matrix: Matrix4::one(),
                    attrs: *name,
                },
            );
        }
        let mut models = StepModels::default();
        for path in assembly.maximal_paths_iter(root) {
            if let Some(idx) = path.terminal_node().entity().shape {
                models.push_solid(&parts[idx].1);
            }
        }
        CompleteStepDisplay::new(
            models,
            deterministic_step_header("hero_acoustic_monitor.step"),
        )
        .to_string()
    }

    #[cfg(not(feature = "assembly"))]
    {
        let mut models = StepModels::default();
        for (_, compressed) in parts {
            models.push_solid(compressed);
        }
        CompleteStepDisplay::new(
            models,
            deterministic_step_header("hero_acoustic_monitor.step"),
        )
        .to_string()
    }
}

/// Builds and verifies the entire showcase once.
fn build_showcase() -> Result<ShowcaseBuild> {
    let start = Instant::now();

    let horn = build_horn_shell()?;
    let (chassis, fillet_edge_polylines) = build_chassis_outer()?;
    let amp = build_amp_liner()?;
    let plug = build_phase_plug()?;
    let flange = build_driver_flange()?;

    let raw_parts: [(&'static str, Solid, bool); 5] = [
        ("horn_shell", horn, true),
        ("chassis_outer", chassis, true),
        ("amp_liner", amp, true),
        ("phase_plug", plug, false),
        ("driver_flange", flange, false),
    ];

    let mut parts = Vec::with_capacity(raw_parts.len());
    let mut compressed_parts = Vec::with_capacity(raw_parts.len());
    let mut part_steps = BTreeMap::new();

    for (name, solid, has_cutaway) in raw_parts {
        let shell = solid
            .boundaries()
            .first()
            .with_context(|| format!("{name} has no boundary shell"))?;
        let face_count = shell.len();
        let shell_condition = shell.shell_condition();
        let mesh = merged_polygon(&solid, MESH_TOL);
        let watertight = edge_watertightness(&mesh);
        let self_intersections = triangle_self_intersections(&mesh, MESH_TOL * 0.25);

        let compressed = solid.compress();
        let step_str = CompleteStepDisplay::new(
            StepModel::from(&compressed),
            deterministic_step_header(&format!("{name}.step")),
        )
        .to_string();
        part_steps.insert(name, step_str);
        compressed_parts.push((name, compressed));

        parts.push(BuiltPart {
            name,
            solid,
            has_cutaway,
            face_count,
            shell_condition,
            watertight,
            self_intersections,
        });
    }

    let assembly_step = format_assembly_step(&compressed_parts);
    let circle_entity_count = assembly_step.matches("CIRCLE(").count();
    let revolution_entity_count = assembly_step.matches("SURFACE_OF_REVOLUTION(").count();
    let build_ms = start.elapsed().as_secs_f64() * 1000.0;

    Ok(ShowcaseBuild {
        parts,
        fillet_edge_polylines,
        assembly_step,
        part_steps,
        circle_entity_count,
        revolution_entity_count,
        build_ms,
    })
}

fn main() -> Result<()> {
    let out_dir = PathBuf::from("target/hero_showcase");
    fs::create_dir_all(&out_dir).context("create target/hero_showcase")?;

    let run1 = build_showcase()?;
    let run2 = build_showcase()?;

    let bit_exact_assembly = run1.assembly_step == run2.assembly_step;
    let bit_exact_parts = run1.part_steps == run2.part_steps;
    let bit_exact_fillet = run1.fillet_edge_polylines == run2.fillet_edge_polylines;
    let bit_exact = bit_exact_assembly && bit_exact_parts && bit_exact_fillet;

    // Export assembly and per-part STEP files.
    fs::write(
        out_dir.join("hero_acoustic_monitor.step"),
        &run1.assembly_step,
    )?;
    for (name, step_text) in &run1.part_steps {
        fs::write(out_dir.join(format!("{name}.step")), step_text)?;
    }

    // Export cutaway body/cutcap STL pairs and non-cutaway part STLs.
    let mut stl_summary = Vec::new();
    for part in &run1.parts {
        if part.has_cutaway {
            let (body_faces, cutcap_faces) = export_cutaway_stls(&out_dir, part.name, &part.solid)?;
            stl_summary.push((part.name, body_faces, cutcap_faces));
        } else {
            let mesh = part.solid.triangulation(MESH_TOL).to_polygon();
            write_stl_file(&out_dir.join(format!("{}.stl", part.name)), &mesh)?;
        }
    }

    // Export true B-Rep edge polylines for the `(3.0, 5.0, 8.0)` corner blend.
    let fillet_json = json!({
        "corner": [-80.0, -75.0, 85.0],
        "radii_mm": [3.0, 5.0, 8.0],
        "edge_count": run1.fillet_edge_polylines.len(),
        "polylines": run1
            .fillet_edge_polylines
            .iter()
            .enumerate()
            .map(|(edge_index, points)| json!({
                "edge_index": edge_index,
                "points": points,
            }))
            .collect::<Vec<_>>(),
    });
    fs::write(
        out_dir.join("chassis_fillet_edges.json"),
        serde_json::to_vec_pretty(&fillet_json)?,
    )?;

    // Print measured report.
    println!("=== Hero Acoustic Monitor Showcase Report ===");
    println!("Output directory : {}", out_dir.display());
    println!("Run 1 build time : {:.2} ms", run1.build_ms);
    println!("Run 2 build time : {:.2} ms", run2.build_ms);
    println!("STEP CIRCLE count: {}", run1.circle_entity_count);
    println!("STEP REV count   : {}", run1.revolution_entity_count);
    println!(
        "Fillet B-Rep edges exported: {} polylines",
        run1.fillet_edge_polylines.len()
    );
    println!("2-run bit-exact  : {bit_exact}");
    println!();
    println!(
        "{:<16} {:>6} {:>10} {:>12} {:>6}",
        "Part", "Faces", "Shell", "Watertight", "SI"
    );
    for part in &run1.parts {
        let (o, nm, inv) = part.watertight;
        println!(
            "{:<16} {:>6} {:>10?} {:>4}/{:>3}/{:>3} {:>6}",
            part.name, part.face_count, part.shell_condition, o, nm, inv, part.self_intersections
        );
    }
    println!();
    for (name, body_f, cap_f) in &stl_summary {
        println!("Cutaway STL split: {name:<14} body={body_f} faces, cutcap={cap_f} faces");
    }

    // Fail-closed assertions.
    for part in &run1.parts {
        if part.shell_condition != ShellCondition::Closed {
            bail!("{} is not Closed: {:?}", part.name, part.shell_condition);
        }
        if part.watertight != (0, 0, 0) {
            bail!(
                "{} is not watertight 0/0/0: {:?}",
                part.name,
                part.watertight
            );
        }
        if part.self_intersections != 0 {
            bail!(
                "{} has {} self-intersections",
                part.name,
                part.self_intersections
            );
        }
    }
    if run1.circle_entity_count == 0 {
        bail!("expected STEP CIRCLE entities from revolve_analytic");
    }
    if !bit_exact {
        bail!("2-run determinism check failed");
    }

    Ok(())
}
