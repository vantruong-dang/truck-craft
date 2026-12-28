//! Stage 2G-2b root-cause regression tests for geometrically consistent 3D
//! helical sweeps (`Chain D`) across multi-parameter helices, SE(3) off-axis
//! `(1, 2, 3)` poses, and multiscale (`0.01x`, `1x`, `100x`).

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

use truck_craft_modeling::{
    BoundedCurve, BoundedSurface, BsplineCurve, Curve, EdgeId, EuclideanSpace, Face, InnerSpace,
    KnotVector, Matrix4, ParametricCurve, ParametricSurface, Point3, Rad, Shell, Solid,
    SquareMatrix, Surface, SweepOptions, Vector3, Wire, builder, sweep_profile_along_path,
};
use truck_craft_topology::shell::ShellCondition;

fn off_axis_se3(angle_rad: f64, shift: Vector3) -> Matrix4 {
    let axis = Vector3::new(1.0, 2.0, 3.0).normalize();
    Matrix4::from_translation(shift) * Matrix4::from_axis_angle(axis, Rad(angle_rad))
}

fn transform_point(m: Matrix4, p: Point3) -> Point3 {
    let h = m * p.to_homogeneous();
    Point3::new(h.x / h.w, h.y / h.w, h.z / h.w)
}

/// Counts `(open_edges, non_manifold_edges, inconsistent_edges)` on a shell.
fn boundary_defect_counts(shell: &Shell) -> (usize, usize, usize) {
    let mut map: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    let mut id_table: Vec<EdgeId> = Vec::new();
    for face in shell.face_iter() {
        for wire in face.boundaries() {
            for edge in wire.edge_iter() {
                let eid = edge.id();
                let key = if let Some(pos) = id_table.iter().position(|&k| k == eid) {
                    pos
                } else {
                    id_table.push(eid);
                    id_table.len() - 1
                };
                let entry = map.entry(key).or_insert((0, 0));
                if edge.orientation() {
                    entry.0 += 1;
                } else {
                    entry.1 += 1;
                }
            }
        }
    }
    let mut open = 0usize;
    let mut non_manifold = 0usize;
    let mut inconsistent = 0usize;
    for &(fwd, rev) in map.values() {
        let total = fwd + rev;
        if total == 1 {
            open += 1;
        } else if total > 2 {
            non_manifold += 1;
        } else if fwd != 1 || rev != 1 {
            inconsistent += 1;
        }
    }
    (open, non_manifold, inconsistent)
}

/// Computes exact B-Rep solid volume via divergence theorem on `Plane` and `BsplineSurface`.
fn exact_solid_volume(solid: &Solid) -> f64 {
    const GP: [f64; 4] = [
        -0.861_136_311_594_052_6,
        -0.339_981_043_584_856_3,
        0.339_981_043_584_856_3,
        0.861_136_311_594_052_6,
    ];
    const GW: [f64; 4] = [
        0.347_854_845_137_453_8,
        0.652_145_154_862_546_1,
        0.652_145_154_862_546_1,
        0.347_854_845_137_453_8,
    ];
    let shell = &solid.boundaries()[0];
    let mut vol = 0.0;
    for face in shell.face_iter() {
        let surf = face.oriented_surface();
        vol += match surf {
            Surface::Plane(plane) => {
                let n = plane.normal().normalize();
                let p_origin = plane.origin();
                let d_plane = p_origin.to_vec().dot(n);
                let mut sum = 0.0;
                for wire in face.boundaries() {
                    let mut signed_area = 0.0;
                    for edge in wire.edge_iter() {
                        let c = edge.oriented_curve();
                        let (t0, t1) = c.range_tuple();
                        let n_sub = if matches!(c, Curve::Line(_)) { 1 } else { 16 };
                        let dt = (t1 - t0) / n_sub as f64;
                        for s in 0..n_sub {
                            let tc = t0 + (s as f64 + 0.5) * dt;
                            for (&gp, &gw) in GP.iter().zip(GW.iter()) {
                                let t = tc + 0.5 * dt * gp;
                                let r = c.evaluate(t) - p_origin;
                                let dr = c.der(t);
                                signed_area += gw * (0.5 * dt) * r.cross(dr).dot(n);
                            }
                        }
                    }
                    sum += (d_plane * 0.5 * signed_area) / 3.0;
                }
                sum
            }
            Surface::BsplineSurface(bs) => {
                let ((u0, u1), (v0, v1)) = bs.range_tuple();
                let nu = (bs.control_points().len() * 2).clamp(16, 48);
                let nv = (bs.control_points()[0].len() * 2).clamp(16, 192);
                let du = (u1 - u0) / nu as f64;
                let dv = (v1 - v0) / nv as f64;
                let mut acc = 0.0;
                for iu in 0..nu {
                    let uc = u0 + (iu as f64 + 0.5) * du;
                    for iv in 0..nv {
                        let vc = v0 + (iv as f64 + 0.5) * dv;
                        let mut cell = 0.0;
                        for (&gu, &wu) in GP.iter().zip(GW.iter()) {
                            let u = uc + 0.5 * du * gu;
                            for (&gv, &wv) in GP.iter().zip(GW.iter()) {
                                let v = vc + 0.5 * dv * gv;
                                let p = bs.evaluate(u, v);
                                let su = bs.uder(u, v);
                                let sv = bs.vder(u, v);
                                cell += wu * wv * p.to_vec().dot(su.cross(sv));
                            }
                        }
                        acc += cell * 0.25 * du * dv;
                    }
                }
                acc / 3.0
            }
            _ => 0.0,
        };
    }
    vol
}

fn circle_profile_wire(center: Point3, axis: Vector3, radius: f64, n_arcs: usize) -> Wire {
    let a = axis.normalize();
    let seed = if a.x.abs() < 0.8 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let u = (seed - a * seed.dot(a)).normalize();
    let v = a.cross(u).normalize();
    let verts: Vec<_> = (0..n_arcs)
        .map(|i| {
            let ang = TAU * (i as f64 / n_arcs as f64);
            builder::vertex(center + (u * ang.cos() + v * ang.sin()) * radius)
        })
        .collect();
    (0..n_arcs)
        .map(|i| {
            let ang_m = TAU * ((i as f64 + 0.5) / n_arcs as f64);
            let pm = center + (u * ang_m.cos() + v * ang_m.sin()) * radius;
            builder::circle_arc(&verts[i], &verts[(i + 1) % n_arcs], pm)
        })
        .collect()
}

fn rect_profile_wire(center: Point3, axis: Vector3, w: f64, h: f64) -> Wire {
    let a = axis.normalize();
    let seed = if a.x.abs() < 0.8 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let u = (seed - a * seed.dot(a)).normalize();
    let v = a.cross(u).normalize();
    let hw = 0.5 * w;
    let hh = 0.5 * h;
    let verts = [
        builder::vertex(center - u * hw - v * hh),
        builder::vertex(center + u * hw - v * hh),
        builder::vertex(center + u * hw + v * hh),
        builder::vertex(center - u * hw + v * hh),
    ];
    Wire::from(vec![
        builder::line(&verts[0], &verts[1]),
        builder::line(&verts[1], &verts[2]),
        builder::line(&verts[2], &verts[3]),
        builder::line(&verts[3], &verts[0]),
    ])
}

fn build_helix_wire_se3(
    r_major: f64,
    pitch: f64,
    turns: f64,
    samples: usize,
    pose: Matrix4,
) -> (Wire, Point3, Vector3, f64) {
    let total_angle = TAU * turns;
    let total_h = pitch * turns;
    let pts: Vec<Point3> = (0..=samples)
        .map(|i| {
            let s = i as f64 / samples as f64;
            let theta = total_angle * s;
            let local = Point3::new(r_major * theta.cos(), r_major * theta.sin(), total_h * s);
            transform_point(pose, local)
        })
        .collect();
    let p = 3usize;
    let mut knots = Vec::with_capacity(pts.len() + p + 1);
    knots.extend(std::iter::repeat_n(0.0, p + 1));
    let interior = pts.len().saturating_sub(p + 1);
    for i in 1..=interior {
        knots.push(i as f64 / (interior + 1) as f64);
    }
    knots.extend(std::iter::repeat_n(1.0, p + 1));
    let bs = BsplineCurve::try_new(KnotVector::from(knots), pts.clone()).expect("valid helix");

    const GP: [f64; 4] = [
        -0.861_136_311_594_052_6,
        -0.339_981_043_584_856_3,
        0.339_981_043_584_856_3,
        0.861_136_311_594_052_6,
    ];
    const GW: [f64; 4] = [
        0.347_854_845_137_453_8,
        0.652_145_154_862_546_1,
        0.652_145_154_862_546_1,
        0.347_854_845_137_453_8,
    ];
    let n_seg = 128usize;
    let mut curve_len = 0.0;
    for s in 0..n_seg {
        let a = s as f64 / n_seg as f64;
        let b = (s + 1) as f64 / n_seg as f64;
        let mid = 0.5 * (a + b);
        let half = 0.5 * (b - a);
        for (&gp, &gw) in GP.iter().zip(GW.iter()) {
            let t = mid + half * gp;
            curve_len += gw * bs.der(t).magnitude();
        }
    }
    let curve_len = curve_len * (0.5 / n_seg as f64);

    let start_pt = bs.evaluate(0.0);
    let start_tan = bs.der(0.0).normalize();
    let v0 = builder::vertex(pts[0]);
    let v1 = builder::vertex(pts[pts.len() - 1]);
    let wire = Wire::from(vec![truck_craft_modeling::Edge::new_unchecked(
        &v0,
        &v1,
        Curve::BsplineCurve(bs),
    )]);
    (wire, start_pt, start_tan, curve_len)
}

fn assert_helix_solid_valid(label: &str, solid: &Solid, expected_volume: f64, rel_tol: f64) {
    let shell = &solid.boundaries()[0];
    assert_eq!(
        shell.shell_condition(),
        ShellCondition::Closed,
        "{label}: shell not closed"
    );
    assert_eq!(
        boundary_defect_counts(shell),
        (0, 0, 0),
        "{label}: boundary defects"
    );
    let bad_faces: Vec<usize> = shell
        .face_iter()
        .enumerate()
        .filter(|(_, f): &(usize, &Face)| !f.is_geometric_consistent())
        .map(|(i, _)| i)
        .collect();
    assert!(
        bad_faces.is_empty(),
        "{label}: solid is not geometrically consistent (bad faces={bad_faces:?} of {})",
        shell.len()
    );
    let vol = exact_solid_volume(solid);
    let rel_err = (vol - expected_volume).abs() / expected_volume;
    assert!(
        vol > 0.0 && rel_err < rel_tol,
        "{label}: vol={vol:.6} vs expected={expected_volume:.6} (rel_err={rel_err:.3e})"
    );
}

/// WHY: Prevents `Chain D` (`helix sweep`) from failing `is_geometric_consistent()`
/// when sweeping circular or polygonal profiles along 3D helices.
///
/// ROOT CAUSE: `build_swept_bspline_surface` interpolated each longitudinal column
/// with its own independent chord-length knot vector and discarded every knot
/// vector except column 0, causing `surf`'s `u = 1` boundary to diverge from the
/// shared longitudinal edge curve `lon_edges[kn]` on curved helical tubes; in
/// addition, world-space interpolation lacked `CanonicalFrame` conditioning and
/// `approximate_shell_signed_volume` fanned planar triangles across multi-turn
/// helical ribbons.
///
/// INVARIANT: `sweep_general_rmf` normalizes path and profile geometry into a
/// `CanonicalFrame`, builds all columns and longitudinal rail edges with one
/// shared path-arc-length `v` parameterization and all rows and cap curves with
/// one shared profile-chord `u` parameterization, and verifies
/// `ShellCondition::Closed`, `(0, 0, 0)` defects, positive signed volume, and
/// `solid.is_geometric_consistent() == true`.
///
/// GENERALIZATION: Tested on the exact `Chain D` witness (`r=4, pitch=3, turns=1.25,
/// r_pipe=0.5, divisions=24`), multi-parameter helices (varying pitch/turns/radii
/// and rectangular/circular profiles), SE(3) off-axis `(1, 2, 3)` rotations, and
/// multiscale (`0.01x`, `1x`, `100x`).
#[test]
fn helix_sweep_chain_d_and_multiparam_matrix() {
    // Exact Chain D witness + multi-parameter circular helices.
    let circ_cases: &[(&str, f64, f64, f64, f64, usize, usize)] = &[
        ("chain_d_exact", 4.0, 3.0, 1.25, 0.5, 48, 24),
        ("short_0_75_turn", 3.0, 2.5, 0.75, 0.4, 48, 32),
        ("steep_pitch_1_5_turn", 2.5, 5.0, 1.5, 0.35, 64, 40),
        ("tight_2_0_turn", 5.0, 3.5, 2.0, 0.45, 96, 48),
    ];
    for &(label, r_major, pitch, turns, r_pipe, path_samples, divisions) in circ_cases {
        let (path, p0, t0, l_helix) =
            build_helix_wire_se3(r_major, pitch, turns, path_samples, Matrix4::identity());
        let profile = circle_profile_wire(p0, t0, r_pipe, 4);
        let solid = sweep_profile_along_path(
            &profile,
            &path,
            SweepOptions {
                divisions,
                preserve_analytic: false,
                ..SweepOptions::default()
            },
        )
        .unwrap_or_else(|e| panic!("{label}: helix sweep failed: {e}"));
        let expected_vol = PI * r_pipe * r_pipe * l_helix;
        assert_helix_solid_valid(label, &solid, expected_vol, 2.0e-3);
    }

    // Rectangular profile helix (sharp profile corners).
    let (path, p0, t0, l_helix) = build_helix_wire_se3(4.0, 3.0, 1.25, 48, Matrix4::identity());
    let rect_profile = rect_profile_wire(p0, t0, 0.6, 0.4);
    let rect_solid = sweep_profile_along_path(
        &rect_profile,
        &path,
        SweepOptions {
            divisions: 32,
            preserve_analytic: false,
            ..SweepOptions::default()
        },
    )
    .expect("rectangular helix sweep succeeds");
    assert_helix_solid_valid(
        "rect_profile_helix",
        &rect_solid,
        0.6 * 0.4 * l_helix,
        2.0e-3,
    );
}

/// WHY: Verifies SE(3) invariance and multiscale (`0.01x`, `1x`, `100x`) geometric
/// consistency of helical sweeps under arbitrary off-axis `(1, 2, 3)` rigid poses.
///
/// ROOT CAUSE: Without `CanonicalFrame` normalization and exact parametric volume
/// orientation checks, off-axis translations/rotations and extreme scales amplify
/// B-spline interpolation conditioning errors and break `is_geometric_consistent()`.
///
/// INVARIANT: Helical sweeps transformed by off-axis SE(3) rotations around
/// `(1, 2, 3)` and scaled by `0.01x`, `1x`, and `100x` produce `ShellCondition::Closed`,
/// `(0, 0, 0)` boundary defects, `solid.is_geometric_consistent() == true`, and
/// exact Pappus volume `pi * r_pipe^2 * L_helix`.
///
/// GENERALIZATION: Covers three distinct off-axis `(1, 2, 3)` angles with
/// translations and three orders of magnitude in scale (`0.01x`, `1x`, `100x`).
#[test]
fn helix_sweep_se3_and_multiscale_matrix() {
    let cases: &[(&str, f64, Matrix4)] = &[
        (
            "se3_rot_0_73_1x",
            1.0,
            off_axis_se3(0.73, Vector3::new(15.0, -22.0, 9.0)),
        ),
        (
            "se3_rot_1_85_1x",
            1.0,
            off_axis_se3(1.85, Vector3::new(-40.0, 30.0, -18.0)),
        ),
        (
            "multiscale_0_01x_se3",
            0.01,
            off_axis_se3(0.62, Vector3::new(0.25, -0.15, 0.3)),
        ),
        (
            "multiscale_100x_se3",
            100.0,
            off_axis_se3(1.14, Vector3::new(120.0, -250.0, 80.0)),
        ),
    ];

    for &(label, scale, pose) in cases {
        let r_major = 4.0 * scale;
        let pitch = 3.0 * scale;
        let turns = 1.25;
        let r_pipe = 0.5 * scale;
        let (path, p0, t0, l_helix) = build_helix_wire_se3(r_major, pitch, turns, 48, pose);
        let profile = circle_profile_wire(p0, t0, r_pipe, 4);
        let solid = sweep_profile_along_path(
            &profile,
            &path,
            SweepOptions {
                divisions: 24,
                preserve_analytic: false,
                ..SweepOptions::default()
            },
        )
        .unwrap_or_else(|e| panic!("{label}: helix sweep failed: {e}"));
        let expected_vol = PI * r_pipe * r_pipe * l_helix;
        assert_helix_solid_valid(label, &solid, expected_vol, 3.0e-3);
    }
}
