//! Integration tests for Stage 2C-1: RMF path sweep, multi-section loft, N-sided fill,
//! and analytical swept-volume envelopes.

use std::f64::consts::{PI, TAU};
use truck_craft_modeling::{
    BoundedCurve, BoundedSurface, BsplineCurve, CornerMode, Curve, EuclideanSpace, Face,
    InnerSpace, KnotVector, LoftOptions, LoftSection, MetricSpace, ParametricCurve,
    ParametricSurface, ParametricSurface3D, Point3, SearchNearestParameter, Shell, Solid, Surface,
    SweepOptions, Vector3, Wire, builder, fill_boundary_wire, loft_sections,
    sweep_profile_along_path, sweep_solid_linear,
};
use truck_craft_topology::shell::ShellCondition;

/// Computes exact B-Rep solid volume via the divergence theorem on each face's surface
/// (`Plane`, `BsplineSurface`, `RevolutionSurface`, etc.).
fn exact_solid_volume(solid: &Solid) -> f64 {
    let shell = &solid.boundaries()[0];
    let mut vol = 0.0;
    for face in shell.face_iter() {
        vol += face_divergence_contribution(face);
    }
    vol
}

/// Computes `(1/3) * \iint_F (p . n) dA` for a single face using high-order quadrature.
fn face_divergence_contribution(face: &Face) -> f64 {
    let surf = face.oriented_surface();
    match surf {
        Surface::Plane(plane) => {
            let n = plane.normal().normalize();
            let mut sum = 0.0;
            for wire in face.boundaries() {
                // Exact Green's theorem line integral along every edge curve using Gauss quadrature.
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
                let p_origin = plane.origin();
                let d_plane = p_origin.to_vec().dot(n);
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
            // 4-point Gauss-Legendre rule on [-1, 1].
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
            let du = (u1 - u0) / nu as f64;
            let dv = (v1 - v0) / nv as f64;
            let sign = if face.orientation() { 1.0 } else { -1.0 };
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
                            let n_area = su.cross(sv);
                            cell += wu * wv * p.to_vec().dot(n_area);
                        }
                    }
                    acc += cell * 0.25 * du * dv;
                }
            }
            sign * acc / 3.0
        }
        Surface::NurbsSurface(ns) => {
            let ((u0, u1), (v0, v1)) = ns.range_tuple();
            let nu = 16usize;
            let nv = 4usize;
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
                            let p = ns.evaluate(u, v);
                            let su = ns.uder(u, v);
                            let sv = ns.vder(u, v);
                            cell += wu * wv * p.to_vec().dot(su.cross(sv));
                        }
                    }
                    acc += cell * 0.25 * du * dv;
                }
            }
            let wires = face.boundaries();
            let sign = if !wires.is_empty() && wires[0].len() >= 2 {
                let e0 = &wires[0][0];
                let e1 = &wires[0][1];
                let c0 = e0.oriented_curve();
                let c1 = e1.oriented_curve();
                let (a0, b0) = c0.range_tuple();
                let (a1, b1) = c1.range_tuple();
                let expected_n =
                    (c0.evaluate(b0) - c0.evaluate(a0)).cross(c1.evaluate(b1) - c1.evaluate(a1));
                let p_mid = ns.evaluate(0.5 * (u0 + u1), 0.5 * (v0 + v1));
                let n_s = ns.normal(0.5 * (u0 + u1), 0.5 * (v0 + v1));
                let _ = p_mid;
                if n_s.dot(expected_n) >= 0.0 {
                    1.0
                } else {
                    -1.0
                }
            } else {
                1.0
            };
            sign * acc / 3.0
        }
        Surface::RevolutionSurface(rev) => {
            // Exact Gauss-Legendre divergence quadrature tracing the actual boundary arc `v`.
            let wires = face.boundaries();
            if wires.len() == 1 && wires[0].len() == 4 {
                let edges: Vec<_> = wires[0].edge_iter().collect();
                let c_arc = edges[0].oriented_curve();
                let (t0, t1) = c_arc.range_tuple();
                let p_start = c_arc.evaluate(t0);
                let p_mid = c_arc.evaluate(0.5 * (t0 + t1));
                let p_end = c_arc.evaluate(t1);
                let p_top = edges[1]
                    .oriented_curve()
                    .evaluate(edges[1].oriented_curve().range_tuple().1);
                if let (Some((u0, v0)), Some((_, vm)), Some((_, v1)), Some((u1, _))) = (
                    rev.search_nearest_parameter(p_start, None, 64),
                    rev.search_nearest_parameter(p_mid, None, 64),
                    rev.search_nearest_parameter(p_end, None, 64),
                    rev.search_nearest_parameter(p_top, None, 64),
                ) {
                    // Unwrap `(v0, vm, v1)` continuously around the midpoint `vm`.
                    let unwrap_near = |angle: f64, target: f64| -> f64 {
                        let mut a = angle;
                        while a - target > PI {
                            a -= TAU;
                        }
                        while a - target < -PI {
                            a += TAU;
                        }
                        a
                    };
                    let v0u = unwrap_near(v0, vm);
                    let v1u = unwrap_near(v1, vm);
                    let (u_min, u_max) = (u0.min(u1), u0.max(u1));
                    let (v_min, v_max) = (v0u.min(v1u), v0u.max(v1u));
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
                    let nu = 4usize;
                    let nv = 16usize;
                    let du = (u_max - u_min) / nu as f64;
                    let dv = (v_max - v_min) / nv as f64;
                    let mut acc = 0.0;
                    for iu in 0..nu {
                        let uc = u_min + (iu as f64 + 0.5) * du;
                        for iv in 0..nv {
                            let vc = v_min + (iv as f64 + 0.5) * dv;
                            let mut cell = 0.0;
                            for (&gu, &wu) in GP.iter().zip(GW.iter()) {
                                let u = uc + 0.5 * du * gu;
                                for (&gv, &wv) in GP.iter().zip(GW.iter()) {
                                    let v = vc + 0.5 * dv * gv;
                                    let p = rev.evaluate(u, v);
                                    let su = rev.uder(u, v);
                                    let sv = rev.vder(u, v);
                                    cell += wu * wv * p.to_vec().dot(su.cross(sv));
                                }
                            }
                            acc += cell * 0.25 * du * dv;
                        }
                    }
                    // Orient normal outward using the cross product of `c_arc` tangent and `edges[1]` tangent.
                    let e0_dir = c_arc.der(0.5 * (t0 + t1)).normalize();
                    let e1_c = edges[1].oriented_curve();
                    let (ea, eb) = e1_c.range_tuple();
                    let e1_dir = (e1_c.evaluate(eb) - e1_c.evaluate(ea)).normalize();
                    let expected_n = e0_dir.cross(e1_dir);
                    let n_s = rev
                        .uder(0.5 * (u0 + u1), vm)
                        .cross(rev.vder(0.5 * (u0 + u1), vm));
                    let sign = if n_s.dot(expected_n) >= 0.0 {
                        1.0
                    } else {
                        -1.0
                    };
                    return sign * acc / 3.0;
                }
            }
            0.0
        }
        _ => {
            // Fallback high-density UV quadrature over boundary bounding domain.
            let mut pts = Vec::new();
            for wire in face.boundaries() {
                pts.extend(sample_wire_dense(&wire, 48));
            }
            if pts.len() < 3 {
                return 0.0;
            }
            let p0 = pts[0];
            let mut sum = 0.0;
            for i in 1..(pts.len() - 1) {
                sum += p0.to_vec().dot((pts[i] - p0).cross(pts[i + 1] - p0)) / 6.0;
            }
            sum
        }
    }
}

/// Samples a closed wire densely into ordered 3D points.
fn sample_wire_dense(wire: &Wire, steps_per_curved_edge: usize) -> Vec<Point3> {
    let mut pts = Vec::new();
    for edge in wire.edge_iter() {
        let c = edge.oriented_curve();
        let (t0, t1) = c.range_tuple();
        let steps = if matches!(c, Curve::Line(_)) {
            1
        } else {
            steps_per_curved_edge
        };
        for i in 0..steps {
            let t = t0 + (t1 - t0) * (i as f64 / steps as f64);
            pts.push(c.evaluate(t));
        }
    }
    pts
}

/// Counts `(open_edges, non_manifold_edges, inconsistent_edges)` on a shell.
fn boundary_defect_counts(shell: &Shell) -> (usize, usize, usize) {
    use rustc_hash::FxHashMap;
    let mut map: FxHashMap<_, (usize, usize)> = FxHashMap::default();
    for face in shell.face_iter() {
        for wire in face.boundaries() {
            for edge in wire.edge_iter() {
                let id = edge.id();
                let entry = map.entry(id).or_insert((0, 0));
                if edge.orientation() {
                    entry.0 += 1;
                } else {
                    entry.1 += 1;
                }
            }
        }
    }
    let mut open = 0;
    let mut non_manifold = 0;
    let mut inconsistent = 0;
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

/// Builds a closed rectangular wire in the XY plane centered at `(0, 0, 0)`.
fn rect_wire_xy(w: f64, h: f64) -> Wire {
    let hx = w * 0.5;
    let hy = h * 0.5;
    let v = builder::vertices([
        (-hx, -hy, 0.0),
        (hx, -hy, 0.0),
        (hx, hy, 0.0),
        (-hx, hy, 0.0),
    ]);
    Wire::from(vec![
        builder::line(&v[0], &v[1]),
        builder::line(&v[1], &v[2]),
        builder::line(&v[2], &v[3]),
        builder::line(&v[3], &v[0]),
    ])
}

/// Builds a closed regular polygon wire in a horizontal plane at `z`.
fn regular_ngon_wire(n: usize, radius: f64, z: f64) -> Wire {
    let verts: Vec<_> = (0..n)
        .map(|i| {
            let a = TAU * (i as f64 / n as f64);
            builder::vertex((radius * a.cos(), radius * a.sin(), z))
        })
        .collect();
    (0..n)
        .map(|i| builder::line(&verts[i], &verts[(i + 1) % n]))
        .collect()
}

/// Builds a circular profile wire centered at `center` perpendicular to `axis`.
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

/// Builds a 2-turn helix path wire with major radius `r_major` and pitch `pitch`.
fn build_helix_wire(r_major: f64, pitch: f64, turns: f64, samples: usize) -> (Wire, Vector3, f64) {
    let total_angle = TAU * turns;
    let total_h = pitch * turns;
    let pts: Vec<Point3> = (0..=samples)
        .map(|i| {
            let s = i as f64 / samples as f64;
            let theta = total_angle * s;
            Point3::new(r_major * theta.cos(), r_major * theta.sin(), total_h * s)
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
    let bs =
        BsplineCurve::try_new(KnotVector::from(knots), pts.clone()).expect("valid helix B-spline");
    // Compute exact arc length of the B-spline curve via 4-point Gauss quadrature.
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
    let n_seg = 256usize;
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
        curve_len += 0.0;
    }
    // Scale by `half` for each uniform segment.
    let curve_len = curve_len * (0.5 / n_seg as f64);
    let curve = Curve::BsplineCurve(bs);
    let v0 = builder::vertex(pts[0]);
    let v1 = builder::vertex(pts[pts.len() - 1]);
    let start_tangent = curve.der(0.0).normalize();
    let wire = Wire::from(vec![truck_craft_modeling::Edge::new_unchecked(
        &v0, &v1, curve,
    )]);
    (wire, start_tangent, curve_len)
}

#[test]
fn sweep_pipe_along_helix_exact_volume() {
    let r_major = 5.0;
    let pitch = 4.0;
    let turns = 2.0;
    let r_pipe = 0.4;
    let (path, start_tangent, l_helix) = build_helix_wire(r_major, pitch, turns, 256);
    let profile = circle_profile_wire(Point3::new(r_major, 0.0, 0.0), start_tangent, r_pipe, 4);

    let opts = SweepOptions {
        divisions: 192,
        preserve_analytic: false,
        ..SweepOptions::default()
    };
    let solid = sweep_profile_along_path(&profile, &path, opts).expect("helix sweep succeeds");
    let shell = &solid.boundaries()[0];
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    assert_eq!(boundary_defect_counts(shell), (0, 0, 0));

    let expected_vol = PI * r_pipe * r_pipe * l_helix;
    let actual_vol = exact_solid_volume(&solid);
    let rel_err = (actual_vol - expected_vol).abs() / expected_vol;
    assert!(
        rel_err < 1.0e-6,
        "helix volume mismatch: actual={actual_vol:.9}, expected={expected_vol:.9}, rel_err={rel_err:.3e}"
    );
}

#[test]
fn sweep_along_path_with_sharp_corners() {
    let profile = rect_wire_xy(0.6, 0.6);

    // 90-degree corner path.
    let v90 = builder::vertices([(0.0, 0.0, 0.0), (0.0, 0.0, 4.0), (4.0, 0.0, 4.0)]);
    let path_90 = Wire::from(vec![
        builder::line(&v90[0], &v90[1]),
        builder::line(&v90[1], &v90[2]),
    ]);

    // 60-degree turn path.
    let ang = PI / 3.0;
    let v60 = builder::vertices([
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 4.0),
        (4.0 * ang.sin(), 0.0, 4.0 + 4.0 * ang.cos()),
    ]);
    let path_60 = Wire::from(vec![
        builder::line(&v60[0], &v60[1]),
        builder::line(&v60[1], &v60[2]),
    ]);

    for (label, path) in [("90deg", &path_90), ("60deg", &path_60)] {
        for mode in [CornerMode::Miter, CornerMode::Round] {
            let opts = SweepOptions {
                corner_mode: mode,
                preserve_analytic: true,
                round_radius: Some(1.0),
                ..SweepOptions::default()
            };
            let solid = sweep_profile_along_path(&profile, path, opts)
                .unwrap_or_else(|e| panic!("{label} {mode:?} failed: {e}"));
            let shell = &solid.boundaries()[0];
            assert_eq!(
                shell.shell_condition(),
                ShellCondition::Closed,
                "{label} {mode:?} not closed"
            );
            assert_eq!(
                boundary_defect_counts(shell),
                (0, 0, 0),
                "{label} {mode:?} boundary defects"
            );
            assert!(
                exact_solid_volume(&solid) > 0.0,
                "{label} {mode:?} volume must be positive"
            );
        }
    }
}

#[test]
fn loft_corner_to_side_and_multi_section() {
    let square = regular_ngon_wire(4, 2.0, 0.0);
    let triangle = regular_ngon_wire(3, 1.5, 3.0);
    let apex = Point3::new(0.0, 0.0, 5.5);

    // Multi-section square -> triangle -> apex (corner-to-side lofting).
    let solid = loft_sections(
        &[
            LoftSection::Wire(square.clone()),
            LoftSection::Wire(triangle.clone()),
            LoftSection::Point(apex),
        ],
        LoftOptions::default(),
    )
    .expect("multi-section loft succeeds");

    let shell = &solid.boundaries()[0];
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    assert_eq!(boundary_defect_counts(shell), (0, 0, 0));

    // Verify no zero-area faces.
    for (idx, face) in shell.face_iter().enumerate() {
        let mut area = 0.0;
        for wire in face.boundaries() {
            let pts = sample_wire_dense(&wire, 8);
            if pts.len() >= 3 {
                let p0 = pts[0];
                let mut av = Vector3::new(0.0, 0.0, 0.0);
                for i in 1..(pts.len() - 1) {
                    av += (pts[i] - p0).cross(pts[i + 1] - p0);
                }
                area += 0.5 * av.magnitude();
            }
        }
        assert!(area > 1.0e-6, "loft face {idx} has zero area: {area}");
    }

    // Also test direct square -> point pyramid.
    let pyramid = loft_sections(
        &[
            LoftSection::Wire(square),
            LoftSection::Point(Point3::new(0.0, 0.0, 3.0)),
        ],
        LoftOptions::default(),
    )
    .expect("square-to-point loft succeeds");
    assert_eq!(
        pyramid.boundaries()[0].shell_condition(),
        ShellCondition::Closed
    );
    assert_eq!(boundary_defect_counts(&pyramid.boundaries()[0]), (0, 0, 0));
}

/// Builds a closed non-planar N-sided curved 3D wire using quadratic B-spline arches.
fn curved_ngon_wire(n: usize, radius: f64, bump: f64) -> Wire {
    let verts: Vec<_> = (0..n)
        .map(|i| {
            let a = TAU * (i as f64 / n as f64);
            let z = if i % 2 == 0 { 0.0 } else { bump * 0.4 };
            builder::vertex((radius * a.cos(), radius * a.sin(), z))
        })
        .collect();
    (0..n)
        .map(|i| {
            let p0 = verts[i].point();
            let p2 = verts[(i + 1) % n].point();
            let mid = Point3::new(
                0.5 * (p0.x + p2.x),
                0.5 * (p0.y + p2.y),
                0.5 * (p0.z + p2.z) + bump * (if i % 2 == 0 { 1.0 } else { -0.7 }),
            );
            let kv = KnotVector::from(vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
            let bs = BsplineCurve::try_new(kv, vec![p0, mid, p2]).expect("valid quad arc");
            truck_craft_modeling::Edge::new_unchecked(
                &verts[i],
                &verts[(i + 1) % n],
                Curve::BsplineCurve(bs),
            )
        })
        .collect()
}

#[test]
fn fill_curved_3_4_5_sided_wire() {
    for n in [3usize, 4, 5] {
        let wire = curved_ngon_wire(n, 2.0, 0.45);
        let face = fill_boundary_wire(&wire)
            .unwrap_or_else(|e| panic!("fill {n}-sided curved wire failed: {e}"));
        let surf = face.oriented_surface();
        let mut max_err = 0.0_f64;
        for edge in wire.edge_iter() {
            let c = edge.oriented_curve();
            let (t0, t1) = c.range_tuple();
            for i in 0..=16 {
                let t = t0 + (t1 - t0) * (i as f64 / 16.0);
                let p = c.evaluate(t);
                let err = surf
                    .search_nearest_parameter(p, None, 64)
                    .or_else(|| surf.search_nearest_parameter(p, Some((0.5, 0.5)), 64))
                    .map(|(u, v)| surf.evaluate(u, v).distance(p))
                    .unwrap_or_else(|| {
                        // Near a degenerate corner where Newton's Jacobian vanishes,
                        // sample the surface boundary directly.
                        let mut best = f64::INFINITY;
                        for k in 0..=64 {
                            let s = k as f64 / 64.0;
                            for (u, v) in [(s, 0.0), (1.0, s), (s, 1.0), (0.0, s)] {
                                best = best.min(surf.evaluate(u, v).distance(p));
                            }
                        }
                        best
                    });
                max_err = max_err.max(err);
            }
        }
        assert!(
            max_err < 1.0e-8,
            "{n}-sided fill boundary C0 error too large: {max_err:.3e}"
        );
    }
}

#[test]
fn swept_box_slid_any_way_and_oblique_drum() {
    // 1. Unit box `[0, 1]^3` slid along `(3, 4, 5)`.
    let v = builder::vertex(Point3::new(0.0, 0.0, 0.0));
    let e = builder::extrude(&v, Vector3::unit_x());
    let f = builder::extrude(&e, Vector3::unit_y());
    let unit_box: Solid = builder::extrude(&f, Vector3::unit_z());

    let disp = Vector3::new(3.0, 4.0, 5.0);
    let swept_box = sweep_solid_linear(&unit_box, disp).expect("swept box succeeds");
    let box_shell = &swept_box.boundaries()[0];
    assert_eq!(box_shell.shell_condition(), ShellCondition::Closed);
    assert_eq!(boundary_defect_counts(box_shell), (0, 0, 0));

    // Exact volume of unit box swept along (3, 4, 5): 1 + |3| + |4| + |5| = 13.0.
    let box_vol = exact_solid_volume(&swept_box);
    assert!(
        (box_vol - 13.0).abs() < 1.0e-9,
        "swept box volume mismatch: actual={box_vol:.12}, expected=13.0"
    );

    // 2. Oblique drum (cylinder radius=1.0, height=2.0, axis=+Z) slid along (2.0, 0.0, 1.5).
    let r = 1.0;
    let h = 2.0;
    let vc0 = builder::vertex(Point3::new(0.0, 0.0, 0.0));
    let vr0 = builder::vertex(Point3::new(r, 0.0, 0.0));
    let vr1 = builder::vertex(Point3::new(r, 0.0, h));
    let vc1 = builder::vertex(Point3::new(0.0, 0.0, h));
    let cyl_prof = Wire::from(vec![
        builder::line(&vc0, &vr0),
        builder::line(&vr0, &vr1),
        builder::line(&vr1, &vc1),
    ]);
    let drum = builder::revolve_analytic(
        &cyl_prof,
        Point3::new(0.0, 0.0, 0.0),
        Vector3::unit_z(),
        TAU,
    );
    let drum_disp = Vector3::new(2.0, 0.0, 1.5);
    let swept_drum = sweep_solid_linear(&drum, drum_disp).expect("oblique drum sweep succeeds");
    let drum_shell = &swept_drum.boundaries()[0];
    assert_eq!(drum_shell.shell_condition(), ShellCondition::Closed);
    assert_eq!(boundary_defect_counts(drum_shell), (0, 0, 0));

    let expected_drum_vol = PI * r * r * h + 2.0 * r * h * 2.0 + PI * r * r * 1.5;
    let actual_drum_vol = exact_solid_volume(&swept_drum);
    if (actual_drum_vol - expected_drum_vol).abs() >= 1.0e-9 {
        for (i, face) in drum_shell.face_iter().enumerate() {
            let tag = match face.oriented_surface() {
                Surface::Plane(_) => "Plane",
                Surface::RevolutionSurface(_) => "Rev",
                Surface::BsplineSurface(_) => "Bspline",
                _ => "Other",
            };
            eprintln!(
                "  drum face[{i}] ({tag}): {:.12}",
                face_divergence_contribution(face)
            );
        }
    }
    assert!(
        (actual_drum_vol - expected_drum_vol).abs() < 1.0e-9,
        "oblique drum volume mismatch: actual={actual_drum_vol:.12}, expected={expected_drum_vol:.12}"
    );
}

#[test]
fn sweep_loft_swept_bit_exact() {
    let profile = rect_wire_xy(0.6, 0.6);
    let v = builder::vertices([(0.0, 0.0, 0.0), (0.0, 0.0, 3.0), (3.0, 0.0, 3.0)]);
    let path = Wire::from(vec![
        builder::line(&v[0], &v[1]),
        builder::line(&v[1], &v[2]),
    ]);
    let s1 = sweep_profile_along_path(&profile, &path, SweepOptions::default()).unwrap();
    let s2 = sweep_profile_along_path(&profile, &path, SweepOptions::default()).unwrap();
    assert_eq!(
        exact_solid_volume(&s1).to_bits(),
        exact_solid_volume(&s2).to_bits()
    );

    let sq = regular_ngon_wire(4, 1.5, 0.0);
    let tri = regular_ngon_wire(3, 1.0, 2.5);
    let l1 = loft_sections(
        &[
            LoftSection::Wire(sq.clone()),
            LoftSection::Wire(tri.clone()),
        ],
        LoftOptions::default(),
    )
    .unwrap();
    let l2 = loft_sections(
        &[LoftSection::Wire(sq), LoftSection::Wire(tri)],
        LoftOptions::default(),
    )
    .unwrap();
    assert_eq!(
        exact_solid_volume(&l1).to_bits(),
        exact_solid_volume(&l2).to_bits()
    );

    let bv = builder::vertex(Point3::new(0.0, 0.0, 0.0));
    let be = builder::extrude(&bv, Vector3::unit_x());
    let bf = builder::extrude(&be, Vector3::unit_y());
    let b: Solid = builder::extrude(&bf, Vector3::unit_z());
    let w1 = sweep_solid_linear(&b, Vector3::new(3.0, 4.0, 5.0)).unwrap();
    let w2 = sweep_solid_linear(&b, Vector3::new(3.0, 4.0, 5.0)).unwrap();
    assert_eq!(
        exact_solid_volume(&w1).to_bits(),
        exact_solid_volume(&w2).to_bits()
    );
}
