//! Integration tests for Stage 2F-3: Twisted loft sections (`acid-9` Stage 1 Twisted Tower),
//! minimum-twist cyclic vertex correspondence, exact bilinear ruled hyperbolic paraboloid faces,
//! and multi-section continuous twist.

use rustc_hash::FxHashMap;
use std::f64::consts::TAU;
use truck_craft_modeling::{
    BoundedCurve, BoundedSurface, Curve, EuclideanSpace, Face, InnerSpace, LoftOptions,
    LoftSeamAlignment, LoftSection, ParametricCurve, ParametricSurface, Point3, Shell, Solid,
    Surface, Wire, builder, loft_sections,
};
use truck_craft_topology::shell::ShellCondition;

/// 4-point Gauss-Legendre nodes on `[-1, 1]`.
const GP: [f64; 4] = [
    -0.861_136_311_594_052_6,
    -0.339_981_043_584_856_3,
    0.339_981_043_584_856_3,
    0.861_136_311_594_052_6,
];

/// 4-point Gauss-Legendre weights on `[-1, 1]`.
const GW: [f64; 4] = [
    0.347_854_845_137_453_8,
    0.652_145_154_862_546_1,
    0.652_145_154_862_546_1,
    0.347_854_845_137_453_8,
];

/// Computes exact B-Rep solid volume via the divergence theorem on each face surface.
fn exact_solid_volume(solid: &Solid) -> f64 {
    solid.boundaries()[0]
        .face_iter()
        .map(face_divergence_contribution)
        .sum()
}

/// Computes `(1/3) * \iint_F (p . n) dA` for a single face using exact quadrature.
fn face_divergence_contribution(face: &Face) -> f64 {
    let surf = face.oriented_surface();
    match surf {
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
            let nv = (bs.control_points()[0].len() * 2).clamp(16, 48);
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
                            let n_area = bs.uder(u, v).cross(bs.vder(u, v));
                            cell += wu * wv * p.to_vec().dot(n_area);
                        }
                    }
                    acc += cell * 0.25 * du * dv;
                }
            }
            acc / 3.0
        }
        _ => 0.0,
    }
}

/// Counts `(open_edges, non_manifold_edges, inconsistent_edges)` on a shell.
fn boundary_defect_counts(shell: &Shell) -> (usize, usize, usize) {
    let mut map: FxHashMap<_, (usize, usize)> = FxHashMap::default();
    for face in shell.face_iter() {
        for wire in face.boundaries() {
            for edge in wire.edge_iter() {
                let entry = map.entry(edge.id()).or_insert((0, 0));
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

/// Returns `true` if `probe` lies strictly inside the triangulated B-Rep shell
/// via signed solid angle (generalized winding number).
fn point_inside_shell(shell: &Shell, probe: Point3) -> bool {
    let mut total_omega = 0.0_f64;
    let sub = 12usize;
    for face in shell.face_iter() {
        let surf = face.oriented_surface();
        match surf {
            Surface::Plane(_) => {
                for wire in face.boundaries() {
                    let pts: Vec<Point3> = wire
                        .edge_iter()
                        .map(|e| {
                            let c = e.oriented_curve();
                            c.evaluate(c.range_tuple().0)
                        })
                        .collect();
                    for i in 1..(pts.len().saturating_sub(1)) {
                        total_omega += tri_solid_angle(probe, pts[0], pts[i], pts[i + 1]);
                    }
                }
            }
            Surface::BsplineSurface(bs) => {
                let ((u0, u1), (v0, v1)) = bs.range_tuple();
                for iu in 0..sub {
                    let ua = u0 + (u1 - u0) * (iu as f64 / sub as f64);
                    let ub = u0 + (u1 - u0) * ((iu + 1) as f64 / sub as f64);
                    for iv in 0..sub {
                        let va = v0 + (v1 - v0) * (iv as f64 / sub as f64);
                        let vb = v0 + (v1 - v0) * ((iv + 1) as f64 / sub as f64);
                        let p00 = bs.evaluate(ua, va);
                        let p10 = bs.evaluate(ub, va);
                        let p11 = bs.evaluate(ub, vb);
                        let p01 = bs.evaluate(ua, vb);
                        total_omega += tri_solid_angle(probe, p00, p10, p11);
                        total_omega += tri_solid_angle(probe, p00, p11, p01);
                    }
                }
            }
            _ => {}
        }
    }
    (total_omega / (2.0 * TAU)).abs() > 0.5
}

/// Van Oosterom-Strackee signed solid angle of triangle `(p0, p1, p2)` viewed from `origin`.
fn tri_solid_angle(origin: Point3, p0: Point3, p1: Point3, p2: Point3) -> f64 {
    let a = p0 - origin;
    let b = p1 - origin;
    let c = p2 - origin;
    let la = a.magnitude();
    let lb = b.magnitude();
    let lc = c.magnitude();
    let num = a.dot(b.cross(c));
    let den = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
    2.0 * num.atan2(den)
}

/// Builds a closed square wire of side `side` centered at `(0, 0, z)`, rotated by `angle_rad`.
fn rotated_square_wire(side: f64, z: f64, angle_rad: f64, clockwise: bool) -> Wire {
    let h = side * 0.5;
    let (s, c) = angle_rad.sin_cos();
    let base = [(-h, -h), (h, -h), (h, h), (-h, h)];
    let mut pts: Vec<(f64, f64, f64)> = base
        .iter()
        .map(|&(x, y)| (x * c - y * s, x * s + y * c, z))
        .collect();
    if clockwise {
        pts.reverse();
    }
    let verts: Vec<_> = pts.into_iter().map(builder::vertex).collect();
    (0..4)
        .map(|i| builder::line(&verts[i], &verts[(i + 1) % 4]))
        .collect()
}

/// Builds a closed regular `n`-gon wire at height `z`, rotated by `angle_rad`.
fn rotated_ngon_wire(n: usize, radius: f64, z: f64, angle_rad: f64) -> Wire {
    let verts: Vec<_> = (0..n)
        .map(|i| {
            let a = TAU * (i as f64 / n as f64) + angle_rad;
            builder::vertex((radius * a.cos(), radius * a.sin(), z))
        })
        .collect();
    (0..n)
        .map(|i| builder::line(&verts[i], &verts[(i + 1) % n]))
        .collect()
}

#[test]
fn acid9_stage1_twisted_square_tower_exact() {
    let side = 40.0;
    let height = 100.0;
    let twist = 45.0_f64.to_radians();

    let bottom = rotated_square_wire(side, 0.0, 0.0, false);
    let top = rotated_square_wire(side, height, twist, false);

    let solid = loft_sections(
        &[LoftSection::Wire(bottom), LoftSection::Wire(top)],
        LoftOptions::default(),
    )
    .expect("acid-9 stage 1 twisted square tower loft succeeds");

    let shell = &solid.boundaries()[0];
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    assert_eq!(boundary_defect_counts(shell), (0, 0, 0));
    assert_eq!(shell.face_iter().count(), 6);

    let bspline_faces = shell
        .face_iter()
        .filter(|f| matches!(f.oriented_surface(), Surface::BsplineSurface(_)))
        .count();
    assert_eq!(bspline_faces, 4, "expected 4 bilinear ruled side faces");

    let expected = 144_379.028_330;
    let actual = exact_solid_volume(&solid);
    assert!(
        (actual - expected).abs() < 1.0e-5,
        "acid-9 volume mismatch: actual={actual:.6}, expected={expected:.6}"
    );

    let probe = Point3::new(9.949_769, 24.020_868, 50.0);
    assert!(
        point_inside_shell(shell, probe),
        "expected probe {probe:?} to be inside twisted tower"
    );

    // Multi-section continuous twist: 0 -> 22.5 -> 45 -> 90 deg.
    let angles = [0.0_f64, 22.5, 45.0, 90.0];
    let zs = [0.0, 30.0, 60.0, 100.0];
    let sections: Vec<LoftSection> = angles
        .iter()
        .zip(zs.iter())
        .map(|(&deg, &z)| LoftSection::Wire(rotated_square_wire(side, z, deg.to_radians(), false)))
        .collect();
    let multi = loft_sections(&sections, LoftOptions::default())
        .expect("multi-section continuous twist loft succeeds");
    let multi_shell = &multi.boundaries()[0];
    assert_eq!(multi_shell.shell_condition(), ShellCondition::Closed);
    assert_eq!(boundary_defect_counts(multi_shell), (0, 0, 0));
    let expected_multi: f64 = angles
        .windows(2)
        .zip(zs.windows(2))
        .map(|(a, z)| {
            let dtheta = (a[1] - a[0]).to_radians();
            let dz = z[1] - z[0];
            dz * side * side * (2.0 + dtheta.cos()) / 3.0
        })
        .sum();
    let actual_multi = exact_solid_volume(&multi);
    assert!(
        (actual_multi - expected_multi).abs() < 1.0e-4,
        "multi-section twist volume mismatch: actual={actual_multi:.6}, expected={expected_multi:.6}"
    );
}

#[test]
fn twisted_loft_general_angles_and_polygons() {
    let radius = 10.0;
    let height = 25.0;
    for n in [3usize, 5, 6] {
        let base_area = 0.5 * (n as f64) * radius * radius * (TAU / n as f64).sin();
        for deg in [15.0_f64, 30.0, 60.0] {
            let theta = deg.to_radians();
            let bottom = rotated_ngon_wire(n, radius, 0.0, 0.0);
            let top = rotated_ngon_wire(n, radius, height, theta);
            // INVARIANT (WHY): This test specifically validates minimum-twist cyclic
            // correspondence wrapping `theta` into `[-step/2, step/2]`.
            let opts = LoftOptions {
                seam_alignment: LoftSeamAlignment::MinTwist,
                ..LoftOptions::default()
            };
            let solid = loft_sections(&[LoftSection::Wire(bottom), LoftSection::Wire(top)], opts)
                .unwrap_or_else(|e| panic!("twisted {n}-gon at {deg} deg failed: {e}"));
            let shell = &solid.boundaries()[0];
            assert_eq!(shell.shell_condition(), ShellCondition::Closed);
            assert_eq!(boundary_defect_counts(shell), (0, 0, 0));
            assert_eq!(shell.face_iter().count(), n + 2);

            // Minimum-twist cyclic correspondence wraps `theta` into `[-step/2, step/2]`.
            let step = TAU / n as f64;
            let eff_theta = (theta + 0.5 * step).rem_euclid(step) - 0.5 * step;
            let expected = height * base_area * (2.0 + eff_theta.cos()) / 3.0;
            let actual = exact_solid_volume(&solid);
            let rel_err = (actual - expected).abs() / expected;
            assert!(
                rel_err < 1.0e-6,
                "{n}-gon {deg} deg mismatch: actual={actual:.6}, expected={expected:.6}, rel_err={rel_err:.3e}"
            );
        }
    }
}

#[test]
fn twisted_loft_clockwise_input_reorients_outward() {
    let side = 40.0;
    let height = 100.0;
    let twist = 45.0_f64.to_radians();
    let bottom = rotated_square_wire(side, 0.0, 0.0, true);
    let top = rotated_square_wire(side, height, twist, true);
    let solid = loft_sections(
        &[LoftSection::Wire(bottom), LoftSection::Wire(top)],
        LoftOptions::default(),
    )
    .expect("clockwise twisted tower succeeds");
    let shell = &solid.boundaries()[0];
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    assert_eq!(boundary_defect_counts(shell), (0, 0, 0));
    let actual = exact_solid_volume(&solid);
    let expected = 144_379.028_330;
    assert!(
        (actual - expected).abs() < 1.0e-5,
        "clockwise tower volume mismatch: actual={actual:.6}, expected={expected:.6}"
    );
}

#[test]
fn loft_existing_corner_to_side_no_regression() {
    let square = rotated_ngon_wire(4, 2.0, 0.0, 0.0);
    let triangle = rotated_ngon_wire(3, 1.5, 3.0, 0.0);
    let apex = Point3::new(0.0, 0.0, 5.5);
    let solid = loft_sections(
        &[
            LoftSection::Wire(square),
            LoftSection::Wire(triangle),
            LoftSection::Point(apex),
        ],
        LoftOptions::default(),
    )
    .expect("square-triangle-apex loft succeeds");
    let shell = &solid.boundaries()[0];
    assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    assert_eq!(boundary_defect_counts(shell), (0, 0, 0));
    assert!(exact_solid_volume(&solid) > 0.0);
}
