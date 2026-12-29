//! Integration tests for DS-L1: preserving vertex order in `loft_sections`
//! when twist angles exceed the half-symmetry angle `pi / N`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};
use truck_craft_modeling::{
    BoundedCurve, BoundedSurface, Curve, EuclideanSpace, Face, InnerSpace, LoftOptions,
    LoftSeamAlignment, LoftSection, Matrix4, ParametricCurve, ParametricSurface, Point3, Rad,
    Shell, Solid, Surface, Transform, Vector3, Wire, builder, loft_sections,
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
    let mut map: BTreeMap<[i64; 6], (usize, usize)> = BTreeMap::new();
    let quantize = |p: Point3| -> [i64; 3] {
        [
            (p.x * 1.0e6).round() as i64,
            (p.y * 1.0e6).round() as i64,
            (p.z * 1.0e6).round() as i64,
        ]
    };
    for face in shell.face_iter() {
        for wire in face.boundaries() {
            for edge in wire.edge_iter() {
                let a = quantize(edge.front().point());
                let b = quantize(edge.back().point());
                let key = if a <= b {
                    [a[0], a[1], a[2], b[0], b[1], b[2]]
                } else {
                    [b[0], b[1], b[2], a[0], a[1], a[2]]
                };
                let entry = map.entry(key).or_insert((0, 0));
                if a <= b {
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

/// Builds a closed regular `n`-gon wire at `z`, rotated by `angle_rad`, optionally transformed by `se3`.
fn transformed_ngon_wire(
    n: usize,
    radius: f64,
    z: f64,
    angle_rad: f64,
    reverse: bool,
    se3: Option<&Matrix4>,
) -> Wire {
    let verts: Vec<_> = (0..n)
        .map(|i| {
            let idx = if reverse { (n - i) % n } else { i };
            let a = angle_rad + TAU * (idx as f64 / n as f64);
            let p = Point3::new(radius * a.cos(), radius * a.sin(), z);
            let tp = se3.map_or(p, |m| m.transform_point(p));
            builder::vertex(tp)
        })
        .collect();
    (0..n)
        .map(|i| builder::line(&verts[i], &verts[(i + 1) % n]))
        .collect()
}

/// Builds a closed square wire of side `side` at `z`, rotated by `angle_rad`, optionally transformed by `se3`.
fn transformed_square_wire(
    side: f64,
    z: f64,
    angle_rad: f64,
    reverse: bool,
    se3: Option<&Matrix4>,
) -> Wire {
    let half = 0.5 * side;
    let corners = [
        Point3::new(-half, -half, z),
        Point3::new(half, -half, z),
        Point3::new(half, half, z),
        Point3::new(-half, half, z),
    ];
    let (c, s) = (angle_rad.cos(), angle_rad.sin());
    let ordered: Vec<_> = if reverse {
        std::iter::once(corners[0])
            .chain(corners[1..].iter().rev().copied())
            .collect()
    } else {
        corners.to_vec()
    };
    let verts: Vec<_> = ordered
        .into_iter()
        .map(|p| {
            let rot = Point3::new(p.x * c - p.y * s, p.x * s + p.y * c, p.z);
            let tp = se3.map_or(rot, |m| m.transform_point(rot));
            builder::vertex(tp)
        })
        .collect();
    (0..4)
        .map(|i| builder::line(&verts[i], &verts[(i + 1) % 4]))
        .collect()
}

/// WHAT: Verifies `loft_sections` preserves vertex index pairing (`i -> i`) by default
/// across twist angles exceeding the half-symmetry threshold `pi / N`.
///
/// WHY: Users supplying correspondingly ordered closed wires (such as CAD sketch profiles
/// rotated past `45 deg` on a square) expect continuous twist interpolation rather than
/// sudden seam jumps (`+60 deg -> -30 deg`).
///
/// ROOT CAUSE: Previously, same-edge-count wire lofting unconditionally ran
/// `best_cyclic_rotation`, which minimized vertex-to-vertex chord distance and jumped to
/// the next cyclic index whenever `|theta| > pi / N`.
///
/// INVARIANT: With `LoftSeamAlignment::PreserveOrder` (the default for `LoftOptions`),
/// same-edge-count wires pair vertex `i -> i` for all `theta in (-pi/2, pi/2)`, matching
/// the exact twisted-prism volume `V(theta) = A * H * (2 + cos(theta)) / 3`, while
/// `LoftSeamAlignment::MinTwist` remains available when cyclic alignment is requested.
///
/// GENERALIZATION: GENERAL -- tested across `N in {3, 4, 5, 6}`, negative/positive angles
/// past `pi / N`, opposite section winding, SE(3) rigid transforms, and `0.01x..100x` scales.
#[test]
fn twisted_loft_large_angles_past_half_symmetry_3axis() {
    let off_axis = Vector3::new(1.0, 2.0, 3.0).normalize();
    let se3_off_axis = Matrix4::from_translation(Vector3::new(17.5, -23.0, 41.25))
        * Matrix4::from_axis_angle(off_axis, Rad(0.73));
    let frames: [Option<&Matrix4>; 2] = [None, Some(&se3_off_axis)];
    let scales = [0.01_f64, 1.0, 100.0];

    // Axis 1 + 2 + 3: Square loft across {-70, -60, 45, 60, 75} deg, SE(3), and multiscale.
    let base_side = 40.0_f64;
    let base_height = 100.0_f64;
    let square_angles = [
        -7.0 * PI / 18.0,
        -PI / 3.0,
        PI / 4.0,
        PI / 3.0,
        5.0 * PI / 12.0,
    ];
    for &scale in &scales {
        let side = base_side * scale;
        let height = base_height * scale;
        let opts = LoftOptions {
            tolerance: 1.0e-6 * scale,
            ..LoftOptions::default()
        };
        for &se3 in &frames {
            for &theta in &square_angles {
                let bottom = transformed_square_wire(side, 0.0, 0.0, false, se3);
                let top = transformed_square_wire(side, height, theta, false, se3);
                let solid =
                    loft_sections(&[LoftSection::Wire(bottom), LoftSection::Wire(top)], opts)
                        .expect("square twisted loft past half-symmetry succeeds");
                let shell = &solid.boundaries()[0];
                assert_eq!(shell.shell_condition(), ShellCondition::Closed);
                assert_eq!(boundary_defect_counts(shell), (0, 0, 0));

                let expected = side * side * height * (2.0 + theta.cos()) / 3.0;
                let actual = exact_solid_volume(&solid);
                let rel_err = (actual - expected).abs() / expected;
                assert!(
                    rel_err < 1.0e-4,
                    "square scale={scale} theta={theta:.4} mismatch: actual={actual:.6}, expected={expected:.6}, rel_err={rel_err:.3e}"
                );
            }
        }
    }

    // Opposite winding on the top section must still reverse consistently and preserve order.
    let opp_theta = PI / 3.0;
    let bottom_ccw = transformed_square_wire(base_side, 0.0, 0.0, false, None);
    let top_cw = transformed_square_wire(base_side, base_height, opp_theta, true, None);
    let opp_solid = loft_sections(
        &[LoftSection::Wire(bottom_ccw), LoftSection::Wire(top_cw)],
        LoftOptions::default(),
    )
    .expect("opposite-winding square loft succeeds");
    assert_eq!(
        opp_solid.boundaries()[0].shell_condition(),
        ShellCondition::Closed
    );
    assert_eq!(
        boundary_defect_counts(&opp_solid.boundaries()[0]),
        (0, 0, 0)
    );
    let opp_expected = base_side * base_side * base_height * (2.0 + opp_theta.cos()) / 3.0;
    let opp_actual = exact_solid_volume(&opp_solid);
    let opp_rel = (opp_actual - opp_expected).abs() / opp_expected;
    assert!(
        opp_rel < 1.0e-4,
        "opposite-winding volume mismatch: actual={opp_actual:.6}, expected={opp_expected:.6}"
    );

    // Multi-param N in {3, 4, 5, 6} at both small (< pi/N) and large (> pi/N) angles.
    let base_radius = 10.0_f64;
    let ngon_height = 25.0_f64;
    for n in [3usize, 4, 5, 6] {
        let step = TAU / n as f64;
        let small_angle = 0.25 * step;
        let large_angle = 0.65 * step;
        for &scale in &scales {
            let radius = base_radius * scale;
            let height = ngon_height * scale;
            let base_area = 0.5 * (n as f64) * radius * radius * step.sin();
            let opts = LoftOptions {
                tolerance: 1.0e-6 * scale,
                ..LoftOptions::default()
            };
            for &theta in &[small_angle, large_angle, -large_angle] {
                let bottom = transformed_ngon_wire(n, radius, 0.0, 0.0, false, Some(&se3_off_axis));
                let top =
                    transformed_ngon_wire(n, radius, height, theta, false, Some(&se3_off_axis));
                let solid =
                    loft_sections(&[LoftSection::Wire(bottom), LoftSection::Wire(top)], opts)
                        .expect("ngon twisted loft succeeds");
                let shell = &solid.boundaries()[0];
                assert_eq!(shell.shell_condition(), ShellCondition::Closed);
                assert_eq!(boundary_defect_counts(shell), (0, 0, 0));

                let expected = height * base_area * (2.0 + theta.cos()) / 3.0;
                let actual = exact_solid_volume(&solid);
                let rel_err = (actual - expected).abs() / expected;
                assert!(
                    rel_err < 1.0e-4,
                    "n={n} scale={scale} theta={theta:.4} mismatch: actual={actual:.6}, expected={expected:.6}, rel_err={rel_err:.3e}"
                );
            }
        }
    }

    // Explicit MinTwist still wraps `theta` past `pi / N`.
    let min_twist_opts = LoftOptions {
        seam_alignment: LoftSeamAlignment::MinTwist,
        ..LoftOptions::default()
    };
    let bottom = transformed_square_wire(base_side, 0.0, 0.0, false, None);
    let top = transformed_square_wire(base_side, base_height, PI / 3.0, false, None);
    let min_twist_solid = loft_sections(
        &[LoftSection::Wire(bottom), LoftSection::Wire(top)],
        min_twist_opts,
    )
    .expect("MinTwist loft succeeds");
    let wrapped_theta = -PI / 6.0;
    let wrapped_expected = base_side * base_side * base_height * (2.0 + wrapped_theta.cos()) / 3.0;
    let min_twist_actual = exact_solid_volume(&min_twist_solid);
    let min_twist_rel = (min_twist_actual - wrapped_expected).abs() / wrapped_expected;
    assert!(
        min_twist_rel < 1.0e-4,
        "MinTwist volume mismatch: actual={min_twist_actual:.6}, expected={wrapped_expected:.6}"
    );
}
