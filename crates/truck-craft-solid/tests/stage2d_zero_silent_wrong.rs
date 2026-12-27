//! Regression tests for Stage 2D zero silent-wrong fixes on shelling boundaries.

use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{ShellError, shell_solid};

#[test]
fn shell_box_open_two_adjacent_overflow_fails_closed() {
    let block: Solid = primitive::cuboid(BoundingBox::from_iter([
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(10.0, 10.0, 10.0),
    ]));
    let top = block
        .face_iter()
        .find(|f| f.vertex_iter().all(|v| v.point().z > 9.0))
        .expect("top face")
        .id();
    let front = block
        .face_iter()
        .find(|f| f.vertex_iter().all(|v| v.point().y < 1.0))
        .expect("front face")
        .id();
    for ratio in [1.0_f64, 1.01] {
        let thickness = 5.0 * ratio;
        let res = shell_solid(&block, &[top, front], thickness);
        assert!(
            matches!(res, Err(ShellError::WallTooThick) | Err(_)),
            "ratio={ratio} (t={thickness}) must fail closed, got Ok"
        );
    }
}

#[test]
fn shell_cone_near_limit_fails_closed_or_is_valid() {
    let cone: Solid = primitive::cone(Point3::origin(), Vector3::unit_z(), 10.0, 0.0, 20.0);
    let bottom = cone
        .face_iter()
        .find(|f| matches!(f.oriented_surface(), Surface::Plane(_)))
        .expect("cone base")
        .id();
    let half_angle = 10.0_f64.atan2(20.0);
    let r_in = 10.0 * half_angle.cos();
    let thickness = 0.99 * r_in;
    let res = shell_solid(&cone, &[bottom], thickness);
    if let Ok(solid) = res {
        let poly = solid.robust_triangulation(0.05).to_polygon();
        let vol = poly.volume();
        assert!(
            vol.is_finite() && vol > 0.0,
            "non-finite/non-positive vol={vol}"
        );
    }
}

#[test]
fn torus_band_cut_edge_face_search_parameter_finite() {
    let torus: Solid = primitive::torus(Point3::origin(), Vector3::unit_z(), 10.0, 2.0);
    let box_top: Solid = primitive::cuboid(BoundingBox::from_iter([
        Point3::new(-20.0, -20.0, 0.0),
        Point3::new(20.0, 20.0, 20.0),
    ]));
    let half = truck_craft_solid::and(&torus, &box_top, 0.05).expect("torus band cut");
    let mut missing = 0usize;
    let mut max_dev = 0.0_f64;
    for (fi, face) in half.face_iter().enumerate() {
        let surf = face.oriented_surface();
        for edge in face.edge_iter() {
            let c = edge.oriented_curve();
            let (t0, t1) = c.range_tuple();
            for k in 0..=16 {
                let t = t0 + (t1 - t0) * (k as f64 / 16.0);
                let p = c.evaluate(t);
                match surf.search_parameter(p, None, 12) {
                    Some((u, v)) => {
                        let d = surf.evaluate(u, v).distance(p);
                        max_dev = max_dev.max(d);
                    }
                    None => {
                        missing += 1;
                        if missing <= 5 {
                            eprintln!(
                                "face {fi} ({:?}) k={k} p={p:?} returned None",
                                matches!(surf, Surface::ToroidalSurface(_))
                            );
                        }
                    }
                }
            }
        }
    }
    assert_eq!(missing, 0, "search_parameter returned None {missing} times");
    assert!(max_dev < 1.0e-5, "max_dev={max_dev}");
}

#[test]
fn sweep_solid_linear_drum_volume_matches_analytic() {
    let r = 1.0_f64;
    let h = 2.0_f64;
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
        std::f64::consts::TAU,
    );
    let disp = Vector3::new(2.0, 0.0, 1.5);
    let swept = sweep_solid_linear(&drum, disp).expect("oblique drum sweep");
    let poly = swept.robust_triangulation(0.01).to_polygon();
    let expected =
        std::f64::consts::PI * r * r * h + 2.0 * r * h * 2.0 + std::f64::consts::PI * r * r * 1.5;
    let vol = poly.volume();
    for (i, face) in swept.face_iter().enumerate() {
        let fpoly = Shell::from(vec![face.clone()])
            .robust_triangulation(0.01)
            .to_polygon();
        let fvol = fpoly.volume();
        let farea: f64 = fpoly
            .faces()
            .triangle_iter()
            .map(|t| {
                let pos = fpoly.positions();
                0.5 * (pos[t[1].pos] - pos[t[0].pos])
                    .cross(pos[t[2].pos] - pos[t[0].pos])
                    .magnitude()
            })
            .sum();
        eprintln!(
            "drum face[{i}] ori={} area={farea:.6} vol={fvol:.6}",
            face.orientation()
        );
    }
    eprintln!("drum total mesh vol={vol:.9} expected={expected:.9}");
    assert!(
        (vol - expected).abs() < 0.05,
        "drum mesh vol {vol:.9} vs expected {expected:.9}"
    );
}
