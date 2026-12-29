//! Diagnostic harness for Stage 3A Boolean deep cuts.

use std::f64::consts::PI;

use truck_craft_geometry::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{and, difference, or};

type TSolid = truck_craft_modeling::Solid;

const DEG: f64 = PI / 180.0;

fn perpendicular(axis: Vector3) -> Vector3 {
    let candidate = if axis.z.abs() < 0.9 {
        Vector3::unit_z()
    } else {
        Vector3::unit_x()
    };
    axis.cross(candidate).normalize()
}

fn block(min: [f64; 3], size: [f64; 3]) -> TSolid {
    let bbox = BoundingBox::from_iter([
        Point3::new(min[0], min[1], min[2]),
        Point3::new(min[0] + size[0], min[1] + size[1], min[2] + size[2]),
    ]);
    primitive::cuboid(bbox)
}

fn cylinder(base: [f64; 3], dir: [f64; 3], r: f64, h: f64) -> TSolid {
    let axis = Vector3::new(dir[0], dir[1], dir[2]).normalize();
    primitive::cone(Point3::new(base[0], base[1], base[2]), axis, r, r, h)
}

fn cut_cylinder(base: [f64; 3], dir: [f64; 3], r: f64, h: f64) -> TSolid {
    let axis = Vector3::new(dir[0], dir[1], dir[2]).normalize();
    let o = Point3::new(base[0], base[1], base[2]);
    let start = o + perpendicular(axis) * r;
    let wire: Wire = primitive::circle(start, o, axis, 2);
    let face: Face = builder::try_attach_plane(&[wire]).expect("cylinder base");
    builder::extrude(&face, axis * h)
}

fn tol_for(a: &TSolid, b: &TSolid) -> f64 {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for p in a.vertex_iter().chain(b.vertex_iter()).map(|v| v.point()) {
        min[0] = min[0].min(p.x);
        min[1] = min[1].min(p.y);
        min[2] = min[2].min(p.z);
        max[0] = max[0].max(p.x);
        max[1] = max[1].max(p.y);
        max[2] = max[2].max(p.z);
    }
    let diag =
        ((max[0] - min[0]).powi(2) + (max[1] - min[1]).powi(2) + (max[2] - min[2]).powi(2)).sqrt();
    (diag * 1.0e-5).clamp(1.0e-6, 0.05)
}

#[test]
fn diag_acid4_st3() {
    let mut part = block([-20.0; 3], [40.0; 3]);
    for (idx, (base, dir)) in [
        ([-21.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
        ([0.0, -21.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 0.0, -21.0], [0.0, 0.0, 1.0]),
    ]
    .into_iter()
    .enumerate()
    {
        let tool = cut_cylinder(base, dir, 9.0, 42.0);
        let tol = tol_for(&part, &tool);
        part = difference(&part, &tool, tol)
            .unwrap_or_else(|e| panic!("acid4 st2 cut {idx} (tol={tol:.3e}) failed: {e}"));
    }
    eprintln!("acid4 st2 succeeded: {} faces", part.face_iter().count());
    let st3_cuts = [
        ("x_y-10", [-21.0, -10.0, 0.0], [1.0, 0.0, 0.0]),
        ("x_y+10", [-21.0, 10.0, 0.0], [1.0, 0.0, 0.0]),
        ("y_x-10", [-10.0, -21.0, 1.0e-5], [0.0, 1.0, 0.0]),
        ("y_x+10", [10.0, -21.0, 1.0e-5], [0.0, 1.0, 0.0]),
    ];
    for (label, base, dir) in st3_cuts {
        let tool = cut_cylinder(base, dir, 4.0, 42.0);
        let tol = tol_for(&part, &tool);
        match difference(&part, &tool, tol) {
            Ok(next) => {
                eprintln!(
                    "acid4 st3 {label} OK (tol={tol:.3e}, faces={})",
                    next.face_iter().count()
                );
                part = next;
            }
            Err(e) => {
                panic!("acid4 st3 {label} (tol={tol:.3e}) FAILED: {e}");
            }
        }
    }
}

#[test]
fn diag_acid8_st3() {
    let mut part = cylinder([0.0; 3], [0.0, 0.0, 1.0], 50.0, 120.0);
    for ring_idx in 0..5 {
        let z = 20.0 + 20.0 * ring_idx as f64;
        for k in 0..24 {
            let a = 15.0 * k as f64 * DEG;
            let tool = cut_cylinder(
                [51.0 * a.cos(), 51.0 * a.sin(), z],
                [-a.cos(), -a.sin(), 0.0],
                3.0,
                21.0,
            );
            let tol = tol_for(&part, &tool);
            match difference(&part, &tool, tol) {
                Ok(next) => {
                    part = next;
                }
                Err(e) => {
                    panic!(
                        "acid8 ring={ring_idx} (z={z}) hole={k} (angle={}deg, tol={tol:.3e}) FAILED: {e}",
                        15 * k
                    );
                }
            }
        }
        eprintln!(
            "acid8 ring={ring_idx} (z={z}) OK (faces={})",
            part.face_iter().count()
        );
    }
}

#[test]
fn diag_acid10_st2_st3_st4() {
    let mut part = block([0.0; 3], [50.0; 3]);
    let tool2 = cylinder([0.0, 25.0, 59.99998], [1.0, 0.0, 0.0], 10.0, 50.0);
    let tol2 = tol_for(&part, &tool2);
    match or(&part, &tool2, tol2) {
        Ok(next) => {
            eprintln!("acid10 st2 OK (tol={tol2:.3e})");
            part = next;
        }
        Err(e) => panic!("acid10 st2 (tol={tol2:.3e}) FAILED: {e}"),
    }
    let tool3 = primitive::sphere(Point3::new(64.99998, 25.0, 25.0), 15.0);
    let tol3 = tol_for(&part, &tool3);
    match or(&part, &tool3, tol3) {
        Ok(next) => {
            eprintln!("acid10 st3 OK (tol={tol3:.3e})");
            part = next;
        }
        Err(e) => panic!("acid10 st3 (tol={tol3:.3e}) FAILED: {e}"),
    }
    let tool4 = block([20.0, -1.0, -1.0], [10.0, 1.00002, 52.0]);
    let tol4 = tol_for(&part, &tool4);
    match difference(&part, &tool4, tol4) {
        Ok(_) => eprintln!("acid10 st4 OK (tol={tol4:.3e})"),
        Err(e) => panic!("acid10 st4 (tol={tol4:.3e}) FAILED: {e}"),
    }
}

#[test]
fn diag_multi_component_sphere_cut() {
    let sphere = primitive::sphere(Point3::origin(), 50.0);
    let slab = block([-60.0, -60.0, -10.0], [120.0, 120.0, 20.0]);
    let tol = 1.0e-3;
    let res = difference(&sphere, &slab, tol).expect("sphere minus slab");
    eprintln!(
        "sphere minus slab: {} boundaries",
        res.boundaries().len()
    );
    let res2 = and(&sphere, &slab, tol).expect("sphere and slab");
    eprintln!("sphere and slab: {} boundaries", res2.boundaries().len());
}

#[test]
fn diag_isolate_minimal() {
    // 1. Isolate acid-4: does a block minus x_y-10 minus y_x-10 (1e-5 offset) fail alone?
    {
        let b = block([-20.0; 3], [40.0; 3]);
        let h1 = cut_cylinder([-21.0, -10.0, 0.0], [1.0, 0.0, 0.0], 4.0, 42.0);
        let h2 = cut_cylinder([-10.0, -21.0, 1.0e-5], [0.0, 1.0, 0.0], 4.0, 42.0);
        let d1 = difference(&b, &h1, 7.0e-4).expect("h1 alone");
        let r_exact = difference(&d1, &h2, 7.0e-4);
        eprintln!("acid4_min (block - h1 - h2[1e-5]): {:?}", r_exact.as_ref().err());
        let h2_zero = cut_cylinder([-10.0, -21.0, 0.0], [0.0, 1.0, 0.0], 4.0, 42.0);
        let r_zero = difference(&d1, &h2_zero, 7.0e-4);
        eprintln!("acid4_min (block - h1 - h2[0.0]): {:?}", r_zero.as_ref().err());
        let h2_big = cut_cylinder([-10.0, -21.0, 0.1], [0.0, 1.0, 0.0], 4.0, 42.0);
        let r_big = difference(&d1, &h2_big, 7.0e-4);
        eprintln!("acid4_min (block - h1 - h2[0.1]): {:?}", r_big.as_ref().err());

        // Test subsets of acid-4 cuts before y_x-10:
        let x0 = cut_cylinder([-21.0, 0.0, 0.0], [1.0, 0.0, 0.0], 9.0, 42.0);
        let y0 = cut_cylinder([0.0, -21.0, 0.0], [0.0, 1.0, 0.0], 9.0, 42.0);
        let z0 = cut_cylinder([0.0, 0.0, -21.0], [0.0, 0.0, 1.0], 9.0, 42.0);
        let xm10 = cut_cylinder([-21.0, -10.0, 0.0], [1.0, 0.0, 0.0], 4.0, 42.0);
        let xp10 = cut_cylinder([-21.0, 10.0, 0.0], [1.0, 0.0, 0.0], 4.0, 42.0);
        let ym10 = cut_cylinder([-10.0, -21.0, 1.0e-5], [0.0, 1.0, 0.0], 4.0, 42.0);
        for (name, seq) in [
            ("x0+ym10", vec![&x0, &ym10]),
            ("y0+ym10", vec![&y0, &ym10]),
            ("z0+ym10", vec![&z0, &ym10]),
            ("x0+y0+ym10", vec![&x0, &y0, &ym10]),
            ("x0+z0+ym10", vec![&x0, &z0, &ym10]),
            ("y0+z0+ym10", vec![&y0, &z0, &ym10]),
            ("x0+y0+z0+ym10", vec![&x0, &y0, &z0, &ym10]),
            ("x0+xm10+ym10", vec![&x0, &xm10, &ym10]),
            ("z0+xm10+ym10", vec![&z0, &xm10, &ym10]),
            ("x0+y0+z0+xm10+ym10", vec![&x0, &y0, &z0, &xm10, &ym10]),
            ("x0+y0+z0+xp10+ym10", vec![&x0, &y0, &z0, &xp10, &ym10]),
        ] {
            let mut acc = b.clone();
            let mut failed = None;
            for (step, tool) in seq.into_iter().enumerate() {
                match difference(&acc, tool, 7.046e-4) {
                    Ok(next) => acc = next,
                    Err(e) => {
                        failed = Some((step, format!("{e}")));
                        break;
                    }
                }
            }
            eprintln!("acid4_sub {name}: {failed:?}");
        }
    }
    // 2. Isolate acid-8: 2 holes at angle=0deg (z=20 and z=40) on drum R=50, H=120!
    {
        let drum = cylinder([0.0; 3], [0.0, 0.0, 1.0], 50.0, 120.0);
        let h_z20 = cut_cylinder([51.0, 0.0, 20.0], [-1.0, 0.0, 0.0], 3.0, 21.0);
        let h_z40 = cut_cylinder([51.0, 0.0, 40.0], [-1.0, 0.0, 0.0], 3.0, 21.0);
        let d1 = difference(&drum, &h_z20, 1.86e-3).expect("drum - h_z20");
        eprintln!("acid8_min after h_z20: faces={}", d1.face_iter().count());
        for (i, f) in d1.face_iter().enumerate() {
            let wires: Vec<usize> = f.boundaries().iter().map(|w| w.len()).collect();
            eprintln!("  face {i}: ori={} surf={:?} wires={:?}", f.orientation(), std::mem::discriminant(&f.surface()), wires);
        }
        let d2 = difference(&d1, &h_z40, 1.86e-3);
        eprintln!("acid8_min (drum - h_z20 - h_z40 at 0deg): {:?}", d2.as_ref().err());
        let a = 15.0 * DEG;
        let h_z40_15 = cut_cylinder([51.0 * a.cos(), 51.0 * a.sin(), 40.0], [-a.cos(), -a.sin(), 0.0], 3.0, 21.0);
        let d2_15 = difference(&d1, &h_z40_15, 1.86e-3);
        eprintln!("acid8_min (drum - h_z20 - h_z40 at 15deg): {:?}", d2_15.as_ref().err());
    }
    // 3. Isolate acid-10: coplanar caps vs non-coplanar caps (e.g. cylinder x in [5, 45] vs [0, 50])
    {
        let b = block([0.0; 3], [50.0; 3]);
        let cyl_coplanar = cylinder([0.0, 25.0, 59.99998], [1.0, 0.0, 0.0], 10.0, 50.0);
        let cyl_inset = cylinder([5.0, 25.0, 59.99998], [1.0, 0.0, 0.0], 10.0, 40.0);
        let cyl_overhang = cylinder([-5.0, 25.0, 59.99998], [1.0, 0.0, 0.0], 10.0, 60.0);
        eprintln!("acid10 coplanar (x=0..50, d=2e-5): {:?}", or(&b, &cyl_coplanar, 9.95e-4).as_ref().err());
        eprintln!("acid10 inset (x=5..45, d=2e-5): {:?}", or(&b, &cyl_inset, 9.95e-4).as_ref().err());
        eprintln!("acid10 overhang (x=-5..55, d=2e-5): {:?}", or(&b, &cyl_overhang, 9.95e-4).as_ref().err());
        let cyl_deep = cylinder([0.0, 25.0, 59.9], [1.0, 0.0, 0.0], 10.0, 50.0);
        eprintln!("acid10 coplanar deep (x=0..50, d=0.1): {:?}", or(&b, &cyl_deep, 9.95e-4).as_ref().err());
        // Also check acid-10 st.3 (sphere) and st.4 (block) on base block alone!
        let sph = primitive::sphere(Point3::new(64.99998, 25.0, 25.0), 15.0);
        eprintln!("acid10 st3 sphere alone (d=2e-5): {:?}", or(&b, &sph, 1.0e-3).as_ref().err());
        let blk4 = block([20.0, -1.0, -1.0], [10.0, 1.00002, 52.0]);
        eprintln!("acid10 st4 block cut alone (d=2e-5): {:?}", difference(&b, &blk4, 1.0e-3).as_ref().err());
    }
}
