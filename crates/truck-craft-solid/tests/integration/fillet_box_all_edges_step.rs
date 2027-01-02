//! Strict NURBS-integrated measurement regression for all 12 filleted box edges.

use std::f64::consts::PI;

use truck_craft_io::step::load::{
    Table,
    step_geometry::{Curve3D, Surface as StepSurface},
};
use truck_craft_io::step::save::{CompleteStepDisplay, StepHeaderDescriptor, StepModel};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_topology::Solid as TopologySolid;
use truck_craft_topology::shell::ShellCondition;

fn unique_edges(shell: &Shell) -> Vec<Edge> {
    shell.edge_iter().fold(Vec::new(), |mut edges, edge| {
        if !edges.iter().any(|known: &Edge| known.id() == edge.id()) {
            edges.push(edge.clone());
        }
        edges
    })
}

fn filleted_cube() -> Solid {
    let cube: Solid = primitive::cuboid(BoundingBox::from_iter([
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(10.0, 10.0, 10.0),
    ]));
    let mut shell = cube.boundaries()[0].clone();
    let edges = unique_edges(&shell);
    assert_eq!(edges.len(), 12);
    fillet_edges(&mut shell, &edges, Some(&FilletOptions::constant(1.0)))
        .expect("all-12 box fillet");
    Solid::try_new(vec![shell]).expect("valid filleted cube")
}

fn load_clean_step_text(text: &str) -> Solid {
    let table = Table::from_step(text).expect("parse emitted STEP");
    let holder = table
        .manifold_solid_brep
        .values()
        .next()
        .expect("emitted STEP has one solid");
    let csolid = table
        .to_compressed_solid(holder)
        .expect("compress emitted STEP solid");
    let extracted: TopologySolid<Point3, Curve3D, StepSurface> =
        TopologySolid::extract(csolid).expect("extract emitted STEP solid");
    extracted
        .try_mapped(
            |point| Some(*point),
            |curve: &Curve3D| Curve::try_from(curve).ok(),
            |surface: &StepSurface| Surface::try_from(surface).ok(),
        )
        .expect("map emitted STEP solid")
}

fn step_text(solid: &Solid) -> String {
    let compressed = solid.compress();
    CompleteStepDisplay::new(
        StepModel::from(&compressed),
        StepHeaderDescriptor {
            organization_system: "fillet-box-all-edges-regression".to_owned(),
            ..Default::default()
        },
    )
    .to_string()
}

fn gauss_legendre(order: usize) -> (Vec<f64>, Vec<f64>) {
    let mut nodes = vec![0.0; order];
    let mut weights = vec![0.0; order];
    for (index, (node, weight)) in nodes.iter_mut().zip(weights.iter_mut()).enumerate() {
        let mut x = (PI * (index as f64 + 0.75) / (order as f64 + 0.5)).cos();
        for _ in 0..40 {
            let mut previous = 1.0;
            let mut current = x;
            for degree in 2..=order {
                let next = ((2 * degree - 1) as f64 * x * current - (degree - 1) as f64 * previous)
                    / degree as f64;
                previous = current;
                current = next;
            }
            let derivative = order as f64 * (x * current - previous) / (x * x - 1.0);
            let step = current / derivative;
            x -= step;
            if step.abs() < 1.0e-15 {
                break;
            }
        }
        *node = x;
        let mut previous = 1.0;
        let mut current = x;
        for degree in 2..=order {
            let next = ((2 * degree - 1) as f64 * x * current - (degree - 1) as f64 * previous)
                / degree as f64;
            previous = current;
            current = next;
        }
        let derivative = order as f64 * (x * current - previous) / (x * x - 1.0);
        *weight = 2.0 / ((1.0 - x * x) * derivative * derivative);
    }
    (nodes, weights)
}

fn measure_solid(solid: &Solid, nodes: &[f64], weights: &[f64]) -> (f64, f64) {
    let mut volume = 0.0;
    let mut area = 0.0;
    for face in solid.face_iter() {
        match face.surface() {
            Surface::NurbsSurface(nurbs) => {
                let ((u0, u1), (v0, v1)) = nurbs.range_tuple();
                let sign = if face.orientation() { 1.0 } else { -1.0 };
                let scale_u = 0.5 * (u1 - u0);
                let scale_v = 0.5 * (v1 - v0);
                let mid_u = 0.5 * (u1 + u0);
                let mid_v = 0.5 * (v1 + v0);
                for (i, &xi) in nodes.iter().enumerate() {
                    let u = mid_u + scale_u * xi;
                    for (j, &eta) in nodes.iter().enumerate() {
                        let v = mid_v + scale_v * eta;
                        let point = nurbs.subs(u, v);
                        let derivative_u = nurbs.uder(u, v);
                        let derivative_v = nurbs.vder(u, v);
                        let normal = derivative_u.cross(derivative_v);
                        let weight = weights[i] * weights[j] * scale_u * scale_v;
                        area += normal.magnitude() * weight;
                        volume += sign * point.to_vec().dot(normal) / 3.0 * weight;
                    }
                }
            }
            _ => {
                let single: Shell = vec![face.clone()].into();
                let polygon = single.triangulation(1.0e-4).to_polygon();
                let positions = polygon.positions();
                for triangle in polygon.faces().triangle_iter() {
                    let points = triangle.map(|vertex| positions[vertex.pos]);
                    let normal = (points[1] - points[0]).cross(points[2] - points[0]);
                    area += 0.5 * normal.magnitude();
                    volume += points[0]
                        .to_vec()
                        .dot(points[1].to_vec().cross(points[2].to_vec()))
                        / 6.0;
                }
            }
        }
    }
    (volume, area)
}

fn expected_measurements() -> (f64, f64) {
    let inner = 8.0_f64;
    let radius = 1.0_f64;
    let volume = inner.powi(3)
        + 6.0 * inner.powi(2) * radius
        + 3.0 * inner * PI * radius * radius
        + 4.0 / 3.0 * PI * radius.powi(3);
    let area = 6.0 * inner * inner + 6.0 * inner * PI * radius + 4.0 * PI * radius * radius;
    (volume, area)
}

fn assert_face_topology(solid: &Solid, label: &str) {
    assert_eq!(
        solid.boundaries()[0].shell_condition(),
        ShellCondition::Closed,
        "{label}: shell must be closed"
    );
    assert!(
        solid.is_geometric_consistent(),
        "{label}: B-rep must be geometrically consistent"
    );
    let mut planes = 0;
    let mut nurbs = 0;
    let mut other = 0;
    for face in solid.face_iter() {
        match face.surface() {
            Surface::Plane(_) => planes += 1,
            Surface::NurbsSurface(_) => nurbs += 1,
            _ => other += 1,
        }
    }
    assert_eq!(
        (planes, nurbs, other),
        (6, 36, 0),
        "{label}: expected 6 planes and 36 rational B-spline faces"
    );
}

fn assert_measurements(solid: &Solid, label: &str, nodes: &[f64], weights: &[f64]) {
    let (expected_volume, expected_area) = expected_measurements();
    let (volume, area) = measure_solid(solid, nodes, weights);
    assert!(
        (volume - expected_volume).abs() <= expected_volume * 1.0e-6,
        "{label}: volume {volume:.12} differs from {expected_volume:.12} by {:.3e}",
        (volume - expected_volume).abs() / expected_volume
    );
    assert!(
        (area - expected_area).abs() <= expected_area * 1.0e-6,
        "{label}: area {area:.12} differs from {expected_area:.12} by {:.3e}",
        (area - expected_area).abs() / expected_area
    );
}

#[test]
fn fillet_box_all_edges_step_strict_measurements() {
    let (nodes, weights) = gauss_legendre(24);
    let solid = filleted_cube();
    assert_face_topology(&solid, "in-memory");
    assert_measurements(&solid, "in-memory", &nodes, &weights);

    let reloaded = load_clean_step_text(&step_text(&solid));
    assert_face_topology(&reloaded, "step");
    assert_measurements(&reloaded, "step", &nodes, &weights);

    let reference = {
        let (volume, area) = measure_solid(&solid, &nodes, &weights);
        (volume.to_bits(), area.to_bits(), solid.face_iter().count())
    };
    for _ in 0..2 {
        let repeat = filleted_cube();
        let (volume, area) = measure_solid(&repeat, &nodes, &weights);
        assert_eq!(
            (volume.to_bits(), area.to_bits(), repeat.face_iter().count()),
            reference,
            "all-12 equal-radius fillet is not bit-exact across runs"
        );
    }
}
