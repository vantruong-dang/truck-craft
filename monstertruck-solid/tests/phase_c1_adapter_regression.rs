//! Regression coverage for the two curved-solid scenarios exercised through
//! the `.mscraft` adapter: cutting a spherical cap and cutting a lofted
//! B-spline circle block.

use monstertruck_geometry::prelude::{AnalyticSurfaceKind, TryIntoAnalyticSurfaceKind};
use monstertruck_meshing::prelude::*;
use monstertruck_modeling::*;
use monstertruck_topology::shell::ShellCondition;
use std::collections::HashSet;
use std::f64::consts::PI;

const TOL: f64 = 0.05;

fn cuboid(min: [f64; 3], max: [f64; 3]) -> Solid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::new(min[0], min[1], min[2]),
        Point3::new(max[0], max[1], max[2]),
    ]))
}

fn euler(shell: &monstertruck_topology::Shell<Point3, Curve, Surface>) -> i128 {
    let vertices: HashSet<_> = shell.vertex_iter().map(|vertex| vertex.id()).collect();
    let edges: HashSet<_> = shell.edge_iter().map(|edge| edge.id()).collect();
    let faces = shell.face_iter().count() as i128;
    vertices.len() as i128 - edges.len() as i128 + faces
}

fn full_sphere(radius: f64) -> Solid {
    let top = builder::vertex(Point3::new(0.0, radius, 0.0));
    let wire: Wire = builder::revolve(
        &top,
        Point3::origin(),
        Vector3::unit_x(),
        builder::SweepAngle::Partial(Rad(PI)),
        3,
    );
    let shell = builder::revolve_wire(
        &wire,
        Point3::origin(),
        Vector3::unit_y(),
        builder::SweepAngle::Closed,
        4,
    );
    Solid::new(vec![shell])
}

fn spherical_cap(radius: f64) -> Solid {
    let sphere = full_sphere(radius);
    let slab = cuboid(
        [-2.0 * radius, -2.0 * radius, 0.4 * radius],
        [2.0 * radius, 2.0 * radius, 2.0 * radius],
    );
    monstertruck_solid::and(&sphere, &slab, TOL).expect("spherical cap intersection")
}

fn bezier_circle(radius: f64, z: f64) -> Wire {
    let kappa = 4.0 / 3.0 * (PI / 8.0).tan();
    let points = [
        Point3::new(radius, 0.0, z),
        Point3::new(0.0, radius, z),
        Point3::new(-radius, 0.0, z),
        Point3::new(0.0, -radius, z),
    ];
    let controls = [
        [
            Point3::new(radius, radius * kappa, z),
            Point3::new(radius * kappa, radius, z),
        ],
        [
            Point3::new(-radius * kappa, radius, z),
            Point3::new(-radius, radius * kappa, z),
        ],
        [
            Point3::new(-radius, -radius * kappa, z),
            Point3::new(-radius * kappa, -radius, z),
        ],
        [
            Point3::new(radius * kappa, -radius, z),
            Point3::new(radius, -radius * kappa, z),
        ],
    ];
    let vertices = points.map(builder::vertex);
    let edges: Vec<Edge> = (0..4)
        .map(|index| {
            builder::bezier(
                &vertices[index],
                &vertices[(index + 1) % 4],
                vec![controls[index][0], controls[index][1]],
            )
        })
        .collect();
    edges.into()
}

fn lofted_circle_block(radius: f64, height: f64) -> Solid {
    let bottom = bezier_circle(radius, 0.0);
    let top = bezier_circle(radius, height);
    let mut shell: Shell =
        builder::try_skin_wires(&[bottom.clone(), top.clone()]).expect("lofted shell");
    let bottom_cap = builder::try_attach_plane(&[bottom]).expect("bottom cap");
    let top_cap = builder::try_attach_plane(&[top]).expect("top cap");
    shell.push(bottom_cap.inverse());
    shell.push(top_cap);
    Solid::new(vec![shell])
}

#[derive(Default)]
struct Carriers {
    planes: usize,
    curved_surfaces: usize,
    other_surfaces: usize,
    line_curves: usize,
    free_form_curves: usize,
    nurbs_curves: usize,
    edge_uses: usize,
    pcurves: usize,
    spherical_analytic: usize,
}

fn carrier_summary(solid: &Solid) -> Carriers {
    let compressed = solid.compress_with_parameter_curves(0.01);
    let mut result = Carriers::default();
    for shell in &compressed.boundaries {
        for edge in &shell.edges {
            match &edge.curve {
                Curve::Line(_) => result.line_curves += 1,
                Curve::NurbsCurve(_) | Curve::BsplineCurve(_) => {
                    result.free_form_curves += 1;
                    result.nurbs_curves += 1;
                }
                _ => result.free_form_curves += 1,
            }
        }
        for face in &shell.faces {
            match &face.surface {
                Surface::Plane(_) => {
                    result.planes += 1;
                }
                Surface::NurbsSurface(_)
                | Surface::BsplineSurface(_)
                | Surface::RevolutionSurface(_)
                | Surface::SphericalSurface(_) => {
                    result.curved_surfaces += 1;
                }
                _ => result.other_surfaces += 1,
            }
            if matches!(
                face.surface.try_into_analytic_surface_kind(),
                Some(AnalyticSurfaceKind::SphericalRevolution(_))
            ) {
                result.spherical_analytic += 1;
            }
            for wire in &face.boundaries {
                for edge_use in wire {
                    result.edge_uses += 1;
                    if edge_use.trim_curve.is_some() {
                        result.pcurves += 1;
                    }
                }
            }
        }
    }
    result
}

#[test]
fn spherical_cap_cut_keeps_closed_shell_and_carriers() {
    let cap = spherical_cap(5.0);
    for shell in cap.boundaries() {
        assert_eq!(
            shell.shell_condition(),
            ShellCondition::Closed,
            "spherical cap construction is open"
        );
    }
    let cutter = cuboid([-10.0, -10.0, 3.0], [10.0, 10.0, 10.0]);
    let result = monstertruck_solid::difference(&cap, &cutter, TOL).expect("spherical cap cut");
    assert!(!result.boundaries().is_empty(), "no boundary shells");
    for shell in result.boundaries() {
        assert_eq!(shell.shell_condition(), ShellCondition::Closed);
        let characteristic = euler(shell);
        assert_eq!(characteristic, 2, "Euler characteristic {characteristic}");
    }
    let carriers = carrier_summary(&result);
    assert!(carriers.planes >= 1, "analytic plane carrier lost");
    assert!(
        carriers.spherical_analytic >= 1,
        "analytic spherical carrier lost"
    );
    assert_eq!(carriers.other_surfaces, 0, "unexpected surface carrier");
    assert!(carriers.nurbs_curves >= 1, "NURBS curve carrier lost");
    assert_eq!(
        carriers.pcurves, carriers.edge_uses,
        "pcurve loss: {} of {} edge uses carry a trim",
        carriers.pcurves, carriers.edge_uses
    );
    let volume = result.triangulation(0.02).to_polygon().volume();
    let outer_cap_volume = PI * 3.0_f64.powi(2) * (3.0 * 5.0 - 3.0) / 3.0;
    let inner_cap_volume = PI * 2.0_f64.powi(2) * (3.0 * 5.0 - 2.0) / 3.0;
    let expected = outer_cap_volume - inner_cap_volume;
    assert!(
        (volume - expected).abs() <= expected * 0.01,
        "volume {volume}, expected {expected}"
    );
}

#[test]
fn lofted_bspline_circle_block_boolean_keeps_carriers() {
    let block = lofted_circle_block(5.0, 10.0);
    let cutter = cuboid([-10.0, -1.0, 4.0], [10.0, 10.0, 11.0]);
    let result =
        monstertruck_solid::difference(&block, &cutter, TOL).expect("lofted circle block cut");
    assert!(!result.boundaries().is_empty(), "no boundary shells");
    for shell in result.boundaries() {
        assert_eq!(shell.shell_condition(), ShellCondition::Closed);
        let characteristic = euler(shell);
        assert_eq!(characteristic, 2, "Euler characteristic {characteristic}");
    }
    let carriers = carrier_summary(&result);
    assert!(carriers.planes >= 1, "analytic plane carrier lost");
    assert!(
        carriers.curved_surfaces >= 1,
        "B-spline surface carrier lost"
    );
    assert_eq!(carriers.other_surfaces, 0, "unexpected surface carrier");
    assert!(carriers.nurbs_curves >= 1, "B-spline curve carrier lost");
    assert_eq!(
        carriers.pcurves, carriers.edge_uses,
        "pcurve loss: {} of {} edge uses carry a trim",
        carriers.pcurves, carriers.edge_uses
    );
}
