//! Final v0.1.1 regression guards for dirty STEP Booleans and round-trips.

use std::path::{Path, PathBuf};

use truck_craft_geometry::prelude::WindingMesh;
use truck_craft_io::step::load::{
    Table,
    step_geometry::{Curve3D, Surface as StepSurface},
};
use truck_craft_io::step::save::{CompleteStepDisplay, StepHeaderDescriptor, StepModel};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_topology::Solid as TopologySolid;
use truck_craft_topology::shell::ShellCondition;

type TSolid = truck_craft_modeling::Solid;

const HEALING_TOLERANCES: [f64; 4] = [1.0e-4, 1.0e-3, 1.0e-5, 1.0e-6];

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("resources")
        .join("step")
        .join(name)
}

fn block(min: [f64; 3], size: [f64; 3]) -> TSolid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::new(min[0], min[1], min[2]),
        Point3::new(min[0] + size[0], min[1] + size[1], min[2] + size[2]),
    ]))
}

fn cylinder_z(cx: f64, cy: f64, z0: f64, radius: f64, height: f64, division: usize) -> TSolid {
    let origin = Point3::new(cx, cy, z0);
    let rim: Wire = primitive::circle(
        Point3::new(cx + radius, cy, z0),
        origin,
        Vector3::unit_z(),
        division,
    );
    let base = builder::try_attach_plane(&[rim]).expect("cylinder base plane");
    builder::extrude(&base, Vector3::unit_z() * height)
}

fn mesh_volume(solid: &TSolid, tolerance: f64) -> f64 {
    solid.triangulation(tolerance).to_polygon().volume()
}

fn load_step_bodies(path: &Path) -> Vec<TSolid> {
    let source = std::fs::read_to_string(path).expect("read STEP fixture");
    let table = Table::from_step(&source).expect("parse STEP fixture");
    table
        .manifold_solid_brep
        .values()
        .map(|holder| {
            let csolid = table
                .to_compressed_trimmed_solid(holder)
                .expect("compress trimmed STEP solid");
            let healed = HEALING_TOLERANCES
                .iter()
                .find_map(|tolerance| {
                    truck_craft_healing::extract_healed_trimmed_solid(csolid.clone(), *tolerance)
                        .ok()
                })
                .expect("heal STEP solid");
            healed
                .erase_trims()
                .try_mapped(
                    |point| Some(*point),
                    |curve: &Curve3D| Curve::try_from(curve).ok(),
                    |surface: &StepSurface| Surface::try_from(surface).ok(),
                )
                .expect("map STEP solid to modeling geometry")
        })
        .collect()
}

fn load_clean_step_text(text: &str) -> TSolid {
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

fn step_text(solid: &TSolid) -> String {
    let compressed = solid.compress();
    CompleteStepDisplay::new(
        StepModel::from(&compressed),
        StepHeaderDescriptor {
            organization_system: "truck-craft-test".to_owned(),
            ..Default::default()
        },
    )
    .to_string()
}

fn antipodal_gwn_audit(solid: &TSolid, tol: f64) -> (usize, usize, usize) {
    let polygon = solid.triangulation(tol).to_polygon();
    let positions = polygon.positions();
    let mut vertices: Vec<Point3> = Vec::new();
    let mut lookup = std::collections::BTreeMap::<[i64; 3], usize>::new();
    let triangles: Vec<[usize; 3]> = polygon
        .faces()
        .triangle_iter()
        .map(|triangle| {
            triangle.map(|vertex| {
                let point = positions[vertex.pos];
                let key = [
                    (point.x * 1.0e6).round() as i64,
                    (point.y * 1.0e6).round() as i64,
                    (point.z * 1.0e6).round() as i64,
                ];
                *lookup.entry(key).or_insert_with(|| {
                    vertices.push(point);
                    vertices.len() - 1
                })
            })
        })
        .collect();
    let winding = WindingMesh::new(&vertices, &triangles);
    let bounds: BoundingBox<Point3> = vertices.iter().copied().collect();
    let delta = (bounds.diameter() * 1.0e-3).max(1.0e-6);
    let stride = triangles.len().div_ceil(64).max(1);
    let mut flipped = 0usize;
    let mut open = 0usize;
    let mut nested = 0usize;
    for triangle in triangles.iter().step_by(stride) {
        let [a, b, c] = triangle.map(|index| vertices[index]);
        let normal = (b - a).cross(c - a);
        let length = normal.magnitude();
        if !length.is_finite() || length <= 0.0 {
            continue;
        }
        let normal = normal / length;
        let centroid = Point3::from_vec((a.to_vec() + b.to_vec() + c.to_vec()) / 3.0);
        for side in [-1.0, 1.0] {
            let value = winding.winding_number(centroid + normal * (delta * side));
            if !value.is_finite() || (value - value.round()).abs() > 0.05 {
                open += 1;
            }
            if value < -0.5 {
                flipped += 1;
            }
            if value.abs() > 1.05 {
                nested += 1;
            }
        }
    }
    (flipped, open, nested)
}

fn abc_boolean_cut(name: &str, use_box: bool) -> TSolid {
    let solids = load_step_bodies(&fixture(name));
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for solid in &solids {
        let mesh = solid.triangulation(0.01).to_polygon();
        for point in mesh.positions() {
            min[0] = min[0].min(point.x);
            min[1] = min[1].min(point.y);
            min[2] = min[2].min(point.z);
            max[0] = max[0].max(point.x);
            max[1] = max[1].max(point.y);
            max[2] = max[2].max(point.z);
        }
    }
    let cx = (min[0] + max[0]) / 2.0;
    let cy = (min[1] + max[1]) / 2.0;
    let dx = (max[0] - min[0]).max(f64::MIN_POSITIVE);
    let dy = (max[1] - min[1]).max(f64::MIN_POSITIVE);
    let dz = (max[2] - min[2]).max(f64::MIN_POSITIVE);
    let characteristic = dx.max(dy).max(dz);
    let combined = TSolid::try_new(
        solids
            .into_iter()
            .flat_map(|solid| solid.into_boundaries())
            .collect::<Vec<_>>(),
    )
    .expect("combined dirty STEP solid");
    let tool = if use_box {
        primitive::cuboid(BoundingBox::from_iter([
            Point3::new(cx - dx * 0.25, cy - dy * 0.25, min[2] - dz * 0.1),
            Point3::new(cx + dx * 0.25, cy + dy * 0.25, max[2] + dz * 0.1),
        ]))
    } else {
        cylinder_z(cx, cy, min[2] - dz * 0.1, dx.min(dy) * 0.25, dz * 1.2, 16)
    };
    let tolerances = [
        characteristic * 1.0e-3,
        characteristic * 3.0e-3,
        characteristic * 1.0e-4,
        characteristic * 1.0e-5,
    ];
    let result = tolerances
        .iter()
        .find_map(|tolerance| truck_craft_solid::difference(&combined, &tool, *tolerance).ok())
        .expect("ABC boolean cut must succeed at one tolerance");
    assert_eq!(
        result.boundaries()[0].shell_condition(),
        ShellCondition::Closed,
        "{name}: boolean cut shell must be closed and oriented"
    );
    assert!(
        result.is_geometric_consistent(),
        "{name}: boolean cut B-rep must be geometrically consistent"
    );
    assert!(
        mesh_volume(&result, 0.01) > 0.0,
        "{name}: boolean cut volume must be positive"
    );
    result
}

fn loft_solid() -> TSolid {
    let sections = [(10.0, 0.0), (6.0, 15.0), (8.0, 30.0)];
    let wires: Vec<Wire> = sections
        .iter()
        .map(|(radius, z)| {
            primitive::circle(
                Point3::new(*radius, 0.0, *z),
                Point3::new(0.0, 0.0, *z),
                Vector3::unit_z(),
                16,
            )
        })
        .collect();
    let side = builder::try_skin_wires(&wires).expect("loft side skin");
    let bottom = builder::try_attach_plane(&[wires[0].clone()]).expect("loft bottom cap");
    let top = builder::try_attach_plane(&[wires[2].clone()]).expect("loft top cap");
    [false, true]
        .into_iter()
        .flat_map(|invert_bottom| [false, true].map(move |invert_top| (invert_bottom, invert_top)))
        .find_map(|(invert_bottom, invert_top)| {
            let mut shell = side.clone();
            let mut bottom = bottom.clone();
            let mut top = top.clone();
            if invert_bottom {
                bottom.invert();
            }
            if invert_top {
                top.invert();
            }
            shell.push(bottom);
            shell.push(top);
            TSolid::try_new(vec![shell]).ok()
        })
        .expect("loft shell is closed and oriented")
}

#[test]
fn abc_0006_boolean_cut_keeps_closed_oriented_shell() {
    let cut = abc_boolean_cut("abc-0006.step", true);
    assert!(cut.face_iter().next().is_some());
}

#[test]
fn abc_0008_and_0035_step_roundtrip_keeps_positive_winding() {
    for (name, use_box) in [("abc-0008.step", false), ("abc-0035.step", true)] {
        let cut = abc_boolean_cut(name, use_box);
        let text = step_text(&cut);
        let reloaded = load_clean_step_text(&text);
        assert!(
            reloaded.is_geometric_consistent(),
            "{name}: STEP round-trip B-rep must stay geometrically consistent"
        );
        let bounds: BoundingBox<Point3> = reloaded
            .vertex_iter()
            .map(|vertex| vertex.point())
            .collect();
        let tolerance = (bounds.diameter() * 1.0e-3).clamp(1.0e-6, 1.0e-2);
        assert_eq!(
            antipodal_gwn_audit(&reloaded, tolerance),
            (0, 0, 0),
            "{name}: STEP round-trip winding audit must be clean"
        );
    }
}

#[test]
fn acid_loft_cut_recut_step_roundtrip_stays_consistent() {
    let loft = loft_solid();
    let core = cylinder_z(0.0, 0.0, -1.0, 3.0, 32.0, 16);
    let hollow = truck_craft_solid::difference(&loft, &core, 0.05).expect("loft core cut");
    let slot = block([0.0, -1.0, 5.0], [25.0, 2.0, 20.0]);
    let recut = truck_craft_solid::difference(&hollow, &slot, 0.05).expect("loft slot recut");
    let volume = mesh_volume(&recut, 0.01);
    assert!(volume > 0.0, "acid loft recut volume must be positive");
    let reloaded = load_clean_step_text(&step_text(&recut));
    assert!(
        reloaded.is_geometric_consistent(),
        "acid loft STEP re-import must stay geometrically consistent"
    );
    let reloaded_volume = mesh_volume(&reloaded, 0.01);
    assert!(
        (reloaded_volume - volume).abs() / volume.abs() < 1.0e-4,
        "acid loft STEP round-trip volume changed from {volume} to {reloaded_volume}"
    );
}
