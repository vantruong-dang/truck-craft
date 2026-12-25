//! Suite D: STEP round-trip, determinism and fail-closed gates.

use super::super::check::{
    PLANAR_TOL, assert_valid_solid, audit_solid, cuboid, cylinder_z, describe_error, triangle_mesh,
    unique_edges,
};
use crate::BenchCase;
use crate::Suite;
use crate::check::{boolean_difference as difference, boolean_or as or};
use std::f64::consts::PI;
use std::result::Result;
use truck_craft_geometry::prelude::Point3;
use truck_craft_io::step::load::Table;
use truck_craft_io::step::load::step_geometry::{Curve3D, Surface as StepSurface};
use truck_craft_io::step::save::{CompleteStepDisplay, StepHeaderDescriptor, StepModel};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::{ShapeOpsError, shell_solid};
use truck_craft_topology::Solid as TopologySolid;
use truck_craft_verify::{TriangleMesh, measure_triangle_mesh};

/// Returns all Suite D cases.
pub fn cases() -> Vec<BenchCase> {
    vec![
        BenchCase {
            id: "d/step_roundtrip_cube",
            suite: Suite::D,
            description: "cube compresses, saves to STEP and reloads a shell",
            run: step_roundtrip_cube,
        },
        BenchCase {
            id: "d/step_roundtrip_punched_cube",
            suite: Suite::D,
            description: "boolean punched cube survives STEP save and reload",
            run: step_roundtrip_punched_cube,
        },
        BenchCase {
            id: "d/fail_closed_invalid_tolerance",
            suite: Suite::D,
            description: "non-positive boolean tolerance must return a typed error",
            run: fail_closed_invalid_tolerance,
        },
        BenchCase {
            id: "d/repeat_union_determinism",
            suite: Suite::D,
            description: "repeating the same union gives identical counts and volume",
            run: repeat_union_determinism,
        },
        BenchCase {
            id: "d/bit_exact_parallel_parity",
            suite: Suite::D,
            description: "Boolean/fillet/shell/tessellation/spans/STEP signatures are bit-exact between 1-thread and 4-thread rayon pools",
            run: bit_exact_parallel_parity,
        },
    ]
}

fn roundtrip(label: &str, solid: &Solid) -> Result<(usize, usize), String> {
    let compressed = solid.compress();
    let step = CompleteStepDisplay::new(
        StepModel::from(&compressed),
        StepHeaderDescriptor {
            organization_system: "truck-craft-bench".to_owned(),
            ..Default::default()
        },
    )
    .to_string();
    if !step.starts_with("ISO-10303-21;") {
        return Err(format!(
            "{label}: STEP output lacks the ISO-10303-21 header"
        ));
    }
    if !step.contains("MANIFOLD_SOLID_BREP") {
        return Err(format!("{label}: STEP output has no MANIFOLD_SOLID_BREP"));
    }
    let table = Table::from_step(&step)
        .map_err(|error| format!("{label}: emitted STEP does not parse: {error}"))?;
    let shell = table
        .shell
        .values()
        .next()
        .ok_or_else(|| format!("{label}: reloaded STEP table contains no shell"))?;
    let reloaded = table
        .to_compressed_shell(shell)
        .map_err(|error| format!("{label}: reloaded STEP shell does not convert: {error}"))?;
    if reloaded.faces.is_empty() {
        return Err(format!("{label}: reloaded STEP shell has no faces"));
    }
    Ok((table.shell.len(), reloaded.faces.len()))
}

fn step_roundtrip_cube() -> Result<(), String> {
    let cube = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let (shells, faces) = roundtrip("cube", &cube)?;
    if shells != 1 || faces != 6 {
        return Err(format!(
            "cube round-trip changed topology: shells {shells}, faces {faces}, expected 1 and 6"
        ));
    }
    Ok(())
}

fn step_roundtrip_punched_cube() -> Result<(), String> {
    let cube = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let drill = cylinder_z(5.0, 5.0, -1.0, 3.0, 12.0, 8)?;
    let punched = difference(&cube, &drill, PLANAR_TOL)
        .map_err(|error| format!("punched cube boolean failed: {}", describe_error(&error)))?;
    let expected = 1000.0 - PI * 9.0 * 10.0;
    assert_valid_solid("punched cube", &punched, expected, 5.0e-3, 0.01)?;
    let (shells, faces) = roundtrip("punched cube", &punched)?;
    if shells == 0 || faces == 0 {
        return Err(format!(
            "punched cube round-trip is empty: shells {shells}, faces {faces}"
        ));
    }
    Ok(())
}

fn fail_closed_invalid_tolerance() -> Result<(), String> {
    let a = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let b = cuboid([5.0, 5.0, 5.0], [15.0, 15.0, 15.0]);
    match or(&a, &b, 0.0) {
        Err(ShapeOpsError::InvalidTolerance) => Ok(()),
        Err(other) => Err(format!(
            "zero tolerance returned the wrong error: {}",
            describe_error(&other)
        )),
        Ok(solid) => Err(format!(
            "zero tolerance returned Ok with {} shells instead of a typed error",
            solid.boundaries().len()
        )),
    }
}

fn solid_signature(solid: &Solid) -> (usize, usize, usize, usize, u64) {
    let faces = solid.face_iter().count();
    let edges = solid.edge_iter().count();
    let vertices = solid.vertex_iter().count();
    let volume = solid.triangulation(0.01).to_polygon().volume();
    (
        solid.boundaries().len(),
        faces,
        edges,
        vertices,
        volume.to_bits(),
    )
}

fn repeat_union_determinism() -> Result<(), String> {
    let a = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let b = cuboid([5.0, 0.0, 0.0], [20.0, 10.0, 10.0]);
    let first = union_once(&a, &b, "first")?;
    let second = union_once(&a, &b, "second")?;
    let first_signature = solid_signature(&first);
    let second_signature = solid_signature(&second);
    if first_signature != second_signature {
        return Err(format!(
            "repeated union differed: {first_signature:?} vs {second_signature:?}"
        ));
    }
    Ok(())
}

fn union_once(a: &Solid, b: &Solid, label: &str) -> Result<Solid, String> {
    let solid = or(a, b, PLANAR_TOL)
        .map_err(|error| format!("{label} union failed: {}", describe_error(&error)))?;
    assert_valid_solid(label, &solid, 2000.0, 1.0e-6, 0.01)?;
    Ok(solid)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ParitySignature {
    volume_bits: u64,
    area_bits: u64,
    vertex_hash: u64,
    triangle_hash: u64,
    triangles: usize,
    step_hash: u64,
    spans_hash: u64,
}

fn fnv_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn mesh_parts_hash(mesh: &TriangleMesh) -> (u64, u64) {
    let vertex_hash = mesh
        .vertices
        .iter()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, vertex| {
            vertex.iter().fold(hash, |hash, coordinate| {
                fnv_bytes(hash, &coordinate.to_bits().to_le_bytes())
            })
        });
    let triangle_hash = mesh
        .triangles
        .iter()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, triangle| {
            triangle.iter().fold(hash, |hash, index| {
                fnv_bytes(hash, &(*index as u64).to_le_bytes())
            })
        });
    (vertex_hash, triangle_hash)
}

fn step_string(solid: &Solid) -> Result<String, String> {
    let compressed = solid.compress();
    let step = CompleteStepDisplay::new(
        StepModel::from(&compressed),
        StepHeaderDescriptor {
            organization_system: "truck-craft-bench".to_owned(),
            time_stamp: "2000-01-01 00:00:00".to_owned(),
            ..Default::default()
        },
    )
    .to_string();
    if !step.starts_with("ISO-10303-21;") || !step.contains("MANIFOLD_SOLID_BREP") {
        return Err("parallel parity STEP output lacks header or MANIFOLD_SOLID_BREP".to_owned());
    }
    Ok(step)
}

fn step_bytes_hash(step: &str) -> u64 {
    fnv_bytes(0xcbf2_9ce4_8422_2325_u64, step.as_bytes())
}

fn reload_step_solid(step: &str) -> Result<Solid, String> {
    let table = Table::from_step(step)
        .map_err(|error| format!("parallel parity STEP did not parse: {error}"))?;
    let holder = table
        .manifold_solid_brep
        .values()
        .next()
        .ok_or_else(|| "parallel parity STEP has no MANIFOLD_SOLID_BREP".to_owned())?;
    let compressed = table
        .to_compressed_solid(holder)
        .map_err(|error| format!("parallel parity STEP compress failed: {error}"))?;
    let extracted: TopologySolid<Point3, Curve3D, StepSurface> = TopologySolid::extract(compressed)
        .map_err(|error| format!("parallel parity STEP extract failed: {error:?}"))?;
    extracted
        .try_mapped(
            |point| Some(*point),
            |curve: &Curve3D| Curve::try_from(curve).ok(),
            |surface: &StepSurface| Surface::try_from(surface).ok(),
        )
        .ok_or_else(|| "parallel parity STEP-to-modeling mapping failed".to_owned())
}

fn signature_from_mesh(
    mesh: &TriangleMesh,
    step_hash: u64,
    spans_hash: u64,
    label: &str,
) -> Result<ParitySignature, String> {
    let measured = measure_triangle_mesh(mesh)
        .ok_or_else(|| format!("parallel parity {label} mesh could not be measured"))?;
    let (vertex_hash, triangle_hash) = mesh_parts_hash(mesh);
    Ok(ParitySignature {
        volume_bits: measured.volume.to_bits(),
        area_bits: measured.surface_area.to_bits(),
        vertex_hash,
        triangle_hash,
        triangles: mesh.triangles.len(),
        step_hash,
        spans_hash,
    })
}

fn parity_solid_signature(
    task: fn() -> Result<Solid, String>,
    label: &str,
) -> Result<ParitySignature, String> {
    let solid = task()?;
    audit_solid(label, &solid, 0.01)?;
    let mesh = triangle_mesh(&solid, 0.01);
    let step = step_string(&solid)?;
    signature_from_mesh(&mesh, step_bytes_hash(&step), 0, label)
}

fn parity_task(task: fn() -> Result<Solid, String>) -> Result<ParitySignature, String> {
    parity_solid_signature(task, "parallel parity")
}

fn parity_boolean() -> Result<Solid, String> {
    let a = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let b = cuboid([5.0, 0.0, 0.0], [20.0, 10.0, 10.0]);
    or(&a, &b, PLANAR_TOL)
        .map_err(|error| format!("parity union failed: {}", describe_error(&error)))
}

fn parity_fillet() -> Result<Solid, String> {
    let cube = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let mut shell = cube
        .boundaries()
        .first()
        .cloned()
        .ok_or_else(|| "parity fillet cube has no shell".to_owned())?;
    let corner = Point3::origin();
    let edges: Vec<Edge> = unique_edges(&shell)
        .into_iter()
        .filter(|edge| {
            let (a, b) = (edge.front().point(), edge.back().point());
            (a - corner).magnitude() < 1.0e-9 || (b - corner).magnitude() < 1.0e-9
        })
        .collect();
    if edges.len() != 3 {
        return Err(format!("parity fillet found {} corner edges", edges.len()));
    }
    fillet_edges(&mut shell, &edges, Some(&FilletOptions::constant(1.0)))
        .map_err(|error| format!("parity fillet failed: {error}"))?;
    Solid::try_new(vec![shell]).map_err(|error| format!("parity fillet solid invalid: {error:?}"))
}

fn parity_shell() -> Result<Solid, String> {
    let block = cuboid([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]);
    let open = crate::shelling_audit::top_open_face(&block, 5.0)?;
    shell_solid(&block, &[open], 1.5).map_err(|error| format!("parity shell failed: {error}"))
}

fn parity_tessellation() -> Result<Solid, String> {
    cylinder_z(0.0, 0.0, 0.0, 3.0, 8.0, 12)
}

fn polygon_mesh_to_triangle_mesh(polygon: &PolygonMesh) -> TriangleMesh {
    TriangleMesh {
        vertices: polygon
            .positions()
            .iter()
            .map(|point| [point.x, point.y, point.z])
            .collect(),
        triangles: polygon
            .faces()
            .triangle_iter()
            .map(|triangle| triangle.map(|vertex| vertex.pos))
            .collect(),
    }
}

fn parity_spans() -> Result<ParitySignature, String> {
    let solid = parity_tessellation()?;
    let shell = solid
        .boundaries()
        .first()
        .cloned()
        .ok_or_else(|| "parallel parity spans cylinder has no shell".to_owned())?;
    let result = triangulate_with_spans(&shell, 0.01);
    let polygon = result.shell.to_polygon();
    let mesh = polygon_mesh_to_triangle_mesh(&polygon);
    let spanned_triangles: usize = result
        .spans
        .face_triangles
        .iter()
        .map(|span| span.tri_range.end - span.tri_range.start)
        .sum();
    if spanned_triangles != mesh.triangles.len() {
        return Err(format!(
            "parallel parity spans cover {spanned_triangles} triangles, mesh has {}",
            mesh.triangles.len()
        ));
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for span in &result.spans.face_triangles {
        hash = fnv_bytes(hash, &(span.tri_range.start as u64).to_le_bytes());
        hash = fnv_bytes(hash, &(span.tri_range.end as u64).to_le_bytes());
    }
    for span in &result.spans.edge_polylines {
        hash = fnv_bytes(hash, &(span.point_range.start as u64).to_le_bytes());
        hash = fnv_bytes(hash, &(span.point_range.end as u64).to_le_bytes());
    }
    signature_from_mesh(&mesh, 0, hash, "spans")
}

fn parity_step_roundtrip() -> Result<ParitySignature, String> {
    let source = parity_tessellation()?;
    let step = step_string(&source)?;
    let reloaded = reload_step_solid(&step)?;
    audit_solid("parallel parity STEP reload", &reloaded, 0.01)?;
    let mesh = triangle_mesh(&reloaded, 0.01);
    signature_from_mesh(&mesh, step_bytes_hash(&step), 0, "STEP reload")
}

type ParityTaskFn = fn() -> Result<ParitySignature, String>;

fn parity_boolean_signature() -> Result<ParitySignature, String> {
    parity_task(parity_boolean)
}

fn parity_fillet_signature() -> Result<ParitySignature, String> {
    parity_task(parity_fillet)
}

fn parity_shell_signature() -> Result<ParitySignature, String> {
    parity_task(parity_shell)
}

fn parity_tessellation_signature() -> Result<ParitySignature, String> {
    parity_task(parity_tessellation)
}

fn parity_tasks() -> [(&'static str, ParityTaskFn); 6] {
    [
        ("boolean_union", parity_boolean_signature),
        ("fillet_corner", parity_fillet_signature),
        ("shell_box", parity_shell_signature),
        ("tessellate_cylinder", parity_tessellation_signature),
        ("triangulate_with_spans", parity_spans),
        ("step_roundtrip", parity_step_roundtrip),
    ]
}

#[cfg(not(target_arch = "wasm32"))]
fn run_parity_pool(threads: usize) -> Result<Vec<(&'static str, ParitySignature)>, String> {
    use rayon::prelude::*;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|error| format!("could not build {threads}-thread pool: {error}"))?;
    let tasks = parity_tasks();
    let results: Vec<(&'static str, Result<ParitySignature, String>)> = pool.install(|| {
        tasks
            .par_iter()
            .map(|(name, task)| (*name, task()))
            .collect()
    });
    let mut records = Vec::with_capacity(results.len());
    for (name, result) in results {
        records.push((name, result?));
    }
    records.sort_by_key(|(name, _)| *name);
    Ok(records)
}

#[cfg(target_arch = "wasm32")]
fn run_parity_pool(_threads: usize) -> Result<Vec<(&'static str, ParitySignature)>, String> {
    let mut records = Vec::new();
    for (name, task) in parity_tasks() {
        records.push((name, task()?));
    }
    records.sort_by_key(|(name, _)| *name);
    Ok(records)
}

fn bit_exact_parallel_parity() -> Result<(), String> {
    let single = run_parity_pool(1)?;
    let parallel = run_parity_pool(4)?;
    if single.len() != parallel.len() {
        return Err(format!(
            "parallel parity task count differs: {} vs {}",
            single.len(),
            parallel.len()
        ));
    }
    for ((name, left), (other_name, right)) in single.iter().zip(&parallel) {
        if name != other_name {
            return Err(format!(
                "parallel parity task order differs: {name} vs {other_name}"
            ));
        }
        if left != right {
            return Err(format!(
                "parallel parity mismatch for {name}: jobs=1 {left:?} vs jobs=4 {right:?}"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_parity_is_bit_exact() {
        if let Err(error) = bit_exact_parallel_parity() {
            panic!("{error}");
        }
    }
}
