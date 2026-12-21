//! Metamorphic invariance checks over representative solids.
//!
//! Each representative body is moved by a fixed non-axis-aligned rotation,
//! translated by a large offset and uniformly scaled by `0.01x`, `1x` and
//! `100x`. After dividing the volume back by `scale^3`, volume, Antipodal GWN,
//! shared-edge watertightness, self-intersection count and analytic G1 gaps
//! must all agree with the untransformed body.

use std::result::Result;

use truck_craft_modeling::*;
use truck_craft_solid::{difference, or};
use truck_craft_topology::shell::ShellCondition;
use truck_craft_verify::{
    METAMORPHIC_SCALES, MetamorphicTransform, TriangleMesh, analytic_g1_edge_gaps,
    antipodal_winding_report, self_intersection_count, shared_edge_watertightness,
    weld_triangle_mesh,
};

use crate::cases::{suite_h, suite_i};
use crate::check::{PLANAR_TOL, cuboid, cylinder_z, describe_error, triangle_mesh};

/// Relative volume tolerance after undoing the uniform scale.
const VOLUME_RELATIVE_TOLERANCE: f64 = 2.0e-4;
/// Absolute analytic G1 gap tolerance under rigid motion, radians.
const G1_TOLERANCE_RADIANS: f64 = 2.0e-3;
/// Base chord tolerance before scale adjustment.
const BASE_MESH_TOLERANCE: f64 = 0.01;

struct MetamorphicMetrics {
    volume: f64,
    gwn_consistent: bool,
    gwn_flipped: usize,
    gwn_open: usize,
    gwn_nested: usize,
    gwn_integer_defect: f64,
    open_boundary_edges: usize,
    non_manifold_edges: usize,
    t_junction_cracks: usize,
    self_intersections: usize,
    g1_edges: usize,
    g1_max_radians: Option<f64>,
}

/// Signed mesh volume relative to the vertex centroid, avoiding the
/// catastrophic cancellation of `PolygonMesh::volume()` when a small body is
/// translated far from the origin.
fn translation_stable_volume(mesh: &TriangleMesh) -> f64 {
    if mesh.vertices.is_empty() || mesh.triangles.is_empty() {
        return 0.0;
    }
    let count = mesh.vertices.len() as f64;
    let center = mesh.vertices.iter().fold([0.0; 3], |sum, point| {
        [
            sum[0] + point[0] / count,
            sum[1] + point[1] / count,
            sum[2] + point[2] / count,
        ]
    });
    let shifted = |index: usize| {
        let point = mesh.vertices[index];
        [
            point[0] - center[0],
            point[1] - center[1],
            point[2] - center[2],
        ]
    };
    mesh.triangles
        .iter()
        .map(|triangle| {
            let [p, q, r] = triangle.map(shifted);
            let det = (q[1] - p[1]) * (r[2] - p[2]) - (r[1] - p[1]) * (q[2] - p[2]);
            (p[0] + q[0] + r[0]) * det / 6.0
        })
        .sum()
}

fn audit_metrics(
    label: &str,
    solid: &Solid,
    mesh_tolerance: f64,
) -> Result<MetamorphicMetrics, String> {
    let closed = solid
        .boundaries()
        .iter()
        .all(|shell| shell.shell_condition() == ShellCondition::Closed);
    if !closed {
        return Err(format!("{label}: shell is not Closed"));
    }
    let raw_mesh = triangle_mesh(solid, mesh_tolerance);
    let mesh: TriangleMesh = weld_triangle_mesh(&raw_mesh, mesh_tolerance * 0.05);
    let winding = antipodal_winding_report(&mesh, 0.0, 256);
    let water = shared_edge_watertightness(&mesh, mesh_tolerance);
    let self_intersections = self_intersection_count(&mesh, mesh_tolerance);
    let gaps = analytic_g1_edge_gaps(solid.boundaries(), 12);
    let g1_edges = gaps.as_ref().map_or(0, Vec::len);
    let g1_max_radians = gaps
        .as_ref()
        .map(|gaps| gaps.iter().map(|gap| gap.gap_radians).fold(0.0, f64::max));
    let volume = translation_stable_volume(&mesh);
    Ok(MetamorphicMetrics {
        volume,
        gwn_consistent: winding.is_consistent(0.05),
        gwn_flipped: winding.flipped_samples,
        gwn_open: winding.open_samples,
        gwn_nested: winding.nested_samples,
        gwn_integer_defect: winding.max_integer_defect,
        open_boundary_edges: water.open_boundary_edges,
        non_manifold_edges: water.non_manifold_edges,
        t_junction_cracks: water.t_junction_cracks,
        self_intersections,
        g1_edges,
        g1_max_radians,
    })
}

fn assert_clean_topology(label: &str, metrics: &MetamorphicMetrics) -> Result<(), String> {
    if !metrics.gwn_consistent
        || metrics.gwn_flipped != 0
        || metrics.gwn_open != 0
        || metrics.gwn_nested != 0
        || metrics.gwn_integer_defect > 0.05
    {
        return Err(format!(
            "{label}: Antipodal GWN not 0/0/0 (consistent={}, flipped={}, open={}, nested={}, integer_defect={:.3e})",
            metrics.gwn_consistent,
            metrics.gwn_flipped,
            metrics.gwn_open,
            metrics.gwn_nested,
            metrics.gwn_integer_defect
        ));
    }
    if metrics.open_boundary_edges != 0
        || metrics.non_manifold_edges != 0
        || metrics.t_junction_cracks != 0
    {
        return Err(format!(
            "{label}: watertightness not 0/0/0 (open={}, non_manifold={}, t_junction={})",
            metrics.open_boundary_edges, metrics.non_manifold_edges, metrics.t_junction_cracks
        ));
    }
    if metrics.self_intersections != 0 {
        return Err(format!(
            "{label}: self_intersection_count={} (expected 0)",
            metrics.self_intersections
        ));
    }
    Ok(())
}

fn coplanar_boolean() -> Result<Solid, String> {
    let lower = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let upper = cuboid([2.5, 2.5, 10.0], [7.5, 7.5, 15.0]);
    or(&lower, &upper, PLANAR_TOL)
        .map_err(|error| format!("coplanar union failed: {}", describe_error(&error)))
}

fn cylinder_box_boolean() -> Result<Solid, String> {
    let plate = cuboid([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]);
    let drill = cylinder_z(10.0, 10.0, -1.0, 3.0, 12.0, 8)?;
    difference(&plate, &drill, PLANAR_TOL)
        .map_err(|error| format!("cylinder-box cut failed: {}", describe_error(&error)))
}

fn curved_boolean() -> Result<Solid, String> {
    let block = suite_i::wavy_block([0.0, 0.0, 0.0], 10.0, 0.5, 10.0)?;
    let drill = cylinder_z(9.5, 5.0, -1.0, 1.5, 12.0, 16)?;
    difference(&block, &drill, PLANAR_TOL)
        .map_err(|error| format!("curved cut failed: {}", describe_error(&error)))
}

fn vertex_blend() -> Result<Solid, String> {
    suite_h::filleted_box_corner(&[5.0, 5.0, 5.0])
}

fn check_case(name: &str, solid: &Solid) -> Result<(), String> {
    let base = audit_metrics(&format!("{name} [base]"), solid, BASE_MESH_TOLERANCE)?;
    assert_clean_topology(&format!("{name} [base]"), &base)?;
    let base_g1 = base.g1_max_radians.ok_or_else(|| {
        format!(
            "{name} [base]: analytic G1 sampling returned no gaps ({} edges)",
            base.g1_edges
        )
    })?;
    for scale in METAMORPHIC_SCALES {
        let transform = MetamorphicTransform::standard(scale);
        let matrix = transform
            .matrix()
            .ok_or_else(|| format!("{name} [scale {scale}]: invalid transform matrix"))?;
        let transformed = builder::transformed(solid, matrix);
        let label = format!("{name} [scale {scale}, rigid+translated]");
        let mesh_tolerance = BASE_MESH_TOLERANCE * scale;
        let metrics = audit_metrics(&label, &transformed, mesh_tolerance)?;
        assert_clean_topology(&label, &metrics)?;
        let normalized = metrics.volume / scale.powi(3);
        let relative = (normalized - base.volume).abs() / base.volume.abs().max(f64::MIN_POSITIVE);
        if relative > VOLUME_RELATIVE_TOLERANCE {
            return Err(format!(
                "{label}: volume/scale^3 {normalized:.9} deviates {relative:.3e} from base {:.9}",
                base.volume
            ));
        }
        let transformed_g1 = metrics.g1_max_radians.ok_or_else(|| {
            format!(
                "{label}: analytic G1 sampling returned no gaps ({} edges)",
                metrics.g1_edges
            )
        })?;
        if metrics.g1_edges != base.g1_edges {
            return Err(format!(
                "{label}: analytic G1 sampled {} edges, base sampled {}",
                metrics.g1_edges, base.g1_edges
            ));
        }
        let g1_delta = (transformed_g1 - base_g1).abs();
        if g1_delta > G1_TOLERANCE_RADIANS {
            return Err(format!(
                "{label}: analytic G1 max {:.6} deg deviates {:.3e} rad from base {:.6} deg",
                transformed_g1.to_degrees(),
                g1_delta,
                base_g1.to_degrees()
            ));
        }
    }
    Ok(())
}

type CaseBuilder = fn() -> Result<Solid, String>;

#[test]
fn metamorphic_invariance_over_representative_cases() {
    let cases: [(&str, CaseBuilder); 4] = [
        ("coplanar_box_union", coplanar_boolean),
        ("cylinder_box_cut", cylinder_box_boolean),
        ("curved_wavy_block_cut", curved_boolean),
        ("vertex_blend_5_5_5", vertex_blend),
    ];
    for (name, build) in cases {
        let solid = build().unwrap_or_else(|error| panic!("{name}: {error}"));
        check_case(name, &solid).unwrap_or_else(|error| panic!("{error}"));
    }
}
