//! Suite B: analytic and curved surface intersections.

use super::super::check::{
    PLANAR_TOL, assert_valid_solid, cuboid, cylinder_x, cylinder_z, describe_error,
    external_corpus_skip, skip,
};
use crate::BenchCase;
use crate::Suite;
use std::f64::consts::PI;
use std::result::Result;
use truck_craft_modeling::*;
use truck_craft_solid::{and, or};

macro_rules! tangent_case {
    ($name:literal, $description:literal, $offset:expr) => {
        BenchCase {
            id: concat!("b/", $name),
            suite: Suite::B,
            description: $description,
            run: || cylinder_plane_grazing($offset),
        }
    };
}

/// Returns all Suite B cases.
pub fn cases() -> Vec<BenchCase> {
    vec![
        BenchCase {
            id: "b/cylinder_cylinder_tee_intersection",
            suite: Suite::B,
            description: "perpendicular equal cylinders: Steinmetz intersection volume",
            run: cylinder_tee_intersection,
        },
        BenchCase {
            id: "b/cylinder_cylinder_tee_union",
            suite: Suite::B,
            description: "perpendicular equal cylinders: union volume",
            run: cylinder_tee_union,
        },
        BenchCase {
            id: "b/cylinder_through_plate_intersection",
            suite: Suite::B,
            description: "cylinder intersecting a plate larger than its radius",
            run: cylinder_plate_intersection,
        },
        BenchCase {
            id: "b/ssi_corpus_external",
            suite: Suite::B,
            description: "jyviko/ssi-corpus ground truth requiring a compatible SSI runner",
            run: ssi_corpus_external,
        },
        BenchCase {
            id: "b/brep_bench_curved_chamfer_external",
            suite: Suite::B,
            description: "curved chamfer and saddle fillet cases from brep-bench",
            run: || external_corpus_skip("brep-bench curved cases"),
        },
        tangent_case!(
            "tangent_cylinder_090",
            "cylinder-plane grazing intersection at offset 0.90",
            0.90
        ),
        tangent_case!(
            "tangent_cylinder_099",
            "cylinder-plane grazing intersection at offset 0.99",
            0.99
        ),
        tangent_case!(
            "tangent_cylinder_0999",
            "cylinder-plane grazing intersection at offset 0.999",
            0.999
        ),
        tangent_case!(
            "tangent_cylinder_09999",
            "cylinder-plane grazing intersection at offset 0.9999",
            0.9999
        ),
        tangent_case!(
            "tangent_cylinder_10000",
            "exact cylinder-plane tangency at offset 1.0",
            1.0
        ),
        tangent_case!(
            "tangent_cylinder_10001",
            "disjoint cylinder-plane near miss at offset 1.0001",
            1.0001
        ),
        tangent_case!(
            "tangent_cylinder_1001",
            "disjoint cylinder-plane near miss at offset 1.001",
            1.001
        ),
        tangent_case!(
            "tangent_cylinder_101",
            "disjoint cylinder-plane near miss at offset 1.01",
            1.01
        ),
    ]
}

fn cylinder_plane_grazing(offset: f64) -> Result<(), String> {
    let cylinder = cylinder_z(0.0, 0.0, 0.0, 1.0, 2.0, 64)?;
    let half_space = cuboid([-2.0, offset, -0.1], [2.0, 1.2, 2.1]);
    let result = and(&cylinder, &half_space, PLANAR_TOL);
    if offset >= 1.0 {
        match result {
            Ok(solid) if solid.boundaries().is_empty() => Err(format!(
                "tangent offset {offset:.6} returned Ok with no boundary shells"
            )),
            Ok(_) => Err(format!(
                "zero-volume tangent/near-miss at offset {offset:.6} returned a solid"
            )),
            Err(_) => Ok(()),
        }
    } else {
        let solid = result.map_err(|error| {
            format!(
                "grazing intersection at offset {offset:.6} failed: {}",
                describe_error(&error)
            )
        })?;
        let cap_area = offset.acos() - offset * (1.0 - offset * offset).sqrt();
        assert_valid_solid(
            &format!("grazing cylinder-plane offset {offset:.6}"),
            &solid,
            cap_area * 2.0,
            0.05,
            0.002,
        )
    }
}

fn ssi_corpus_external() -> Result<(), String> {
    let corpus = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("corpus")
        .join("ssi-corpus")
        .join("cases")
        .join("data");
    if corpus.is_dir() {
        skip(
            "119 SSI ground-truth inputs are present, but truck-craft has no standalone SSI runner; no engine verdict was produced",
        )
    } else {
        external_corpus_skip("jyviko/ssi-corpus")
    }
}

fn tee_volume(radius: f64, height: f64) -> f64 {
    PI * radius * radius * height
}

fn steinmetz_volume(radius: f64) -> f64 {
    16.0 * radius.powi(3) / 3.0
}

fn tee_solids() -> Result<(Solid, Solid), String> {
    let vertical = cylinder_z(0.0, 0.0, 0.0, 2.0, 10.0, 8)?;
    let horizontal = cylinder_x(-5.0, 0.0, 5.0, 2.0, 10.0, 8)?;
    Ok((vertical, horizontal))
}

fn cylinder_tee_intersection() -> Result<(), String> {
    let (vertical, horizontal) = tee_solids()?;
    let result = and(&vertical, &horizontal, PLANAR_TOL)
        .map_err(|error| format!("tee intersection failed: {}", describe_error(&error)))?;
    assert_valid_solid(
        "tee intersection",
        &result,
        steinmetz_volume(2.0),
        5.0e-3,
        0.005,
    )
}

fn cylinder_tee_union() -> Result<(), String> {
    let (vertical, horizontal) = tee_solids()?;
    let expected = 2.0 * tee_volume(2.0, 10.0) - steinmetz_volume(2.0);
    let result = or(&vertical, &horizontal, PLANAR_TOL)
        .map_err(|error| format!("tee union failed: {}", describe_error(&error)))?;
    assert_valid_solid("tee union", &result, expected, 5.0e-3, 0.005)
}

fn cylinder_plate_intersection() -> Result<(), String> {
    let cylinder = cylinder_z(0.0, 0.0, 2.0, 3.0, 8.0, 8)?;
    let plate = cuboid([-4.0, -4.0, 0.0], [4.0, 4.0, 10.0]);
    let expected = PI * 3.0 * 3.0 * 8.0;
    let result = and(&cylinder, &plate, PLANAR_TOL).map_err(|error| {
        format!(
            "cylinder-plate intersection failed: {}",
            describe_error(&error)
        )
    })?;
    assert_valid_solid(
        "cylinder-plate intersection",
        &result,
        expected,
        5.0e-3,
        0.01,
    )
}
