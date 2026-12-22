use crate::OracleRecord;
use crate::step_load::load_step_bodies;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use truck_craft_meshing::prelude::*;
use truck_craft_verify::{TriangleMesh, antipodal_winding_report};

/// Relative volume limit for agreeing with the SolidCraft reference.
const AGREEMENT_LIMIT: f64 = 1.0e-3;

/// Wider limit under which monotone order-2 Gmsh convergence is a
/// discretization warning instead of a failure.
const DISCRETIZATION_LIMIT: f64 = 2.5e-3;

/// Gmsh curvature-adaptive mesh sizing (elements per `2 pi` curvature radius).
const CURVATURE_ELEMENTS: usize = 12;

fn guarded_oracle(oracle: &str, step: &str, run: impl FnOnce() -> OracleRecord) -> OracleRecord {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
        Ok(record) => record,
        Err(payload) => {
            let message = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| {
                    payload
                        .downcast_ref::<&str>()
                        .map(|text| (*text).to_owned())
                })
                .unwrap_or_else(|| "non-string panic payload".to_owned());
            failed(
                oracle,
                step,
                &format!("[ORACLE_PANIC] oracle panicked: {message}"),
            )
        }
    }
}

pub(super) fn run(step_files: &[String]) -> Vec<OracleRecord> {
    step_files
        .iter()
        .flat_map(|step| {
            let solidcraft_record = guarded_oracle("solidcraft-cli", step, || solidcraft(step));
            let mut gmsh_linear_record =
                guarded_oracle("wsl-gmsh-linear", step, || gmsh(step, 1, false));
            let mut gmsh_order2_record =
                guarded_oracle("wsl-gmsh-order2", step, || gmsh(step, 2, false));
            compare_volumes(&solidcraft_record, &mut gmsh_linear_record, "linear");
            compare_volumes(&solidcraft_record, &mut gmsh_order2_record, "order-2");
            if let (Some(reference), Some(linear), Some(order2)) = (
                solidcraft_record.volume,
                gmsh_linear_record.volume,
                gmsh_order2_record.volume,
            ) {
                let linear_delta = relative_delta(reference, linear);
                let order2_delta = relative_delta(reference, order2);
                if order2_delta > AGREEMENT_LIMIT && order2_delta >= linear_delta {
                    // Curved faces need curvature-driven sizing before the
                    // order-2 result can be classified as discretization.
                    let refined = guarded_oracle("wsl-gmsh-order2", step, || gmsh(step, 2, true));
                    if let Some(refined_volume) = refined.volume
                        && relative_delta(reference, refined_volume) < order2_delta
                    {
                        gmsh_order2_record = refined;
                        gmsh_order2_record
                            .detail
                            .push_str("; curvature-adaptive retry improved the order-2 volume");
                        compare_volumes(&solidcraft_record, &mut gmsh_order2_record, "order-2");
                    }
                }
                classify_gmsh(
                    reference,
                    linear_delta,
                    gmsh_order2_record
                        .volume
                        .map(|v| relative_delta(reference, v)),
                    &mut gmsh_linear_record,
                    &mut gmsh_order2_record,
                );
            }
            let winding_record = guarded_oracle("antipodal-gwn", step, || antipodal_winding(step));
            [
                solidcraft_record,
                gmsh_linear_record,
                gmsh_order2_record,
                winding_record,
            ]
        })
        .collect()
}

fn relative_delta(reference: f64, sample: f64) -> f64 {
    (reference - sample).abs() / reference.abs().max(sample.abs()).max(f64::MIN_POSITIVE)
}

/// Classifies Gmsh volumes as agreement, curved-surface discretization
/// warning, or failure without touching the SolidCraft outcome.
fn classify_gmsh(
    reference: f64,
    linear_delta: f64,
    order2_delta: Option<f64>,
    linear_record: &mut OracleRecord,
    order2_record: &mut OracleRecord,
) {
    let Some(order2_delta) = order2_delta else {
        order2_record.outcome = "fail".to_owned();
        order2_record
            .detail
            .insert_str(0, "[NO_TETRAHEDRAL_VOLUME] ");
        return;
    };
    if order2_delta <= AGREEMENT_LIMIT {
        order2_record.detail.push_str(&format!(
            "; [AGREE] order-2 relative_delta={order2_delta:.3e} <= {AGREEMENT_LIMIT:.3e}"
        ));
    } else if order2_delta < linear_delta && order2_delta <= DISCRETIZATION_LIMIT {
        order2_record.outcome = "warning".to_owned();
        order2_record.detail.push_str(&format!(
            "; [DISCRETIZATION] curved-surface warning: order-2 relative_delta={order2_delta:.3e} improves on linear {linear_delta:.3e} and stays <= {DISCRETIZATION_LIMIT:.3e} (SolidCraft={reference:.9} mm^3)"
        ));
    } else {
        order2_record.outcome = "fail".to_owned();
        order2_record.detail.push_str(&format!(
            "; [DISCRETIZATION_DELTA] order-2 relative_delta={order2_delta:.3e} is not monotone convergence from linear {linear_delta:.3e}"
        ));
    }
    if linear_delta > AGREEMENT_LIMIT {
        linear_record.detail.push_str(&format!(
            "; [DISCRETIZATION] linear relative_delta={linear_delta:.3e} > {AGREEMENT_LIMIT:.3e}"
        ));
    }
}

/// Re-imports the exported STEP and runs the Antipodal generalized winding
/// number probes on its tessellation. This is an independent check of the
/// written file, not of the in-memory Builder solid.
fn antipodal_winding(step: &str) -> OracleRecord {
    let input = Path::new(step);
    if !input.is_file() {
        return skipped("antipodal-gwn", step, "STEP input file does not exist");
    }
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        antipodal_winding_inner(input)
    }));
    match outcome {
        Ok(Ok(record)) => record,
        Ok(Err(error)) => failed("antipodal-gwn", step, &error),
        Err(payload) => {
            let message = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| {
                    payload
                        .downcast_ref::<&str>()
                        .map(|text| (*text).to_owned())
                })
                .unwrap_or_else(|| "non-string panic payload".to_owned());
            failed(
                "antipodal-gwn",
                step,
                &format!("[ORACLE_PANIC] STEP re-import/tessellation panicked: {message}"),
            )
        }
    }
}

fn antipodal_winding_inner(input: &Path) -> Result<OracleRecord, String> {
    let step = input.to_string_lossy().into_owned();
    let solids = load_step_bodies(input)
        .map_err(|error| format!("[BROKEN_STEP] STEP re-import failed: {error}"))?;
    let diagonal = solids
        .iter()
        .map(crate::check::solid_extent)
        .fold(0.0_f64, f64::max);
    let tolerance = truck_craft_verify::scale_relative_tolerance(diagonal);
    let mesh = merged_triangle_mesh(&solids, tolerance)?;
    let report = antipodal_winding_report(&mesh, 0.0, 256);
    let detail = format!(
        "Antipodal GWN on re-imported STEP at scale-relative chord {tolerance:.3e} mm (extent {diagonal:.3e} mm): triangles={}, sampled_faces={}, min_w={:.6}, max_w={:.6}, integer_defect={:.3e}, pair_jump_defect={:.3e}, flipped={}, open={}, nested={}",
        mesh.triangles.len(),
        report.sampled_faces,
        report.min_winding,
        report.max_winding,
        report.max_integer_defect,
        report.max_pair_jump_defect,
        report.flipped_samples,
        report.open_samples,
        report.nested_samples,
    );
    Ok(OracleRecord {
        oracle: "antipodal-gwn".to_owned(),
        input: Some(step),
        outcome: if report.is_consistent(0.05) {
            "pass"
        } else {
            "fail"
        }
        .to_owned(),
        detail,
        volume: None,
        watertight: None,
    })
}

/// Tessellates every solid body into one position-indexed triangle mesh.
fn merged_triangle_mesh(
    solids: &[truck_craft_modeling::Solid],
    tolerance: f64,
) -> Result<TriangleMesh, String> {
    let mut mesh = TriangleMesh::default();
    for solid in solids {
        let polygon = solid.triangulation(tolerance).to_polygon();
        let offset = mesh.vertices.len();
        mesh.vertices.extend(
            polygon
                .positions()
                .iter()
                .map(|point| [point.x, point.y, point.z]),
        );
        mesh.triangles.extend(
            polygon
                .faces()
                .triangle_iter()
                .map(|triangle| triangle.map(|vertex| vertex.pos + offset)),
        );
    }
    if mesh.triangles.is_empty() {
        Err("[BROKEN_STEP] re-imported STEP tessellated to no triangles".to_owned())
    } else {
        Ok(mesh)
    }
}

fn solidcraft(step: &str) -> OracleRecord {
    let input = Path::new(step);
    if !input.is_file() {
        return skipped("solidcraft-cli", step, "STEP input file does not exist");
    }
    let Some(executable) = find_program("solidcraft-cli") else {
        return skipped("solidcraft-cli", step, "solidcraft-cli is not on PATH");
    };
    let temporary_directory = match tempfile::tempdir() {
        Ok(directory) => directory,
        Err(error) => {
            return failed(
                "solidcraft-cli",
                step,
                &format!("could not create temporary directory: {error}"),
            );
        }
    };
    let report = temporary_directory.path().join("solidcraft-report.json");
    let output = Command::new(executable)
        .args(["eval", "--in"])
        .arg(input)
        .arg("--json-out")
        .arg(&report)
        .output();
    match output {
        Ok(output) if output.status.success() => match fs::read_to_string(&report)
            .map_err(|error| format!("could not read measurement report: {error}"))
            .and_then(|text| parse_solidcraft_report(&text))
        {
            Ok((volume, watertight, detail)) => OracleRecord {
                oracle: "solidcraft-cli".to_owned(),
                input: Some(step.to_owned()),
                outcome: if watertight { "pass" } else { "fail" }.to_owned(),
                detail: if watertight {
                    format!("STEP import/eval; closed=true; {detail}")
                } else {
                    format!("[BROKEN_SOLID] STEP import/eval; closed=false (open shell); {detail}")
                },
                volume: Some(volume),
                watertight: Some(watertight),
            },
            Err(error) => OracleRecord {
                oracle: "solidcraft-cli".to_owned(),
                input: Some(step.to_owned()),
                outcome: "fail".to_owned(),
                detail: format!("[BROKEN_SOLID] {error}"),
                volume: None,
                watertight: None,
            },
        },
        Ok(output) => OracleRecord {
            oracle: "solidcraft-cli".to_owned(),
            input: Some(step.to_owned()),
            outcome: "fail".to_owned(),
            detail: format!(
                "exit {}; {}",
                output.status,
                truncate(&String::from_utf8_lossy(&output.stderr), 400)
            ),
            volume: None,
            watertight: None,
        },
        Err(error) => skipped(
            "solidcraft-cli",
            step,
            &format!("could not launch: {error}"),
        ),
    }
}

fn gmsh(step: &str, order: u8, curvature_adaptive: bool) -> OracleRecord {
    let input = Path::new(step);
    if !input.is_file() {
        return skipped("wsl-gmsh", step, "STEP input file does not exist");
    }
    let Some(wsl) = find_program("wsl") else {
        return skipped("wsl-gmsh", step, "wsl is not on PATH");
    };
    let input = match wsl_path(&wsl, input) {
        Ok(path) => path,
        Err(reason) => return skipped("wsl-gmsh", step, &reason),
    };
    let temporary_directory = match tempfile::tempdir() {
        Ok(directory) => directory,
        Err(error) => {
            return failed(
                "wsl-gmsh",
                step,
                &format!("could not create temporary directory: {error}"),
            );
        }
    };
    let mesh_windows = temporary_directory.path().join("mesh.msh");
    let mesh_linux = match wsl_path(&wsl, &mesh_windows) {
        Ok(path) => path,
        Err(reason) => return skipped("wsl-gmsh", step, &reason),
    };
    let oracle_name = if order == 2 {
        "wsl-gmsh-order2"
    } else {
        "wsl-gmsh-linear"
    };
    let order_flag = if order == 2 { " -order 2" } else { "" };
    let sizing_flag = if curvature_adaptive {
        format!(" -setnumber Mesh.MeshSizeFromCurvature {CURVATURE_ELEMENTS}")
    } else {
        String::new()
    };
    let command = format!(
        "OMP_NUM_THREADS=4 gmsh {} -3 -format msh2 -o {} -v 0{}{}",
        bash_quote(&input),
        bash_quote(&mesh_linux),
        sizing_flag,
        order_flag
    );
    let output = Command::new(wsl).args(["bash", "-lc", &command]).output();
    match output {
        Ok(output) if output.status.success() => match fs::read_to_string(&mesh_windows) {
            Ok(mesh) => match tetra_volume(&mesh) {
                Ok(volume) => OracleRecord {
                    oracle: oracle_name.to_owned(),
                    input: Some(step.to_owned()),
                    outcome: "pass".to_owned(),
                    detail: format!(
                        "STEP meshed successfully with order {order}; tetrahedral volume approximation"
                    ),
                    volume: Some(volume),
                    watertight: None,
                },
                Err(error) => OracleRecord {
                    oracle: oracle_name.to_owned(),
                    input: Some(step.to_owned()),
                    outcome: "fail".to_owned(),
                    detail: format!("[NO_TETRAHEDRAL_VOLUME] {error}"),
                    volume: None,
                    watertight: None,
                },
            },
            Err(error) => OracleRecord {
                oracle: oracle_name.to_owned(),
                input: Some(step.to_owned()),
                outcome: "fail".to_owned(),
                detail: format!("meshing succeeded but output could not be read: {error}"),
                volume: None,
                watertight: None,
            },
        },
        Ok(output) => OracleRecord {
            oracle: oracle_name.to_owned(),
            input: Some(step.to_owned()),
            outcome: "fail".to_owned(),
            detail: format!(
                "[GMSH_MESHING_FAILED] exit {}; {}",
                output.status,
                truncate(&String::from_utf8_lossy(&output.stderr), 400)
            ),
            volume: None,
            watertight: None,
        },
        Err(error) => skipped(oracle_name, step, &format!("could not launch: {error}")),
    }
}

fn wsl_path(wsl: &Path, path: &Path) -> Result<String, String> {
    let path = path.to_string_lossy().replace('\\', "/");
    let output = Command::new(wsl)
        .arg("wslpath")
        .arg("-a")
        .arg(path)
        .output()
        .map_err(|error| format!("could not run wslpath: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "wslpath failed: {}",
            truncate(&String::from_utf8_lossy(&output.stderr), 240)
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn find_program(name: &str) -> Option<PathBuf> {
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|directory| directory.join(name))
        .find(|path| path.is_file())
        .or_else(|| {
            std::env::split_paths(&std::env::var_os("PATH")?)
                .flat_map(|directory| {
                    [".exe", ".cmd", ".bat"]
                        .map(|extension| directory.join(format!("{name}{extension}")))
                })
                .find(|path| path.is_file())
        })
}

fn bash_quote(argument: &str) -> String {
    format!("'{}'", argument.replace('\'', "'\\''"))
}

fn failed(oracle: &str, input: &str, detail: &str) -> OracleRecord {
    OracleRecord {
        oracle: oracle.to_owned(),
        input: Some(input.to_owned()),
        outcome: "fail".to_owned(),
        detail: detail.to_owned(),
        volume: None,
        watertight: None,
    }
}

fn skipped(oracle: &str, input: &str, detail: &str) -> OracleRecord {
    OracleRecord {
        oracle: oracle.to_owned(),
        input: Some(input.to_owned()),
        outcome: "skip".to_owned(),
        detail: detail.to_owned(),
        volume: None,
        watertight: None,
    }
}

fn truncate(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

fn tetra_volume(mesh: &str) -> Result<f64, String> {
    let lines: Vec<_> = mesh.lines().map(str::trim).collect();
    let node_start = lines
        .iter()
        .position(|line| *line == "$Nodes")
        .ok_or("MSH output has no $Nodes section")?;
    let node_count: usize = lines
        .get(node_start + 1)
        .ok_or("MSH $Nodes count is missing")?
        .parse()
        .map_err(|_| "MSH $Nodes count is invalid")?;
    let nodes: std::collections::BTreeMap<usize, [f64; 3]> = lines
        .iter()
        .skip(node_start + 2)
        .take(node_count)
        .map(|line| {
            let fields: Vec<_> = line.split_whitespace().collect();
            if fields.len() < 4 {
                return Err("MSH node row is incomplete".to_owned());
            }
            let id = fields[0]
                .parse()
                .map_err(|_| "MSH node ID is invalid".to_owned())?;
            let point = [fields[1], fields[2], fields[3]].map(|value| {
                value
                    .parse::<f64>()
                    .map_err(|_| "MSH node coordinate is invalid".to_owned())
            });
            Ok((
                id,
                [point[0].clone()?, point[1].clone()?, point[2].clone()?],
            ))
        })
        .collect::<Result<_, String>>()?;
    let element_start = lines
        .iter()
        .position(|line| *line == "$Elements")
        .ok_or("MSH output has no $Elements section")?;
    let element_count: usize = lines
        .get(element_start + 1)
        .ok_or("MSH $Elements count is missing")?
        .parse()
        .map_err(|_| "MSH $Elements count is invalid")?;
    let volume = lines
        .iter()
        .skip(element_start + 2)
        .take(element_count)
        .filter_map(|line| {
            let fields: Vec<_> = line.split_whitespace().collect();
            if fields.len() < 2 {
                return None;
            }
            let element_type = fields[1].parse::<usize>().ok()?;
            matches!(element_type, 4 | 11).then_some(fields)
        })
        .try_fold(0.0, |sum, fields| {
            if fields.len() < 3 {
                return Err("MSH element row is incomplete".to_owned());
            }
            let element_type: usize = fields[1]
                .parse()
                .map_err(|_| "MSH element type is invalid".to_owned())?;
            let tag_count: usize = fields[2]
                .parse()
                .map_err(|_| "MSH tetrahedron tag count is invalid".to_owned())?;
            let first_node = 3 + tag_count;
            let node_count = if element_type == 11 { 10 } else { 4 };
            if fields.len() < first_node + node_count {
                return Err("MSH tetrahedron connectivity is incomplete".to_owned());
            }
            let ids: Vec<usize> = fields[first_node..first_node + node_count]
                .iter()
                .map(|id| {
                    id.parse()
                        .map_err(|_| "MSH tetrahedron node ID is invalid".to_owned())
                })
                .collect::<Result<_, String>>()?;
            let coordinates: Vec<_> = ids
                .iter()
                .map(|id| {
                    nodes
                        .get(id)
                        .copied()
                        .ok_or("MSH tetrahedron references an unknown node")
                })
                .collect::<Result<_, _>>()?;
            let volume = if element_type == 4 {
                tetra_linear_volume(
                    coordinates[0],
                    coordinates[1],
                    coordinates[2],
                    coordinates[3],
                )
            } else {
                tetra_quadratic_volume(&coordinates)?
            };
            Ok::<_, String>(sum + volume)
        })?;
    if volume.is_finite() && volume > 0.0 {
        Ok(volume)
    } else {
        Err("MSH output contains no positive tetrahedral volume".to_owned())
    }
}

fn tetra_linear_volume(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    let ab = subtract(b, a);
    let ac = subtract(c, a);
    let ad = subtract(d, a);
    let determinant = ab[0] * (ac[1] * ad[2] - ac[2] * ad[1])
        - ab[1] * (ac[0] * ad[2] - ac[2] * ad[0])
        + ab[2] * (ac[0] * ad[1] - ac[1] * ad[0]);
    determinant.abs() / 6.0
}

fn tetra_quadratic_volume(nodes: &[[f64; 3]]) -> Result<f64, String> {
    let [a, b, c, d, ab, bc, ca, ad, bd, cd]: [[f64; 3]; 10] = nodes
        .to_vec()
        .try_into()
        .map_err(|_| "second-order tetrahedron needs 10 nodes")?;
    let corner_tetrahedra = [
        [a, ab, ca, ad],
        [ab, b, bc, bd],
        [ca, bc, c, cd],
        [ad, bd, cd, d],
        [ab, ca, ad, cd],
        [ab, ca, bc, cd],
        [ab, ad, bd, cd],
        [ab, bc, bd, cd],
    ];
    Ok(corner_tetrahedra
        .into_iter()
        .map(|[a, b, c, d]| tetra_linear_volume(a, b, c, d))
        .sum())
}

fn subtract(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [left[0] - right[0], left[1] - right[1], left[2] - right[2]]
}

fn parse_solidcraft_report(report: &str) -> Result<(f64, bool, String), String> {
    let json: serde_json::Value = serde_json::from_str(report)
        .map_err(|error| format!("SolidCraft measurement JSON is invalid: {error}"))?;
    let bodies = json["bodies"]
        .as_array()
        .filter(|bodies| !bodies.is_empty())
        .ok_or_else(|| "SolidCraft report has no measured bodies".to_owned())?;
    let watertight = bodies
        .iter()
        .all(|body| body["closed"].as_bool() == Some(true));
    let volume = json["total"]["volume_mm3"]
        .as_f64()
        .filter(|volume| volume.is_finite() && *volume > 0.0)
        .ok_or_else(|| "SolidCraft report has no positive finite total volume_mm3".to_owned())?;
    let topology = bodies
        .iter()
        .map(|body| {
            format!(
                "V={} E={} F={}",
                body["vertices"].as_u64().unwrap_or_default(),
                body["edges"].as_u64().unwrap_or_default(),
                body["faces"].as_u64().unwrap_or_default()
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    Ok((
        volume,
        watertight,
        format!("volume={volume:.9} mm^3; {topology}"),
    ))
}

fn compare_volumes(solidcraft: &OracleRecord, gmsh: &mut OracleRecord, order: &str) {
    if let (Some(solidcraft_volume), Some(gmsh_volume)) = (solidcraft.volume, gmsh.volume) {
        let relative_delta = relative_delta(solidcraft_volume, gmsh_volume);
        let agrees = relative_delta <= AGREEMENT_LIMIT;
        let result = if agrees {
            "agree"
        } else {
            "DISCRETIZATION_DELTA"
        };
        let note = format!(
            "{order} mesh volume comparison: SolidCraft={solidcraft_volume:.9} mm^3, Gmsh={gmsh_volume:.9} mm^3, relative_delta={relative_delta:.3e} ({result}; strict limit {AGREEMENT_LIMIT:.3e}); SolidCraft outcome retained independently"
        );
        gmsh.detail.push_str("; ");
        gmsh.detail.push_str(&note);
        if !agrees {
            gmsh.detail
                .push_str("; requires order comparison before classification");
        }
    }
}
