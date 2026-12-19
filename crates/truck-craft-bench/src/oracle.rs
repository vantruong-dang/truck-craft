use crate::OracleRecord;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

pub(super) fn run(step_files: &[String]) -> Vec<OracleRecord> {
    step_files
        .iter()
        .flat_map(|step| {
            let mut solidcraft_record = solidcraft(step);
            let mut gmsh_linear_record = gmsh(step, 1);
            let mut gmsh_order2_record = gmsh(step, 2);
            compare_volumes(&mut solidcraft_record, &mut gmsh_linear_record);
            compare_volumes(&mut solidcraft_record, &mut gmsh_order2_record);
            [solidcraft_record, gmsh_linear_record, gmsh_order2_record]
        })
        .collect()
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
                detail: format!("STEP import/eval; closed={watertight}; {detail}"),
                volume: Some(volume),
                watertight: Some(watertight),
            },
            Err(error) => OracleRecord {
                oracle: "solidcraft-cli".to_owned(),
                input: Some(step.to_owned()),
                outcome: "fail".to_owned(),
                detail: error,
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

fn gmsh(step: &str, order: u8) -> OracleRecord {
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
    let command = format!(
        "OMP_NUM_THREADS=4 gmsh {} -3 -format msh2 -o {} -v 0{}",
        bash_quote(&input),
        bash_quote(&mesh_linux),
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
                    detail: error,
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
                "exit {}; {}",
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
            matches!(fields.get(1)?.parse::<usize>().ok()?, 4 | 11).then_some(fields)
        })
        .try_fold(0.0, |sum, fields| {
            let element_type: usize = fields
                .get(1)
                .ok_or("MSH element type is missing")?
                .parse()
                .map_err(|_| "MSH element type is invalid")?;
            let tag_count: usize = fields
                .get(2)
                .ok_or("MSH tetrahedron tags are missing")?
                .parse()
                .map_err(|_| "MSH tetrahedron tag count is invalid")?;
            let first_node = 3 + tag_count;
            let node_count = if element_type == 11 { 10 } else { 4 };
            let ids: Vec<usize> = fields
                .get(first_node..first_node + node_count)
                .ok_or("MSH tetrahedron connectivity is incomplete")?
                .iter()
                .map(|id| id.parse().map_err(|_| "MSH tetrahedron node ID is invalid"))
                .collect::<Result<_, _>>()?;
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
                    *coordinates
                        .first()
                        .ok_or("MSH tetrahedron is missing node 1")?,
                    *coordinates
                        .get(1)
                        .ok_or("MSH tetrahedron is missing node 2")?,
                    *coordinates
                        .get(2)
                        .ok_or("MSH tetrahedron is missing node 3")?,
                    *coordinates
                        .get(3)
                        .ok_or("MSH tetrahedron is missing node 4")?,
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

fn compare_volumes(solidcraft: &mut OracleRecord, gmsh: &mut OracleRecord) {
    if let (Some(solidcraft_volume), Some(gmsh_volume)) = (solidcraft.volume, gmsh.volume) {
        let relative_delta = (solidcraft_volume - gmsh_volume).abs()
            / solidcraft_volume
                .abs()
                .max(gmsh_volume.abs())
                .max(f64::MIN_POSITIVE);
        let agrees = relative_delta <= 1.0e-3;
        let result = if agrees { "agree" } else { "DISAGREE" };
        let note = format!(
            "volume comparison: SolidCraft={solidcraft_volume:.9} mm^3, Gmsh={gmsh_volume:.9} mm^3, relative_delta={relative_delta:.3e} ({result}; limit 1.000e-3)"
        );
        solidcraft.detail.push_str("; ");
        solidcraft.detail.push_str(&note);
        gmsh.detail.push_str("; ");
        gmsh.detail.push_str(&note);
        if !agrees {
            solidcraft.outcome = "fail".to_owned();
            gmsh.outcome = "fail".to_owned();
        }
    }
}
