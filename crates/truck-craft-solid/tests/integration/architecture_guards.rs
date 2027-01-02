//! Architecture and historic-regression guards for the solid kernel.
//!
//! The static guards lock invariants that are easy to undo by accident:
//! tolerance layering, source hygiene, deterministic topology collection,
//! the TCB/license boundary, and fail-closed public entry points. Each
//! behavioral guard names the commit or issue that introduced the bug it
//! prevents from returning.

use std::collections::HashSet;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::ShapeOpsError;
use truck_craft_topology::shell::ShellCondition;

const TOL: f64 = 0.05;

const DEBUG_PRINT_ALLOWLIST: &[&str] = &[
    // Public T-mesh diagnostic printer.
    "truck-craft-geometry/src/t_spline/t_mesh/ops.rs",
    // Deliberate `MT_*` debug lenses.
    "truck-craft-modeling/src/geometry/curve.rs",
    "truck-craft-modeling/src/geometry/domain_projection.rs",
    "truck-craft-fillet/src/edge_select.rs",
    "truck-craft-fillet/src/topology.rs",
];

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("truck-craft-solid lives under crates/")
        .to_path_buf()
}

fn crates_root() -> PathBuf {
    workspace_root().join("crates")
}

fn resolve_workspace(relative: &str) -> PathBuf {
    let direct = workspace_root().join(relative);
    if direct.exists() {
        direct
    } else {
        crates_root().join(relative)
    }
}

fn read_workspace(relative: &str) -> String {
    let path = resolve_workspace(relative);
    fs::read_to_string(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()))
}

fn relative_workspace_path(path: &Path) -> String {
    path.strip_prefix(crates_root())
        .or_else(|_| path.strip_prefix(workspace_root()))
        .expect("source path is under the workspace root")
        .to_string_lossy()
        .replace('\\', "/")
}

fn rust_files(root: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(directory) = stack.pop() {
        let entries = fs::read_dir(&directory)
            .unwrap_or_else(|error| panic!("read directory {}: {error}", directory.display()));
        for entry in entries {
            let path = entry.expect("directory entry").path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|extension| extension == "rs") {
                files.push(path);
            }
        }
    }
    files.sort();
    files
}

fn strip_line_comment(line: &str) -> &str {
    line.split_once("//").map_or(line, |(code, _comment)| code)
}

fn is_test_source(relative: &str) -> bool {
    relative.ends_with("tests.rs")
        || relative.ends_with("_tests.rs")
        || relative.contains("/tests/")
}

fn has_ident_call(line: &str, ident: &str, suffix: &str) -> bool {
    line.match_indices(ident).any(|(start, _)| {
        let before = line[..start].chars().next_back();
        let after = start + ident.len();
        let boundary =
            before.is_none_or(|character| !(character.is_alphanumeric() || character == '_'));
        boundary && line[after..].starts_with(suffix)
    })
}

fn iterates_in_for(line: &str, ident: &str) -> bool {
    line.split_once(" in ").is_some_and(|(_, tail)| {
        let tail = tail.trim_start();
        let tail = tail.strip_prefix('&').unwrap_or(tail).trim_start();
        tail.strip_prefix(ident).is_some_and(|after| {
            after
                .chars()
                .next()
                .is_none_or(|character| !(character.is_alphanumeric() || character == '_'))
        })
    })
}

fn declared_collection_names(source: &str, type_name: &str) -> Vec<String> {
    let mut names = Vec::new();
    let needle = format!("{type_name}<");
    for line in source.lines() {
        let code = strip_line_comment(line);
        for (index, _) in code.match_indices(&needle) {
            let prefix = code[..index].trim_end();
            let Some((binding, annotation)) = prefix.rsplit_once(':') else {
                continue;
            };
            let annotation = annotation.trim();
            let annotation = annotation
                .strip_prefix('&')
                .unwrap_or(annotation)
                .trim_start();
            let annotation = annotation
                .strip_prefix("mut")
                .and_then(|rest| {
                    rest.chars()
                        .next()
                        .is_none_or(char::is_whitespace)
                        .then_some(rest)
                })
                .unwrap_or(annotation)
                .trim();
            if !annotation.is_empty() {
                continue;
            }
            let identifier: String = binding
                .trim_end()
                .chars()
                .rev()
                .take_while(|character| character.is_alphanumeric() || *character == '_')
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            if !identifier.is_empty() && !names.contains(&identifier) {
                names.push(identifier);
            }
        }
    }
    names
}

fn crate_sources(crate_name: &str) -> Vec<(String, String)> {
    let root = crates_root().join(crate_name).join("src");
    rust_files(&root)
        .into_iter()
        .map(|path| {
            let relative = relative_workspace_path(&path);
            let source = fs::read_to_string(&path)
                .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
            (relative, source)
        })
        .collect()
}

/// Hygiene guard: no leftover debug prints or temporary `TCM_*` switches in
/// core `src/`.
#[test]
fn core_sources_stay_free_of_debug_prints_and_tcm_switches() {
    for crate_name in [
        "truck-craft-geometry",
        "truck-craft-modeling",
        "truck-craft-solid",
        "truck-craft-fillet",
    ] {
        for (relative, source) in crate_sources(crate_name) {
            for (index, raw_line) in source.lines().enumerate() {
                let line_number = index + 1;
                assert!(
                    !raw_line.contains("TCM_"),
                    "{relative}:{line_number}: temporary `TCM_*` switch found"
                );
                let code = strip_line_comment(raw_line);
                assert!(
                    !code.contains("dbg!"),
                    "{relative}:{line_number}: `dbg!` left in core source"
                );
                if code.contains("println!") || code.contains("eprintln!") {
                    let test_source = is_test_source(&relative);
                    let allowlisted = DEBUG_PRINT_ALLOWLIST.iter().any(|allowed| {
                        relative == *allowed
                            && (*allowed == "truck-craft-geometry/src/t_spline/t_mesh/ops.rs"
                                || source.contains("MT_"))
                    });
                    assert!(
                        test_source || allowlisted,
                        "{relative}:{line_number}: unguarded print macro in core source"
                    );
                }
            }
        }
    }
}

/// Tolerance-isolation guard: the caller Boolean tolerance must stay in the
/// marching layer; coplanar imprint and `coplanar()` receive `ToleranceLayers`.
#[test]
fn coplanar_stages_receive_tolerance_layers_not_caller_tolerance() {
    let classic = read_workspace("truck-craft-solid/src/transversal/classic/mod.rs");
    assert!(
        classic.contains("let layers = coplanar::tolerance_layers(shell0, shell1, tol);"),
        "classic pipeline must build `ToleranceLayers` from the caller tolerance"
    );
    assert!(
        classic.contains("let tol = layers.marching_tol;"),
        "marching stages must consume the marching layer around"
    );
    assert!(
        classic.contains("coplanar::imprint(shell0, shell1, layers.coplanar_eps)"),
        "`coplanar::imprint` must receive `layers.coplanar_eps`"
    );
    assert!(
        classic.contains("flat.then_some(layers.coplanar_eps),"),
        "coplanar `coplanar()` calls inside the loops store must receive `layers.coplanar_eps`"
    );
    assert!(
        !classic.contains("coplanar::imprint(shell0, shell1, tol)"),
        "raw caller `tol` must never reach `coplanar::imprint`"
    );
    assert!(
        !classic.contains("coplanar::imprint(shell1, shell0, tol)"),
        "raw caller `tol` must never reach `coplanar::imprint`"
    );
    let coplanar = read_workspace("truck-craft-solid/src/transversal/classic/coplanar/mod.rs");
    assert!(
        coplanar.contains("coplanar_eps: 1.0e-12 * scale,"),
        "coplanar epsilon must remain scale-aware and separate from marching tolerance"
    );
    assert!(
        coplanar.contains("local_tol: 1.0e-10 * scale,"),
        "local sewing tolerance must remain a distinct layer"
    );
}

/// Determinism guard: topology-producing paths avoid unordered collection
/// iteration and only use ordered rayon collects.
#[test]
fn topology_paths_use_deterministic_collections_and_ordered_parallel_collects() {
    let classic_root = "truck-craft-solid/src/transversal/classic/";
    let topology_prefixes = [
        classic_root,
        "truck-craft-solid/src/transversal/polyline_construction/",
        "truck-craft-modeling/src/geometry/",
        "truck-craft-fillet/src/",
    ];
    for crate_name in [
        "truck-craft-geometry",
        "truck-craft-modeling",
        "truck-craft-solid",
        "truck-craft-fillet",
    ] {
        for (relative, source) in crate_sources(crate_name) {
            if !topology_prefixes
                .iter()
                .any(|prefix| relative.starts_with(prefix))
            {
                continue;
            }
            if relative.starts_with(classic_root) {
                assert!(
                    !source.contains("std::collections::HashMap"),
                    "{relative}: classic topology code must use `rustc_hash::FxHashMap` or `BTreeMap`, not `std::collections::HashMap`"
                );
                if source.contains("HashMap<") || source.contains("HashMap::") {
                    assert!(
                        source.contains("use rustc_hash::FxHashMap as HashMap;")
                            || source.contains("use std::collections::BTreeMap as HashMap;"),
                        "{relative}: `HashMap` must be a deterministic alias"
                    );
                }
            }
            let lines: Vec<&str> = source.lines().collect();
            for (index, line) in lines.iter().enumerate() {
                if line.contains("par_iter()") || line.contains("into_par_iter()") {
                    let window = lines[index..(index + 16).min(lines.len())].join("\n");
                    assert!(
                        !window.contains("collect::<HashMap")
                            && !window.contains("collect::<HashSet")
                            && !window.contains("collect::<std::collections::HashMap")
                            && !window.contains("collect::<std::collections::HashSet"),
                        "{relative}:{}: parallel collect must target an ordered `Vec`, not a hash collection",
                        index + 1
                    );
                }
            }

            let unordered_hash_map = source.contains("use std::collections::HashMap")
                || source.contains("use std::collections::{")
                    && source.contains("HashMap")
                    && !source.contains("FxHashMap as HashMap")
                || source.contains("use ahash::AHashMap")
                || source.contains("std::collections::HashMap<");
            let unordered_hash_set = source.contains("use std::collections::HashSet")
                || source.contains("use std::collections::{")
                    && source.contains("HashSet")
                    && !source.contains("FxHashSet as HashSet")
                || source.contains("use crate::HashSet")
                || source.contains("use ahash::AHashSet")
                || source.contains("std::collections::HashSet<");
            let mut unordered_names = Vec::new();
            if unordered_hash_map {
                unordered_names.extend(
                    declared_collection_names(&source, "HashMap")
                        .into_iter()
                        .map(|name| (name, "HashMap")),
                );
            }
            if unordered_hash_set {
                unordered_names.extend(
                    declared_collection_names(&source, "HashSet")
                        .into_iter()
                        .map(|name| (name, "HashSet")),
                );
            }
            for (name, type_name) in unordered_names {
                if !source.contains(&format!("{type_name}<")) {
                    continue;
                }
                let suffix = format!("{name}.values().any(");
                let all_suffix = format!("{name}.values().all(");
                for (index, line) in lines.iter().enumerate() {
                    let code = strip_line_comment(line);
                    if code.contains(&suffix) || code.contains(&all_suffix) {
                        // Order-independent membership predicates are allowed.
                        continue;
                    }
                    let iterated = has_ident_call(code, &name, ".iter()")
                        || has_ident_call(code, &name, ".iter_mut()")
                        || has_ident_call(code, &name, ".into_iter()")
                        || has_ident_call(code, &name, ".keys()")
                        || has_ident_call(code, &name, ".values()")
                        || has_ident_call(code, &name, ".drain()")
                        || iterates_in_for(code, &name);
                    assert!(
                        !iterated,
                        "{relative}:{}: unordered `{type_name}` `{name}` is iterated on a topology path",
                        index + 1
                    );
                }
            }
        }
    }
}

/// TCB and license boundary guard.
#[test]
fn tcb_verifier_and_license_boundary_stay_clean_room() {
    for relative in ["LICENSE", "NOTICE", "ATTRIBUTION.md"] {
        let path = workspace_root().join(relative);
        let metadata = fs::metadata(&path)
            .unwrap_or_else(|error| panic!("required license file {}: {error}", path.display()));
        assert!(
            metadata.is_file() && metadata.len() > 0,
            "required license file {relative} must be a non-empty file"
        );
    }
    let candidates = [
        crates_root().join("truck-craft-verify/Cargo.toml"),
        workspace_root().join("truck-craft-verify/Cargo.toml"),
        workspace_root()
            .parent()
            .expect("workspace parent")
            .join("truck-craft-redteam/truck-craft-verify/Cargo.toml"),
    ];
    for path in candidates {
        if path.exists() {
            let manifest = fs::read_to_string(&path)
                .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
            assert!(
                !manifest.contains("truck-craft-solid"),
                "{}: verifier must not depend on `truck-craft-solid`",
                path.display()
            );
            assert!(
                !manifest.contains("truck-craft-fillet"),
                "{}: verifier must not depend on `truck-craft-fillet`",
                path.display()
            );
        }
    }
}

/// Names of functions defined on a line: `fn name`, `pub fn name`,
/// `const fn name`, `async fn name`.
fn fn_definition_names(line: &str) -> Vec<String> {
    let Some((_, tail)) = line.split_once("fn ") else {
        return Vec::new();
    };
    let name: String = tail
        .chars()
        .take_while(|character| character.is_alphanumeric() || *character == '_')
        .collect();
    if name.is_empty() {
        Vec::new()
    } else {
        vec![name]
    }
}

/// Whether a line calls `name` directly: a free call `name(...)`, a method on
/// `self` (`self.name(...)`) or an associated call (`Self::name(...)`).
/// Method calls on other receivers (`self.field.name(...)`) do not count.
fn calls_itself(line: &str, name: &str) -> bool {
    line.match_indices(name).any(|(start, _)| {
        if !line[start + name.len()..].starts_with('(') {
            return false;
        }
        let before = &line[..start];
        match before.chars().next_back() {
            None => true,
            Some(character) if character.is_alphanumeric() || character == '_' => false,
            Some('.') => before[..before.len() - 1].trim_end() == "self",
            Some(':') => {
                before.ends_with("::") && before[..before.len() - 2].trim_end().ends_with("Self")
            }
            Some(_) => true,
        }
    })
}

/// Lines of the body of the function starting at `start`, found by counting
/// braces. Strings containing unbalanced braces can fool the count, so this is
/// deliberately only used to bound a lexical guard.
fn function_body<'a>(lines: &[&'a str], start: usize) -> Vec<&'a str> {
    let mut body = Vec::new();
    let mut depth = 0i32;
    let mut opened = false;
    for line in &lines[start..] {
        for character in line.chars() {
            match character {
                '{' => {
                    depth += 1;
                    opened = true;
                }
                '}' => depth -= 1,
                _ => {}
            }
        }
        body.push(*line);
        if opened && depth <= 0 {
            break;
        }
    }
    body
}

/// Recursive walkers that predate the stack guard and terminate on a
/// well-founded measure rather than a hard depth cap. Each entry names the
/// measure that strictly decreases; a new recursive function must either take a
/// depth/budget parameter or justify an entry here.
const RECURSION_ALLOWLIST: &[(&str, &str)] = &[
    // Recurses only while the `v` division vector grows; every call inserts at
    // least one parameter, so it stops once no interval needs splitting.
    // Rewriting it as an explicit stack is deferred to the watertight
    // tessellation work.
    (
        "truck-craft-geometry/src/decorators/rolling_ball_fillet/algo.rs",
        "parameter_division_v_for_fillet",
    ),
    // `trialis` is decremented on every call and the `trialis == 0` arm returns
    // `None`.
    (
        "truck-craft-geometry/src/nurbs/bspline_curve.rs",
        "sub_cubic_approximation",
    ),
    // `der_order` is decremented on every call and reaches the closed-form arms
    // for 0, 1 and 2.
    (
        "truck-craft-geometry/src/t_spline/t_mesh/basis.rs",
        "basis_function_der",
    ),
    // Each call receives a strictly shorter polygon: the split happens at a
    // repeated vertex, so both halves are shorter than the input.
    (
        "truck-craft-meshing/src/filters/optimizing/mod.rs",
        "split_into_nondegenerate",
    ),
    // Every call peels one hole off the region; the base case is a region with
    // no holes left.
    (
        "truck-craft-solid/src/transversal/classic/planar_faces.rs",
        "split_region",
    ),
    // The interval halves on every call and stops once it is shorter than a
    // quarter of the target.
    (
        "truck-craft-healing/src/naked_edge_weld.rs",
        "segment_bound",
    ),
];

/// Stack-safety guard: directly recursive kernel walkers must carry a
/// depth/budget parameter or check a bounded constant.
///
/// `.cargo/config.toml` caps both the native thread stack and the wasm32 stack
/// at 8 MiB. A recursive descent over a deep BVH, subdivision tree or winding
/// ray set can exhaust that without a single allocation to blame, so the
/// walkers that JCDE tessellation and Antipodal GWN will add are constrained
/// here before they land. Indirect recursion across functions is out of scope
/// for this lexical guard.
#[test]
fn kernel_recursive_walkers_are_depth_bounded() {
    let mut violations = Vec::new();
    let guard_tokens = ["depth", "budget", "limit", "max_", "remaining", "stack"];
    for crate_name in [
        "truck-craft-geometry",
        "truck-craft-meshing",
        "truck-craft-solid",
        "truck-craft-healing",
        "truck-craft-modeling",
        "truck-craft-fillet",
    ] {
        for (relative, source) in crate_sources(crate_name) {
            if is_test_source(&relative) {
                continue;
            }
            let lines: Vec<&str> = source.lines().collect();
            let defined: Vec<String> = lines
                .iter()
                .flat_map(|line| fn_definition_names(strip_line_comment(line)))
                .collect();
            for (index, raw_line) in lines.iter().enumerate() {
                let code = strip_line_comment(raw_line);
                let Some(name) = fn_definition_names(code).into_iter().next() else {
                    continue;
                };
                // Overloaded names (`new`, `search`) cannot be attributed to one
                // body, so they are not checked.
                if defined.iter().filter(|other| **other == name).count() != 1 {
                    continue;
                }
                let body = function_body(&lines, index);
                let recursive = body
                    .iter()
                    .enumerate()
                    .skip(1)
                    .any(|(_, line)| calls_itself(strip_line_comment(line), &name));
                if !recursive {
                    continue;
                }
                if RECURSION_ALLOWLIST
                    .iter()
                    .any(|(file, function)| *file == relative && *function == name)
                {
                    continue;
                }
                let text = body.join("\n");
                if !guard_tokens.iter().any(|token| text.contains(token)) {
                    violations.push(format!(
                        "{relative}:{}: `{name}` recurses without a depth/budget guard",
                        index + 1
                    ));
                }
            }
        }
    }
    assert!(
        violations.is_empty(),
        "unbounded recursion in kernel source:\n{}",
        violations.join("\n")
    );
}

/// Stack-budget guard: the 8 MiB stack contract stays pinned for native and
/// wasm32 builds.
#[test]
fn native_and_wasm_stack_budgets_stay_at_eight_mib() {
    let config = read_workspace(".cargo/config.toml");
    assert!(
        config.contains("RUST_MIN_STACK = \"8388608\""),
        ".cargo/config.toml must keep the 8 MiB native stack"
    );
    assert!(
        config.contains("-zstack-size=8388608"),
        ".cargo/config.toml must keep the 8 MiB wasm32 stack"
    );
}

/// Panic ratchet for the newest kernel modules.
///
/// `winding`, `nurbs_ssi`, `analytic_ssi` and the whole healing crate are
/// written to fail closed rather than panic. The counts below are the
/// pre-existing, invariant-justified sites: they may shrink but never grow, and
/// a new file starts at zero. Test sources and `#[cfg(test)]` sections are not
/// counted (the first `#[cfg(test)]` line ends the scan, since test modules sit
/// at the end of these files).
#[test]
fn new_kernel_modules_do_not_add_panicking_unwraps() {
    const BASELINE: &[(&str, usize)] = &[
        ("truck-craft-geometry/src/analytic_ssi.rs", 4),
        ("truck-craft-geometry/src/nurbs_ssi/bezier.rs", 4),
        ("truck-craft-healing/src/split_seam_faces.rs", 1),
    ];
    for crate_name in ["truck-craft-geometry", "truck-craft-healing"] {
        for (relative, source) in crate_sources(crate_name) {
            if is_test_source(&relative) {
                continue;
            }
            let guarded = relative.ends_with("/winding.rs")
                || relative.contains("/nurbs_ssi/")
                || relative.ends_with("/analytic_ssi.rs")
                || crate_name == "truck-craft-healing";
            if !guarded {
                continue;
            }
            let count = source
                .lines()
                .take_while(|line| !line.contains("#[cfg(test)]"))
                .filter(|line| {
                    let code = strip_line_comment(line);
                    code.contains(".unwrap()") || code.contains(".expect(")
                })
                .count();
            let baseline = BASELINE
                .iter()
                .find(|(file, _)| *file == relative.as_str())
                .map_or(0, |(_, count)| *count);
            assert!(
                count <= baseline,
                "{relative}: {count} `.unwrap()`/`.expect()` in production code, baseline \
                 {baseline}: new panicking sites are not allowed in winding, nurbs_ssi, \
                 analytic_ssi or healing"
            );
        }
    }
}

/// Fail-closed guard: public Boolean entry points validate tolerance, and
/// neither Boolean nor fillet public entry files contain bare panic unwraps.
#[test]
fn public_boolean_and_fillet_entries_fail_closed_without_bare_unwraps() {
    let integrate = read_workspace("truck-craft-solid/src/transversal/integrate/mod.rs");
    for entry in [
        "and",
        "and_with_orientation_hints",
        "clip_half_space_z",
        "or",
        "difference",
        "symmetric_difference",
    ] {
        let marker = format!("pub fn {entry}");
        let start = integrate
            .find(&marker)
            .unwrap_or_else(|| panic!("missing public entry `{entry}`"));
        let tail = &integrate[start..];
        let end = tail[marker.len()..]
            .find("\npub fn ")
            .map_or(tail.len(), |offset| marker.len() + offset);
        let body = &tail[..end];
        assert!(
            body.contains("validate_tolerance(tol)?;"),
            "public entry `{entry}` must validate `tol` before any backend work"
        );
        assert!(
            !body.contains(".unwrap()") && !body.contains(".expect("),
            "public entry `{entry}` must not panic with bare `unwrap`/`expect`"
        );
    }
    let plane_cut = {
        let marker = "pub fn plane_cut";
        let start = integrate.find(marker).expect("plane_cut entry");
        let tail = &integrate[start..];
        let end = tail[marker.len()..]
            .find("\npub fn ")
            .map_or(tail.len(), |offset| marker.len() + offset);
        &tail[..end]
    };
    assert!(
        plane_cut.contains("clip_half_space_z("),
        "`plane_cut` must delegate tolerance validation to `clip_half_space_z`"
    );

    for relative in [
        "truck-craft-solid/src/transversal/integrate/mod.rs",
        "truck-craft-fillet/src/ops.rs",
        "truck-craft-fillet/src/edge_select.rs",
    ] {
        let source = read_workspace(relative);
        assert!(
            !source.contains(".unwrap()") && !source.contains(".expect("),
            "{relative}: public entry files must not contain bare `unwrap`/`expect`"
        );
    }
}

fn cuboid(min: [f64; 3], max: [f64; 3]) -> Solid {
    primitive::cuboid(BoundingBox::from_iter([
        Point3::new(min[0], min[1], min[2]),
        Point3::new(max[0], max[1], max[2]),
    ]))
}

fn cylinder_z(cx: f64, cy: f64, z0: f64, radius: f64, height: f64, division: usize) -> Solid {
    let origin = Point3::new(cx, cy, z0);
    let rim: Wire = primitive::circle(
        Point3::new(cx + radius, cy, z0),
        origin,
        Vector3::unit_z(),
        division,
    );
    let base = builder::try_attach_plane(&[rim]).expect("planar cylinder cap");
    builder::extrude(&base, Vector3::unit_z() * height)
}

fn cylinder_x(x0: f64, cy: f64, cz: f64, radius: f64, height: f64, division: usize) -> Solid {
    let origin = Point3::new(x0, cy, cz);
    let rim: Wire = primitive::circle(
        Point3::new(x0, cy + radius, cz),
        origin,
        Vector3::unit_x(),
        division,
    );
    let base = builder::try_attach_plane(&[rim]).expect("planar cylinder cap");
    builder::extrude(&base, Vector3::unit_x() * height)
}

fn mesh_volume(solid: &Solid) -> f64 {
    solid.triangulation(0.01).to_polygon().volume()
}

fn assert_closed_oriented(label: &str, solid: &Solid) {
    assert!(
        !solid.boundaries().is_empty(),
        "{label}: no boundary shells"
    );
    for shell in solid.boundaries() {
        assert_eq!(
            shell.shell_condition(),
            ShellCondition::Closed,
            "{label}: shell is not closed and oriented"
        );
    }
}

fn euler(shell: &truck_craft_topology::Shell<Point3, Curve, Surface>) -> i128 {
    let vertices: HashSet<_> = shell.vertex_iter().map(|vertex| vertex.id()).collect();
    let edges: HashSet<_> = shell.edge_iter().map(|edge| edge.id()).collect();
    let faces = shell.face_iter().count() as i128;
    vertices.len() as i128 - edges.len() as i128 + faces
}

fn assert_closed_disk_complex(label: &str, solid: &Solid, expected_euler: Option<i128>) -> f64 {
    assert_closed_oriented(label, solid);
    for shell in solid.boundaries() {
        let characteristic = euler(shell);
        assert!(
            characteristic <= 2 && characteristic.rem_euclid(2) == 0,
            "{label}: non-surface Euler characteristic {characteristic}"
        );
        if let Some(expected) = expected_euler {
            assert_eq!(
                characteristic, expected,
                "{label}: Euler characteristic {characteristic}, expected {expected}"
            );
        }
    }
    mesh_volume(solid)
}

fn assert_volume(label: &str, actual: f64, expected: f64, relative: f64) {
    assert!(
        (actual - expected).abs() <= expected.abs() * relative,
        "{label}: volume {actual:.6}, expected {expected:.6} within {:.2}%",
        relative * 100.0
    );
}

/// Regression for `c4309439`: non-finite, zero, negative and sub-`TOLERANCE`
/// booleans must fail closed with `InvalidTolerance` before backend work.
#[test]
fn invalid_tolerances_fail_closed_at_entry_c4309439() {
    let a = cuboid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let b = cuboid([0.5, 0.5, 0.5], [1.5, 1.5, 1.5]);
    let invalid = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.0,
        -0.05,
        1.0e-7,
    ];
    for tol in invalid {
        for (label, result) in [
            ("and", truck_craft_solid::and(&a, &b, tol)),
            ("or", truck_craft_solid::or(&a, &b, tol)),
            ("difference", truck_craft_solid::difference(&a, &b, tol)),
            (
                "symmetric_difference",
                truck_craft_solid::symmetric_difference(&a, &b, tol),
            ),
        ] {
            match result {
                Err(ShapeOpsError::InvalidTolerance) => {}
                Err(other) => panic!("{label} with tol {tol:?}: wrong error {other}"),
                Ok(solid) => panic!(
                    "{label} with tol {tol:?}: returned Ok with {} shells",
                    solid.boundaries().len()
                ),
            }
        }
    }
}

/// Regressions for `2557e35a`, `4772955b` and `06aa62ec`: scale-tolerant
/// coplanar merging must not absorb separated blocks, and coplanarity checks
/// all eight box corners plus the normal cross product.
#[test]
fn coplanar_near_misses_do_not_merge_blocks_2557e35a_4772955b_06aa62ec() {
    let gaps = [1.0e-4, 5.0e-4, 1.0e-3, 1.0e-8, f64::EPSILON];
    for gap in gaps {
        let left = cuboid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
        let start = 1.0 + gap;
        let right = cuboid([start, 0.0, 0.0], [start + 1.0, 1.0, 1.0]);
        let union = truck_craft_solid::or(&left, &right, TOL)
            .unwrap_or_else(|error| panic!("gap {gap:e}: union failed: {error}"));
        assert_closed_oriented(&format!("gap {gap:e}"), &union);
        assert_eq!(
            union.boundaries().len(),
            2,
            "gap {gap:e}: near-miss blocks must stay separate shells"
        );
        assert_volume(&format!("gap {gap:e}"), mesh_volume(&union), 2.0, 5.0e-4);
    }

    let coplanar = read_workspace("truck-craft-solid/src/transversal/classic/coplanar/mod.rs");
    assert!(
        coplanar.contains("fn corners(self) -> [Point3; 8]"),
        "coplanarity must sample all eight bounding-box corners"
    );
    assert!(
        coplanar.contains("fn max_distance_to(self, plane: PlaneOf) -> f64"),
        "coplanarity must measure the full face extent, not just one point"
    );
    assert!(
        coplanar.contains(".chain([self.origin])"),
        "coplanarity must include the plane origin in the extent check"
    );
    assert!(
        coplanar.contains("a.normal.cross(b.normal).magnitude() > NORMAL_ANGLE_EPS"),
        "coplanarity must reject tilted planes through `|n_a x n_b|`"
    );
    assert!(
        coplanar.contains(
            "a.max_distance_to(b) <= effective_tol && b.max_distance_to(a) <= effective_tol"
        ),
        "coplanarity must check both faces against the other plane"
    );
}

/// Regression for `8a5b32be`: planar faces with holes split into disk-like
/// cells so the Euler characteristic stays surface-like for the verifier.
#[test]
fn planar_hole_faces_become_closed_oriented_disk_complexes_8a5b32be() {
    let plate = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let stack = cuboid([2.5, 2.5, 10.0], [7.5, 7.5, 15.0]);
    let union = truck_craft_solid::or(&plate, &stack, TOL).expect("centered stack union");
    let volume = assert_closed_disk_complex("coplanar_stack_smaller_centered", &union, Some(2));
    assert_volume("coplanar_stack_smaller_centered", volume, 1125.0, 1.0e-3);

    let pocket = cuboid([3.0, 3.0, 8.0], [7.0, 7.0, 12.0]);
    let pocketed = truck_craft_solid::difference(&plate, &pocket, TOL).expect("top-center pocket");
    let volume = assert_closed_disk_complex("coplanar_pocket_top_center", &pocketed, Some(2));
    assert_volume("coplanar_pocket_top_center", volume, 968.0, 1.0e-3);

    let base = cuboid([-10.0, -10.0, 0.0], [10.0, 10.0, 2.0]);
    let outer = cylinder_z(0.0, 0.0, 2.0, 5.0, 3.0, 8);
    let inner = cylinder_z(0.0, 0.0, 1.9, 2.0, 3.2, 8);
    let ring = truck_craft_solid::difference(&outer, &inner, TOL).expect("ring difference");
    assert_closed_disk_complex("ring difference", &ring, None);
    let boss = truck_craft_solid::or(&base, &ring, TOL).expect("annular boss union");
    let volume = assert_closed_disk_complex("annular_boss_union", &boss, Some(2));
    assert_volume(
        "annular_boss_union",
        volume,
        800.0 + PI * 21.0 * 3.0,
        5.0e-3,
    );
}

/// Regression for `8a5b32be`: `finalize` never returns `Ok(empty)`, disjoint
/// intersections fail closed, tangent near-misses fail closed, and unions keep
/// both shells for near-misses and the 1e-6 sliver.
#[test]
fn empty_shells_fail_closed_and_near_miss_unions_keep_material_8a5b32be() {
    let classic = read_workspace("truck-craft-solid/src/transversal/classic/mod.rs");
    let finalize_start = classic
        .find("fn finalize<")
        .expect("finalize in classic/mod.rs");
    let finalize_tail = &classic[finalize_start..];
    let finalize_end = finalize_tail
        .find("\n/// AND operation")
        .unwrap_or(finalize_tail.len());
    let finalize = &finalize_tail[..finalize_end];
    assert!(
        finalize.contains("if shell.face_iter().next().is_none()")
            && finalize.contains("if boundaries.is_empty()")
            && finalize.matches("ShapeOpsError::EmptyOutputShell").count() >= 3,
        "`finalize` must reject empty shells at every boundary"
    );

    let left = cuboid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let right = cuboid([2.0, 0.0, 0.0], [3.0, 1.0, 1.0]);
    assert!(
        truck_craft_solid::and(&left, &right, TOL).is_err(),
        "disjoint intersection must fail closed"
    );
    let union = truck_craft_solid::or(&left, &right, TOL).expect("disjoint union");
    assert_closed_oriented("disjoint union", &union);
    assert_eq!(
        union.boundaries().len(),
        2,
        "disjoint union keeps both shells"
    );
    assert!(
        truck_craft_solid::difference(&left, &left, TOL).is_err(),
        "empty self-difference must fail closed"
    );

    for offset in [1.0, 1.0001, 1.001, 1.01] {
        let cylinder = cylinder_z(0.0, 0.0, 0.0, 1.0, 2.0, 64);
        let half_space = cuboid([-2.0, offset, -0.1], [2.0, 1.2, 2.1]);
        assert!(
            truck_craft_solid::and(&cylinder, &half_space, TOL).is_err(),
            "tangent/near-miss offset {offset} must return a typed error, never `Ok(empty)`"
        );
    }

    let width = 1.0e-6;
    let left = cuboid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let right = cuboid([1.0 - width, 0.0, 0.0], [2.0 - width, 1.0, 1.0]);
    let sliver = truck_craft_solid::or(&left, &right, TOL).expect("sliver union");
    assert_closed_oriented("sliver union", &sliver);
    assert_eq!(sliver.boundaries().len(), 1, "sliver union stays one shell");
    assert_volume("sliver union", mesh_volume(&sliver), 2.0 - width, 1.0e-4);
}

/// Regression for `4341fa99`: at a Steinmetz crossing, `LoopsStore::add_edge`
/// prefers the wire that already contains both endpoints, avoiding
/// `NotSimpleWire` and dropped boundary shells.
#[test]
fn steinmetz_crossing_keeps_closed_boundaries_4341fa99() {
    let loops_store = read_workspace("truck-craft-solid/src/transversal/classic/loops_store.rs");
    let same_wire = loops_store
        .find("let same_wire =")
        .expect("`add_edge` same-wire search");
    let fallback = loops_store
        .find("None => (find(edge0.back()), find(edge0.front()))")
        .expect("`add_edge` endpoint fallback");
    assert!(
        same_wire < fallback,
        "`add_edge` must prefer a wire holding both endpoints before the arbitrary fallback"
    );

    let vertical = cylinder_z(0.0, 0.0, 0.0, 2.0, 10.0, 8);
    let horizontal = cylinder_x(-5.0, 0.0, 5.0, 2.0, 10.0, 8);
    let steinmetz = 16.0 * 2.0_f64.powi(3) / 3.0;

    let intersection =
        truck_craft_solid::and(&vertical, &horizontal, TOL).expect("tee intersection");
    let volume = assert_closed_disk_complex("tee intersection", &intersection, Some(2));
    assert_volume("tee intersection", volume, steinmetz, 5.0e-3);

    let union = truck_craft_solid::or(&vertical, &horizontal, TOL).expect("tee union");
    let volume = assert_closed_disk_complex("tee union", &union, Some(2));
    assert_volume(
        "tee union",
        volume,
        2.0 * PI * 4.0 * 10.0 - steinmetz,
        5.0e-3,
    );
}

/// Regressions for `8e508545` and `f1528a6d`: grazing cylinder-plane offsets
/// keep closed oriented shells while exact tangency and near-misses fail.
#[test]
fn trimmed_analytic_grazing_stays_closed_and_oriented_8e508545_f1528a6d() {
    for offset in [0.99, 0.999, 0.9999] {
        let cylinder = cylinder_z(0.0, 0.0, 0.0, 1.0, 2.0, 64);
        let half_space = cuboid([-2.0, offset, -0.1], [2.0, 1.2, 2.1]);
        let result = truck_craft_solid::and(&cylinder, &half_space, TOL)
            .unwrap_or_else(|error| panic!("grazing offset {offset}: {error}"));
        let volume = assert_closed_disk_complex(&format!("grazing {offset}"), &result, None);
        assert!(
            volume > 0.0,
            "grazing offset {offset} must keep positive material"
        );
    }
}

fn radial_deviation(shell: &Shell, z: f64, cx: f64, cy: f64, radius: f64) -> Option<f64> {
    shell
        .edge_iter()
        .filter_map(|edge| {
            let curve = edge.curve();
            let (t0, t1) = curve.range_tuple();
            let points: Vec<Point3> = (0..=200)
                .map(|i| curve.evaluate(t0 + (t1 - t0) * i as f64 / 200.0))
                .collect();
            let radial_distance =
                |point: Point3| ((point.x - cx).powi(2) + (point.y - cy).powi(2)).sqrt();
            let is_end_edge = points.iter().all(|point| {
                (point.z - z).abs() < 1.0e-9
                    && (radial_distance(*point) - radius).abs() < radius * 0.25
            });
            is_end_edge.then(|| {
                points
                    .iter()
                    .map(|point| (radial_distance(*point) - radius).abs())
                    .fold(0.0, f64::max)
            })
        })
        .reduce(f64::max)
}

/// Regression for Issue #34 / `e9c6ce97`: fillet end edges stay on the exact
/// radius and never fall back to a faceted 16-segment polyline.
#[test]
fn fillet_end_edges_remain_exact_circles_issue_34_e9c6ce97() {
    let v = builder::vertex(Point3::origin());
    let e = builder::extrude(&v, Vector3::unit_x() * 10.0);
    let f = builder::extrude(&e, Vector3::unit_y() * 10.0);
    let cube: Solid = builder::extrude(&f, Vector3::unit_z() * 10.0);

    let mut shell = cube.boundaries()[0].clone();
    let edge = shell
        .edge_iter()
        .find(|edge| {
            let (a, b) = (edge.front().point(), edge.back().point());
            [a, b]
                .iter()
                .all(|p| (p.x - 10.0).abs() < 1.0e-9 && (p.y - 10.0).abs() < 1.0e-9)
        })
        .expect("vertical corner edge at x = y = 10");
    fillet_edges(&mut shell, &[edge], Some(&FilletOptions::constant(2.0))).expect("fillet");

    let bottom =
        radial_deviation(&shell, 0.0, 8.0, 8.0, 2.0).expect("bottom end edge of the round");
    let top = radial_deviation(&shell, 10.0, 8.0, 8.0, 2.0).expect("top end edge of the round");
    assert!(
        bottom <= 1.0e-6,
        "bottom end edge deviates from exact radius by {bottom:.3e}"
    );
    assert!(
        top <= 1.0e-6,
        "top end edge deviates from exact radius by {top:.3e}"
    );

    let expected_volume = 1000.0 - (4.0 - PI) * 10.0;
    let volume = shell.triangulation(0.0005).to_polygon().volume();
    assert!(
        (volume - expected_volume).abs() <= expected_volume * 5.0e-6,
        "fillet volume {volume:.9} differs from exact {expected_volume:.9}"
    );
}

/// Regression for PR #31 / `57170b8e`: `collide_with` keeps the transverse
/// triangle test (`collide_triangles`), not the coplanar `cross_triangles` path.
#[test]
fn collide_with_keeps_collide_triangles_pr_31_57170b8e() {
    let source = read_workspace("truck-craft-meshing/src/analyzers/collision.rs");
    let impl_start = source
        .find("impl Collision for PolygonMesh")
        .expect("`Collision` implementation for `PolygonMesh`");
    let collide_with_start = source[impl_start..].find("fn collide_with(").map_or_else(
        || panic!("`collide_with` implementation"),
        |offset| impl_start + offset,
    );
    let collide_with_tail = &source[collide_with_start..];
    let collide_with_end = collide_with_tail
        .find("fn extract_interference(")
        .unwrap_or(collide_with_tail.len());
    let collide_with = &collide_with_tail[..collide_with_end];
    assert!(
        collide_with.contains("are_colliding(self, other)"),
        "`collide_with` must call `are_colliding`"
    );

    let are_colliding_start = source
        .find("fn are_colliding(")
        .expect("`are_colliding` helper");
    let are_colliding_tail = &source[are_colliding_start..];
    let are_colliding_end = are_colliding_tail
        .find("\n#[test]")
        .unwrap_or(are_colliding_tail.len());
    let are_colliding = &are_colliding_tail[..are_colliding_end];
    assert!(
        are_colliding.contains("collide_triangles(tri0, tri1)"),
        "`are_colliding` must use `collide_triangles` for `collide_with`"
    );
    assert!(
        !are_colliding.contains("cross_triangles"),
        "`are_colliding` must not use the coplanar `cross_triangles` path"
    );
}

fn freeform_profile(cx: f64, cy: f64, half: f64, bulge: f64, z: f64) -> Wire {
    let corners = [
        Point3::new(cx - half, cy - half, z),
        Point3::new(cx + half, cy - half, z),
        Point3::new(cx + half, cy + half, z),
        Point3::new(cx - half, cy + half, z),
    ];
    let vertices = corners.map(builder::vertex);
    let controls = [
        [
            Point3::new(cx - half * 0.35, cy - half - bulge, z),
            Point3::new(cx + half * 0.35, cy - half - bulge, z),
        ],
        [
            Point3::new(cx + half + bulge, cy - half * 0.35, z),
            Point3::new(cx + half + bulge, cy + half * 0.35, z),
        ],
        [
            Point3::new(cx + half * 0.35, cy + half + bulge, z),
            Point3::new(cx - half * 0.35, cy + half + bulge, z),
        ],
        [
            Point3::new(cx - half - bulge, cy + half * 0.35, z),
            Point3::new(cx - half - bulge, cy - half * 0.35, z),
        ],
    ];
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

fn freeform_extruded_block(cx: f64, cy: f64, half: f64, z0: f64, height: f64) -> Solid {
    let profile = freeform_profile(cx, cy, half, 0.12 * half, z0);
    let bottom = builder::try_attach_plane(&[profile]).expect("free-form planar cap");
    let solid = builder::extrude(&bottom, Vector3::unit_z() * height);
    assert!(
        solid.face_iter().any(|face| matches!(
            face.surface(),
            Surface::BsplineSurface(_) | Surface::NurbsSurface(_)
        )),
        "free-form block must carry B-spline side faces"
    );
    solid
}

/// Guard for the general NURBS Boolean path: two free-form cubic B-spline
/// blocks must intersect through `clipped_nurbs_curves` into a non-empty closed
/// oriented shell with a valid Euler characteristic, never an empty fallback.
#[test]
fn freeform_cubic_nurbs_boolean_stays_closed_oriented_and_nonempty() {
    let loops_store = read_workspace("truck-craft-solid/src/transversal/classic/loops_store.rs");
    assert!(
        loops_store.contains("clipped_nurbs_curves("),
        "classic pipeline must route free-form NURBS pairs through `clipped_nurbs_curves`"
    );

    let first = freeform_extruded_block(0.0, 0.0, 1.0, 0.0, 2.0);
    let second = freeform_extruded_block(0.0, 0.0, 2.0, 0.5, 2.0);
    let result = truck_craft_solid::and(&first, &second, TOL)
        .expect("free-form cubic B-spline intersection must not fail closed empty");
    assert!(
        !result.boundaries().is_empty(),
        "free-form NURBS intersection must not be empty"
    );
    let volume = assert_closed_disk_complex("free-form cubic NURBS intersection", &result, Some(2));
    assert!(volume > 0.1, "free-form NURBS intersection volume {volume}");
}

fn unique_shell_edges(shell: &Shell) -> Vec<Edge> {
    shell.edge_iter().fold(Vec::new(), |mut edges, edge| {
        if !edges.iter().any(|known: &Edge| known.id() == edge.id()) {
            edges.push(edge);
        }
        edges
    })
}

/// Guard for Phase C.3 fillet consistency: the closed four-edge top loop and
/// every near-overflow radius keep exact curve/vertex order and closed shells,
/// while the exact overflow radius fails closed instead of silently succeeding.
#[test]
fn fillet_consistency_and_overflow_boundary_refuse_silent_noop() {
    let plate = cuboid([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]);
    let plate_shell = plate.boundaries()[0].clone();
    let top_edges: Vec<Edge> = unique_shell_edges(&plate_shell)
        .into_iter()
        .filter(|edge| {
            let (a, b) = (edge.front().point(), edge.back().point());
            (a.z - 10.0).abs() < 1.0e-9 && (b.z - 10.0).abs() < 1.0e-9
        })
        .collect();
    assert_eq!(top_edges.len(), 4, "expected four top edges");

    let mut loop_shell = plate_shell.clone();
    fillet_edges(
        &mut loop_shell,
        &top_edges,
        Some(&FilletOptions::constant(2.0)),
    )
    .expect("four-edge closed top-loop fillet");
    let looped = Solid::try_new(vec![loop_shell]).expect("closed top-loop solid");
    assert_closed_oriented("closed top-loop fillet", &looped);
    assert!(
        looped.is_geometric_consistent(),
        "closed top-loop fillet must satisfy geometric consistency"
    );

    let single_edge: Vec<Edge> = unique_shell_edges(&plate_shell)
        .into_iter()
        .filter(|edge| {
            let (a, b) = (edge.front().point(), edge.back().point());
            (a.y - 20.0).abs() < 1.0e-9
                && (b.y - 20.0).abs() < 1.0e-9
                && (a.z - 10.0).abs() < 1.0e-9
                && (b.z - 10.0).abs() < 1.0e-9
        })
        .collect();
    assert_eq!(single_edge.len(), 1, "expected one top edge");
    for radius in [1.0, 9.5, 9.9, 9.99] {
        let mut shell = plate_shell.clone();
        fillet_edges(
            &mut shell,
            &single_edge,
            Some(&FilletOptions::constant(radius)),
        )
        .unwrap_or_else(|error| panic!("single-edge fillet r={radius}: {error}"));
        let solid = Solid::try_new(vec![shell]).expect("near-overflow solid");
        assert_closed_oriented(&format!("single-edge fillet r={radius}"), &solid);
        assert!(
            solid.is_geometric_consistent(),
            "single-edge fillet r={radius} must satisfy geometric consistency"
        );
        assert!(
            mesh_volume(&solid) < 4000.0,
            "single-edge fillet r={radius} must remove material"
        );
    }

    let mut refused_shell = plate_shell.clone();
    let face_count = refused_shell.face_iter().count();
    let result = fillet_edges(
        &mut refused_shell,
        &single_edge,
        Some(&FilletOptions::constant(10.0)),
    );
    assert!(
        result.is_err(),
        "overflow-radius fillet must fail closed, got {result:?}"
    );
    assert_eq!(
        refused_shell.face_iter().count(),
        face_count,
        "refused fillet must leave the shell unchanged"
    );
}

/// Guard for Phase C.3 SameVertex hardening: no degenerate vertex edge can
/// panic through `Edge::new` in the Boolean cut/split paths, and a degenerate
/// edge returns the typed `SameVertex` error.
#[test]
fn degenerate_edges_return_typed_same_vertex_without_panicking() {
    for relative in [
        "truck-craft-solid/src/transversal/classic/loops_store.rs",
        "truck-craft-solid/src/transversal/classic/coplanar/arrangement.rs",
        "truck-craft-solid/src/transversal/classic/coplanar/split.rs",
        "truck-craft-solid/src/transversal/classic/planar_faces.rs",
    ] {
        let source = read_workspace(relative);
        assert!(
            !source.contains("Edge::new("),
            "{relative}: cutting/splitting paths must not call panicking `Edge::new`"
        );
        assert!(
            source.contains("Edge::try_new"),
            "{relative}: cutting/splitting paths must use `Edge::try_new`"
        );
    }

    let vertex = Vertex::new(Point3::origin());
    let curve = Curve::Line(Line(Point3::origin(), Point3::new(1.911, 0.685, 0.491)));
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        truck_craft_topology::Edge::try_new(&vertex, &vertex, curve)
    }));
    match outcome {
        Ok(Err(truck_craft_topology::errors::Error::SameVertex)) => {}
        Ok(Ok(_)) => panic!("degenerate edge must be rejected as SameVertex"),
        Ok(Err(other)) => panic!("unexpected degenerate-edge error: {other:?}"),
        Err(_) => panic!("degenerate edge panicked instead of returning SameVertex"),
    }

    let first = cuboid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let second = cuboid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let union = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        truck_craft_solid::or(&first, &second, TOL)
    }));
    match union {
        Ok(Ok(solid)) => assert_closed_oriented("coincident union", &solid),
        Ok(Err(_)) => {}
        Err(_) => panic!("coincident coplanar union panicked"),
    }
}

/// Guard for Phase C.3 deterministic planar splitting: the FxHashSet used for
/// Euler counting must never be iterated in topology order.
#[test]
fn planar_split_fxhashset_is_not_iterated() {
    let source = read_workspace("truck-craft-solid/src/transversal/classic/planar_faces.rs");
    assert!(
        source.contains("use rustc_hash::FxHashSet as HashSet;"),
        "planar_faces must use deterministic `FxHashSet as HashSet`"
    );
    let names = declared_collection_names(&source, "HashSet");
    assert!(!names.is_empty(), "expected planar_faces HashSet bindings");
    for name in names {
        for (index, raw_line) in source.lines().enumerate() {
            let code = strip_line_comment(raw_line);
            let iterated = has_ident_call(code, &name, ".iter()")
                || has_ident_call(code, &name, ".iter_mut()")
                || has_ident_call(code, &name, ".into_iter()")
                || has_ident_call(code, &name, ".keys()")
                || has_ident_call(code, &name, ".values()")
                || has_ident_call(code, &name, ".drain()")
                || iterates_in_for(code, &name);
            assert!(
                !iterated,
                "planar_faces.rs:{}: `HashSet` `{name}` is iterated; topology order must stay deterministic",
                index + 1
            );
        }
    }
}

/// Guard for Phase C.3 metric-scale tolerance: small planar-hole booleans keep
/// closed disk-like shells with consistent geometry under `ToleranceLayers`.
#[test]
fn small_scale_boolean_holes_keep_tolerance_layers_and_disk_complexes() {
    let coplanar = read_workspace("truck-craft-solid/src/transversal/classic/coplanar/mod.rs");
    assert!(coplanar.contains("coplanar_eps: 1.0e-12 * scale,"));
    assert!(coplanar.contains("local_tol: 1.0e-10 * scale,"));
    for scale in [0.01, 1.0] {
        let plate = cuboid([0.0, 0.0, 0.0], [80.0 * scale, 50.0 * scale, 2.0 * scale]);
        let hole = cylinder_z(
            40.0 * scale,
            25.0 * scale,
            -0.1 * scale,
            0.4 * scale,
            2.2 * scale,
            8,
        );
        let solid = truck_craft_solid::difference(&plate, &hole, 0.05 * scale)
            .unwrap_or_else(|error| panic!("scale {scale}: difference failed: {error}"));
        assert_closed_disk_complex(&format!("scaled hole scale {scale}"), &solid, None);
        assert!(
            solid.is_geometric_consistent(),
            "scale {scale}: boolean output must keep geometric consistency"
        );
        let block = cuboid([0.0, 0.0, 0.0], [10.0 * scale, 10.0 * scale, 10.0 * scale]);
        let stack = cuboid(
            [2.5 * scale, 2.5 * scale, 10.0 * scale],
            [7.5 * scale, 7.5 * scale, 15.0 * scale],
        );
        let union = truck_craft_solid::or(&block, &stack, 0.05 * scale)
            .unwrap_or_else(|error| panic!("scale {scale}: coplanar union failed: {error}"));
        let volume = assert_closed_disk_complex(
            &format!("scaled coplanar stack scale {scale}"),
            &union,
            Some(2),
        );
        assert_volume(
            &format!("scaled coplanar stack scale {scale}"),
            volume,
            1125.0 * scale * scale * scale,
            1.0e-3,
        );
        assert!(
            union.is_geometric_consistent(),
            "scale {scale}: coplanar union must keep geometric consistency"
        );
    }
}

/// Guard for the winding-number retry in the classic pipeline: the normal
/// path keeps the historic ray cast, the geometric retry classifies the first
/// operand with `WindingMesh`, and the retry is accepted only when every
/// component is a valid solid boundary -- otherwise the original typed error
/// still wins.
#[test]
fn classic_retry_uses_winding_numbers_and_stays_fail_closed() {
    let classic = read_workspace("truck-craft-solid/src/transversal/classic/mod.rs");
    assert!(
        classic.contains("geometric_only")
            && classic.contains(".then(|| winding_mesh_of(poly_shell0))")
            && classic.contains(".then(|| winding_mesh_of(poly_shell1))"),
        "the retry, and only the retry, must classify with the winding mesh"
    );
    assert!(
        classic.contains("fn process_one_pair_with_retry"),
        "the classic pipeline must route pairs through the retry wrapper"
    );
    let start = classic
        .find("fn process_one_pair_with_retry")
        .expect("retry wrapper");
    let tail = &classic[start..];
    let end = tail.find("\nfn finalize").unwrap_or(tail.len());
    let retry = &tail[..end];
    assert!(
        retry.contains("if shell_components_are_valid(&part)"),
        "a valid status-guided result must be returned without retrying"
    );
    assert!(
        retry.contains("shell_components_are_valid(&retry)"),
        "the geometric retry must be validated before it is accepted"
    );
    assert!(
        retry.contains("_ => part,"),
        "an invalid retry must fall back to the original part, not a guess"
    );
    assert!(
        classic.contains("fn shell_components_are_valid"),
        "component validity must stay one shared definition"
    );
}

/// Curved NURBS block cut by four cylinders and two spheres must remove all
/// six tools, not silently return the block for any tool.
#[test]
fn curved_grid_stress_removes_every_tool() {
    use std::f64::consts::TAU;
    use truck_craft_geometry::prelude::{BsplineSurface, KnotVector, Vector3};

    fn wavy_block() -> Solid {
        let count = 6usize;
        let degree = 3usize;
        let mut knots = vec![0.0; degree + 1];
        (1..count - degree).for_each(|index| {
            knots.push(index as f64 / (count - degree) as f64);
        });
        knots.extend(std::iter::repeat_n(1.0, degree + 1));
        let knots = KnotVector::from(knots);
        let rows = (0..count)
            .map(|row| {
                (0..count)
                    .map(|column| {
                        let u = row as f64 / 5.0;
                        let v = column as f64 / 5.0;
                        Point3::new(20.0 * u, 20.0 * v, 0.6 * (TAU * u).sin() * (TAU * v).sin())
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let surface = BsplineSurface::try_new((knots.clone(), knots), rows).expect("wavy surface");
        let vertices = builder::vertices([
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(20.0, 0.0, 0.0),
            Point3::new(20.0, 20.0, 0.0),
            Point3::new(0.0, 20.0, 0.0),
        ]);
        let wire = wire![
            builder::line(&vertices[0], &vertices[1]),
            builder::line(&vertices[1], &vertices[2]),
            builder::line(&vertices[2], &vertices[3]),
            builder::line(&vertices[3], &vertices[0]),
        ];
        let face = Face::new(vec![wire], surface.into());
        builder::extrude(&face, Vector3::unit_z() * 12.0)
    }

    fn drill(x: f64, y: f64) -> Solid {
        let origin = Point3::new(x, y, -1.0);
        let rim = primitive::circle(Point3::new(x + 1.2, y, -1.0), origin, Vector3::unit_z(), 16);
        let base = builder::try_attach_plane(&[rim]).expect("cap");
        builder::extrude(&base, Vector3::unit_z() * 14.0)
    }

    fn ball(x: f64, y: f64, z: f64, radius: f64) -> Solid {
        let center = Point3::new(x, y, z);
        let north = builder::vertex(center + Vector3::unit_z() * radius);
        let south = builder::vertex(center - Vector3::unit_z() * radius);
        let arc: Edge = builder::circle_arc(&north, &south, Vector3::unit_x());
        let wire: Wire = vec![arc].into();
        let mut shell: Shell = builder::revolve_wire(
            &wire,
            center,
            Vector3::unit_z(),
            builder::SweepAngle::Closed,
            8,
        );
        let mut solid = Solid::try_new(vec![shell.clone()]).expect("sphere");
        if solid.triangulation(0.01).to_polygon().volume() < 0.0 {
            shell.iter_mut().for_each(|face| {
                face.invert();
            });
            solid = Solid::try_new(vec![shell]).expect("sphere");
        }
        solid
    }

    let mut solid = wavy_block();
    for (x, y) in [(4.0, 4.0), (16.0, 4.0), (4.0, 16.0), (16.0, 16.0)] {
        solid = truck_craft_solid::difference(&solid, &drill(x, y), TOL)
            .expect("cylinder difference must not be a silent no-op");
    }
    for (x, y) in [(10.0, 6.0), (10.0, 14.0)] {
        solid = truck_craft_solid::difference(&solid, &ball(x, y, 6.0, 1.5), TOL)
            .expect("sphere difference must not be a silent no-op");
    }
    for shell in solid.boundaries() {
        assert_eq!(shell.shell_condition(), ShellCondition::Closed);
    }
    let volume = solid.triangulation(0.01).to_polygon().volume();
    let expected =
        20.0 * 20.0 * 12.0 - 4.0 * PI * 1.2 * 1.2 * 12.0 - 2.0 * (4.0 / 3.0 * PI * 1.5_f64.powi(3));
    assert!(
        (volume - expected).abs() <= 0.02 * expected,
        "volume {volume}, expected {expected}"
    );
}

/// Cutting a revolved spherical dome flat must keep the analytic spherical
/// carrier and produce a closed solid (not `no boundary shells`).
#[test]
fn cut_spherical_dome_roof_keeps_spherical_carrier() {
    use truck_craft_geometry::prelude::{AnalyticSurfaceKind, TryIntoAnalyticSurfaceKind};
    let radius = 20.0;
    let north = builder::vertex(Point3::new(0.0, 0.0, radius));
    let south = builder::vertex(Point3::new(0.0, 0.0, -radius));
    let arc: Edge = builder::circle_arc(&north, &south, Vector3::unit_x());
    let wire: Wire = vec![arc].into();
    let mut shell: Shell = builder::revolve_wire(
        &wire,
        Point3::origin(),
        Vector3::unit_z(),
        builder::SweepAngle::Closed,
        12,
    );
    let mut ball = Solid::try_new(vec![shell.clone()]).expect("sphere");
    if ball.triangulation(0.01).to_polygon().volume() < 0.0 {
        shell.iter_mut().for_each(|face| {
            face.invert();
        });
        ball = Solid::try_new(vec![shell]).expect("sphere");
    }
    let slab = cuboid(
        [-radius - 1.0, -radius - 1.0, 10.0],
        [radius + 1.0, radius + 1.0, radius + 1.0],
    );
    let dome = truck_craft_solid::and(&ball, &slab, TOL).expect("dome roof cut");
    assert_eq!(
        dome.boundaries()[0].shell_condition(),
        ShellCondition::Closed
    );
    let spherical = dome
        .face_iter()
        .filter(|face| {
            matches!(
                face.surface().try_into_analytic_surface_kind(),
                Some(AnalyticSurfaceKind::SphericalRevolution(_))
            )
        })
        .count();
    assert!(spherical >= 1, "analytic spherical carrier was lost");
    let volume = dome.triangulation(0.01).to_polygon().volume();
    let expected = PI * 10.0 * 10.0 * (3.0 * radius - 10.0) / 3.0;
    assert!(
        (volume - expected).abs() <= 0.005 * expected,
        "volume {volume}"
    );
}

/// Subtracting a box that crosses the Z cylinder seam used to leave the
/// output shell `Oriented` instead of `Closed` once short SSI branches were
/// sampled past their 3D trim bounds (`af20dcd4` regression, caught by
/// `c/cylinder_cross_seam`). The seam must stay closed and the removed
/// volume must match the closed-form chord integral.
#[test]
fn cylinder_seam_subtraction_stays_closed_and_keeps_volume() {
    let cylinder = cylinder_z(0.0, 0.0, 0.0, 5.0, 10.0, 8);
    let tool = cuboid([0.0, -2.0, 3.0], [10.0, 2.0, 7.0]);
    let half_chord_integral = 2.0 * 21.0_f64.sqrt() + 25.0 * 0.4_f64.asin();
    let removed = 4.0 * half_chord_integral;
    let expected = PI * 25.0 * 10.0 - removed;
    let result = truck_craft_solid::difference(&cylinder, &tool, TOL)
        .expect("cylinder seam cut must not fail");
    for shell in result.boundaries() {
        assert_eq!(
            shell.shell_condition(),
            ShellCondition::Closed,
            "the box cut crosses the cylinder seam, the output must close"
        );
    }
    let volume = result.triangulation(0.01).to_polygon().volume();
    assert!(
        (volume - expected).abs() <= 5.0e-3 * expected,
        "cylinder seam cut volume {volume}, expected {expected}"
    );
}
