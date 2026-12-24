//! Classic (0.3.2) boolean pipeline -- the self-contained default backend.
//!
//! This subtree grafts the proven upstream boolean assembly from the published
//! 0.3.2 crate. It is compiled only when the marching SSI is the active backend
//! (default features); a build with an external SSI backend never touches it
//! and runs the current `integrate` pipeline unchanged. The public entry points in
//! `transversal::integrate` cfg-dispatch `and`/`or`/`difference`/
//! `symmetric_difference` here.
//!
//! Graft-boundary adaptations vs. the 0.3.2 source (all documented inline):
//! - The Alternative intersection-curve arm is a raw
//!   `IntersectionCurve<PolylineCurve<Point3>, S, S>` (0.3.2 wrapped it with
//!   parameter polylines the pipeline never consumed).
//! - `altshell_to_shell` converts that arm back to `C` via
//!   `SurfaceCurve::with_boundaries(..).into()` (the conversion the current
//!   `ShapeOpsCurve` bound provides), not `IntersectionCurve::new(..).into()`.
//! - Failures map onto the current `ShapeOpsError` (`EmptyOutputShell` for a
//!   `None` pipeline result, `InvalidOutputShell` for a rejected solid), since
//!   the current error enum has no single `Internal` variant.

mod analytic_curves;
mod audit;
mod coplanar;
mod curved_overlap;
mod divide_face;
mod faces_classification;
mod intersection_curve;
mod loops_store;
mod planar_faces;

use super::integrate::{ShapeOpsCurve, ShapeOpsError, ShapeOpsSurface};
use rustc_hash::FxHashMap as HashMap;
use truck_craft_geometry::prelude::*;
use truck_craft_meshing::prelude::*;
use truck_craft_topology::*;

type ClassicResult<T> = std::result::Result<T, ShapeOpsError>;

fn shell_mesh_bounds(
    shell: &Shell<Point3, PolylineCurve<Point3>, Option<PolygonMesh>>,
) -> Option<BoundingBox<Point3>> {
    let bounds: BoundingBox<Point3> = shell
        .face_iter()
        .filter_map(|face| face.surface())
        .flat_map(|mesh| mesh.positions().to_vec())
        .collect();
    (!bounds.is_empty()).then_some(bounds)
}

fn face_mesh_bounds<C, S>(
    shell: &Shell<Point3, C, S>,
    poly: &Shell<Point3, PolylineCurve<Point3>, Option<PolygonMesh>>,
) -> HashMap<FaceId<S>, BoundingBox<Point3>> {
    shell
        .face_iter()
        .zip(poly.face_iter())
        .filter_map(|(face, poly)| {
            let mesh = poly.surface()?;
            let bounds: BoundingBox<Point3> = mesh.positions().iter().copied().collect();
            (!bounds.is_empty()).then_some((face.id(), bounds))
        })
        .collect()
}

fn bounds_disjoint(a: &BoundingBox<Point3>, b: &BoundingBox<Point3>, margin: f64) -> bool {
    (0..3).any(|axis| {
        a.max()[axis] + margin < b.min()[axis] || b.max()[axis] + margin < a.min()[axis]
    })
}

/// Builds a winding-number mesh from a polygonal shell, welding vertices that
/// are bit-identical so shared edges cancel in the boundary integral.
fn winding_mesh_of(
    shell: &Shell<Point3, PolylineCurve<Point3>, Option<PolygonMesh>>,
) -> Option<WindingMesh> {
    let mut vertices: Vec<Point3> = Vec::new();
    let mut lookup = std::collections::BTreeMap::<[u64; 3], usize>::new();
    let mut triangles: Vec<[usize; 3]> = Vec::new();
    for face in shell.face_iter() {
        let mesh = face.surface()?;
        let local: Vec<usize> = mesh
            .positions()
            .iter()
            .map(|point| {
                let key = [point.x.to_bits(), point.y.to_bits(), point.z.to_bits()];
                *lookup.entry(key).or_insert_with(|| {
                    vertices.push(*point);
                    vertices.len() - 1
                })
            })
            .collect();
        let flip = !face.orientation();
        for triangle in mesh.faces().triangle_iter() {
            let [a, b, c] = triangle.map(|vertex| local[vertex.pos]);
            triangles.push(if flip { [a, c, b] } else { [a, b, c] });
        }
    }
    Some(WindingMesh::new(&vertices, &triangles))
}

/// Signed volume of a solid measured from its own tessellation.
pub(super) fn solid_signed_volume<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    solid: &Solid<Point3, C, S>,
    tol: f64,
) -> f64 {
    super::deterministic::deterministic_sum(
        solid
            .boundaries()
            .iter()
            .map(|shell| shell.triangulation(tol).to_polygon().volume()),
    )
}

/// Winding mesh of a whole solid, welding bit-identical vertices so shared
/// edges cancel across faces.
fn solid_winding_mesh<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    solid: &Solid<Point3, C, S>,
    tol: f64,
) -> Option<WindingMesh> {
    let triangulated = solid.triangulation(tol);
    let mut vertices: Vec<Point3> = Vec::new();
    let mut lookup = std::collections::BTreeMap::<[u64; 3], usize>::new();
    let mut triangles: Vec<[usize; 3]> = Vec::new();
    for shell in triangulated.boundaries() {
        for face in shell.face_iter() {
            let mesh = face.surface()?;
            let local: Vec<usize> = mesh
                .positions()
                .iter()
                .map(|point| {
                    let key = [point.x.to_bits(), point.y.to_bits(), point.z.to_bits()];
                    *lookup.entry(key).or_insert_with(|| {
                        vertices.push(*point);
                        vertices.len() - 1
                    })
                })
                .collect();
            let flip = !face.orientation();
            for triangle in mesh.faces().triangle_iter() {
                let [a, b, c] = triangle.map(|vertex| local[vertex.pos]);
                triangles.push(if flip { [a, c, b] } else { [a, b, c] });
            }
        }
    }
    Some(WindingMesh::new(&vertices, &triangles))
}

/// Whether a no-op difference really did miss material that the tool covers.
///
/// Only called when the result's volume is indistinguishable from the base
/// solid's. It probes a point just inside each triangle of the tool: if one of
/// those points also lies inside the base solid, the tool overlaps material
/// and an unchanged result is a silent no-op, not a legitimate empty cut.
fn difference_tool_overlaps_material<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    base: &Solid<Point3, C, S>,
    tool: &Solid<Point3, C, S>,
    tol: f64,
) -> bool {
    let (Some(base_mesh), Some(tool_mesh)) =
        (solid_winding_mesh(base, tol), solid_winding_mesh(tool, tol))
    else {
        return false;
    };
    let triangulated = tool.triangulation(tol);
    let mut vertices: Vec<Point3> = Vec::new();
    for shell in triangulated.boundaries() {
        for face in shell.face_iter() {
            if let Some(mesh) = face.surface() {
                vertices.extend_from_slice(mesh.positions());
            }
        }
    }
    let bounds: BoundingBox<Point3> = vertices.iter().copied().collect();
    if bounds.is_empty() {
        return false;
    }
    let delta = (bounds.diameter() * 1.0e-4).max(1.0e-9);
    for shell in triangulated.boundaries() {
        for face in shell.face_iter() {
            let Some(mesh) = face.surface() else {
                continue;
            };
            let flip = !face.orientation();
            for triangle in mesh.faces().triangle_iter() {
                let [a, b, c] = triangle.map(|vertex| mesh.positions()[vertex.pos]);
                let normal = (b - a).cross(c - a) * if flip { -1.0 } else { 1.0 };
                let length = normal.magnitude();
                if length <= 0.0 {
                    continue;
                }
                let normal = normal / length;
                let centroid = Point3::from_vec((a.to_vec() + b.to_vec() + c.to_vec()) / 3.0);
                for probe in [centroid - normal * delta, centroid + normal * delta] {
                    if tool_mesh.winding_number(probe).abs() < 0.5 {
                        continue;
                    }
                    if base_mesh.winding_number(probe).abs() >= 0.5 {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Split one pair of shells into `[and_shell, or_shell]` (0.3.2 verbatim): build
/// intersection loops, divide faces, classify each divided face as `and`/`or`,
/// then ray-cast the remaining `unknown` faces against the other shell.
fn process_one_pair_of_shells<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    shell0: &Shell<Point3, C, S>,
    shell1: &Shell<Point3, C, S>,
    tol: f64,
    keep_and: bool,
) -> Option<Shell<Point3, C, S>> {
    process_one_pair_of_shells_classified(shell0, shell1, tol, keep_and, false)
}

/// [`process_one_pair_of_shells`] with control over the loop-status hints.
///
/// With `geometric_only`, the first operand's loops are reset to `Unknown`,
/// its faces are divided regardless, and each region is classified by its
/// winding number against the second operand instead of by the local
/// `and`/`or` side hint. The caller uses this to recover a pair whose
/// status-guided split does not close.
fn process_one_pair_of_shells_classified<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    shell0: &Shell<Point3, C, S>,
    shell1: &Shell<Point3, C, S>,
    tol: f64,
    keep_and: bool,
    geometric_only: bool,
) -> Option<Shell<Point3, C, S>> {
    if tol <= 0.0 {
        return None;
    }
    let layers = coplanar::tolerance_layers(shell0, shell1, tol);
    // Keep the caller tolerance in the marching layer; coplanar imprint and
    // coplanar classification use the strict scale-aware `coplanar_eps` layer.
    let tol = layers.marching_tol;
    let imprinted = coplanar::imprint(shell0, shell1, layers.coplanar_eps);
    let (shell0, shell1) = match &imprinted {
        Some(found) => (&found.shell0, &found.shell1),
        None => (shell0, shell1),
    };
    let flat = imprinted.is_some();
    let curved = curved_overlap::detect(shell0, shell1, layers.coplanar_eps, tol)?;
    let has_curved_overlap = !curved.skip_pairs.is_empty();
    let skip_polygon_shells =
        !flat && !has_curved_overlap && loops_store::can_skip_polygon_shells(shell0, shell1, tol);
    let mut poly_shell0 = (!skip_polygon_shells).then(|| shell0.triangulation(tol));
    let mut poly_shell1 = (!skip_polygon_shells).then(|| shell1.triangulation(tol));
    let loops_store::LoopsStoreQuadruple {
        geom_loops_store0: mut loops_store0,
        geom_loops_store1: loops_store1,
        ..
    } = loops_store::create_loops_stores(
        shell0,
        poly_shell0.as_ref(),
        shell1,
        poly_shell1.as_ref(),
        flat.then_some(layers.coplanar_eps),
        tol,
        &curved.skip_pairs,
    )?;
    if geometric_only {
        loops_store0.clear_status();
    }
    let cls0 = divide_face::divide_faces(shell0, &loops_store0, tol, geometric_only);
    let mut cls0 = cls0?;
    let cls1 = divide_face::divide_faces(shell1, &loops_store1, tol, false);
    let mut cls1 = cls1?;
    let (mut taken0, mut taken1) = match &imprinted {
        Some(found) => (cls0.take(&found.overlap0), cls1.take(&found.overlap1)),
        None => (Vec::new(), Vec::new()),
    };
    if has_curved_overlap {
        taken0.extend(cls0.take(&curved.overlap0));
        taken1.extend(cls1.take(&curved.overlap1));
    }
    if !geometric_only {
        cls0.integrate_by_component();
    }
    cls1.integrate_by_component();
    let [mut and0, mut or0, unknown0] = cls0.and_or_unknown();
    let [mut and1, mut or1, unknown1] = cls1.and_or_unknown();
    if !unknown0.is_empty() || !unknown1.is_empty() {
        if poly_shell0.is_none() || poly_shell1.is_none() {
            poly_shell0.get_or_insert_with(|| shell0.triangulation(tol));
            poly_shell1.get_or_insert_with(|| shell1.triangulation(tol));
        }
        // SAFETY: the block above fills both polygon shells when either is missing.
        let poly_shell0 = poly_shell0.as_ref().unwrap();
        // SAFETY: as above.
        let poly_shell1 = poly_shell1.as_ref().unwrap();
        let meshes: HashMap<FaceId<S>, PolygonMesh> = match flat {
            true => shell0
                .face_iter()
                .zip(poly_shell0.face_iter())
                .chain(shell1.face_iter().zip(poly_shell1.face_iter()))
                .filter_map(|(face, poly)| Some((face.id(), poly.surface()?)))
                .collect(),
            false => Default::default(),
        };
        let bounds0 = shell_mesh_bounds(poly_shell0);
        let bounds1 = shell_mesh_bounds(poly_shell1);
        let face_bounds0 = face_mesh_bounds(shell0, poly_shell0);
        let face_bounds1 = face_mesh_bounds(shell1, poly_shell1);
        let probe = |face: &Face<Point3, C, S>| -> Point3 {
            let from_mesh = || {
                let mesh = meshes.get(&face.id())?;
                let positions = mesh.positions();
                mesh.faces()
                    .triangle_iter()
                    .map(|t| t.map(|v| positions[v.pos]))
                    .max_by(|a, b| {
                        let area = |t: &[Point3; 3]| (t[1] - t[0]).cross(t[2] - t[0]).magnitude();
                        area(a).total_cmp(&area(b))
                    })
                    .map(|[a, b, c]| Point3::from_vec((a.to_vec() + b.to_vec() + c.to_vec()) / 3.0))
            };
            // Probe the face interior, never a boundary vertex: a vertex sits
            // on the shared surface where ray/winding classification is
            // ambiguous and can put two faces of one closed component on
            // opposite sides of the other solid.
            let interior = if flat || geometric_only {
                coplanar::inner_point(face, tol).or_else(from_mesh)
            } else {
                None
            };
            interior
                .or_else(|| divide_face::face_interior_point(face, tol))
                .or_else(|| coplanar::inner_point(face, tol))
                .or_else(from_mesh)
                .unwrap_or_else(|| face.boundaries()[0].vertex_iter().next().unwrap().point())
        };
        // An inverted operand has negative signed volume even when not flat.
        // Its winding count must be shifted for the inside test.
        let inverted = |poly: &Shell<Point3, PolylineCurve<Point3>, Option<PolygonMesh>>| -> isize {
            isize::from(poly.to_polygon().volume() < 0.0)
        };
        let (shift0, shift1) = (inverted(poly_shell0), inverted(poly_shell1));
        // The winding-number classifier is reserved for the geometric retry:
        // the status-guided path keeps the historic ray cast, whose behaviour
        // on grazing contacts is locked by existing regression guards.
        let winding0 = geometric_only
            .then(|| winding_mesh_of(poly_shell0))
            .flatten();
        let winding1 = geometric_only
            .then(|| winding_mesh_of(poly_shell1))
            .flatten();
        unknown0.into_iter().try_for_each(|face| {
            // Far-feature fast path: an untouched face whose mesh bounds are
            // disjoint from the other operand cannot lie inside it, so it has the
            // same winding count (zero) as a ray test without paying for the scan.
            if let (Some(face_bounds), Some(other_bounds)) =
                (face_bounds0.get(&face.id()), bounds1.as_ref())
                && bounds_disjoint(face_bounds, other_bounds, tol)
            {
                if shift1 >= 1 {
                    and0.push(face);
                } else {
                    or0.push(face);
                }
                return Some(());
            }
            let pt = probe(&face);
            let inside = match &winding1 {
                Some(winding) => winding.winding_number(pt) + shift1 as f64 >= 0.5,
                None => {
                    let rays = if flat { 5 } else { 1 };
                    let mut inside = 0;
                    for k in 0..rays {
                        let dir = hash::take_one_unit(
                            pt + Vector3::new(k as f64 * 0.37, k as f64 * 0.11, k as f64 * 0.23),
                        );
                        let count = poly_shell1.iter().try_fold(0, |count, face| {
                            let poly = face.surface()?;
                            let crossed = poly.signed_crossing_faces(pt, dir);
                            Some(
                                count
                                    + if face.orientation() {
                                        crossed
                                    } else {
                                        -crossed
                                    },
                            )
                        })?;
                        if count + shift1 >= 1 {
                            inside += 1;
                        }
                    }
                    inside * 2 > rays
                }
            };
            if inside {
                and0.push(face);
            } else {
                or0.push(face);
            }
            Some(())
        })?;
        unknown1.into_iter().try_for_each(|face| {
            if let (Some(face_bounds), Some(other_bounds)) =
                (face_bounds1.get(&face.id()), bounds0.as_ref())
                && bounds_disjoint(face_bounds, other_bounds, tol)
            {
                if shift0 >= 1 {
                    and1.push(face);
                } else {
                    or1.push(face);
                }
                return Some(());
            }
            let pt = probe(&face);
            let inside = match &winding0 {
                Some(winding) => winding.winding_number(pt) + shift0 as f64 >= 0.5,
                None => {
                    let rays = if flat { 5 } else { 1 };
                    let mut inside = 0;
                    for k in 0..rays {
                        let dir = hash::take_one_unit(
                            pt + Vector3::new(k as f64 * 0.37, k as f64 * 0.11, k as f64 * 0.23),
                        );
                        let count = poly_shell0.iter().try_fold(0, |count, face| {
                            let poly = face.surface()?;
                            let crossed = poly.signed_crossing_faces(pt, dir);
                            Some(
                                count
                                    + if face.orientation() {
                                        crossed
                                    } else {
                                        -crossed
                                    },
                            )
                        })?;
                        if count + shift0 >= 1 {
                            inside += 1;
                        }
                    }
                    inside * 2 > rays
                }
            };
            if inside {
                and1.push(face);
            } else {
                or1.push(face);
            }
            Some(())
        })?;
    }
    for (face, mark) in taken0 {
        if mark == coplanar::Overlap::Same {
            or0.push(face);
        }
    }
    for (face, mark) in taken1 {
        if mark == coplanar::Overlap::Same {
            and1.push(face);
        }
    }
    and0.append(&mut and1);
    or0.append(&mut or1);
    let shell = if keep_and {
        let mut shell = Shell::with_capacity(and0.len());
        shell.append(&mut and0);
        shell
    } else {
        let mut shell = Shell::with_capacity(or0.len());
        shell.append(&mut or0);
        shell
    };
    match flat || has_curved_overlap {
        true => Some(coplanar::sew(&shell, layers.local_tol)?),
        false => Some(shell),
    }
}

/// Whether every connected component of `shell` is a valid solid boundary.
fn shell_components_are_valid<C, S>(shell: &Shell<Point3, C, S>) -> bool {
    let components = shell.connected_components();
    !components.is_empty()
        && components
            .iter()
            .all(|component| component.check_solid_boundary().is_ok())
}

/// [`process_one_pair_of_shells`] with a geometric-retry fallback.
///
/// The status-guided split of a face can produce regions whose boundary does
/// not close. Retry with the first operand's loop hints cleared, so each of its
/// regions is classified by winding number against the second operand, and
/// keep the retry only when it is valid: the original result still wins
/// otherwise, so the caller sees the same typed failure as before.
fn process_one_pair_with_retry<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    shell0: &Shell<Point3, C, S>,
    shell1: &Shell<Point3, C, S>,
    tol: f64,
    keep_and: bool,
    operation: &'static str,
) -> ClassicResult<Shell<Point3, C, S>> {
    let part = process_one_pair_of_shells(shell0, shell1, tol, keep_and)
        .ok_or(ShapeOpsError::EmptyOutputShell { operation })?;
    if shell_components_are_valid(&part) {
        return Ok(part);
    }
    let retry = process_one_pair_of_shells_classified(shell0, shell1, tol, keep_and, true);
    Ok(match retry {
        Some(retry) if shell_components_are_valid(&retry) => retry,
        _ => part,
    })
}

fn finalize<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    operation: &'static str,
    shell: Shell<Point3, C, S>,
    tol: f64,
) -> ClassicResult<Solid<Point3, C, S>> {
    // Fail closed: an empty face list, split result or component set returns
    // a typed error instead of an empty `Solid`.
    if shell.face_iter().next().is_none() {
        return Err(ShapeOpsError::EmptyOutputShell { operation });
    }
    let shell = planar_faces::split_faces_with_holes(shell)?;
    if shell.face_iter().next().is_none() {
        return Err(ShapeOpsError::EmptyOutputShell { operation });
    }
    let solid = if shell.check_solid_boundary().is_ok() {
        Solid::new_unchecked(vec![shell])
    } else {
        let boundaries = shell.connected_components();
        if boundaries.is_empty() {
            return Err(ShapeOpsError::EmptyOutputShell { operation });
        }
        Solid::try_new(boundaries)
            .map_err(|source| ShapeOpsError::InvalidOutputShell { operation, source })?
    };
    audit::audit_solid(operation, solid, tol)
}

/// AND operation between two solids (classic backend).
pub(crate) fn and<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    solid0: &Solid<Point3, C, S>,
    solid1: &Solid<Point3, C, S>,
    tol: f64,
) -> ClassicResult<Solid<Point3, C, S>> {
    let operation = "and";
    let boundaries0 = solid0.boundaries();
    let boundaries1 = solid1.boundaries();
    if boundaries0.len() > 1 || boundaries1.len() > 1 {
        // An inverted operand is the complement of its original solid, which
        // is how `difference` drives `and` (`and(solid0, !solid1)`). A boundary
        // component of `solid0` that does not touch the other operand therefore
        // still bounds the result: it is the untouched material of an outer
        // body, or an interior cavity the tool never reached. Dropping it
        // silently loses that body or replaces one cavity with another.
        let operand1_is_complement = solid1
            .boundaries()
            .iter()
            .map(|shell| shell.triangulation(tol).to_polygon().volume())
            .sum::<f64>()
            < 0.0;
        let mut combined = Vec::new();
        for shell0 in boundaries0.iter() {
            let bounds0: BoundingBox<Point3> =
                shell0.vertex_iter().map(|vertex| vertex.point()).collect();
            let mut touched = false;
            for shell1 in boundaries1.iter() {
                let bounds1: BoundingBox<Point3> =
                    shell1.vertex_iter().map(|vertex| vertex.point()).collect();
                let margin = (bounds0.diameter() + bounds1.diameter()) * 1.0e-6 + tol;
                if bounds_disjoint(&bounds0, &bounds1, margin) {
                    continue;
                }
                touched = true;
                let part = process_one_pair_with_retry(shell0, shell1, tol, true, operation)?;
                if part.face_iter().next().is_none() {
                    continue;
                }
                let solid = finalize(operation, part, tol)?;
                combined.extend(solid.into_boundaries());
            }
            if !touched && operand1_is_complement {
                combined.push(shell0.clone());
            }
        }
        if combined.is_empty() {
            return Err(ShapeOpsError::EmptyOutputShell { operation });
        }
        let solid = Solid::try_new(combined)
            .map_err(|source| ShapeOpsError::InvalidOutputShell { operation, source })?;
        return audit::audit_solid(operation, solid, tol);
    }
    let pair = |a: &Shell<Point3, C, S>, b: &Shell<Point3, C, S>| {
        process_one_pair_with_retry(a, b, tol, true, operation)
    };
    let mut iter0 = boundaries0.iter();
    let mut iter1 = boundaries1.iter();
    // SAFETY: `Solid::try_new` rejects solids with no boundary shells.
    let shell0 = iter0.next().unwrap();
    // SAFETY: `Solid::try_new` rejects solids with no boundary shells.
    let shell1 = iter1.next().unwrap();
    let mut and_shell = pair(shell0, shell1)?;
    for shell in iter0 {
        and_shell = pair(&and_shell, shell)?;
    }
    for shell in iter1 {
        and_shell = pair(&and_shell, shell)?;
    }
    finalize(operation, and_shell, tol)
}

/// OR operation between two solids (classic backend).
pub(crate) fn or<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    solid0: &Solid<Point3, C, S>,
    solid1: &Solid<Point3, C, S>,
    tol: f64,
) -> ClassicResult<Solid<Point3, C, S>> {
    let operation = "or";
    let pair = |a: &Shell<Point3, C, S>, b: &Shell<Point3, C, S>| {
        process_one_pair_of_shells(a, b, tol, false)
            .ok_or(ShapeOpsError::EmptyOutputShell { operation })
    };
    let mut iter0 = solid0.boundaries().iter();
    let mut iter1 = solid1.boundaries().iter();
    // SAFETY: `Solid::try_new` rejects solids with no boundary shells.
    let shell0 = iter0.next().unwrap();
    // SAFETY: `Solid::try_new` rejects solids with no boundary shells.
    let shell1 = iter1.next().unwrap();
    let mut or_shell = pair(shell0, shell1)?;
    for shell in iter0 {
        or_shell = pair(&or_shell, shell)?;
    }
    for shell in iter1 {
        or_shell = pair(&or_shell, shell)?;
    }
    finalize(operation, or_shell, tol)
}

/// Difference: the region inside `solid0` but outside `solid1` (classic backend).
pub(crate) fn difference<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    solid0: &Solid<Point3, C, S>,
    solid1: &Solid<Point3, C, S>,
    tol: f64,
) -> ClassicResult<Solid<Point3, C, S>> {
    let mut neg = solid1.clone();
    neg.not();
    let result = and(solid0, &neg, tol)?;
    let base_volume = solid_signed_volume(solid0, tol);
    let tool_volume = solid_signed_volume(solid1, tol);
    let result_volume = solid_signed_volume(&result, tol);
    let unchanged = (result_volume - base_volume).abs()
        <= 1.0e-7 * base_volume.abs().max(tool_volume.abs()).max(1.0e-12);
    if unchanged
        && tool_volume.abs() > 1.0e-12
        && difference_tool_overlaps_material(solid0, solid1, tol)
    {
        return Err(ShapeOpsError::NoEffectiveIntersection {
            operation: "difference",
        });
    }
    Ok(result)
}

/// Symmetric difference (XOR): the region inside exactly one solid (classic backend).
pub(crate) fn symmetric_difference<C: ShapeOpsCurve<S>, S: ShapeOpsSurface>(
    solid0: &Solid<Point3, C, S>,
    solid1: &Solid<Point3, C, S>,
    tol: f64,
) -> ClassicResult<Solid<Point3, C, S>> {
    let d0 = difference(solid0, solid1, tol)?;
    let d1 = difference(solid1, solid0, tol)?;
    or(&d0, &d1, tol)
}
