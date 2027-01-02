//! Structured interior plus constrained boundary-band tessellation.
//!
//! A non-planar trimmed face keeps its parameter grid. Cells wholly inside the
//! trim and untouched by a trim segment are emitted directly as two triangles;
//! the boundary band around them is triangulated by the constrained Delaunay
//! triangulator with trim and grid-interface constraints. The two regions share
//! the exact grid vertices and interface edges, so the mesh stays watertight
//! while the expensive CDT insertion is limited to the boundary band.
//!
//! Invariants: every safe cell has all four corners inside the trim and no
//! trim segment intersects its closed parameter-space rectangle; every band
//! cell registers all included corners; the interface edges get grid
//! constraints; and every triangle uses the same UV winding sign. A failure to
//! build the band returns `None` so the caller falls back to the full CDT.

use std::collections::hash_map::Entry;

use super::*;

fn cell_span(divisions: &[f64], min: f64, max: f64, cell_count: usize) -> (usize, usize) {
    let first = divisions
        .partition_point(|value| *value <= min)
        .saturating_sub(1)
        .min(cell_count - 1);
    let last = divisions
        .partition_point(|value| *value < max)
        .saturating_sub(1)
        .min(cell_count - 1);
    (first.saturating_sub(1), (last + 1).min(cell_count - 1))
}

fn segment_intersects_rect(
    p0: Point2,
    p1: Point2,
    xmin: f64,
    xmax: f64,
    ymin: f64,
    ymax: f64,
) -> bool {
    let dx = p1.x - p0.x;
    let dy = p1.y - p0.y;
    let checks = [
        (-dx, p0.x - xmin),
        (dx, xmax - p0.x),
        (-dy, p0.y - ymin),
        (dy, ymax - p0.y),
    ];
    let (mut t0, mut t1) = (0.0_f64, 1.0_f64);
    for (p, q) in checks {
        if p == 0.0 {
            if q < 0.0 {
                return false;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return false;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return false;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }
    t0 <= t1
}

fn mark_segment_cells(
    p0: Point2,
    p1: Point2,
    udiv: &[f64],
    vdiv: &[f64],
    nu_cells: usize,
    nv_cells: usize,
    cells: &mut [bool],
) {
    let (i0, i1) = cell_span(udiv, p0.x.min(p1.x), p0.x.max(p1.x), nu_cells);
    let (j0, j1) = cell_span(vdiv, p0.y.min(p1.y), p0.y.max(p1.y), nv_cells);
    // A boundary segment can sit one ulp outside the parameter division range;
    // widening the cell test by a relative margin keeps the trimmed strip in
    // the band instead of admitting a direct cell that grazes the trim.
    let span = (udiv[nu_cells] - udiv[0])
        .abs()
        .max((vdiv[nv_cells] - vdiv[0]).abs())
        .max(f64::MIN_POSITIVE);
    let margin = span * 1.0e-12;
    for i in i0..=i1 {
        for j in j0..=j1 {
            if segment_intersects_rect(
                p0,
                p1,
                udiv[i] - margin,
                udiv[i + 1] + margin,
                vdiv[j] - margin,
                vdiv[j + 1] + margin,
            ) {
                cells[i * nv_cells + j] = true;
            }
        }
    }
}

fn endpoint_line_collapsed<S: PreMeshableSurface>(
    surface: &S,
    axis: usize,
    endpoint: f64,
    other_range: (f64, f64),
) -> bool {
    let at = |other: f64| {
        if axis == 0 {
            surface.evaluate(endpoint, other)
        } else {
            surface.evaluate(other, endpoint)
        }
    };
    let start = at(other_range.0);
    let middle = at((other_range.0 + other_range.1) * 0.5);
    let end = at(other_range.1);
    start.distance(middle) <= TOLERANCE && start.distance(end) <= TOLERANCE
}

fn trim_collapsed_endpoint_division<S: PreMeshableSurface>(
    surface: &S,
    divisions: &mut Vec<f64>,
    axis: usize,
    other_range: (f64, f64),
) {
    if divisions.len() <= 2 {
        return;
    }
    let last = divisions.len() - 1;
    let start_collapsed = endpoint_line_collapsed(surface, axis, divisions[0], other_range);
    let end_collapsed = endpoint_line_collapsed(surface, axis, divisions[last], other_range);
    if start_collapsed {
        let _ = divisions.try_remove(1);
    }
    if end_collapsed && divisions.len() > 2 {
        let _ = divisions.try_remove(divisions.len() - 2);
    }
}

/// Returns whether the carrier has zero parametric curvature over the face
/// parameter rectangle, which identifies a bilinear ruled surface.
///
/// Degree-one bilinear carriers evaluate zero `derivative_uu` and
/// `derivative_vv` at every sample; curved surfaces have a nonzero second
/// derivative effect over the face span. The tolerance is relative to the
/// face extent so the test is translation-invariant and scales with the model.
fn face_is_bilinear<S>(surface: &S, range: ((f64, f64), (f64, f64)), extent: f64) -> bool
where
    S: PreMeshableSurface,
{
    let ((u0, u1), (v0, v1)) = range;
    let span_u = (u1 - u0).abs();
    let span_v = (v1 - v0).abs();
    if ![u0, u1, v0, v1, extent].into_iter().all(f64::is_finite)
        || span_u <= 0.0
        || span_v <= 0.0
        || extent <= 0.0
    {
        return false;
    }
    let curvature_limit = extent * 1.0e-12;
    const SAMPLES: [f64; 5] = [0.25, 0.75, 0.0, 0.5, 1.0];
    SAMPLES.iter().all(|&fu| {
        let u = u0 + (u1 - u0) * fu;
        SAMPLES.iter().all(|&fv| {
            let v = v0 + (v1 - v0) * fv;
            let uu = surface.derivative_uu(u, v).magnitude() * span_u * span_u;
            let vv = surface.derivative_vv(u, v).magnitude() * span_v * span_v;
            uu.is_finite() && vv.is_finite() && uu + vv <= curvature_limit
        })
    })
}

/// Out-of-plane distance between the two diagonals of a quad cell.
///
/// The midpoint offset `0.5 * (P00 + P11 - P10 - P01)` measures the bilinear
/// twist of the cell; its projection onto the diagonal normal removes in-plane
/// shear of planar trapezoids so only truly non-planar cells report a warp.
fn out_of_plane_quad_warp<S>(surface: &S, corners: [Point2; 4]) -> f64
where
    S: PreMeshableSurface,
{
    let points = corners.map(|uv| surface.evaluate(uv.x, uv.y));
    let diagonal0 = points[2] - points[0];
    let diagonal1 = points[3] - points[1];
    let normal = diagonal0.cross(diagonal1);
    let normal_magnitude = normal.magnitude();
    let diagonal_scale = diagonal0.magnitude() * diagonal1.magnitude();
    if !normal_magnitude.is_finite() || normal_magnitude <= 1.0e-12 * diagonal_scale {
        return 0.0;
    }
    let midpoint_offset =
        (points[0].to_vec() + points[2].to_vec() - points[1].to_vec() - points[3].to_vec()) * 0.5;
    midpoint_offset.dot(normal).abs() / normal_magnitude
}

pub(super) fn try_structured_tessellation<S>(
    surface: &S,
    polyboundary: &PolyBoundary,
    tolerance: f64,
    face_idx: usize,
    force_curvature: bool,
    repair_collapsed_poles: bool,
) -> Option<PolygonMesh>
where
    S: PreMeshableSurface,
{
    if !force_curvature && surface_is_nearly_planar(surface, polyboundary) {
        return None;
    }
    let range = (
        (polyboundary.uv_min.x, polyboundary.uv_max.x),
        (polyboundary.uv_min.y, polyboundary.uv_max.y),
    );
    let surface_extent = surface
        .evaluate(range.0.0, range.1.0)
        .distance(surface.evaluate(range.0.1, range.1.1))
        .max(
            surface
                .evaluate(range.0.1, range.1.0)
                .distance(surface.evaluate(range.0.0, range.1.1)),
        );
    let bilinear_twist_face = !surface_is_nearly_planar(surface, polyboundary)
        && face_is_bilinear(surface, range, surface_extent);
    let twist_tolerance = surface_extent * 1.0e-8;
    let face_warp = if bilinear_twist_face {
        out_of_plane_quad_warp(
            surface,
            [
                Point2::new(range.0.0, range.1.0),
                Point2::new(range.0.1, range.1.0),
                Point2::new(range.0.1, range.1.1),
                Point2::new(range.0.0, range.1.1),
            ],
        )
    } else {
        0.0
    };
    let twisted_bilinear_face = bilinear_twist_face && face_warp > twist_tolerance;
    let division_start = Instant::now();
    let initial_divisions = if force_curvature {
        algo::surface::parameter_division_rigid_invariant(surface, range, tolerance)
    } else {
        surface.parameter_division(range, tolerance)
    };
    let (udiv, vdiv) = densify_surface_divisions(surface, range, initial_divisions, tolerance);
    let (mut udiv, mut vdiv) = if twisted_bilinear_face {
        (
            densify_divisions(udiv, range.0, MAX_SURFACE_SPAN_INTERVALS),
            densify_divisions(vdiv, range.1, MAX_SURFACE_SPAN_INTERVALS),
        )
    } else {
        (udiv, vdiv)
    };
    let u_start_collapsed = endpoint_line_collapsed(surface, 0, udiv[0], range.1);
    let u_end_collapsed = endpoint_line_collapsed(surface, 0, udiv[udiv.len() - 1], range.1);
    let v_start_collapsed = endpoint_line_collapsed(surface, 1, vdiv[0], range.0);
    let v_end_collapsed = endpoint_line_collapsed(surface, 1, vdiv[vdiv.len() - 1], range.0);
    let full_meridian_collapse =
        (u_start_collapsed && u_end_collapsed) || (v_start_collapsed && v_end_collapsed);
    let repair_collapsed_pole = repair_collapsed_poles
        && !full_meridian_collapse
        && (u_start_collapsed || u_end_collapsed || v_start_collapsed || v_end_collapsed);
    let dense_pole_band = repair_collapsed_pole
        && tolerance < LEGACY_COARSE_TOLERANCE
        && udiv.len() >= 12
        && vdiv.len() >= 12
        && surface_extent.is_finite()
        && surface_extent > 0.0
        && tolerance <= surface_extent * 1.0e-3;
    if dense_pole_band {
        trim_collapsed_endpoint_division(surface, &mut udiv, 0, range.1);
        trim_collapsed_endpoint_division(surface, &mut vdiv, 1, range.0);
    }
    let (nu, nv) = (udiv.len(), vdiv.len());
    if nu < 2 || nv < 2 {
        return None;
    }
    let (nu_cells, nv_cells) = (nu - 1, nv - 1);
    log_mesh_trace(
        face_idx,
        "parameter_division",
        format!(
            "range=({:.6},{:.6})x({:.6},{:.6}) udiv={} vdiv={} structured=true",
            range.0.0, range.0.1, range.1.0, range.1.1, nu, nv,
        ),
        division_start,
    );

    let total_grid = nu.checked_mul(nv)?;
    if (total_grid as u64) > algo::surface::MAX_PARAMETER_DIVISION_CELLS {
        return None;
    }
    let total_boundary = polyboundary.loops.iter().map(Vec::len).sum::<usize>();
    let total_reserve = total_grid.checked_add(total_boundary)?;
    let mut uvs = Vec::<Point2>::new();
    let mut boundary_positions = Vec::<Option<Point3>>::new();
    if uvs.try_reserve(total_reserve).is_err()
        || boundary_positions.try_reserve(total_reserve).is_err()
    {
        return None;
    }
    let mut seen = HashMap::<(u64, u64), usize>::default();
    let mut boundary_ids = Vec::<usize>::new();
    let mut boundary_loops = Vec::<Vec<Option<usize>>>::with_capacity(polyboundary.loops.len());
    for curve in &polyboundary.loops {
        let mut row = Vec::with_capacity(curve.len());
        for point in curve {
            let x = spade_round(point.x);
            let y = spade_round(point.y);
            let key = (canonical_coord_bits(x), canonical_coord_bits(y));
            let id = match seen.entry(key) {
                Entry::Occupied(_) => None,
                Entry::Vacant(entry) => {
                    let id = uvs.len();
                    entry.insert(id);
                    uvs.push(Point2::new(x, y));
                    boundary_positions.push(Some(point.point));
                    boundary_ids.push(id);
                    Some(id)
                }
            };
            row.push(id);
        }
        boundary_loops.push(row);
    }

    let boundary_eps = 1.0e-9;
    let boundary_eps2 = boundary_eps * boundary_eps;
    let seam_segments = if repair_collapsed_pole {
        polyboundary
            .loops
            .iter()
            .flat_map(|curve| {
                (0..curve.len()).filter_map(move |index| {
                    let a = curve[index];
                    let b = curve[(index + 1) % curve.len()];
                    (a.seam && b.seam && a.point.distance(b.point) > TOLERANCE)
                        .then_some((a.uv, b.uv))
                })
            })
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let point_on_segment = |point: Point2, a: Point2, b: Point2| {
        let segment = b - a;
        let length2 = segment.dot(segment);
        let distance2 = if length2 <= 1.0e-30 {
            point.distance2(a)
        } else {
            let parameter = ((point - a).dot(segment) / length2).clamp(0.0, 1.0);
            point.distance2(a + segment * parameter)
        };
        distance2 <= boundary_eps2
    };
    let grid_index = |i: usize, j: usize| i * nv + j;
    let cell_index = |i: usize, j: usize| i * nv_cells + j;
    let mut inside = Vec::new();
    let mut grid_ids = Vec::new();
    let mut on_seam_grid = Vec::new();
    if inside.try_reserve_exact(total_grid).is_err()
        || grid_ids.try_reserve_exact(total_grid).is_err()
        || on_seam_grid.try_reserve_exact(total_grid).is_err()
    {
        return None;
    }
    inside.resize(total_grid, false);
    grid_ids.resize(total_grid, usize::MAX);
    on_seam_grid.resize(total_grid, false);
    for (i, &u) in udiv.iter().enumerate() {
        for (j, &v) in vdiv.iter().enumerate() {
            let uv = Point2::new(u, v);
            let on_seam = !seam_segments.is_empty()
                && seam_segments
                    .iter()
                    .any(|&(a, b)| point_on_segment(uv, a, b));
            let included = polyboundary.include(uv) || on_seam;
            if !included {
                continue;
            }
            let key = (canonical_coord_bits(u), canonical_coord_bits(v));
            let id = match seen.get(&key) {
                Some(&id) => id,
                None => {
                    let id = uvs.len();
                    uvs.push(uv);
                    boundary_positions.push(None);
                    id
                }
            };
            inside[grid_index(i, j)] = true;
            grid_ids[grid_index(i, j)] = id;
            on_seam_grid[grid_index(i, j)] = on_seam;
        }
    }

    let total_cells = nu_cells.checked_mul(nv_cells)?;
    let mut boundary_cells = Vec::new();
    if boundary_cells.try_reserve_exact(total_cells).is_err() {
        return None;
    }
    boundary_cells.resize(total_cells, false);
    for curve in &polyboundary.loops {
        let Some(mut p0) = curve.last().map(|point| point.uv) else {
            continue;
        };
        for point in curve {
            let p1 = point.uv;
            mark_segment_cells(
                p0,
                p1,
                &udiv,
                &vdiv,
                nu_cells,
                nv_cells,
                &mut boundary_cells,
            );
            p0 = p1;
        }
    }

    // Grid samples that land on a trim segment are not extra topological
    // boundary vertices: excluding them keeps a shared edge's vertex list
    // identical to the adjacent face that owns the same edge.
    let boundary_segments = polyboundary
        .loops
        .iter()
        .flat_map(|curve| {
            let mut segments = Vec::with_capacity(curve.len());
            if let Some(mut previous) = curve.last().map(|point| point.uv) {
                for point in curve {
                    let current = point.uv;
                    segments.push((previous, current));
                    previous = current;
                }
            }
            segments
        })
        .collect::<Vec<_>>();
    let mut grid_on_boundary = vec![false; nu * nv];
    for &(a, b) in &boundary_segments {
        if seam_segments
            .iter()
            .any(|&(sa, sb)| (sa == a && sb == b) || (sa == b && sb == a))
        {
            continue;
        }
        let (min_x, max_x) = (a.x.min(b.x) - boundary_eps, a.x.max(b.x) + boundary_eps);
        let (min_y, max_y) = (a.y.min(b.y) - boundary_eps, a.y.max(b.y) + boundary_eps);
        let i0 = udiv.partition_point(|value| *value < min_x);
        let i1 = udiv.partition_point(|value| *value <= max_x);
        let j0 = vdiv.partition_point(|value| *value < min_y);
        let j1 = vdiv.partition_point(|value| *value <= max_y);
        if i0 >= i1 || j0 >= j1 {
            continue;
        }
        for (offset_i, &u) in udiv[i0..i1].iter().enumerate() {
            let i = i0 + offset_i;
            for (offset_j, &v) in vdiv[j0..j1].iter().enumerate() {
                let j = j0 + offset_j;
                let index = grid_index(i, j);
                if grid_on_boundary[index] {
                    continue;
                }
                let point = Point2::new(u, v);
                if point_on_segment(point, a, b) {
                    grid_on_boundary[index] = true;
                }
            }
        }
    }
    for index in 0..nu * nv {
        if grid_on_boundary[index] && inside[index] && !on_seam_grid[index] {
            inside[index] = false;
            grid_ids[index] = usize::MAX;
        }
    }
    for i in 0..nu {
        for j in 0..nv {
            let index = grid_index(i, j);
            if !inside[index] {
                continue;
            }
            let near_collapsed_u = dense_pole_band
                && ((u_start_collapsed && (1..=2).contains(&i))
                    || (u_end_collapsed
                        && (nu.saturating_sub(3)..nu.saturating_sub(1)).contains(&i)));
            let near_collapsed_v = dense_pole_band
                && ((v_start_collapsed && (1..=2).contains(&j))
                    || (v_end_collapsed
                        && (nv.saturating_sub(3)..nv.saturating_sub(1)).contains(&j)));
            let skip = (near_collapsed_u && j % 3 != 0 && j + 1 < nv)
                || (near_collapsed_v && i % 3 != 0 && i + 1 < nu);
            if skip {
                inside[index] = false;
                grid_ids[index] = usize::MAX;
                for ci in i.saturating_sub(1)..=i.min(nu - 2) {
                    for cj in j.saturating_sub(1)..=j.min(nv - 2) {
                        if ci < nu - 1 && cj < nv - 1 {
                            boundary_cells[ci * (nv - 1) + cj] = true;
                        }
                    }
                }
            }
        }
    }

    let mut safe = vec![false; nu_cells * nv_cells];
    let mut band = vec![false; nu_cells * nv_cells];
    for i in 0..nu_cells {
        for j in 0..nv_cells {
            let a = inside[grid_index(i, j)];
            let b = inside[grid_index(i + 1, j)];
            let c = inside[grid_index(i + 1, j + 1)];
            let d = inside[grid_index(i, j + 1)];
            let index = cell_index(i, j);
            if a && b && c && d && !boundary_cells[index] {
                safe[index] = true;
            } else if a || b || c || d || boundary_cells[index] {
                band[index] = true;
            }
        }
    }

    let mut global_to_local = vec![None::<usize>; uvs.len()];
    let mut local_to_global = Vec::<usize>::new();
    let mut register = |id: usize| {
        if global_to_local[id].is_none() {
            global_to_local[id] = Some(local_to_global.len());
            local_to_global.push(id);
        }
    };
    boundary_ids.iter().copied().for_each(&mut register);
    for i in 0..nu_cells {
        for j in 0..nv_cells {
            if !band[cell_index(i, j)] {
                continue;
            }
            for (ci, cj) in [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)] {
                let id = grid_ids[grid_index(ci, cj)];
                if id != usize::MAX {
                    register(id);
                }
            }
        }
    }
    if local_to_global.len() < 3 {
        return None;
    }
    let band_points = local_to_global
        .iter()
        .map(|&id| {
            let uv = uvs[id];
            SPoint2::new(uv.x, uv.y)
        })
        .collect::<Vec<_>>();
    let mut triangulation = Cdt::bulk_load_cdt(band_points, Vec::new()).ok()?;

    let mut band_loops = Vec::<Vec<Option<FixedVertexHandle>>>::with_capacity(boundary_loops.len());
    for row in &boundary_loops {
        band_loops.push(
            row.iter()
                .map(|id| {
                    id.and_then(|id| global_to_local[id])
                        .map(FixedVertexHandle::from_index)
                })
                .collect(),
        );
    }
    let mut split_ids = boundary_ids.clone();
    split_ids.extend((0..nu * nv).filter_map(|index| {
        (on_seam_grid[index] && grid_ids[index] != usize::MAX).then_some(grid_ids[index])
    }));
    split_ids.sort_unstable();
    split_ids.dedup();
    let mut split_y = split_ids
        .iter()
        .filter_map(|&id| {
            let local = global_to_local[id]?;
            Some(SplitVertex {
                handle: FixedVertexHandle::from_index(local),
                point: uvs[id],
            })
        })
        .collect::<Vec<_>>();
    let mut split_x = split_y.clone();
    split_x.sort_by(|lhs, rhs| lhs.point.x.total_cmp(&rhs.point.x));
    split_y.sort_by(|lhs, rhs| lhs.point.y.total_cmp(&rhs.point.y));
    let mut chain = Vec::<(f64, FixedVertexHandle)>::new();
    let mut constraint_counts = (0usize, 0usize);
    let boundary_start = Instant::now();
    band_loops.iter().for_each(|row| {
        let len = row.len();
        let mut previous = None::<usize>;
        (0..len).for_each(|i| {
            let j = (i + 1) % len;
            let Some(back) = row[j] else { return };
            if let Some(previous_index) = previous {
                let Some(front) = row[previous_index] else {
                    return;
                };
                if add_boundary_constraint_through_existing_vertices(
                    &mut triangulation,
                    &split_x,
                    &split_y,
                    &mut chain,
                    front,
                    back,
                    &mut constraint_counts,
                ) {
                    previous = None;
                }
            } else {
                let Some(front) = row[i] else { return };
                if !add_boundary_constraint_through_existing_vertices(
                    &mut triangulation,
                    &split_x,
                    &split_y,
                    &mut chain,
                    front,
                    back,
                    &mut constraint_counts,
                ) {
                    previous = Some(i);
                }
            }
        });
    });
    log_mesh_trace(
        face_idx,
        "cdt_boundary",
        format!(
            "loops={} boundary_vertices={} constraints={} skipped_constraints={} structured=true",
            polyboundary.loops.len(),
            boundary_ids.len(),
            constraint_counts.0,
            constraint_counts.1,
        ),
        boundary_start,
    );

    let band_handle = |id: usize| {
        let local = global_to_local[id].expect("band grid vertex is registered");
        FixedVertexHandle::from_index(local)
    };
    let mut add_grid_edge = |triangulation: &mut Cdt, a: Option<usize>, b: Option<usize>| {
        let (Some(a), Some(b)) = (a, b) else {
            return;
        };
        let (a, b) = (grid_ids[a], grid_ids[b]);
        if a == usize::MAX || b == usize::MAX {
            return;
        }
        let (ha, hb) = (band_handle(a), band_handle(b));
        if ha == hb {
            return;
        }
        let ua = uvs[a];
        let ub = uvs[b];
        add_constraint_through_existing_vertices(
            triangulation,
            &split_x,
            &split_y,
            &mut chain,
            (ha, ua),
            (hb, ub),
        );
    };
    for i in 0..nu_cells {
        for j in 0..nv {
            let below = j > 0 && band[cell_index(i, j - 1)];
            let above = j < nv_cells && band[cell_index(i, j)];
            if below || above {
                add_grid_edge(
                    &mut triangulation,
                    Some(grid_index(i, j)),
                    Some(grid_index(i + 1, j)),
                );
            }
        }
    }
    for i in 0..nu {
        for j in 0..nv_cells {
            let left = i > 0 && band[cell_index(i - 1, j)];
            let right = i < nu_cells && band[cell_index(i, j)];
            if left || right {
                add_grid_edge(
                    &mut triangulation,
                    Some(grid_index(i, j)),
                    Some(grid_index(i, j + 1)),
                );
            }
        }
    }
    let emit_start = Instant::now();
    let mut triangles = Vec::<[usize; 3]>::new();
    let mut orientation_sign = None::<f64>;
    for face in triangulation.inner_faces() {
        let vertices = face.vertices();
        let a = vertices[0].position();
        let b = vertices[1].position();
        let c = vertices[2].position();
        let signed_area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        if signed_area.so_small2() {
            continue;
        }
        let center = Point2::new((a.x + b.x + c.x) / 3.0, (a.y + b.y + c.y) / 3.0);
        let cell_u = udiv
            .partition_point(|value| *value <= center.x)
            .saturating_sub(1)
            .min(nu_cells - 1);
        let cell_v = vdiv
            .partition_point(|value| *value <= center.y)
            .saturating_sub(1)
            .min(nv_cells - 1);
        let cell = cell_index(cell_u, cell_v);
        if !band[cell] {
            continue;
        }
        if !polyboundary.include(center) {
            continue;
        }
        if orientation_sign.is_none() {
            orientation_sign = Some(signed_area.signum());
        }
        triangles.push([
            local_to_global[vertices[0].fix().index()],
            local_to_global[vertices[1].fix().index()],
            local_to_global[vertices[2].fix().index()],
        ]);
    }
    let positive = orientation_sign.unwrap_or(1.0) > 0.0;
    // INVARIANT (WHY): On a bilinear saddle S(u,v) the mixed derivative
    // S_uv = P11 - P10 - P01 + P00 is the only nonzero second derivative, so
    // every structured cell bows out of its diagonal plane in the same
    // direction. Splitting each cell along one fixed diagonal therefore adds
    // a same-sign volume bias that flips sign with the twist sign; splitting
    // the cell symmetrically through the true surface centre P_c =
    // S(u_mid, v_mid) into four triangles integrates the bilinear cell exactly
    // for either sign and stays watertight because no shared grid edge gains a
    // vertex. Guarded by `stage2g_1a_twisted_loft_general.rs` and the bit-exact
    // `meshing_optimization_regression.rs` baseline hashes; non-bilinear or
    // planar cells keep the legacy diagonal path. Twisted bilinear faces also
    // densify to the maximal span grid so their residual boundary-band error is
    // independent of absolute model scale.
    for i in 0..nu_cells {
        for j in 0..nv_cells {
            if !safe[cell_index(i, j)] {
                continue;
            }
            let a = grid_ids[grid_index(i, j)];
            let b = grid_ids[grid_index(i + 1, j)];
            let c = grid_ids[grid_index(i + 1, j + 1)];
            let d = grid_ids[grid_index(i, j + 1)];
            if bilinear_twist_face
                && out_of_plane_quad_warp(surface, [uvs[a], uvs[b], uvs[c], uvs[d]])
                    > twist_tolerance
            {
                let center_uv =
                    Point2::new((uvs[a].x + uvs[c].x) * 0.5, (uvs[a].y + uvs[c].y) * 0.5);
                let center = uvs.len();
                uvs.push(center_uv);
                boundary_positions.push(None);
                if positive {
                    triangles.push([a, b, center]);
                    triangles.push([b, c, center]);
                    triangles.push([c, d, center]);
                    triangles.push([d, a, center]);
                } else {
                    triangles.push([a, center, b]);
                    triangles.push([b, center, c]);
                    triangles.push([c, center, d]);
                    triangles.push([d, center, a]);
                }
                continue;
            }
            // Use the lower-right to upper-left diagonal for each structured
            // cell, matching the tie choice of the constrained grid
            // triangulation so downstream Boolean meshes stay compatible.
            if positive {
                triangles.push([a, b, d]);
                triangles.push([b, c, d]);
            } else {
                triangles.push([a, d, b]);
                triangles.push([b, d, c]);
            }
        }
    }
    let mut used = vec![false; uvs.len()];
    for triangle in &triangles {
        for &id in triangle {
            used[id] = true;
        }
    }
    let mut remap = vec![usize::MAX; uvs.len()];
    let mut used_ids = Vec::new();
    for (id, &is_used) in used.iter().enumerate() {
        if is_used {
            remap[id] = used_ids.len();
            used_ids.push(id);
        }
    }
    let mut positions = Vec::with_capacity(used_ids.len());
    let mut uv_coords = Vec::with_capacity(used_ids.len());
    let mut normals = Vec::with_capacity(used_ids.len());
    for &id in &used_ids {
        let uv = uvs[id];
        let (evaluated, normal) = surface.evaluate_with_normal(uv.x, uv.y);
        positions.push(boundary_positions[id].unwrap_or(evaluated));
        uv_coords.push(Vector2::new(uv.x, uv.y));
        normals.push(normal);
    }
    let tri_faces = triangles
        .iter()
        .map(|triangle| {
            [
                [remap[triangle[0]]; 3].into(),
                [remap[triangle[1]]; 3].into(),
                [remap[triangle[2]]; 3].into(),
            ]
        })
        .collect::<Vec<[StandardVertex; 3]>>();
    let tri_faces = if tolerance < LEGACY_COARSE_TOLERANCE {
        if repair_collapsed_pole {
            sanitize_surface_triangles(tri_faces, &positions, &normals)
        } else {
            tri_faces
        }
    } else if repair_collapsed_pole {
        drop_collinear_sliver_triangles(tri_faces, &positions)
    } else {
        drop_near_coincident_triangles(tri_faces, &positions)
    };
    let mesh = PolygonMesh::debug_new(
        StandardAttributes {
            positions,
            uv_coords,
            normals,
        },
        Faces::from_tri_and_quad_faces(tri_faces, Vec::new()),
    );
    log_mesh_trace(
        face_idx,
        "trimmed",
        format!(
            "tris={} quads=0 structured=true safe_cells={} band_cells={}",
            mesh.tri_faces().len(),
            safe.iter().filter(|flag| **flag).count(),
            band.iter().filter(|flag| **flag).count(),
        ),
        emit_start,
    );
    Some(mesh)
}
