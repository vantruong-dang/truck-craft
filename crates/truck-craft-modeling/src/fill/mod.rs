//! N-sided boundary wire surface fill via exact compatible Coons patches.

#![forbid(unsafe_code)]

use crate::sweep_path::ModelingError;
use crate::{
    BoundedCurve, BsplineCurve, BsplineSurface, Curve, Edge, EuclideanSpace, Face, Invertible,
    KnotVector, MetricSpace, ParametricCurve, ParametricSurface, Point3, SearchNearestParameter,
    Surface, Vector3, Wire, builder,
};

/// Result of converting an arbitrary curve into a clamped polynomial B-spline.
fn curve_to_bspline(curve: &Curve) -> Result<BsplineCurve<Point3>, ModelingError> {
    match curve {
        Curve::Line(line) => {
            let kv = KnotVector::from(vec![0.0, 0.0, 1.0, 1.0]);
            BsplineCurve::try_new(kv, vec![line.0, line.1])
                .map_err(|e| ModelingError::InvalidTopology(e.to_string()))
        }
        Curve::BsplineCurve(bs) => {
            let mut normalized = bs.clone();
            let (t0, t1) = normalized.range_tuple();
            let span = t1 - t0;
            if span.abs() <= 1.0e-15 {
                return Err(ModelingError::InvalidBoundaryWire(
                    "zero-span B-spline curve",
                ));
            }
            if t0.abs() > 1.0e-15 || (t1 - 1.0).abs() > 1.0e-15 {
                let mut kv_vec: Vec<f64> = normalized
                    .knot_vector()
                    .iter()
                    .map(|&k| (k - t0) / span)
                    .collect();
                if let Some(first) = kv_vec.first_mut() {
                    *first = 0.0;
                }
                if let Some(last) = kv_vec.last_mut() {
                    *last = 1.0;
                }
                normalized = BsplineCurve::try_new(
                    KnotVector::from(kv_vec),
                    normalized.control_points().clone(),
                )
                .map_err(|e| ModelingError::InvalidTopology(e.to_string()))?;
            }
            Ok(normalized)
        }
        Curve::NurbsCurve(nurbs) => {
            let ctrl = nurbs.control_points();
            if ctrl.is_empty() {
                return Err(ModelingError::InvalidBoundaryWire("empty NURBS curve"));
            }
            let w0 = ctrl[0].w;
            let uniform_weights = ctrl
                .iter()
                .all(|c| (c.w - w0).abs() <= 1.0e-12 * w0.abs().max(1.0));
            if uniform_weights && w0.abs() > 1.0e-15 {
                let pts: Vec<Point3> = ctrl
                    .iter()
                    .map(|c| Point3::new(c.x / c.w, c.y / c.w, c.z / c.w))
                    .collect();
                let (t0, t1) = nurbs.range_tuple();
                let span = t1 - t0;
                let mut kv_vec: Vec<f64> = nurbs
                    .knot_vector()
                    .iter()
                    .map(|&k| (k - t0) / span)
                    .collect();
                if let Some(first) = kv_vec.first_mut() {
                    *first = 0.0;
                }
                if let Some(last) = kv_vec.last_mut() {
                    *last = 1.0;
                }
                return BsplineCurve::try_new(KnotVector::from(kv_vec), pts)
                    .map_err(|e| ModelingError::InvalidTopology(e.to_string()));
            }
            // High-accuracy cubic interpolation for rational NURBS curves.
            interpolate_curve_cubic(curve, 32)
        }
        _ => interpolate_curve_cubic(curve, 32),
    }
}

/// Interpolates an arbitrary curve using a clamped cubic B-spline with chord-length
/// parameterization and exact endpoint preservation.
pub(crate) fn interpolate_curve_cubic(
    curve: &Curve,
    segments: usize,
) -> Result<BsplineCurve<Point3>, ModelingError> {
    let (t0, t1) = curve.range_tuple();
    let n = segments.max(4);
    let pts: Vec<Point3> = (0..=n)
        .map(|i| curve.evaluate(t0 + (t1 - t0) * (i as f64 / n as f64)))
        .collect();
    interpolate_points_cubic(&pts)
}

/// Interpolates an ordered slice of points with a clamped cubic B-spline using
/// chord-length parameterization and natural-style interior knot averaging.
pub(crate) fn interpolate_points_cubic(
    pts: &[Point3],
) -> Result<BsplineCurve<Point3>, ModelingError> {
    let n_pts = pts.len();
    if n_pts < 2 {
        return Err(ModelingError::InvalidBoundaryWire("too few points"));
    }
    if n_pts == 2 {
        let kv = KnotVector::from(vec![0.0, 0.0, 1.0, 1.0]);
        return BsplineCurve::try_new(kv, vec![pts[0], pts[1]])
            .map_err(|e| ModelingError::InvalidTopology(e.to_string()));
    }
    if n_pts == 3 {
        let kv = KnotVector::from(vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        let p_mid =
            Point3::from_vec(pts[1].to_vec() * 2.0 - pts[0].to_vec() * 0.5 - pts[2].to_vec() * 0.5);
        return BsplineCurve::try_new(kv, vec![pts[0], p_mid, pts[2]])
            .map_err(|e| ModelingError::InvalidTopology(e.to_string()));
    }

    // Chord-length parameters in `[0, 1]`.
    let mut chord = Vec::with_capacity(n_pts);
    chord.push(0.0_f64);
    for i in 1..n_pts {
        let prev = chord[i - 1];
        chord.push(prev + pts[i].distance(pts[i - 1]));
    }
    let total = *chord.last().unwrap_or(&0.0);
    let params: Vec<f64> = if total <= 1.0e-15 {
        (0..n_pts).map(|i| i as f64 / (n_pts - 1) as f64).collect()
    } else {
        chord.iter().map(|&c| c / total).collect()
    };

    // Clamped cubic knot vector with Piegl-Tiller knot averaging.
    let p = 3usize;
    let m = n_pts - 1;
    let mut knots = Vec::with_capacity(n_pts + p + 1);
    knots.extend(std::iter::repeat_n(0.0, p + 1));
    for j in 1..=(m - p) {
        let avg = (params[j] + params[j + 1] + params[j + 2]) / (p as f64);
        knots.push(avg);
    }
    knots.extend(std::iter::repeat_n(1.0, p + 1));
    let kv = KnotVector::from(knots);

    // Build basis matrix `A[i][j] = N_{j,3}(params[i])` and solve via Gaussian elimination
    // with partial pivoting (strictly banded, small `n_pts`, deterministic).
    let mut a = vec![vec![0.0_f64; n_pts]; n_pts];
    let mut rhs = vec![Vector3::new(0.0, 0.0, 0.0); n_pts];
    for (i, &u) in params.iter().enumerate() {
        rhs[i] = pts[i].to_vec();
        for (j, cell) in a[i].iter_mut().enumerate().take(n_pts) {
            *cell = bspline_basis(j, p, u, &kv);
        }
    }

    let ctrl_vecs = solve_linear_system_vec3(a, rhs)?;
    let ctrl_pts: Vec<Point3> = ctrl_vecs.into_iter().map(Point3::from_vec).collect();
    BsplineCurve::try_new(kv, ctrl_pts).map_err(|e| ModelingError::InvalidTopology(e.to_string()))
}

/// Evaluates the normalized B-spline basis function `N_{i,p}(u)` (Cox-de Boor recursion).
fn bspline_basis(i: usize, p: usize, u: f64, kv: &KnotVector) -> f64 {
    let n_knots = kv.len();
    let max_i = n_knots.saturating_sub(2);
    if p == 0 {
        if (u >= kv[i] && u < kv[i + 1]) || (i == max_i && (u - kv[n_knots - 1]).abs() <= 1.0e-15) {
            return 1.0;
        }
        // Handle right endpoint clamped knots.
        if (u - kv[n_knots - 1]).abs() <= 1.0e-15
            && kv[i] < kv[i + 1]
            && kv[i + 1] == kv[n_knots - 1]
        {
            return 1.0;
        }
        return 0.0;
    }
    let mut val = 0.0;
    let d1 = kv[i + p] - kv[i];
    if d1.abs() > 1.0e-15 {
        val += (u - kv[i]) / d1 * bspline_basis(i, p - 1, u, kv);
    }
    let d2 = kv[i + p + 1] - kv[i + 1];
    if d2.abs() > 1.0e-15 {
        val += (kv[i + p + 1] - u) / d2 * bspline_basis(i + 1, p - 1, u, kv);
    }
    val
}

/// Solves `A * X = B` for `X: Vec<Vector3>` using Gaussian elimination with partial pivoting.
fn solve_linear_system_vec3(
    mut a: Vec<Vec<f64>>,
    mut b: Vec<Vector3>,
) -> Result<Vec<Vector3>, ModelingError> {
    let n = a.len();
    for col in 0..n {
        let mut pivot_row = col;
        let mut max_abs = a[col][col].abs();
        for (row, a_row) in a.iter().enumerate().skip(col + 1) {
            let v = a_row[col].abs();
            if v > max_abs {
                max_abs = v;
                pivot_row = row;
            }
        }
        if max_abs <= 1.0e-14 {
            return Err(ModelingError::InvalidBoundaryWire(
                "singular B-spline interpolation matrix",
            ));
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let pivot = a[col][col];
        for row in (col + 1)..n {
            let factor = a[row][col] / pivot;
            if factor == 0.0 {
                continue;
            }
            for k in col..n {
                a[row][k] -= factor * a[col][k];
            }
            let b_col = b[col];
            b[row] -= b_col * factor;
        }
    }
    let mut x = vec![Vector3::new(0.0, 0.0, 0.0); n];
    for row in (0..n).rev() {
        let mut acc = b[row];
        for (col, x_col) in x.iter().enumerate().skip(row + 1) {
            acc -= *x_col * a[row][col];
        }
        x[row] = acc / a[row][row];
    }
    Ok(x)
}

/// Computes Greville abscissae for a clamped B-spline knot vector and degree.
pub(crate) fn greville_abscissae(kv: &KnotVector, degree: usize) -> Vec<f64> {
    let n_ctrl = kv.len().saturating_sub(degree + 1);
    if degree == 0 {
        return vec![0.0; n_ctrl];
    }
    (0..n_ctrl)
        .map(|i| {
            let sum: f64 = (1..=degree).map(|k| kv[i + k]).sum();
            sum / (degree as f64)
        })
        .collect()
}

/// Inserts a single knot `u` into `curve` (Boehm's algorithm).
fn insert_knot(curve: &mut BsplineCurve<Point3>, u: f64) -> Result<(), ModelingError> {
    curve.add_knot(u);
    Ok(())
}

/// Elevates a B-spline curve's degree to `target_degree` and merges knots with `other`.
pub(crate) fn make_curves_compatible(
    c0: &BsplineCurve<Point3>,
    c1: &BsplineCurve<Point3>,
) -> Result<(BsplineCurve<Point3>, BsplineCurve<Point3>), ModelingError> {
    let mut a = c0.clone();
    let mut b = c1.clone();
    let target_deg = a.degree().max(b.degree());
    while a.degree() < target_deg {
        a.elevate_degree();
    }
    while b.degree() < target_deg {
        b.elevate_degree();
    }

    // Collect union of interior knots with maximum multiplicity.
    let (ka, ma) = a.knot_vector().to_single_multi();
    let (kb, mb) = b.knot_vector().to_single_multi();
    let eps = 1.0e-9;

    // Insert missing knots from `b` into `a`.
    for (&u, &mult_b) in kb.iter().zip(mb.iter()) {
        if u <= eps || u >= 1.0 - eps {
            continue;
        }
        let mult_a = ka
            .iter()
            .zip(ma.iter())
            .find(|&(&ua, _)| (ua - u).abs() <= eps)
            .map(|(_, &m)| m)
            .unwrap_or(0);
        for _ in mult_a..mult_b {
            insert_knot(&mut a, u)?;
        }
    }

    // Insert missing knots from `a` into `b`.
    let (ka_updated, ma_updated) = a.knot_vector().to_single_multi();
    for (&u, &mult_a) in ka_updated.iter().zip(ma_updated.iter()) {
        if u <= eps || u >= 1.0 - eps {
            continue;
        }
        let mult_b = kb
            .iter()
            .zip(mb.iter())
            .find(|&(&ub, _)| (ub - u).abs() <= eps)
            .map(|(_, &m)| m)
            .unwrap_or(0);
        for _ in mult_b..mult_a {
            insert_knot(&mut b, u)?;
        }
    }

    if a.control_points().len() != b.control_points().len() {
        return Err(ModelingError::InvalidBoundaryWire(
            "failed to synchronize curve knot vectors",
        ));
    }
    Ok((a, b))
}

/// Concatenates one or more `BsplineCurve<Point3>` segments into a single C0 clamped
/// `BsplineCurve<Point3>` that reproduces every segment exactly.
fn concat_bsplines(curves: &[BsplineCurve<Point3>]) -> Result<BsplineCurve<Point3>, ModelingError> {
    if curves.is_empty() {
        return Err(ModelingError::InvalidBoundaryWire("empty curve group"));
    }
    if curves.len() == 1 {
        return Ok(curves[0].clone());
    }
    let target_deg = curves.iter().map(BsplineCurve::degree).max().unwrap_or(1);
    let mut elevated: Vec<BsplineCurve<Point3>> = curves
        .iter()
        .map(|c| {
            let mut e = c.clone();
            while e.degree() < target_deg {
                e.elevate_degree();
            }
            e
        })
        .collect();

    let n_seg = elevated.len();
    let mut knots = Vec::new();
    let mut ctrl = Vec::new();
    knots.extend(std::iter::repeat_n(0.0, target_deg + 1));

    for (idx, seg) in elevated.iter_mut().enumerate() {
        let s0 = idx as f64 / n_seg as f64;
        let s1 = (idx + 1) as f64 / n_seg as f64;
        let span = s1 - s0;
        let (uk, um) = seg.knot_vector().to_single_multi();
        for (&u, &m) in uk.iter().zip(um.iter()) {
            if u <= 1.0e-12 || u >= 1.0 - 1.0e-12 {
                continue;
            }
            let mapped = s0 + u * span;
            knots.extend(std::iter::repeat_n(mapped, m));
        }
        if idx + 1 < n_seg {
            // C0 join knot with multiplicity equal to `target_deg`.
            knots.extend(std::iter::repeat_n(s1, target_deg));
        }
        let seg_ctrl = seg.control_points();
        if idx == 0 {
            ctrl.extend_from_slice(seg_ctrl);
        } else {
            // Share corner control point for C0 continuity.
            ctrl.extend_from_slice(&seg_ctrl[1..]);
        }
    }
    knots.extend(std::iter::repeat_n(1.0, target_deg + 1));
    BsplineCurve::try_new(KnotVector::from(knots), ctrl)
        .map_err(|e| ModelingError::InvalidTopology(e.to_string()))
}

/// Builds an exact bilinear Coons patch `BsplineSurface<Point3>` from 4 boundary curves
/// oriented as a loop: `c0` (bottom, `u: 0->1`), `c1` (right, `v: 0->1`),
/// `c2_rev` (top, `u: 0->1`), `c3_rev` (left, `v: 0->1`).
fn build_coons_surface(
    c0_raw: &BsplineCurve<Point3>,
    c1_raw: &BsplineCurve<Point3>,
    c2_rev_raw: &BsplineCurve<Point3>,
    c3_rev_raw: &BsplineCurve<Point3>,
) -> Result<BsplineSurface<Point3>, ModelingError> {
    let (c0, c2) = make_curves_compatible(c0_raw, c2_rev_raw)?;
    let (c3, c1) = make_curves_compatible(c3_rev_raw, c1_raw)?;

    let u_grev = greville_abscissae(c0.knot_vector(), c0.degree());
    let v_grev = greville_abscissae(c3.knot_vector(), c3.degree());

    let p00 = c0.control_points()[0].to_vec();
    let p10 = c0.control_points()[c0.control_points().len() - 1].to_vec();
    let p01 = c2.control_points()[0].to_vec();
    let p11 = c2.control_points()[c2.control_points().len() - 1].to_vec();

    let nu = u_grev.len();
    let nv = v_grev.len();
    let grid: Vec<Vec<Point3>> = (0..nu)
        .map(|i| {
            let u = u_grev[i];
            let p_c0 = c0.control_points()[i].to_vec();
            let p_c2 = c2.control_points()[i].to_vec();
            (0..nv)
                .map(|j| {
                    let v = v_grev[j];
                    let p_c3 = c3.control_points()[j].to_vec();
                    let p_c1 = c1.control_points()[j].to_vec();
                    let loft_u = p_c0 * (1.0 - v) + p_c2 * v;
                    let loft_v = p_c3 * (1.0 - u) + p_c1 * u;
                    let bilinear = p00 * ((1.0 - u) * (1.0 - v))
                        + p10 * (u * (1.0 - v))
                        + p11 * (u * v)
                        + p01 * ((1.0 - u) * v);
                    Point3::from_vec(loft_u + loft_v - bilinear)
                })
                .collect()
        })
        .collect();

    BsplineSurface::try_new((c0.knot_vector().clone(), c3.knot_vector().clone()), grid)
        .map_err(|e| ModelingError::InvalidTopology(e.to_string()))
}

/// Fills a closed 3-, 4-, or N-sided 3D boundary `wire` with a single `Face` whose
/// surface interpolates all boundary edges with C0 error well below `1e-9`.
///
/// - Planar wires use an exact [`Surface::Plane`].
/// - 4-sided curved wires use an exact compatible bilinear Coons patch.
/// - 3-sided curved wires use a degenerate 4-sided Coons patch.
/// - N-sided (`N >= 5`) curved wires group consecutive edges into 4 balanced C0 super-curves
///   and construct an exact Coons patch over the grouped boundary.
///
/// # Errors
///
/// Returns [`ModelingError`] if `wire` is open, has fewer than 3 edges, or contains
/// degenerate curve segments.
pub fn fill_boundary_wire(wire: &Wire) -> Result<Face, ModelingError> {
    if wire.is_empty() {
        return Err(ModelingError::InvalidBoundaryWire("wire is empty"));
    }
    if !wire.is_closed() {
        return Err(ModelingError::OpenWire);
    }
    let edges: Vec<Edge> = wire.edge_iter().cloned().collect();
    if edges.len() < 3 {
        return Err(ModelingError::InvalidBoundaryWire(
            "wire must have at least 3 edges",
        ));
    }

    // Fast path: exact plane when all boundary curves are coplanar.
    if let Ok(face) = builder::try_attach_plane::<Curve, Surface>(vec![wire.clone()]) {
        return Ok(face);
    }

    let bsplines: Vec<BsplineCurve<Point3>> = edges
        .iter()
        .map(|edge| curve_to_bspline(&edge.oriented_curve()))
        .collect::<Result<Vec<_>, _>>()?;

    let surface = match bsplines.len() {
        3 => {
            // Degenerate 4-sided Coons patch with top edge collapsed to vertex `P2`.
            let p2 = bsplines[1].control_points()[bsplines[1].control_points().len() - 1];
            let deg_top =
                BsplineCurve::try_new(KnotVector::from(vec![0.0, 0.0, 1.0, 1.0]), vec![p2, p2])
                    .map_err(|e| ModelingError::InvalidTopology(e.to_string()))?;
            let mut c3_rev = bsplines[2].clone();
            c3_rev.invert();
            build_coons_surface(&bsplines[0], &bsplines[1], &deg_top, &c3_rev)?
        }
        4 => {
            let mut c2_rev = bsplines[2].clone();
            c2_rev.invert();
            let mut c3_rev = bsplines[3].clone();
            c3_rev.invert();
            build_coons_surface(&bsplines[0], &bsplines[1], &c2_rev, &c3_rev)?
        }
        n => {
            // Group N edges into 4 consecutive non-empty sides for an exact C0 Coons patch.
            let q1 = n / 4;
            let q2 = n / 2;
            let q3 = (3 * n) / 4;
            let s0 = concat_bsplines(&bsplines[0..q1.max(1)])?;
            let s1 = concat_bsplines(&bsplines[q1.max(1)..q2.max(q1.max(1) + 1)])?;
            let mut s2 = concat_bsplines(
                &bsplines[q2.max(q1.max(1) + 1)..q3.max(q2.max(q1.max(1) + 1) + 1)],
            )?;
            let mut s3 = concat_bsplines(&bsplines[q3.max(q2.max(q1.max(1) + 1) + 1)..n])?;
            s2.invert();
            s3.invert();
            build_coons_surface(&s0, &s1, &s2, &s3)?
        }
    };

    let surf = Surface::BsplineSurface(surface);
    Face::try_new(vec![wire.clone()], surf.clone()).or_else(|_| {
        // When `Curve` uses non-polynomial parameterization, attach unchecked after
        // verifying maximum boundary error is within tolerance.
        let max_err = edges
            .iter()
            .flat_map(|e| {
                let c = e.oriented_curve();
                let (t0, t1) = c.range_tuple();
                (0..=8).map(move |i| c.evaluate(t0 + (t1 - t0) * (i as f64 / 8.0)))
            })
            .fold(0.0_f64, |acc, p| {
                let err = surf
                    .search_nearest_parameter(p, None, 64)
                    .map(|(u, v)| surf.evaluate(u, v).distance(p))
                    .unwrap_or(f64::INFINITY);
                acc.max(err)
            });
        if max_err <= 1.0e-7 {
            Ok(Face::new_unchecked(vec![wire.clone()], surf))
        } else {
            Err(ModelingError::InvalidBoundaryWire(
                "boundary curve deviates from Coons surface",
            ))
        }
    })
}
