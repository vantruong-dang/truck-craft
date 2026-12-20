//! Homogeneous rational Bezier patches for subdivision-based SSI.
//!
//! The NURBS sources are split at every active knot span so the subdivision
//! stage works on positive-weight rational Bezier patches. Positive weights
//! guarantee that each patch lies inside the convex hull of its Euclidean
//! control points, which supplies exact AABB bounds and a conservative normal
//! cone without unsafe assumptions.

use super::{SsiError, SsiResult, SurfaceDomain};
use crate::prelude::*;

/// Axis-aligned bounding box in model space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Aabb3 {
    pub(crate) min: Point3,
    pub(crate) max: Point3,
}

impl Aabb3 {
    fn empty() -> Self {
        Self {
            min: Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
            max: Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
        }
    }

    fn include(&mut self, point: Point3) {
        self.min.x = self.min.x.min(point.x);
        self.min.y = self.min.y.min(point.y);
        self.min.z = self.min.z.min(point.z);
        self.max.x = self.max.x.max(point.x);
        self.max.y = self.max.y.max(point.y);
        self.max.z = self.max.z.max(point.z);
    }

    pub(crate) fn diagonal(&self) -> f64 {
        if !self.min.x.is_finite() || !self.max.x.is_finite() {
            return 0.0;
        }
        self.max.distance(self.min)
    }

    fn gap_to(&self, other: &Self, axis: usize) -> f64 {
        let (a0, a1) = (self.min[axis], self.max[axis]);
        let (b0, b1) = (other.min[axis], other.max[axis]);
        (b0 - a1).max(a0 - b1).max(0.0)
    }

    pub(crate) fn distance_to(&self, other: &Self) -> f64 {
        let dx = self.gap_to(other, 0);
        let dy = self.gap_to(other, 1);
        let dz = self.gap_to(other, 2);
        (dx * dx + dy * dy + dz * dz).sqrt()
    }

    pub(crate) fn intersects(&self, other: &Self, tolerance: f64) -> bool {
        self.distance_to(other) <= tolerance
    }
}

/// A rational Bezier surface patch with a trimmed global parameter rectangle.
#[derive(Clone, Debug)]
pub(crate) struct BezierPatch {
    pub(crate) degree_u: usize,
    pub(crate) degree_v: usize,
    pub(crate) ctrl: Vec<Vector4>,
    pub(crate) uv: SurfaceDomain,
    pub(crate) bbox: Aabb3,
}

/// Position and first/second partials in the patch-local `[0, 1]^2` frame.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SurfaceJet {
    pub(crate) point: Point3,
    pub(crate) du: Vector3,
    pub(crate) dv: Vector3,
    pub(crate) duu: Vector3,
    pub(crate) duv: Vector3,
    pub(crate) dvv: Vector3,
}

struct ControlGrid {
    knots_u: Vec<f64>,
    knots_v: Vec<f64>,
    rows: Vec<Vec<Vector4>>,
}

impl BezierPatch {
    pub(crate) fn new(
        degree_u: usize,
        degree_v: usize,
        ctrl: Vec<Vector4>,
        uv: SurfaceDomain,
    ) -> SsiResult<Self> {
        if degree_u == 0 || degree_v == 0 || ctrl.len() != (degree_u + 1) * (degree_v + 1) {
            return Err(SsiError::UnsupportedSurface);
        }
        if ctrl
            .iter()
            .any(|point| !point.w.is_finite() || point.w <= 0.0)
        {
            return Err(SsiError::UnsupportedSurface);
        }
        let bbox = control_bbox(&ctrl, degree_u + 1, degree_v + 1);
        Ok(Self {
            degree_u,
            degree_v,
            ctrl,
            uv,
            bbox,
        })
    }

    #[inline]
    fn index(&self, i: usize, j: usize) -> usize {
        i * (self.degree_v + 1) + j
    }

    pub(crate) fn point_at(&self, s: f64, t: f64) -> Point3 {
        let bu = bernstein(self.degree_u, s);
        let bv = bernstein(self.degree_v, t);
        let mut h = Vector4::zero();
        for i in 0..=self.degree_u {
            let row = i * (self.degree_v + 1);
            for j in 0..=self.degree_v {
                h += self.ctrl[row + j] * (bu[i] * bv[j]);
            }
        }
        h.to_point()
    }

    pub(crate) fn evaluate_first(&self, s: f64, t: f64) -> SurfaceJet {
        let (du, dv) = (self.degree_u, self.degree_v);
        let bu = bernstein(du, s);
        let bv = bernstein(dv, t);
        let mut h = Vector4::zero();
        for i in 0..=du {
            for j in 0..=dv {
                h += self.ctrl[self.index(i, j)] * (bu[i] * bv[j]);
            }
        }
        let w = h.w;
        if w.abs() <= f64::MIN_POSITIVE {
            return zero_jet();
        }
        let point = h.to_point();
        let pv = point.to_vec();
        let hs = if du >= 1 {
            let b1 = bernstein(du - 1, s);
            let mut acc = Vector4::zero();
            for i in 0..du {
                for j in 0..=dv {
                    let weight = du as f64 * b1[i] * bv[j];
                    acc += (self.ctrl[self.index(i + 1, j)] - self.ctrl[self.index(i, j)]) * weight;
                }
            }
            acc
        } else {
            Vector4::zero()
        };
        let ht = if dv >= 1 {
            let b1 = bernstein(dv - 1, t);
            let mut acc = Vector4::zero();
            for i in 0..=du {
                for j in 0..dv {
                    let weight = dv as f64 * bu[i] * b1[j];
                    acc += (self.ctrl[self.index(i, j + 1)] - self.ctrl[self.index(i, j)]) * weight;
                }
            }
            acc
        } else {
            Vector4::zero()
        };
        SurfaceJet {
            point,
            du: (xyz(hs) - pv * hs.w) / w,
            dv: (xyz(ht) - pv * ht.w) / w,
            duu: Vector3::zero(),
            duv: Vector3::zero(),
            dvv: Vector3::zero(),
        }
    }

    pub(crate) fn evaluate(&self, s: f64, t: f64) -> SurfaceJet {
        let (du, dv) = (self.degree_u, self.degree_v);
        let bu = bernstein(du, s);
        let bv = bernstein(dv, t);

        let mut h = Vector4::zero();
        for i in 0..=du {
            for j in 0..=dv {
                let weight = bu[i] * bv[j];
                h += self.ctrl[self.index(i, j)] * weight;
            }
        }
        let w = h.w;
        if w.abs() <= f64::MIN_POSITIVE {
            return zero_jet();
        }
        let point = h.to_point();
        let pv = point.to_vec();

        let hs = if du >= 1 {
            let b1 = bernstein(du - 1, s);
            let mut acc = Vector4::zero();
            for i in 0..du {
                for j in 0..=dv {
                    let weight = du as f64 * b1[i] * bv[j];
                    acc += (self.ctrl[self.index(i + 1, j)] - self.ctrl[self.index(i, j)]) * weight;
                }
            }
            acc
        } else {
            Vector4::zero()
        };

        let ht = if dv >= 1 {
            let b1 = bernstein(dv - 1, t);
            let mut acc = Vector4::zero();
            for i in 0..=du {
                for j in 0..dv {
                    let weight = dv as f64 * bu[i] * b1[j];
                    acc += (self.ctrl[self.index(i, j + 1)] - self.ctrl[self.index(i, j)]) * weight;
                }
            }
            acc
        } else {
            Vector4::zero()
        };

        let du_vec = (xyz(hs) - pv * hs.w) / w;
        let dv_vec = (xyz(ht) - pv * ht.w) / w;

        let hss = if du >= 2 {
            let b2 = bernstein(du - 2, s);
            let mut acc = Vector4::zero();
            for i in 0..=(du - 2) {
                for j in 0..=dv {
                    let weight = (du * (du - 1)) as f64 * b2[i] * bv[j];
                    let second = self.ctrl[self.index(i + 2, j)]
                        - self.ctrl[self.index(i + 1, j)] * 2.0
                        + self.ctrl[self.index(i, j)];
                    acc += second * weight;
                }
            }
            acc
        } else {
            Vector4::zero()
        };

        let hst = if du >= 1 && dv >= 1 {
            let b1u = bernstein(du - 1, s);
            let b1v = bernstein(dv - 1, t);
            let mut acc = Vector4::zero();
            for i in 0..du {
                for j in 0..dv {
                    let weight = (du * dv) as f64 * b1u[i] * b1v[j];
                    let mixed = self.ctrl[self.index(i + 1, j + 1)]
                        - self.ctrl[self.index(i + 1, j)]
                        - self.ctrl[self.index(i, j + 1)]
                        + self.ctrl[self.index(i, j)];
                    acc += mixed * weight;
                }
            }
            acc
        } else {
            Vector4::zero()
        };

        let htt = if dv >= 2 {
            let b2 = bernstein(dv - 2, t);
            let mut acc = Vector4::zero();
            for i in 0..=du {
                for j in 0..=(dv - 2) {
                    let weight = (dv * (dv - 1)) as f64 * bu[i] * b2[j];
                    let second = self.ctrl[self.index(i, j + 2)]
                        - self.ctrl[self.index(i, j + 1)] * 2.0
                        + self.ctrl[self.index(i, j)];
                    acc += second * weight;
                }
            }
            acc
        } else {
            Vector4::zero()
        };

        let duu = (xyz(hss) - pv * hss.w - du_vec * (2.0 * hs.w)) / w;
        let duv = (xyz(hst) - pv * hst.w - du_vec * ht.w - dv_vec * hs.w) / w;
        let dvv = (xyz(htt) - pv * htt.w - dv_vec * (2.0 * ht.w)) / w;

        SurfaceJet {
            point,
            du: du_vec,
            dv: dv_vec,
            duu,
            duv,
            dvv,
        }
    }

    fn split_u(&self) -> (Self, Self) {
        let cols = self.degree_v + 1;
        let rows = self.degree_u + 1;
        let mut left = vec![Vector4::zero(); rows * cols];
        let mut right = vec![Vector4::zero(); rows * cols];
        let mut work = vec![Vector4::zero(); rows];
        for j in 0..cols {
            for i in 0..rows {
                work[i] = self.ctrl[i * cols + j];
            }
            left[j] = work[0];
            right[(rows - 1) * cols + j] = work[rows - 1];
            for level in 1..rows {
                for i in 0..=(rows - 1 - level) {
                    work[i] = (work[i] + work[i + 1]) * 0.5;
                }
                left[level * cols + j] = work[0];
                right[(rows - 1 - level) * cols + j] = work[rows - 1 - level];
            }
        }
        let (u0, u1) = self.uv.u;
        let mid = 0.5 * (u0 + u1);
        let left_domain = SurfaceDomain {
            u: (u0, mid),
            v: self.uv.v,
        };
        let right_domain = SurfaceDomain {
            u: (mid, u1),
            v: self.uv.v,
        };
        (
            Self::new(self.degree_u, self.degree_v, left, left_domain)
                .expect("positive-weight split preserves invariants"),
            Self::new(self.degree_u, self.degree_v, right, right_domain)
                .expect("positive-weight split preserves invariants"),
        )
    }

    fn split_v(&self) -> (Self, Self) {
        let cols = self.degree_v + 1;
        let rows = self.degree_u + 1;
        let mut left = vec![Vector4::zero(); rows * cols];
        let mut right = vec![Vector4::zero(); rows * cols];
        let mut work = vec![Vector4::zero(); cols];
        for i in 0..rows {
            for j in 0..cols {
                work[j] = self.ctrl[i * cols + j];
            }
            left[i * cols] = work[0];
            right[i * cols + cols - 1] = work[cols - 1];
            for level in 1..cols {
                for j in 0..=(cols - 1 - level) {
                    work[j] = (work[j] + work[j + 1]) * 0.5;
                }
                left[i * cols + level] = work[0];
                right[i * cols + cols - 1 - level] = work[cols - 1 - level];
            }
        }
        let (v0, v1) = self.uv.v;
        let mid = 0.5 * (v0 + v1);
        let left_domain = SurfaceDomain {
            u: self.uv.u,
            v: (v0, mid),
        };
        let right_domain = SurfaceDomain {
            u: self.uv.u,
            v: (mid, v1),
        };
        (
            Self::new(self.degree_u, self.degree_v, left, left_domain)
                .expect("positive-weight split preserves invariants"),
            Self::new(self.degree_u, self.degree_v, right, right_domain)
                .expect("positive-weight split preserves invariants"),
        )
    }

    pub(crate) fn split_larger(&self, other: &Self) -> ([Self; 2], [Self; 2]) {
        let self_size = self.bbox.diagonal();
        let other_size = other.bbox.diagonal();
        let split_u = if self.degree_u >= 1 && self.degree_v >= 1 {
            if self_size >= other_size {
                self.uv.u.1 - self.uv.u.0 >= self.uv.v.1 - self.uv.v.0
            } else {
                other.uv.u.1 - other.uv.u.0 >= other.uv.v.1 - other.uv.v.0
            }
        } else {
            true
        };
        if self_size >= other_size {
            let (a, b) = if split_u {
                self.split_u()
            } else {
                self.split_v()
            };
            ([a, b], [other.clone(), other.clone()])
        } else {
            let (a, b) = if split_u {
                other.split_u()
            } else {
                other.split_v()
            };
            ([self.clone(), self.clone()], [a, b])
        }
    }

    pub(crate) fn local_to_global(&self, s: f64, t: f64) -> Point2 {
        let (u0, u1) = self.uv.u;
        let (v0, v1) = self.uv.v;
        Point2::new(u0 + s * (u1 - u0), v0 + t * (v1 - v0))
    }
}

fn xyz(v: Vector4) -> Vector3 {
    Vector3::new(v.x, v.y, v.z)
}

fn zero_jet() -> SurfaceJet {
    SurfaceJet {
        point: Point3::origin(),
        du: Vector3::zero(),
        dv: Vector3::zero(),
        duu: Vector3::zero(),
        duv: Vector3::zero(),
        dvv: Vector3::zero(),
    }
}

fn bernstein(degree: usize, t: f64) -> smallvec::SmallVec<[f64; 16]> {
    let mut values = smallvec::smallvec![0.0; degree + 1];
    match degree {
        0 => {
            values[0] = 1.0;
        }
        _ => {
            let u = 1.0 - t;
            for (i, value) in values.iter_mut().enumerate() {
                *value =
                    binomial(degree, i) as f64 * t.powi(i as i32) * u.powi((degree - i) as i32);
            }
        }
    }
    values
}

fn binomial(n: usize, k: usize) -> u128 {
    let k = k.min(n - k);
    (0..k).fold(1_u128, |acc, i| {
        acc.saturating_mul((n - i) as u128) / (i + 1) as u128
    })
}

fn control_bbox(ctrl: &[Vector4], rows: usize, cols: usize) -> Aabb3 {
    let mut bbox = Aabb3::empty();
    for i in 0..rows {
        for j in 0..cols {
            bbox.include(ctrl[i * cols + j].to_point());
        }
    }
    bbox
}

/// Splits a homogeneous B-spline surface into rational Bezier patches over `domain`.
pub(crate) fn extract_bezier_patches(
    surface: &BsplineSurface<Vector4>,
    domain: SurfaceDomain,
) -> SsiResult<Vec<BezierPatch>> {
    let knots_u = surface.knot_vector_u().to_vec();
    let knots_v = surface.knot_vector_v().to_vec();
    let ctrl = surface.control_points();
    if ctrl.is_empty() || ctrl[0].is_empty() {
        return Err(SsiError::UnsupportedSurface);
    }
    let rows = ctrl.len();
    let cols = ctrl[0].len();
    if rows + surface.udegree() + 1 != knots_u.len()
        || cols + surface.vdegree() + 1 != knots_v.len()
    {
        return Err(SsiError::UnsupportedSurface);
    }
    let degree_u = surface.udegree();
    let degree_v = surface.vdegree();
    if degree_u == 0 || degree_v == 0 {
        return Err(SsiError::UnsupportedSurface);
    }
    if !is_clamped(&knots_u, degree_u) || !is_clamped(&knots_v, degree_v) {
        return Err(SsiError::UnsupportedSurface);
    }
    let full_u = (knots_u[0], knots_u[knots_u.len() - 1]);
    let full_v = (knots_v[0], knots_v[knots_v.len() - 1]);
    let u0 = domain.u.0.max(full_u.0);
    let u1 = domain.u.1.min(full_u.1);
    let v0 = domain.v.0.max(full_v.0);
    let v1 = domain.v.1.min(full_v.1);
    if !(u1 > u0 && v1 > v0 && u0.is_finite() && u1.is_finite() && v0.is_finite() && v1.is_finite())
    {
        return Err(SsiError::InvalidDomain);
    }
    let effective = SurfaceDomain {
        u: (u0, u1),
        v: (v0, v1),
    };
    let mut grid = ControlGrid {
        knots_u,
        knots_v,
        rows: ctrl.clone(),
    };

    let u_breaks = breakpoints(&grid.knots_u, degree_u, effective.u);
    let v_breaks = breakpoints(&grid.knots_v, degree_v, effective.v);
    for (index, &u) in u_breaks.iter().enumerate() {
        let target = if index == 0 || index + 1 == u_breaks.len() {
            degree_u + 1
        } else {
            degree_u
        };
        ensure_multiplicity_u(&mut grid, u, target, degree_u)?;
    }
    for (index, &v) in v_breaks.iter().enumerate() {
        let target = if index == 0 || index + 1 == v_breaks.len() {
            degree_v + 1
        } else {
            degree_v
        };
        ensure_multiplicity_v(&mut grid, v, target, degree_v)?;
    }

    let u_spans = spans_with_controls(&grid.knots_u, grid.rows.len(), degree_u, effective.u);
    let v_spans = spans_with_controls(&grid.knots_v, grid.rows[0].len(), degree_v, effective.v);
    if u_spans.is_empty() || v_spans.is_empty() {
        return Err(SsiError::InvalidDomain);
    }
    let mut patches = Vec::with_capacity(u_spans.len() * v_spans.len());
    for &(u_start, u_stop, u_end, u_lo, u_hi) in &u_spans {
        for &(v_start, v_stop, v_end, v_lo, v_hi) in &v_spans {
            let patch_ctrl: Vec<Vector4> = grid.rows[u_start..u_stop]
                .iter()
                .flat_map(|row| row[v_start..v_stop].iter().copied())
                .collect();
            let _ = (u_end, v_end);
            let uv = SurfaceDomain {
                u: (u_lo, u_hi),
                v: (v_lo, v_hi),
            };
            patches.push(BezierPatch::new(degree_u, degree_v, patch_ctrl, uv)?);
        }
    }
    Ok(patches)
}

fn is_clamped(knots: &[f64], degree: usize) -> bool {
    let len = knots.len();
    if len <= degree + 1 {
        return false;
    }
    let start = knots[0];
    let end = knots[len - 1];
    let head = knots.iter().take_while(|&&k| k == start).count();
    let tail = knots.iter().rev().take_while(|&&k| k == end).count();
    head > degree && tail > degree
}

fn breakpoints(knots: &[f64], degree: usize, range: (f64, f64)) -> Vec<f64> {
    let mut values = vec![range.0, range.1];
    let (a, b) = (knots[0], knots[knots.len() - 1]);
    let tolerance = 1.0e-12 * (b - a).max(1.0);
    for &knot in knots {
        if knot > range.0 + tolerance && knot < range.1 - tolerance {
            values.push(knot);
        }
    }
    values.sort_by(f64::total_cmp);
    values.dedup_by(|left, right| (*left - *right).abs() <= tolerance);
    let _ = degree;
    values
}

fn ensure_multiplicity_u(
    grid: &mut ControlGrid,
    u: f64,
    target: usize,
    degree: usize,
) -> SsiResult<()> {
    let mut value = snap_knot(&grid.knots_u, u);
    if value <= grid.knots_u[0] || value >= grid.knots_u[grid.knots_u.len() - 1] {
        return Ok(());
    }
    let mut guard = 0;
    while multiplicity(&grid.knots_u, value) < target {
        insert_knot_u(grid, value)?;
        guard += 1;
        if guard > degree + 2 {
            return Err(SsiError::UnsupportedSurface);
        }
        value = snap_knot(&grid.knots_u, value);
    }
    Ok(())
}

fn ensure_multiplicity_v(
    grid: &mut ControlGrid,
    v: f64,
    target: usize,
    degree: usize,
) -> SsiResult<()> {
    let mut value = snap_knot(&grid.knots_v, v);
    if value <= grid.knots_v[0] || value >= grid.knots_v[grid.knots_v.len() - 1] {
        return Ok(());
    }
    let mut guard = 0;
    while multiplicity(&grid.knots_v, value) < target {
        insert_knot_v(grid, value)?;
        guard += 1;
        if guard > degree + 2 {
            return Err(SsiError::UnsupportedSurface);
        }
        value = snap_knot(&grid.knots_v, value);
    }
    Ok(())
}

fn snap_knot(knots: &[f64], value: f64) -> f64 {
    let scale = (knots[knots.len() - 1] - knots[0]).max(1.0);
    let tolerance = 1.0e-12 * scale;
    knots
        .iter()
        .copied()
        .find(|knot| (*knot - value).abs() <= tolerance)
        .unwrap_or(value)
}

fn multiplicity(knots: &[f64], value: f64) -> usize {
    knots.iter().filter(|&&knot| knot == value).count()
}

fn insert_knot_u(grid: &mut ControlGrid, u: f64) -> SsiResult<()> {
    let p = grid.knots_u.len() - grid.rows.len() - 1;
    let n = grid.rows.len() - 1;
    let k = grid
        .knots_u
        .iter()
        .rposition(|&x| x <= u)
        .ok_or(SsiError::InvalidDomain)?
        .min(n);
    let s = multiplicity(&grid.knots_u, u);
    if k < p || k + 1 < s {
        return Err(SsiError::UnsupportedSurface);
    }
    let cols = grid.rows[0].len();
    let mut rows = vec![vec![Vector4::zero(); cols]; n + 2];
    rows[..=(k - p)].clone_from_slice(&grid.rows[..=(k - p)]);
    rows[(k - s + 1)..=(n + 1)].clone_from_slice(&grid.rows[(k - s)..=n]);
    for i in (k - p + 1)..=(k - s) {
        let denom = grid.knots_u[i + p] - grid.knots_u[i];
        let alpha = if denom.abs() <= f64::EPSILON {
            0.0
        } else {
            (u - grid.knots_u[i]) / denom
        };
        for j in 0..cols {
            rows[i][j] = grid.rows[i][j] * alpha + grid.rows[i - 1][j] * (1.0 - alpha);
        }
    }
    grid.knots_u.insert(k + 1, u);
    grid.rows = rows;
    Ok(())
}

fn insert_knot_v(grid: &mut ControlGrid, v: f64) -> SsiResult<()> {
    let q = grid.knots_v.len() - grid.rows[0].len() - 1;
    let n = grid.rows[0].len() - 1;
    let k = grid
        .knots_v
        .iter()
        .rposition(|&x| x <= v)
        .ok_or(SsiError::InvalidDomain)?
        .min(n);
    let s = multiplicity(&grid.knots_v, v);
    if k < q || k + 1 < s {
        return Err(SsiError::UnsupportedSurface);
    }
    let rows = grid
        .rows
        .iter()
        .map(|old| {
            let mut row = vec![Vector4::zero(); old.len() + 1];
            row[..=(k - q)].copy_from_slice(&old[..=(k - q)]);
            row[(k - s + 1)..=(n + 1)].copy_from_slice(&old[(k - s)..=n]);
            for i in (k - q + 1)..=(k - s) {
                let denom = grid.knots_v[i + q] - grid.knots_v[i];
                let alpha = if denom.abs() <= f64::EPSILON {
                    0.0
                } else {
                    (v - grid.knots_v[i]) / denom
                };
                row[i] = old[i] * alpha + old[i - 1] * (1.0 - alpha);
            }
            row
        })
        .collect();
    grid.knots_v.insert(k + 1, v);
    grid.rows = rows;
    Ok(())
}

/// Returns consecutive active spans inside `range`: `(control_start, control_stop,
/// knot_index, lower_param, upper_param)`.
fn spans_with_controls(
    knots: &[f64],
    control_count: usize,
    degree: usize,
    range: (f64, f64),
) -> Vec<(usize, usize, usize, f64, f64)> {
    let tolerance = 1.0e-12 * (knots[knots.len() - 1] - knots[0]).max(1.0);
    let mut spans = Vec::new();
    for i in degree..knots.len().saturating_sub(1) {
        let a = knots[i];
        let b = knots[i + 1];
        if b <= a + tolerance {
            continue;
        }
        if a < range.0 - tolerance || b > range.1 + tolerance {
            continue;
        }
        if i < degree || i + 1 > control_count {
            continue;
        }
        spans.push((i - degree, i + 1, i, a.max(range.0), b.min(range.1)));
    }
    spans
}
