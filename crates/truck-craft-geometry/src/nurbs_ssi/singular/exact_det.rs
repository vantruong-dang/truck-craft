//! Cross-architecture exact 2x2 determinant and saddle branching arithmetic.
//!
//! All operations use pure IEEE-754 arithmetic without `f64::mul_add` so
//! `x86_64`, `aarch64`, and `wasm32-unknown-unknown` produce bit-identical
//! branching signs and tangent directions.

/// Veltkamp splitting factor for IEEE-754 `f64` (`2^27 + 1`).
const SPLITTER: f64 = 134_217_729.0;

/// Threshold above which magnitudes are scaled down before `two_prod`.
const HIGH_SCALE: f64 = 1.0e140;

/// Threshold below which non-zero magnitudes are scaled up before `two_prod`.
const LOW_SCALE: f64 = 1.0e-140;

/// Scale factor used to keep Dekker splitting inside the normal `f64` range.
const SCALE_FACTOR: f64 = 1.0e150;

/// Splits `a` into `(hi, lo)` such that `a == hi + lo` with non-overlapping bits.
#[inline]
pub fn split_f64(a: f64) -> (f64, f64) {
    let c = SPLITTER * a;
    let hi = c - (c - a);
    let lo = a - hi;
    (hi, lo)
}

/// Error-free product `a * b == prod + err` using Dekker's algorithm.
///
/// Never uses `f64::mul_add`, keeping exact parity across native and `wasm32`.
#[inline]
pub fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let prod = a * b;
    let (a_hi, a_lo) = split_f64(a);
    let (b_hi, b_lo) = split_f64(b);
    let err = ((a_hi * b_hi - prod) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
    (prod, err)
}

/// Error-free sum `a + b == sum + err` using Knuth's algorithm.
#[inline]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let bv = sum - a;
    let err = (a - (sum - bv)) + (b - bv);
    (sum, err)
}

fn scaled_det2x2(a: f64, b: f64, c: f64, d: f64) -> (f64, f64) {
    let (p1, e1) = two_prod(a, d);
    let (p2, e2) = two_prod(b, c);
    // Exact expansion of (p1 + e1) - (p2 + e2) = (p1 + e1) + (-p2 - e2).
    let (s1, t1) = two_sum(p1, -p2);
    let (s2, t2) = two_sum(e1, -e2);
    let (s3, t3) = two_sum(s1, s2);
    let err = t1 + t2 + t3;
    two_sum(s3, err)
}

/// Computes the 2x2 determinant `a * d - b * c` with Dekker/Knuth error-free
/// transformations to prevent catastrophic cancellation near zero.
#[optimize(speed)]
pub fn det2x2_exact(a: f64, b: f64, c: f64, d: f64) -> f64 {
    if !(a.is_finite() && b.is_finite() && c.is_finite() && d.is_finite()) {
        return f64::NAN;
    }
    let max_mag = a.abs().max(b.abs()).max(c.abs()).max(d.abs());
    if max_mag == 0.0 {
        return 0.0;
    }
    if max_mag > HIGH_SCALE {
        let inv = 1.0 / SCALE_FACTOR;
        let (hi, lo) = scaled_det2x2(a * inv, b * inv, c * inv, d * inv);
        (hi + lo) * SCALE_FACTOR * SCALE_FACTOR
    } else if max_mag < LOW_SCALE {
        let (hi, lo) = scaled_det2x2(
            a * SCALE_FACTOR,
            b * SCALE_FACTOR,
            c * SCALE_FACTOR,
            d * SCALE_FACTOR,
        );
        (hi + lo) / (SCALE_FACTOR * SCALE_FACTOR)
    } else {
        let (hi, lo) = scaled_det2x2(a, b, c, d);
        hi + lo
    }
}

fn canonicalize_dir(dx: f64, dy: f64) -> Option<[f64; 2]> {
    let len = (dx * dx + dy * dy).sqrt();
    if !(len.is_finite() && len > 0.0) {
        return None;
    }
    let (mut x, mut y) = (dx / len, dy / len);
    if x < -1.0e-15 || (x.abs() <= 1.0e-15 && y < 0.0) {
        x = -x;
        y = -y;
    }
    Some([x, y])
}

/// Solves `h_uu * x^2 + 2 * h_uv * x * y + h_vv * y^2 == 0` for the two
/// distinct null directions of an indefinite symmetric 2x2 Hessian.
///
/// Returns `None` when `det(H) >= 0` (elliptic, parabolic, or degenerate).
/// The returned unit vectors are sign-canonicalized and sorted
/// deterministically by `(d[0], d[1])`.
pub fn solve_saddle_directions(h_uu: f64, h_uv: f64, h_vv: f64) -> Option<[[f64; 2]; 2]> {
    let neg_det = -det2x2_exact(h_uu, h_uv, h_uv, h_vv);
    if !(neg_det.is_finite() && neg_det > 0.0) {
        return None;
    }
    let (d1, d2) = if h_uu == 0.0 && h_vv == 0.0 {
        ([0.0, 1.0], [1.0, 0.0])
    } else if h_uu.abs() >= h_vv.abs() {
        // Solve h_uu * r^2 + 2 * h_uv * r + h_vv = 0 for r = x / y.
        let s = neg_det.sqrt();
        let q = -(h_uv + if h_uv >= 0.0 { s } else { -s });
        let v1 = if q.abs() > 0.0 {
            canonicalize_dir(q, h_uu)?
        } else {
            canonicalize_dir(0.0, 1.0)?
        };
        let v2 = if q.abs() > 0.0 {
            canonicalize_dir(h_vv, q)?
        } else {
            canonicalize_dir(1.0, 0.0)?
        };
        (v1, v2)
    } else {
        // Solve h_vv * r^2 + 2 * h_uv * r + h_uu = 0 for r = y / x.
        let s = neg_det.sqrt();
        let q = -(h_uv + if h_uv >= 0.0 { s } else { -s });
        let v1 = if q.abs() > 0.0 {
            canonicalize_dir(h_vv, q)?
        } else {
            canonicalize_dir(1.0, 0.0)?
        };
        let v2 = if q.abs() > 0.0 {
            canonicalize_dir(q, h_uu)?
        } else {
            canonicalize_dir(0.0, 1.0)?
        };
        (v1, v2)
    };
    if d1[0]
        .total_cmp(&d2[0])
        .then_with(|| d1[1].total_cmp(&d2[1]))
        .is_le()
    {
        Some([d1, d2])
    } else {
        Some([d2, d1])
    }
}
