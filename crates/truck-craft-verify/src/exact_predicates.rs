//! Adaptive exact orientation predicates and symbolic-perturbation helpers.
//!
//! The fast path uses a conservative `f64` filter. When the filter cannot
//! certify the sign, the fallback evaluates the determinant exactly as a sum
//! of dyadic integer products (no floating-point approximation remains). All
//! arithmetic is plain IEEE `f64` and integer arithmetic, without fused
//! multiply-add, so native and `wasm32` targets produce identical signs.

/// Canonical globally welded vertex key `(x, y, z)`.
///
/// `-0.0` is canonicalized to `+0.0` before taking bit patterns, so duplicate
/// seam vertices and shared edges perturb identically.
// INVARIANT (WHY): Duplicate seam vertices and `-0.0`/`+0.0` aliases must map
// to one canonical key so shared mesh edges net to zero consistently.
// Guarded by welded_vertex_key_canonicalizes_negative_zero.
pub fn welded_vertex_key(point: [f64; 3]) -> (u64, u64, u64) {
    let canonical = |value: f64| {
        if value == 0.0 {
            0.0_f64.to_bits()
        } else {
            value.to_bits()
        }
    };
    (
        canonical(point[0]),
        canonical(point[1]),
        canonical(point[2]),
    )
}

/// Exact sign of the signed area of triangle `(a, b, c)`.
///
/// Returns `1` for counter-clockwise, `-1` for clockwise, and `0` for a
/// degenerate (collinear or repeated-vertex) triangle. Non-finite coordinates
/// fail closed with `0`.
// INVARIANT (WHY): The adaptive filter must return the exact `i128` sign for
// every finite binary64 triangle, including near-collinear one-ULP cases.
// Guarded by orient2d_matches_exact_i128_over_ten_thousand_point_sets.
pub fn orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> i8 {
    if ![a[0], a[1], b[0], b[1], c[0], c[1]]
        .iter()
        .all(|value| value.is_finite())
    {
        return 0;
    }
    if (a[0] == c[0] && a[1] == c[1])
        || (b[0] == c[0] && b[1] == c[1])
        || (a[0] == b[0] && a[1] == b[1])
        || (a[0] == b[0] && b[0] == c[0])
        || (a[1] == b[1] && b[1] == c[1])
    {
        return 0;
    }
    let ax = a[0] - c[0];
    let ay = a[1] - c[1];
    let bx = b[0] - c[0];
    let by = b[1] - c[1];
    let detleft = ax * by;
    let detright = ay * bx;
    let det = detleft - detright;
    let permanent = detleft.abs() + detright.abs();
    let filter_ok = det.is_finite()
        && permanent.is_finite()
        && !ax.is_subnormal()
        && !ay.is_subnormal()
        && !bx.is_subnormal()
        && !by.is_subnormal()
        && det.abs() > 2.0e-14 * permanent;
    if filter_ok {
        if det > 0.0 { 1 } else { -1 }
    } else {
        exact_orient2d(a, b, c)
    }
}

/// Exact sign of the signed volume of tetrahedron `(a, b, c, d)`.
///
/// The sign matches `det(a - d, b - d, c - d)`: positive when `d` lies on the
/// negative side of the oriented plane `(a, b, c)`. Non-finite coordinates
/// fail closed with `0`.
// INVARIANT (WHY): The adaptive filter must return the exact `i128` sign for
// coplanar and one-ULP near-coplanar inputs across the documented scales.
// Guarded by orient3d_matches_exact_i128_over_ten_thousand_point_sets.
pub fn orient3d(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> i8 {
    if [a, b, c, d]
        .iter()
        .flatten()
        .any(|value| !value.is_finite())
    {
        return 0;
    }
    let adx = a[0] - d[0];
    let ady = a[1] - d[1];
    let adz = a[2] - d[2];
    let bdx = b[0] - d[0];
    let bdy = b[1] - d[1];
    let bdz = b[2] - d[2];
    let cdx = c[0] - d[0];
    let cdy = c[1] - d[1];
    let cdz = c[2] - d[2];
    let p1 = bdy * cdz;
    let p2 = bdz * cdy;
    let p3 = bdz * cdx;
    let p4 = bdx * cdz;
    let p5 = bdx * cdy;
    let p6 = bdy * cdx;
    let det = adx * (p1 - p2) + ady * (p3 - p4) + adz * (p5 - p6);
    let permanent = adx.abs() * (p1.abs() + p2.abs())
        + ady.abs() * (p3.abs() + p4.abs())
        + adz.abs() * (p5.abs() + p6.abs());
    let differences = [adx, ady, adz, bdx, bdy, bdz, cdx, cdy, cdz];
    let filter_ok = det.is_finite()
        && permanent.is_finite()
        && differences.iter().all(|value| !value.is_subnormal())
        && det.abs() > 2.0e-14 * permanent;
    if filter_ok {
        if det > 0.0 { 1 } else { -1 }
    } else {
        exact_orient3d(a, b, c, d)
    }
}

/// Alias for [`orient2d`] returning the exact orientation sign.
// INVARIANT (WHY): The sign alias must stay exactly equivalent to `orient2d`.
// Guarded by orient2d_matches_exact_i128_over_ten_thousand_point_sets.
pub fn orient2d_sign(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> i8 {
    orient2d(a, b, c)
}

/// Alias for [`orient3d`] returning the exact orientation sign.
// INVARIANT (WHY): The sign alias must stay exactly equivalent to `orient3d`.
// Guarded by orient3d_matches_exact_i128_over_ten_thousand_point_sets.
pub fn orient3d_sign(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> i8 {
    orient3d(a, b, c, d)
}

/// Exact symbolic edge-classification sign for the perturbed query point
/// `q_eps = (q.x + eps1, q.y + eps2)` with `eps2 << eps1`.
///
/// For edge `a -> b`, the sign is evaluated lexicographically as
/// `(real orient2d, y_a - y_b, x_b - x_a)`.
// INVARIANT (WHY): Reversing an edge must negate the symbolic side so adjacent
// triangles perturb a shared edge consistently.
// Guarded by sos_edge_and_plane_tie_breaks_are_antisymmetric.
pub fn orient2d_sos_edge(a: [f64; 2], b: [f64; 2], q: [f64; 2]) -> i8 {
    let real = orient2d(a, b, q);
    if real != 0 {
        return real;
    }
    let eps1 = compare_sign(a[1], b[1]);
    if eps1 != 0 {
        return eps1;
    }
    compare_sign(b[0], a[0])
}

/// Exact sign of the dominated perturbation coefficient of
/// `orient3d(a, b, c, q_eps)` for `q_eps = (x + eps1, y + eps2, z + eps3)`
/// with `eps3 << eps2 << eps1`, when the real part vanishes.
// INVARIANT (WHY): The symbolic supporting-plane tie break must resolve every
// projected edge and axis deterministically instead of falling through to zero.
// Guarded by sos_edge_and_plane_tie_breaks_are_antisymmetric.
pub fn orient3d_sos_tie_break(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> i8 {
    let nx = orient2d([a[1], a[2]], [b[1], b[2]], [c[1], c[2]]);
    if nx != 0 {
        return -nx;
    }
    let ny = orient2d([a[2], a[0]], [b[2], b[0]], [c[2], c[0]]);
    if ny != 0 {
        return -ny;
    }
    let nz = orient2d([a[0], a[1]], [b[0], b[1]], [c[0], c[1]]);
    -nz
}

/// Exact signed-volume sign for `q_eps = q + (eps1, eps2, eps3)` where
/// `eps3 << eps2 << eps1`.
// INVARIANT (WHY): A query on a supporting plane must use the exact symbolic
// tie break rather than an ambiguous real zero.
// Guarded by sos_edge_and_plane_tie_breaks_are_antisymmetric.
pub fn orient3d_sos(a: [f64; 3], b: [f64; 3], c: [f64; 3], q: [f64; 3]) -> i8 {
    let real = orient3d(a, b, c, q);
    if real != 0 {
        real
    } else {
        orient3d_sos_tie_break(a, b, c)
    }
}

// INVARIANT (WHY): General ray directions need an exact 2D orientation in the
// plane perpendicular to the direction, evaluated as `det(a - q, b - q, d)`.
// Guarded by direction_projected_predicates_match_i128_oracle.
pub(crate) fn det2_along_direction(
    a: [f64; 3],
    b: [f64; 3],
    q: [f64; 3],
    direction: [f64; 3],
) -> i8 {
    if [a, b, q, direction]
        .iter()
        .flatten()
        .any(|value| !value.is_finite())
    {
        return 0;
    }
    let ax = a[0] - q[0];
    let ay = a[1] - q[1];
    let az = a[2] - q[2];
    let bx = b[0] - q[0];
    let by = b[1] - q[1];
    let bz = b[2] - q[2];
    let t1 = by * direction[2] - bz * direction[1];
    let t2 = bz * direction[0] - bx * direction[2];
    let t3 = bx * direction[1] - by * direction[0];
    let det = ax * t1 + ay * t2 + az * t3;
    let permanent = ax.abs() * (by.abs() * direction[2].abs() + bz.abs() * direction[1].abs())
        + ay.abs() * (bz.abs() * direction[0].abs() + bx.abs() * direction[2].abs())
        + az.abs() * (bx.abs() * direction[1].abs() + by.abs() * direction[0].abs());
    let inputs = [ax, ay, az, bx, by, bz];
    let filter_ok = det.is_finite()
        && permanent.is_finite()
        && inputs.iter().all(|value| !value.is_subnormal())
        && det.abs() > 2.0e-14 * permanent;
    if filter_ok {
        if det > 0.0 { 1 } else { -1 }
    } else {
        exact_det2_along_direction(a, b, q, direction)
    }
}

// INVARIANT (WHY): The symbolic query perturbation must generalize to retry
// ray directions while keeping the exact `eps1 >> eps2 >> eps3` order.
// Guarded by direction_projected_predicates_match_i128_oracle.
pub(crate) fn det2_sos_along_direction(
    a: [f64; 3],
    b: [f64; 3],
    q: [f64; 3],
    direction: [f64; 3],
) -> i8 {
    let real = det2_along_direction(a, b, q, direction);
    if real != 0 {
        return real;
    }
    let dx = direction[0];
    let dy = direction[1];
    let dz = direction[2];
    let e1 = [(1, a[1], dz), (-1, b[1], dz), (-1, a[2], dy), (1, b[2], dy)];
    let e2 = [(1, a[2], dx), (-1, b[2], dx), (-1, a[0], dz), (1, b[0], dz)];
    let e3 = [(1, a[0], dy), (-1, b[0], dy), (-1, a[1], dx), (1, b[1], dx)];
    for terms in [e1, e2, e3] {
        let sign = sum_sign(
            terms
                .into_iter()
                .filter_map(|(sign, value, coefficient)| product_term(sign, &[value, coefficient]))
                .collect(),
        );
        if sign != 0 {
            return sign;
        }
    }
    0
}

fn exact_det2_along_direction(a: [f64; 3], b: [f64; 3], q: [f64; 3], direction: [f64; 3]) -> i8 {
    let mut terms = Vec::with_capacity(36);
    push_det3_terms(1, a, b, direction, &mut terms);
    push_det3_terms(-1, q, b, direction, &mut terms);
    push_det3_terms(-1, a, q, direction, &mut terms);
    sum_sign(terms)
}

fn push_det3_terms(
    coefficient: i8,
    left: [f64; 3],
    right: [f64; 3],
    direction: [f64; 3],
    terms: &mut Vec<ProductTerm>,
) {
    let permutations: [([usize; 3], i8); 6] = [
        ([0, 1, 2], 1),
        ([0, 2, 1], -1),
        ([1, 0, 2], -1),
        ([1, 2, 0], 1),
        ([2, 0, 1], 1),
        ([2, 1, 0], -1),
    ];
    permutations
        .into_iter()
        .filter_map(|(columns, sign)| {
            product_term(
                coefficient * sign,
                &[left[columns[0]], right[columns[1]], direction[columns[2]]],
            )
        })
        .for_each(|term| terms.push(term));
}

fn compare_sign(left: f64, right: f64) -> i8 {
    if left > right {
        1
    } else if left < right {
        -1
    } else {
        0
    }
}

#[derive(Clone, Copy, Debug)]
struct Dyadic {
    sign: i8,
    mantissa: u64,
    exponent: i32,
}

fn decode(value: f64) -> Option<Dyadic> {
    if !value.is_finite() || value == 0.0 {
        return None;
    }
    let bits = value.to_bits();
    let negative = (bits >> 63) != 0;
    let exponent_bits = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & ((1_u64 << 52) - 1);
    let (mut mantissa, mut exponent) = if exponent_bits == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1_u64 << 52), exponent_bits - 1023 - 52)
    };
    let trailing = mantissa.trailing_zeros();
    mantissa >>= trailing;
    exponent += trailing as i32;
    Some(Dyadic {
        sign: if negative { -1 } else { 1 },
        mantissa,
        exponent,
    })
}

#[derive(Clone, Debug)]
struct ProductTerm {
    sign: i8,
    limbs: Vec<u32>,
    exponent: i32,
}

fn mantissa_limbs(mantissa: u64) -> Vec<u32> {
    let low = mantissa as u32;
    let high = (mantissa >> 32) as u32;
    if high == 0 {
        vec![low]
    } else {
        vec![low, high]
    }
}

fn multiply_limbs(left: &[u32], right: &[u32]) -> Vec<u32> {
    let mut product = vec![0_u32; left.len() + right.len() + 1];
    left.iter().enumerate().for_each(|(index, &left_limb)| {
        let mut carry = 0_u64;
        right.iter().enumerate().for_each(|(offset, &right_limb)| {
            let slot = index + offset;
            let current =
                product[slot] as u64 + u64::from(left_limb) * u64::from(right_limb) + carry;
            product[slot] = current as u32;
            carry = current >> 32;
        });
        let mut slot = index + right.len();
        while carry != 0 {
            if slot >= product.len() {
                product.push(0);
            }
            let current = product[slot] as u64 + carry;
            product[slot] = current as u32;
            carry = current >> 32;
            slot += 1;
        }
    });
    while product.last() == Some(&0) {
        product.pop();
    }
    product
}

fn product_term(coefficient: i8, factors: &[f64]) -> Option<ProductTerm> {
    let mut sign = coefficient;
    let mut limbs = vec![1_u32];
    let mut exponent = 0_i32;
    for &factor in factors {
        let dyadic = decode(factor)?;
        sign *= dyadic.sign;
        exponent += dyadic.exponent;
        limbs = multiply_limbs(&limbs, &mantissa_limbs(dyadic.mantissa));
    }
    Some(ProductTerm {
        sign,
        limbs,
        exponent,
    })
}

fn sum_sign(terms: Vec<ProductTerm>) -> i8 {
    let filtered: Vec<_> = terms
        .into_iter()
        .filter(|term| term.sign != 0 && !term.limbs.is_empty())
        .collect();
    if filtered.is_empty() {
        return 0;
    }
    let min_exponent = filtered.iter().map(|term| term.exponent).min().unwrap_or(0);
    let max_bit = filtered
        .iter()
        .map(|term| i64::from(term.exponent) + 32 * term.limbs.len() as i64)
        .max()
        .unwrap_or(0);
    let limb_count = ((max_bit - i64::from(min_exponent) + 31) / 32) as usize + 3;
    let mut accumulator = vec![0_i128; limb_count];
    filtered.iter().for_each(|term| {
        let bit_offset = (term.exponent - min_exponent) as u64;
        let limb_offset = (bit_offset / 32) as usize;
        let shift = (bit_offset % 32) as u32;
        term.limbs.iter().enumerate().for_each(|(index, &limb)| {
            let low = ((u64::from(limb) << shift) & 0xffff_ffff) as i128;
            accumulator[limb_offset + index] += i128::from(term.sign) * low;
            if shift != 0 {
                let high = (limb >> (32 - shift)) as i128;
                accumulator[limb_offset + index + 1] += i128::from(term.sign) * high;
            }
        });
    });
    let base = 1_i128 << 32;
    (0..accumulator.len() - 1).for_each(|index| {
        let carry = accumulator[index].div_euclid(base);
        accumulator[index] -= carry * base;
        accumulator[index + 1] += carry;
    });
    let top = accumulator[accumulator.len() - 1];
    if top > 0 {
        1
    } else if top < 0 {
        -1
    } else if accumulator.iter().any(|&limb| limb != 0) {
        1
    } else {
        0
    }
}

fn exact_orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> i8 {
    let ax = a[0];
    let ay = a[1];
    let bx = b[0];
    let by = b[1];
    let cx = c[0];
    let cy = c[1];
    let terms = [
        (1_i8, bx, cy),
        (-1, bx, ay),
        (-1, ax, cy),
        (-1, by, cx),
        (1, by, ax),
        (1, ay, cx),
    ]
    .into_iter()
    .filter_map(|(sign, left, right)| product_term(sign, &[left, right]))
    .collect();
    sum_sign(terms)
}

fn exact_orient3d(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> i8 {
    let points = [a, b, c, d];
    let mut terms = Vec::with_capacity(24);
    let mut permutation = [0_usize; 4];
    let mut used = [false; 4];
    push_det4_terms(0, &mut permutation, &mut used, 1, &points, &mut terms);
    sum_sign(terms)
}

fn push_det4_terms(
    row: usize,
    permutation: &mut [usize; 4],
    used: &mut [bool; 4],
    sign: i8,
    points: &[[f64; 3]; 4],
    terms: &mut Vec<ProductTerm>,
) {
    if row == 4 {
        let mut factors = [0.0_f64; 3];
        let mut count = 0_usize;
        (0..4).for_each(|row_index| {
            let column = permutation[row_index];
            if column < 3 {
                factors[count] = points[row_index][column];
                count += 1;
            }
        });
        if let Some(term) = product_term(sign, &factors[..count]) {
            terms.push(term);
        }
    } else {
        (0..4).for_each(|column| {
            if !used[column] {
                let greater_used = ((column + 1)..4).filter(|&other| used[other]).count();
                let next_sign = if greater_used % 2 == 0 { sign } else { -sign };
                used[column] = true;
                permutation[row] = column;
                push_det4_terms(row + 1, permutation, used, next_sign, points, terms);
                used[column] = false;
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct SplitMix64 {
        state: u64,
    }

    impl SplitMix64 {
        fn new(seed: u64) -> Self {
            Self { state: seed }
        }

        fn next_u64(&mut self) -> u64 {
            self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut value = self.state;
            value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            value ^ (value >> 31)
        }

        fn signed(&mut self, bound: i64) -> i64 {
            let span = (bound as u64) * 2 + 1;
            (self.next_u64() % span) as i64 - bound
        }
    }

    fn minimal_dyadic(value: f64) -> (i8, u64, i32) {
        let bits = value.to_bits();
        let negative = (bits >> 63) != 0;
        let exponent_bits = ((bits >> 52) & 0x7ff) as i32;
        let fraction = bits & ((1_u64 << 52) - 1);
        let (mut mantissa, mut exponent) = if exponent_bits == 0 {
            (fraction, -1074)
        } else {
            (fraction | (1_u64 << 52), exponent_bits - 1023 - 52)
        };
        if mantissa == 0 {
            return (0, 0, 0);
        }
        let trailing = mantissa.trailing_zeros();
        mantissa >>= trailing;
        exponent += trailing as i32;
        (if negative { -1 } else { 1 }, mantissa, exponent)
    }

    fn common_exponent(values: &[f64]) -> i32 {
        let mut min_exp = i32::MAX;
        values.iter().for_each(|&value| {
            let (sign, _, exponent) = minimal_dyadic(value);
            if sign != 0 && exponent < min_exp {
                min_exp = exponent;
            }
        });
        if min_exp == i32::MAX { 0 } else { min_exp }
    }

    fn integer_at(value: f64, exponent: i32) -> Option<i128> {
        let (sign, mantissa, value_exp) = minimal_dyadic(value);
        if sign == 0 {
            return Some(0);
        }
        let shift = (value_exp - exponent) as u32;
        let magnitude = (mantissa as i128).checked_shl(shift)?;
        Some(if sign < 0 { -magnitude } else { magnitude })
    }

    fn exact_i128_orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> Option<i128> {
        let values = [a[0], a[1], b[0], b[1], c[0], c[1]];
        let exponent = common_exponent(&values);
        let ax = integer_at(a[0], exponent)?;
        let ay = integer_at(a[1], exponent)?;
        let bx = integer_at(b[0], exponent)?;
        let by = integer_at(b[1], exponent)?;
        let cx = integer_at(c[0], exponent)?;
        let cy = integer_at(c[1], exponent)?;
        (bx - ax)
            .checked_mul(cy - ay)?
            .checked_sub((by - ay).checked_mul(cx - ax)?)
    }

    fn exact_i128_orient3d(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> Option<i128> {
        let values = [
            a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], d[0], d[1], d[2],
        ];
        let exponent = common_exponent(&values);
        let sub = |left: [f64; 3], right: [f64; 3]| -> Option<[i128; 3]> {
            Some([
                integer_at(left[0], exponent)? - integer_at(right[0], exponent)?,
                integer_at(left[1], exponent)? - integer_at(right[1], exponent)?,
                integer_at(left[2], exponent)? - integer_at(right[2], exponent)?,
            ])
        };
        let ad = sub(a, d)?;
        let bd = sub(b, d)?;
        let cd = sub(c, d)?;
        let minor_x = bd[1]
            .checked_mul(cd[2])?
            .checked_sub(bd[2].checked_mul(cd[1])?)?;
        let minor_y = bd[2]
            .checked_mul(cd[0])?
            .checked_sub(bd[0].checked_mul(cd[2])?)?;
        let minor_z = bd[0]
            .checked_mul(cd[1])?
            .checked_sub(bd[1].checked_mul(cd[0])?)?;
        ad[0]
            .checked_mul(minor_x)?
            .checked_add(ad[1].checked_mul(minor_y)?)?
            .checked_add(ad[2].checked_mul(minor_z)?)
    }

    fn sign_i128(value: i128) -> i8 {
        if value > 0 {
            1
        } else if value < 0 {
            -1
        } else {
            0
        }
    }

    fn next_up(value: f64) -> f64 {
        if value == 0.0 {
            f64::from_bits(1)
        } else if value > 0.0 {
            f64::from_bits(value.to_bits() + 1)
        } else {
            f64::from_bits(value.to_bits() - 1)
        }
    }

    fn next_down(value: f64) -> f64 {
        -next_up(-value)
    }

    #[test]
    fn welded_vertex_key_canonicalizes_negative_zero() {
        assert_eq!(
            welded_vertex_key([-0.0, 0.0, -0.0]),
            welded_vertex_key([0.0, -0.0, 0.0])
        );
        assert_ne!(
            welded_vertex_key([0.0, 0.0, 0.0]),
            welded_vertex_key([1.0, 0.0, 0.0])
        );
    }

    #[test]
    fn orient2d_matches_exact_i128_over_ten_thousand_point_sets() {
        let mut rng = SplitMix64::new(0x0f3a_2d1c_9b7e_4561);
        let exponents = [-27_i32, -20, -10, 0, 10, 20, 27];
        let mut checked = 0_usize;
        let mut fallback_probes = 0_usize;
        for case in 0..12_000_usize {
            let exponent = exponents[case % exponents.len()];
            let scale = f64::from_bits(((1023 + exponent) as u64) << 52);
            let bound = 1_i64 << 12;
            let a = [
                rng.signed(bound) as f64 * scale,
                rng.signed(bound) as f64 * scale,
            ];
            let (b, c) = match case % 4 {
                0 => (
                    [
                        rng.signed(bound) as f64 * scale,
                        rng.signed(bound) as f64 * scale,
                    ],
                    [
                        rng.signed(bound) as f64 * scale,
                        rng.signed(bound) as f64 * scale,
                    ],
                ),
                1 => {
                    let bx = rng.signed(bound) as f64 * scale;
                    let by = rng.signed(bound) as f64 * scale;
                    let t = 0.5;
                    ([bx, by], [a[0] + (bx - a[0]) * t, a[1] + (by - a[1]) * t])
                }
                2 => {
                    let bx = rng.signed(bound) as f64 * scale;
                    let by = rng.signed(bound) as f64 * scale;
                    let collinear = [a[0] + (bx - a[0]) * 0.5, a[1] + (by - a[1]) * 0.5];
                    let nudged = if rng.next_u64() & 1 == 0 {
                        [next_up(collinear[0]), collinear[1]]
                    } else {
                        [collinear[0], next_down(collinear[1])]
                    };
                    ([bx, by], nudged)
                }
                _ => {
                    let bx = rng.signed(1) as f64 * scale;
                    let by = rng.signed(1) as f64 * scale;
                    (
                        [bx, by],
                        [rng.signed(1) as f64 * scale, rng.signed(1) as f64 * scale],
                    )
                }
            };
            let Some(exact) = exact_i128_orient2d(a, b, c) else {
                continue;
            };
            let expected = sign_i128(exact);
            assert_eq!(
                orient2d(a, b, c),
                expected,
                "case {case}: a={a:?} b={b:?} c={c:?}"
            );
            checked += 1;
            if exact == 0 || expected == 0 {
                fallback_probes += 1;
            }
            if case % 3 == 0 {
                let ulp = if case % 6 == 0 { next_up } else { next_down };
                let c2 = [ulp(c[0]), c[1]];
                if let Some(exact2) = exact_i128_orient2d(a, b, c2) {
                    assert_eq!(
                        orient2d(a, b, c2),
                        sign_i128(exact2),
                        "ulp case {case}: a={a:?} b={b:?} c={c2:?}"
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked >= 10_000, "checked only {checked} cases");
        assert!(fallback_probes > 0, "corpus did not include degeneracies");
    }

    #[test]
    fn orient3d_matches_exact_i128_over_ten_thousand_point_sets() {
        let mut rng = SplitMix64::new(0x51e8_7b92_c3d4_0a6f);
        let exponents = [-27_i32, -18, -8, 0, 8, 18, 27];
        let mut checked = 0_usize;
        let mut coplanar_probes = 0_usize;
        for case in 0..12_000_usize {
            let exponent = exponents[case % exponents.len()];
            let scale = f64::from_bits(((1023 + exponent) as u64) << 52);
            let bound = 1_i64 << 10;
            let point = |rng: &mut SplitMix64| {
                [
                    rng.signed(bound) as f64 * scale,
                    rng.signed(bound) as f64 * scale,
                    rng.signed(bound) as f64 * scale,
                ]
            };
            let a = point(&mut rng);
            let b = point(&mut rng);
            let c = point(&mut rng);
            let d = match case % 5 {
                0 => point(&mut rng),
                1 => {
                    let u = rng.signed(16) as f64 / 32.0;
                    let v = rng.signed(16) as f64 / 32.0;
                    std::array::from_fn(|axis| {
                        a[axis] + (b[axis] - a[axis]) * u + (c[axis] - a[axis]) * v
                    })
                }
                2 => {
                    // Near-coplanar: perturb the duplicated vertex by one ULP.
                    let axis = (rng.next_u64() % 3) as usize;
                    let mut near = a;
                    near[axis] = if rng.next_u64() & 1 == 0 {
                        next_up(near[axis])
                    } else {
                        next_down(near[axis])
                    };
                    near
                }
                3 => a,
                _ => {
                    let s = f64::from_bits(((1023 + exponent - 20) as u64) << 52);
                    [
                        rng.signed(4) as f64 * s,
                        rng.signed(4) as f64 * s,
                        rng.signed(4) as f64 * s,
                    ]
                }
            };
            let Some(exact) = exact_i128_orient3d(a, b, c, d) else {
                continue;
            };
            let expected = sign_i128(exact);
            assert_eq!(
                orient3d(a, b, c, d),
                expected,
                "case {case}: a={a:?} b={b:?} c={c:?} d={d:?}"
            );
            checked += 1;
            if exact == 0 {
                coplanar_probes += 1;
            }
            if case % 3 == 0 {
                let mut d2 = d;
                d2[0] = next_up(d2[0]);
                if let Some(exact2) = exact_i128_orient3d(a, b, c, d2) {
                    assert_eq!(
                        orient3d(a, b, c, d2),
                        sign_i128(exact2),
                        "ulp case {case}: a={a:?} b={b:?} c={c:?} d={d2:?}"
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked >= 10_000, "checked only {checked} cases");
        assert!(coplanar_probes > 0, "corpus did not include coplanar cases");
    }

    #[test]
    fn orient2d_and_orient3d_fallback_agree_with_i128_extremes() {
        let a2 = [1.0e8, -1.0e8];
        let b2 = [1.0e8 + 1.0, -1.0e8];
        let c2 = [1.0e8 + 0.5, -1.0e8 + 0.5];
        match exact_i128_orient2d(a2, b2, c2) {
            Some(exact) => assert_eq!(orient2d(a2, b2, c2), sign_i128(exact)),
            None => panic!("i128 oracle overflowed"),
        }
        let scale = 2.0_f64.powi(-27);
        let a3 = [3.0 * scale, -2.0 * scale, 5.0 * scale];
        let b3 = [-7.0 * scale, 4.0 * scale, 1.0 * scale];
        let c3 = [2.0 * scale, 9.0 * scale, -3.0 * scale];
        let d3 = [11.0 * scale, -5.0 * scale, 7.0 * scale];
        match exact_i128_orient3d(a3, b3, c3, d3) {
            Some(exact) => assert_eq!(orient3d(a3, b3, c3, d3), sign_i128(exact)),
            None => panic!("i128 oracle overflowed"),
        }
    }

    fn exact_i128_det2_along_direction(
        a: [f64; 3],
        b: [f64; 3],
        q: [f64; 3],
        direction: [i128; 3],
    ) -> Option<i128> {
        let values = [a[0], a[1], a[2], b[0], b[1], b[2], q[0], q[1], q[2]];
        let exponent = common_exponent(&values);
        let diff = |left: [f64; 3], right: [f64; 3]| -> Option<[i128; 3]> {
            Some([
                integer_at(left[0], exponent)? - integer_at(right[0], exponent)?,
                integer_at(left[1], exponent)? - integer_at(right[1], exponent)?,
                integer_at(left[2], exponent)? - integer_at(right[2], exponent)?,
            ])
        };
        let ad = diff(a, q)?;
        let bd = diff(b, q)?;
        let x = ad[0].checked_mul(
            bd[1]
                .checked_mul(direction[2])?
                .checked_sub(bd[2].checked_mul(direction[1])?)?,
        )?;
        let y = ad[1].checked_mul(
            bd[2]
                .checked_mul(direction[0])?
                .checked_sub(bd[0].checked_mul(direction[2])?)?,
        )?;
        let z = ad[2].checked_mul(
            bd[0]
                .checked_mul(direction[1])?
                .checked_sub(bd[1].checked_mul(direction[0])?)?,
        )?;
        x.checked_add(y)?.checked_add(z)
    }

    #[test]
    fn direction_projected_predicates_match_i128_oracle() {
        let direction = [1.0_f64, 2.0, 3.0];
        let integer_direction = [1_i128, 2, 3];
        let mut rng = SplitMix64::new(0x7b1d_4c9e_3a52_80f1);
        let exponents = [-27_i32, -12, 0, 12, 27];
        let mut checked = 0_usize;
        for case in 0..12_000_usize {
            let exponent = exponents[case % exponents.len()];
            let scale = f64::from_bits(((1023 + exponent) as u64) << 52);
            let bound = 1_i64 << 10;
            let point = |rng: &mut SplitMix64| {
                [
                    rng.signed(bound) as f64 * scale,
                    rng.signed(bound) as f64 * scale,
                    rng.signed(bound) as f64 * scale,
                ]
            };
            let a = point(&mut rng);
            let b = point(&mut rng);
            let q = match case % 4 {
                0 => point(&mut rng),
                1 => {
                    let t = 0.5;
                    std::array::from_fn(|axis| a[axis] + (b[axis] - a[axis]) * t)
                }
                2 => {
                    let mut p = point(&mut rng);
                    p[0] = next_up(p[0]);
                    p
                }
                _ => a,
            };
            let Some(exact) = exact_i128_det2_along_direction(a, b, q, integer_direction) else {
                continue;
            };
            assert_eq!(
                det2_along_direction(a, b, q, direction),
                sign_i128(exact),
                "case {case}: a={a:?} b={b:?} q={q:?}"
            );
            assert_eq!(
                det2_along_direction(a, b, q, [0.0, 0.0, 1.0]),
                orient2d([a[0], a[1]], [b[0], b[1]], [q[0], q[1]])
            );
            checked += 1;
        }
        assert!(checked >= 10_000, "checked only {checked} cases");
        let a = [0.0_f64, 0.0, 0.0];
        let b = [1.0_f64, 1.0, 2.0];
        let q = [0.5_f64, 0.5, 1.0];
        assert_eq!(det2_along_direction(a, b, q, direction), 0);
        assert_eq!(
            det2_sos_along_direction(a, b, q, direction),
            -det2_sos_along_direction(b, a, q, direction)
        );
        assert_eq!(
            det2_sos_along_direction(a, b, q, [0.0, 0.0, 1.0]),
            orient2d_sos_edge([a[0], a[1]], [b[0], b[1]], [q[0], q[1]])
        );
    }

    #[test]
    fn sos_edge_and_plane_tie_breaks_are_antisymmetric() {
        let a = [0.0_f64, 0.0];
        let b = [1.0_f64, 0.0];
        let q = [0.5_f64, 0.0];
        assert_eq!(orient2d_sos_edge(a, b, q), 1);
        assert_eq!(orient2d_sos_edge(b, a, q), -1);
        assert_eq!(orient2d_sos_edge([0.0, 0.0], [0.0, 1.0], [0.0, 0.5]), -1);
        assert_eq!(orient2d_sos_edge([0.0, 1.0], [0.0, 0.0], [0.0, 0.5]), 1);
        let p0 = [0.0_f64, 0.0, 0.0];
        let p1 = [1.0_f64, 0.0, 0.0];
        let p2 = [0.0_f64, 1.0, 0.0];
        let q_plane = [0.2_f64, 0.2, 0.0];
        assert_eq!(orient3d(p0, p1, p2, q_plane), 0);
        assert_eq!(orient3d_sos(p0, p1, p2, q_plane), -1);
    }
}
