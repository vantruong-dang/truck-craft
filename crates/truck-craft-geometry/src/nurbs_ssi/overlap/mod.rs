//! Bilevel 4D subdivision and overlap region extraction (Yang & Jia, 2025/2026).
//!
//! Level 1 partitions the 4D parameter product domain using quantized integer
//! [`CellKey`] coordinates, pruning disjoint pairs by Taylor-bounded AABBs and
//! transverse pairs by normal cones. Level 2 verifies candidate degenerate
//! cells against the 2D overlap criterion, groups connected components in
//! deterministic [`CellKey`] order, and refines closed boundary loops onto both
//! surface domains.

mod analytic;
mod bilevel;

use super::{SsiError, SsiResult, SurfaceDomain};
use crate::prelude::*;

pub use analytic::{are_coincident_canonical, try_analytic_overlap};
pub use bilevel::extract_bilevel_overlap;

/// Maximum subdivision level representable in a [`CellKey`].
pub const MAX_CELL_LEVEL: u8 = 30;

/// Quantized integer key identifying a 4D parameter cell at `level`.
///
/// Each integer index `i` in `0..2^level` maps deterministically onto a
/// sub-interval of the corresponding surface parameter interval, avoiding
/// floating-point keys in hash maps or neighbor lookups.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CellKey {
    /// Subdivision depth (`0` is the root cell covering both full domains).
    pub level: u8,
    /// First surface `u` cell index.
    pub u1: u32,
    /// First surface `v` cell index.
    pub v1: u32,
    /// Second surface `u` cell index.
    pub u2: u32,
    /// Second surface `v` cell index.
    pub v2: u32,
}

impl CellKey {
    /// Returns the root cell covering the full product domain.
    pub const fn root() -> Self {
        Self {
            level: 0,
            u1: 0,
            v1: 0,
            u2: 0,
            v2: 0,
        }
    }

    /// Constructs a validated cell key when `level <= MAX_CELL_LEVEL` and every
    /// index fits in `0..2^level`.
    pub const fn new(level: u8, u1: u32, v1: u32, u2: u32, v2: u32) -> Option<Self> {
        if level > MAX_CELL_LEVEL {
            return None;
        }
        let limit = 1_u32 << level;
        if u1 < limit && v1 < limit && u2 < limit && v2 < limit {
            Some(Self {
                level,
                u1,
                v1,
                u2,
                v2,
            })
        } else {
            None
        }
    }

    /// Number of cells along each parameter axis at `self.level`.
    #[inline]
    pub const fn resolution(self) -> u64 {
        1_u64 << self.level
    }

    /// Maps this cell to the corresponding `(domain_a, domain_b)` sub-boxes.
    pub fn domain_box(
        self,
        domain_a: SurfaceDomain,
        domain_b: SurfaceDomain,
    ) -> SsiResult<(SurfaceDomain, SurfaceDomain)> {
        if self.level > MAX_CELL_LEVEL {
            return Err(SsiError::InvalidDomain);
        }
        let n = self.resolution();
        let u1 = cell_interval(domain_a.u, self.u1, n)?;
        let v1 = cell_interval(domain_a.v, self.v1, n)?;
        let u2 = cell_interval(domain_b.u, self.u2, n)?;
        let v2 = cell_interval(domain_b.v, self.v2, n)?;
        Ok((
            SurfaceDomain::new(u1.0, u1.1, v1.0, v1.1)?,
            SurfaceDomain::new(u2.0, u2.1, v2.0, v2.1)?,
        ))
    }

    /// Returns the midpoint `[u1, v1, u2, v2]` of this cell in parameter space.
    pub fn center_params(self, domain_a: SurfaceDomain, domain_b: SurfaceDomain) -> [f64; 4] {
        let n = self.resolution() as f64;
        let mid = |(lo, hi): (f64, f64), idx: u32| -> f64 {
            let frac = (idx as f64 + 0.5) / n;
            lo + (hi - lo) * frac
        };
        [
            mid(domain_a.u, self.u1),
            mid(domain_a.v, self.v1),
            mid(domain_b.u, self.u2),
            mid(domain_b.v, self.v2),
        ]
    }

    /// Quantizes continuous parameters `[u1, v1, u2, v2]` to the containing cell
    /// at `level`.
    pub fn locate(
        level: u8,
        params: [f64; 4],
        domain_a: SurfaceDomain,
        domain_b: SurfaceDomain,
    ) -> Option<Self> {
        if level > MAX_CELL_LEVEL {
            return None;
        }
        let n = 1_u64 << level;
        let u1 = quantize_axis(params[0], domain_a.u, n)?;
        let v1 = quantize_axis(params[1], domain_a.v, n)?;
        let u2 = quantize_axis(params[2], domain_b.u, n)?;
        let v2 = quantize_axis(params[3], domain_b.v, n)?;
        Self::new(level, u1, v1, u2, v2)
    }

    /// Returns the parent cell at `level - 1`, or `None` at the root level.
    pub const fn parent(self) -> Option<Self> {
        if self.level == 0 {
            None
        } else {
            Some(Self {
                level: self.level - 1,
                u1: self.u1 >> 1,
                v1: self.v1 >> 1,
                u2: self.u2 >> 1,
                v2: self.v2 >> 1,
            })
        }
    }

    /// Returns a child cell at `level + 1` with binary offsets in `{0, 1}`.
    pub const fn child(self, du1: u32, dv1: u32, du2: u32, dv2: u32) -> Option<Self> {
        if self.level >= MAX_CELL_LEVEL || du1 > 1 || dv1 > 1 || du2 > 1 || dv2 > 1 {
            return None;
        }
        Some(Self {
            level: self.level + 1,
            u1: (self.u1 << 1) | du1,
            v1: (self.v1 << 1) | dv1,
            u2: (self.u2 << 1) | du2,
            v2: (self.v2 << 1) | dv2,
        })
    }
}

fn cell_interval((lo, hi): (f64, f64), idx: u32, n: u64) -> SsiResult<(f64, f64)> {
    let i = u64::from(idx);
    if !lo.is_finite() || !hi.is_finite() || hi <= lo || i >= n {
        return Err(SsiError::InvalidDomain);
    }
    let nf = n as f64;
    let span = hi - lo;
    let a = if i == 0 {
        lo
    } else {
        lo + span * (i as f64 / nf)
    };
    let b = if i + 1 == n {
        hi
    } else {
        lo + span * ((i + 1) as f64 / nf)
    };
    if b <= a {
        Err(SsiError::InvalidDomain)
    } else {
        Ok((a, b))
    }
}

fn quantize_axis(value: f64, (lo, hi): (f64, f64), n: u64) -> Option<u32> {
    if !value.is_finite() || !lo.is_finite() || !hi.is_finite() || hi <= lo {
        return None;
    }
    if value < lo || value > hi {
        return None;
    }
    let nf = n as f64;
    let scaled = ((value - lo) / (hi - lo)) * nf;
    if !scaled.is_finite() {
        return None;
    }
    let idx = scaled.floor().clamp(0.0, (n - 1) as f64) as u64;
    u32::try_from(idx).ok()
}

/// Classification of a candidate Level-2 degenerate cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverlapCellState {
    /// Confirmed 2D overlap cell.
    Overlap,
    /// Degenerate or grazing cell that does not satisfy the 2D overlap criterion.
    NonOverlap,
}

/// Per-cell Level-2 classification record stored in `SsiScratch::overlap_cells`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OverlapCellInfo {
    /// Whether this cell belongs to the 2D overlap region.
    pub state: OverlapCellState,
    /// Whether the surface normals share the same orientation inside this cell.
    pub same_sense: bool,
    /// Representative interior parameter state `[u1, v1, u2, v2]`.
    pub representative: [f64; 4],
}

/// Conservative unit-normal cone bounding the normals of a surface patch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormalCone {
    /// Unit axis direction of the cone.
    pub axis: Vector3,
    /// Sine of the conservative half-angle in `[0, 1]`.
    pub sin_half_angle: f64,
    /// Whether the patch contains a degenerate normal (`||N|| ~ 0`).
    pub degenerate: bool,
}

impl NormalCone {
    /// Full-sphere conservative cone used when a normal vanishes.
    pub const fn full() -> Self {
        Self {
            axis: Vector3::new(0.0, 0.0, 1.0),
            sin_half_angle: 1.0,
            degenerate: true,
        }
    }

    /// Returns whether two cones can contain parallel or antiparallel normals.
    pub fn possibly_parallel(&self, other: &Self, eps_tan: f64) -> bool {
        if self.degenerate || other.degenerate {
            return true;
        }
        let cross_sin = self.axis.cross(other.axis).magnitude();
        let dot_cos = self.axis.dot(other.axis).abs().min(1.0);
        let sin_a = self.sin_half_angle.clamp(0.0, 1.0);
        let sin_b = other.sin_half_angle.clamp(0.0, 1.0);
        let cos_a = (1.0 - sin_a * sin_a).max(0.0).sqrt();
        let cos_b = (1.0 - sin_b * sin_b).max(0.0).sqrt();
        let sin_sum = sin_a * cos_b + cos_a * sin_b;
        let max_angle_margin = if dot_cos < 1.0 { sin_sum } else { sin_sum };
        cross_sin <= max_angle_margin + eps_tan
    }
}
