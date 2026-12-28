//! Canonical right-handed coordinate frames with compile-time world/local
//! separation.
//!
//! Geometry kernels lose accuracy when world-space coordinates far from the
//! origin or at extreme scales mix with local unit-scale tolerances. Wrapping
//! frame-local values in [`LocalPoint`] and [`LocalVector`] prevents accidental
//! mixing with world [`Point3`] and [`Vector3`] at compile time.

use crate::base::{EuclideanSpace, InnerSpace, Matrix3, Point3, SquareMatrix, Vector3};

/// A 3D point expressed in the normalized local coordinates of a
/// [`CanonicalFrame`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalPoint(pub Point3);

/// A 3D displacement or direction vector expressed in the normalized local
/// coordinates of a [`CanonicalFrame`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalVector(pub Vector3);

/// An orthonormal right-handed local coordinate frame with uniform isotropic
/// scaling between world space and normalized local space.
///
/// World points map to local space via
/// `local = basis^T * ((world - origin) * inv_scale)` and back via
/// `world = origin + (basis * local) * scale`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CanonicalFrame {
    origin: Point3,
    basis: Matrix3,
    scale: f64,
    inv_scale: f64,
}

fn is_finite_point(point: Point3) -> bool {
    point.x.is_finite() && point.y.is_finite() && point.z.is_finite()
}

fn is_finite_vector(vector: Vector3) -> bool {
    vector.x.is_finite() && vector.y.is_finite() && vector.z.is_finite()
}

fn normalize_overflow_safe(vector: Vector3) -> Option<Vector3> {
    if !is_finite_vector(vector) {
        return None;
    }
    let max_abs = [vector.x.abs(), vector.y.abs(), vector.z.abs()]
        .into_iter()
        .max_by(f64::total_cmp)?;
    if !max_abs.is_finite() || max_abs == 0.0 {
        return None;
    }
    let scaled = vector / max_abs;
    let norm_sq = scaled.x * scaled.x + scaled.y * scaled.y + scaled.z * scaled.z;
    let norm = norm_sq.sqrt();
    if !norm.is_finite() || norm == 0.0 {
        return None;
    }
    let unit = scaled / norm;
    is_finite_vector(unit).then_some(unit)
}

impl CanonicalFrame {
    /// Builds a right-handed orthonormal frame whose local `+Z` axis aligns
    /// with `axis`, centered at `origin`, with characteristic world-to-local
    /// length `scale`.
    ///
    /// Returns [`None`] if `origin` or `axis` is non-finite, `axis` is zero,
    /// or `scale` is not finite and strictly positive with a finite reciprocal.
    pub fn from_axis_origin(origin: Point3, axis: Vector3, scale: f64) -> Option<Self> {
        if !is_finite_point(origin) || !scale.is_finite() || scale <= 0.0 {
            return None;
        }
        let inv_scale = 1.0 / scale;
        if !inv_scale.is_finite() || inv_scale <= 0.0 {
            return None;
        }
        let axis_z = normalize_overflow_safe(axis)?;

        // INVARIANT (WHY): Selecting the cardinal helper axis with the smallest
        // `|axis_z[i]|` via `f64::total_cmp` keeps `|helper x axis_z| >= sqrt(2/3)`
        // for every 3D direction and breaks ties deterministically across targets.
        // Changing to arbitrary branching or unordered comparison breaks frame
        // conditioning and cross-platform determinism. Guarded by
        // `kernel_spine_invariants::canonical_frame_round_trip_all_orientations_and_scales`.
        let helper = [
            (axis_z.x.abs(), Vector3::unit_x()),
            (axis_z.y.abs(), Vector3::unit_y()),
            (axis_z.z.abs(), Vector3::unit_z()),
        ]
        .into_iter()
        .min_by(|(lhs, _), (rhs, _)| lhs.total_cmp(rhs))
        .map(|(_, vec)| vec)?;

        let axis_x = normalize_overflow_safe(helper.cross(axis_z))?;
        let axis_y = normalize_overflow_safe(axis_z.cross(axis_x))?;
        let basis = Matrix3::from_cols(axis_x, axis_y, axis_z);

        // INVARIANT (WHY): The canonical frame must remain strictly right-handed
        // (`det(basis) > 0`) so oriented normals, cross products, and signed
        // volumes preserve sign across world/local round-trips. Guarded by
        // `kernel_spine_invariants::canonical_frame_round_trip_all_orientations_and_scales`.
        if basis.determinant() <= 0.0 {
            return None;
        }

        Some(Self {
            origin,
            basis,
            scale,
            inv_scale,
        })
    }

    /// Builds an axis-aligned frame that maps the closed bounding box
    /// `[min, max]` into `[-1, 1]^3` with uniform isotropic scaling.
    ///
    /// Returns [`None`] if either corner is non-finite, any coordinate has
    /// `max < min`, or the bounding box has zero extent along all three axes.
    pub fn from_bbox(min: Point3, max: Point3) -> Option<Self> {
        if !is_finite_point(min) || !is_finite_point(max) {
            return None;
        }
        if max.x < min.x || max.y < min.y || max.z < min.z {
            return None;
        }
        let half_extent = (max - min) * 0.5;
        if !is_finite_vector(half_extent) {
            return None;
        }
        let scale = [half_extent.x, half_extent.y, half_extent.z]
            .into_iter()
            .max_by(f64::total_cmp)?;
        if !scale.is_finite() || scale <= 0.0 {
            return None;
        }
        let inv_scale = 1.0 / scale;
        if !inv_scale.is_finite() || inv_scale <= 0.0 {
            return None;
        }
        let origin = min + half_extent;
        if !is_finite_point(origin) {
            return None;
        }
        Some(Self {
            origin,
            basis: Matrix3::identity(),
            scale,
            inv_scale,
        })
    }

    /// Returns the world-space origin of this frame.
    pub const fn origin(&self) -> Point3 {
        self.origin
    }

    /// Returns the orthonormal right-handed basis whose columns are the local
    /// `+X`, `+Y`, and `+Z` axes in world coordinates.
    pub const fn basis(&self) -> Matrix3 {
        self.basis
    }

    /// Returns the characteristic world length represented by one local unit.
    pub const fn scale(&self) -> f64 {
        self.scale
    }

    /// Returns the reciprocal scale (`1.0 / scale`) used when converting from
    /// world units to local units.
    pub const fn inv_scale(&self) -> f64 {
        self.inv_scale
    }

    /// Returns the local `+X` unit axis in world coordinates.
    pub const fn axis_x(&self) -> Vector3 {
        self.basis.x
    }

    /// Returns the local `+Y` unit axis in world coordinates.
    pub const fn axis_y(&self) -> Vector3 {
        self.basis.y
    }

    /// Returns the local `+Z` unit axis in world coordinates.
    pub const fn axis_z(&self) -> Vector3 {
        self.basis.z
    }

    /// Transforms a world-space point into normalized local coordinates.
    pub fn to_local_point(&self, world: Point3) -> LocalPoint {
        let delta = (world - self.origin) * self.inv_scale;
        LocalPoint(Point3::new(
            self.basis.x.dot(delta),
            self.basis.y.dot(delta),
            self.basis.z.dot(delta),
        ))
    }

    /// Transforms a normalized local point back into world-space coordinates.
    pub fn to_world_point(&self, local: LocalPoint) -> Point3 {
        self.origin + (self.basis * local.0.to_vec()) * self.scale
    }

    /// Transforms a world-space vector into normalized local coordinates.
    pub fn to_local_vec(&self, world: Vector3) -> LocalVector {
        let scaled = world * self.inv_scale;
        LocalVector(Vector3::new(
            self.basis.x.dot(scaled),
            self.basis.y.dot(scaled),
            self.basis.z.dot(scaled),
        ))
    }

    /// Transforms a normalized local vector back into world-space coordinates.
    pub fn to_world_vec(&self, local: LocalVector) -> Vector3 {
        (self.basis * local.0) * self.scale
    }

    /// Converts a world-space geometric tolerance into local frame units.
    pub fn to_local_tol(&self, world_tol: f64) -> f64 {
        world_tol * self.inv_scale
    }

    /// Converts a local-frame geometric tolerance back into world units.
    pub fn to_world_tol(&self, local_tol: f64) -> f64 {
        local_tol * self.scale
    }
}
