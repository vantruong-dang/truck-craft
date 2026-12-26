//! Unified surface/surface intersection topology and second-order jet evaluation.
//!
//! `SsiTopology` is the common output contract for analytic and NURBS SSI. The
//! `SingularGraph` and `OverlapRegions` payloads are deliberate slots for the
//! Hessian branching and bilevel 4D overlap stages; the analytic and marching
//! front ends already populate `Disjoint` and `TransverseCurves`, and map
//! singular or coincident reports into the corresponding variants without
//! inventing fake one-dimensional branches.

use crate::nurbs_ssi::{
    IntersectionBranchKind, NurbsIntersection, NurbsIntersectionBranch, NurbsIntersectionPoint,
    SsiError,
};
use crate::prelude::*;

/// First- and second-order Taylor data of a parametric surface at `(u, v)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jet2 {
    /// The surface point `S(u, v)`.
    pub point: Point3,
    /// First partial derivative `dS/du`.
    pub du: Vector3,
    /// First partial derivative `dS/dv`.
    pub dv: Vector3,
    /// Second partial derivative `d2S/du2`.
    pub duu: Vector3,
    /// Mixed second partial derivative `d2S/dudv`.
    pub duv: Vector3,
    /// Second partial derivative `d2S/dv2`.
    pub dvv: Vector3,
}

impl Jet2 {
    /// Whether the point and every derivative component are finite.
    pub fn is_finite(&self) -> bool {
        let finite_point =
            self.point.x.is_finite() && self.point.y.is_finite() && self.point.z.is_finite();
        let finite_derivatives = [self.du, self.dv, self.duu, self.duv, self.dvv]
            .iter()
            .all(|vector| vector.x.is_finite() && vector.y.is_finite() && vector.z.is_finite());
        finite_point && finite_derivatives
    }
}

/// Converts a surface jet evaluation error into [`SsiError`].
///
/// For analytic carriers whose error type is `!`, this conversion is
/// unreachable and compiles away completely.
pub trait IntoSsiError {
    /// Converts `self` into an [`SsiError`].
    fn into_ssi_error(self) -> SsiError;
}

impl IntoSsiError for ! {
    #[inline(always)]
    fn into_ssi_error(self) -> SsiError {
        self
    }
}

impl IntoSsiError for SsiError {
    #[inline(always)]
    fn into_ssi_error(self) -> SsiError {
        self
    }
}

/// Evaluates a surface with derivatives through second order.
///
/// Analytic carriers use the never type as their error, so the compiler removes
/// the error branch from generic Newton/Hessian loops. NURBS carriers report a
/// typed [`SsiError`] when evaluation is not finite.
pub trait SurfaceJet2 {
    /// Evaluation error type.
    type Error;
    /// Evaluates the surface jet at `(u, v)`.
    fn eval_jet2(&self, u: f64, v: f64) -> std::result::Result<Jet2, Self::Error>;
}

impl<S: SurfaceJet2 + ?Sized> SurfaceJet2 for &S {
    type Error = S::Error;

    #[inline]
    fn eval_jet2(&self, u: f64, v: f64) -> std::result::Result<Jet2, Self::Error> {
        (**self).eval_jet2(u, v)
    }
}

#[optimize(speed)]
fn jet_from_surface<S>(surface: &S, u: f64, v: f64) -> Jet2
where
    S: ParametricSurface3D<Point = Point3, Vector = Vector3>,
{
    Jet2 {
        point: surface.evaluate(u, v),
        du: surface.derivative_u(u, v),
        dv: surface.derivative_v(u, v),
        duu: surface.derivative_uu(u, v),
        duv: surface.derivative_uv(u, v),
        dvv: surface.derivative_vv(u, v),
    }
}

#[optimize(speed)]
fn checked_jet(
    surface: &impl ParametricSurface3D<Point = Point3, Vector = Vector3>,
    u: f64,
    v: f64,
) -> std::result::Result<Jet2, SsiError> {
    let jet = jet_from_surface(surface, u, v);
    if jet.is_finite() {
        Ok(jet)
    } else {
        Err(SsiError::InvalidDomain)
    }
}

impl SurfaceJet2 for Plane {
    type Error = !;

    fn eval_jet2(&self, u: f64, v: f64) -> std::result::Result<Jet2, !> {
        Ok(jet_from_surface(self, u, v))
    }
}

impl SurfaceJet2 for Sphere {
    type Error = !;

    fn eval_jet2(&self, u: f64, v: f64) -> std::result::Result<Jet2, !> {
        Ok(jet_from_surface(self, u, v))
    }
}

impl SurfaceJet2 for Torus {
    type Error = !;

    fn eval_jet2(&self, u: f64, v: f64) -> std::result::Result<Jet2, !> {
        Ok(jet_from_surface(self, u, v))
    }
}

impl SurfaceJet2 for BsplineSurface<Point3> {
    type Error = SsiError;

    fn eval_jet2(&self, u: f64, v: f64) -> std::result::Result<Jet2, SsiError> {
        checked_jet(self, u, v)
    }
}

impl SurfaceJet2 for NurbsSurface<Vector4> {
    type Error = SsiError;

    fn eval_jet2(&self, u: f64, v: f64) -> std::result::Result<Jet2, SsiError> {
        checked_jet(self, u, v)
    }
}

impl SurfaceJet2 for BsplineSurface<Vector4> {
    type Error = SsiError;

    fn eval_jet2(&self, u: f64, v: f64) -> std::result::Result<Jet2, SsiError> {
        let nurbs = NurbsSurface::new(self.clone());
        checked_jet(&nurbs, u, v)
    }
}

impl SurfaceJet2 for GeneralSurfacePatch {
    type Error = SsiError;

    fn eval_jet2(&self, u: f64, v: f64) -> std::result::Result<Jet2, SsiError> {
        self.surface().eval_jet2(u, v)
    }
}

fn orthonormal_basis(axis: Vector3) -> (Vector3, Vector3) {
    let helper = if axis.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let e1 = axis.cross(helper).normalize();
    let e2 = axis.cross(e1);
    (e1, e2)
}

impl SurfaceJet2 for CanonicalSurface {
    type Error = !;

    #[optimize(speed)]
    fn eval_jet2(&self, u: f64, v: f64) -> std::result::Result<Jet2, !> {
        let jet = match self {
            Self::Plane(plane) => jet_from_surface(plane, u, v),
            Self::Sphere(sphere) => jet_from_surface(sphere, u, v),
            Self::Torus(torus) => {
                let (e1, e2) = orthonormal_basis(torus.axis());
                let (sin_u, cos_u) = u.sin_cos();
                let (sin_v, cos_v) = v.sin_cos();
                let radial = e1 * cos_u + e2 * sin_u;
                let tangent = e2 * cos_u - e1 * sin_u;
                let ring = torus.major_radius() + torus.minor_radius() * cos_v;
                let minor = torus.minor_radius();
                Jet2 {
                    point: torus.center() + radial * ring + torus.axis() * (minor * sin_v),
                    du: tangent * ring,
                    dv: torus.axis() * (minor * cos_v) + radial * (-minor * sin_v),
                    duu: radial * -ring,
                    duv: tangent * (-minor * sin_v),
                    dvv: radial * (-minor * cos_v) + torus.axis() * (-minor * sin_v),
                }
            }
            Self::Cylinder(cylinder) => {
                let (e1, e2) = orthonormal_basis(cylinder.axis());
                let (sin_u, cos_u) = u.sin_cos();
                let radial = e1 * cos_u + e2 * sin_u;
                let tangent = e2 * cos_u - e1 * sin_u;
                let radius = cylinder.radius();
                Jet2 {
                    point: cylinder.origin() + cylinder.axis() * v + radial * radius,
                    du: tangent * radius,
                    dv: cylinder.axis(),
                    duu: radial * -radius,
                    duv: Vector3::zero(),
                    dvv: Vector3::zero(),
                }
            }
            Self::Cone(cone) => {
                let (e1, e2) = orthonormal_basis(cone.axis());
                let (sin_u, cos_u) = u.sin_cos();
                let radial = e1 * cos_u + e2 * sin_u;
                let tangent = e2 * cos_u - e1 * sin_u;
                let slope = cone.half_angle().tan();
                let ring = slope * v;
                Jet2 {
                    point: cone.apex() + cone.axis() * v + radial * ring,
                    du: tangent * ring,
                    dv: cone.axis() + radial * slope,
                    duu: radial * -ring,
                    duv: tangent * slope,
                    dvv: Vector3::zero(),
                }
            }
        };
        Ok(jet)
    }
}

/// One sampled intersection branch in both surface parameter frames.
#[derive(Clone, Debug, PartialEq)]
pub struct TrimmedSsiCurve {
    /// Ordered model-space samples along the branch.
    pub points: Vec<Point3>,
    /// Parameter samples on the first surface.
    pub uv_a: Vec<Point2>,
    /// Parameter samples on the second surface.
    pub uv_b: Vec<Point2>,
    /// Whether the branch closes back onto its first point.
    pub closed: bool,
    /// Whether the branch is transverse or tangential.
    pub kind: IntersectionBranchKind,
}

impl From<NurbsIntersectionBranch> for TrimmedSsiCurve {
    fn from(branch: NurbsIntersectionBranch) -> Self {
        Self {
            points: branch.points,
            uv_a: branch.uv_a,
            uv_b: branch.uv_b,
            closed: branch.closed,
            kind: branch.kind,
        }
    }
}

/// A singular contact where branches meet or the intersection degenerates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SingularPoint {
    /// Model-space position.
    pub point: Point3,
    /// Parameter on the first surface.
    pub uv_a: Point2,
    /// Parameter on the second surface.
    pub uv_b: Point2,
}

impl From<NurbsIntersectionPoint> for SingularPoint {
    fn from(point: NurbsIntersectionPoint) -> Self {
        Self {
            point: point.point,
            uv_a: point.uv_a,
            uv_b: point.uv_b,
        }
    }
}

/// Boundary loop of a two-dimensional overlap region.
#[derive(Clone, Debug, PartialEq)]
pub struct OverlapLoop {
    /// Ordered model-space boundary samples.
    pub points: Vec<Point3>,
    /// Boundary parameters on the first surface.
    pub uv_a: Vec<Point2>,
    /// Boundary parameters on the second surface.
    pub uv_b: Vec<Point2>,
}

impl OverlapLoop {
    /// Whether the loop has at least three segments and closes onto its start point.
    pub fn is_closed(&self) -> bool {
        let (Some(first), Some(last)) = (self.points.first(), self.points.last()) else {
            return false;
        };
        let scale = 1.0 + first.to_vec().magnitude().max(last.to_vec().magnitude());
        self.points.len() >= 4 && first.distance(*last) <= 1.0e-6 * scale
    }
}

/// Unified surface/surface intersection topology.
#[derive(Clone, Debug, PartialEq)]
pub enum SsiTopology {
    /// No intersection curve, singular contact or overlap.
    Disjoint,
    /// Regular one-dimensional intersection curves with no singular nodes.
    TransverseCurves(Vec<TrimmedSsiCurve>),
    /// Singular graph: branch curves anchored at second-order singular nodes.
    SingularGraph {
        /// Nodes where branches meet or tangency degenerates.
        singular_nodes: Vec<SingularPoint>,
        /// Curves connecting the nodes and face boundaries.
        branches: Vec<TrimmedSsiCurve>,
    },
    /// Two-dimensional overlap regions bounded by closed loops.
    OverlapRegions {
        /// Closed overlap region boundaries.
        boundary_loops: Vec<OverlapLoop>,
        /// Whether the two surfaces share the same orientation.
        same_sense: bool,
    },
}

impl SsiTopology {
    /// Whether the result carries no intersection structure at all.
    pub fn is_disjoint(&self) -> bool {
        matches!(self, Self::Disjoint)
    }

    /// Converts the NURBS intersection report into the unified topology.
    ///
    /// Coincident open regions map to [`SsiTopology::OverlapRegions`]; the
    /// boundary loops stay empty until the bilevel 4D extractor fills them.
    pub fn from_nurbs_intersection(result: NurbsIntersection) -> Self {
        if result.has_coincident_region {
            return Self::OverlapRegions {
                boundary_loops: Vec::new(),
                same_sense: true,
            };
        }
        let branches: Vec<TrimmedSsiCurve> = result
            .branches
            .into_iter()
            .map(TrimmedSsiCurve::from)
            .collect();
        // Isolated tangential contacts (for example a paraboloid touching a
        // plane at one point) have no 1D branch and no crossing branch, but
        // are still genuine non-disjoint singular nodes.
        let mut singular_nodes: Vec<SingularPoint> = result
            .singular_points
            .into_iter()
            .map(SingularPoint::from)
            .collect();
        singular_nodes.extend(result.isolated_points.into_iter().map(SingularPoint::from));
        if !singular_nodes.is_empty() {
            return Self::SingularGraph {
                singular_nodes,
                branches,
            };
        }
        if branches.is_empty() {
            Self::Disjoint
        } else {
            Self::TransverseCurves(branches)
        }
    }
}
