use super::*;
use std::f64::consts::PI;
use truck_craft_traits::ParametricCurve as ParametricCurveTrait;

impl Revolution {
    fn new(origin: Point3, axis: Vector3) -> Self {
        Self {
            origin,
            axis: axis.normalize(),
        }
    }
    #[inline(always)]
    fn rotation_matrix(self, v: f64) -> Matrix3 {
        Matrix3::from_axis_angle(self.axis, Rad(v))
    }
    #[inline(always)]
    fn invert(&mut self) {
        self.axis *= -1.0;
    }
    #[inline(always)]
    fn inverse(mut self) -> Self {
        self.axis *= -1.0;
        self
    }
    #[inline(always)]
    fn contains(self, p: Point3) -> bool {
        (p - self.origin).cross(self.axis).so_small()
    }
    #[inline(always)]
    fn proj_point(&self, p: Point3) -> Point2 {
        let r = p - self.origin;
        let z = r.dot(self.axis);
        let h = r - z * self.axis;
        Point2::new(z, h.magnitude())
    }
    #[inline(always)]
    fn proj_vector(&self, p: Point3, v: Vector3) -> Vector2 {
        let r = self.proj_point(p).y;
        let vz = v.dot(self.axis);
        let vxy = v - vz * self.axis;
        let vq = (p - self.origin).dot(vxy) / r;
        Vector2::new(vz, vq)
    }
    #[inline(always)]
    fn proj_vector2(&self, p: Point3, v: Vector3, v2: Vector3) -> Vector2 {
        let r = self.proj_point(p).y;
        let v2z = v2.dot(self.axis);
        let v2xy = v2 - v2z * self.axis;
        let vz = v.dot(self.axis);
        let vxy = v - vz * self.axis;
        let a = (vxy.dot(vxy) + (p - self.origin).dot(v2xy)) / r;
        let b = f64::powi((p - self.origin).dot(vxy), 2) / (r * r * r);
        Vector2::new(v2z, a - b)
    }
    #[inline(always)]
    fn proj_angle(&self, p: Point3, q: Point3) -> f64 {
        let (p, q) = (p - self.origin, q - self.origin);
        let hp = (p - p.dot(self.axis) * self.axis).normalize();
        let hq = (q - q.dot(self.axis) * self.axis).normalize();
        let dot = hp.dot(hq);
        // Opposite radial directions have the unique angle `PI`; keep `atan2`
        // rounding from moving it below `PI`.
        if dot <= -1.0 {
            return PI;
        }
        let angle = hp.cross(hq).dot(self.axis).atan2(dot);
        if angle < 0.0 { angle + 2.0 * PI } else { angle }
    }
}

impl<C: ParametricCurve3D> ParametricSurface for RevolutionSurface<C> {
    type Point = Point3;
    type Vector = Vector3;
    #[inline(always)]
    fn derivative_mn(&self, m: usize, n: usize, u: f64, v: f64) -> Vector3 {
        let center = match (m, n) {
            (0, 0) => self.origin().to_vec(),
            _ => Vector3::zero(),
        };
        let u_part = match m {
            0 => self.curve.evaluate(u) - self.origin(),
            _ => self.curve.derivative_n(m, u),
        };
        let v_part = from_axis_angle_derivation(n, self.axis(), Rad(v));
        v_part * u_part + center
    }
    #[inline(always)]
    fn evaluate(&self, u: f64, v: f64) -> Point3 {
        let mat = self.revolution.rotation_matrix(v);
        let (p, o) = (self.curve.evaluate(u), self.origin());
        o + mat * (p - o)
    }
    #[inline(always)]
    fn derivative_u(&self, u: f64, v: f64) -> Vector3 {
        self.revolution.rotation_matrix(v) * self.curve.derivative(u)
    }
    #[inline(always)]
    fn derivative_v(&self, u: f64, v: f64) -> Vector3 {
        let u_part = self.curve.evaluate(u) - self.origin();
        let v_part = from_axis_angle_derivation(1, self.axis(), Rad(v));
        v_part * u_part
    }
    #[inline(always)]
    fn derivative_uu(&self, u: f64, v: f64) -> Vector3 {
        self.revolution.rotation_matrix(v) * self.curve.derivative_2(u)
    }
    #[inline(always)]
    fn derivative_vv(&self, u: f64, v: f64) -> Vector3 {
        let u_part = self.curve.evaluate(u) - self.origin();
        let v_part = from_axis_angle_derivation(2, self.axis(), Rad(v));
        v_part * u_part
    }
    #[inline(always)]
    fn derivative_uv(&self, u: f64, v: f64) -> Vector3 {
        let u_part = self.curve.derivative(u);
        let v_part = from_axis_angle_derivation(1, self.axis(), Rad(v));
        v_part * u_part
    }
    #[inline(always)]
    fn parameter_range(&self) -> (ParameterRange, ParameterRange) {
        (
            self.curve.parameter_range(),
            (Bound::Included(0.0), Bound::Excluded(2.0 * PI)),
        )
    }
    #[inline(always)]
    fn period_u(&self) -> Option<f64> {
        self.curve.period()
    }
    #[inline(always)]
    fn period_v(&self) -> Option<f64> {
        Some(2.0 * PI)
    }
}

impl<C: ParametricCurve3D + BoundedCurve> ParametricSurface3D for RevolutionSurface<C> {
    #[inline(always)]
    fn normal(&self, u: f64, v: f64) -> Vector3 {
        self.evaluate_with_normal(u, v).1
    }

    #[inline(always)]
    fn evaluate_with_normal(&self, u: f64, v: f64) -> (Point3, Vector3) {
        let origin = self.origin();
        let rotation = self.revolution.rotation_matrix(v);
        let curve_point = self.curve.evaluate(u);
        let radial = curve_point - origin;
        let point = origin + rotation * radial;
        let mut uder = rotation * self.curve.derivative(u);
        let mut vder = from_axis_angle_derivation(1, self.axis(), Rad(v)) * radial;
        let (u0, u1) = self.curve.range_tuple();
        if u.near(&u0) && self.axis().cross(radial).so_small() {
            let derivative = self.curve.derivative(u);
            uder = derivative;
            vder = self.axis().cross(derivative);
        } else if u.near(&u1) && self.axis().cross(radial).so_small() {
            let derivative = self.curve.derivative(u);
            uder = derivative;
            vder = derivative.cross(self.axis());
        }
        (point, uder.cross(vder).normalize())
    }
}

impl<C: ParametricCurve3D + BoundedCurve> BoundedSurface for RevolutionSurface<C> {}

// -- v2 scalar-generic impls ------------------------------------------------

use truck_craft_traits::v2;

impl<C: ParametricCurve3D> v2::ParametricSurface for RevolutionSurface<C> {
    type Scalar = f64;
    type Point = Point3;
    type Vector = Vector3;

    #[inline(always)]
    fn evaluate(&self, u: f64, v: f64) -> Point3 {
        ParametricSurface::evaluate(self, u, v)
    }
    #[inline(always)]
    fn derivative_u(&self, u: f64, v: f64) -> Vector3 {
        ParametricSurface::derivative_u(self, u, v)
    }
    #[inline(always)]
    fn derivative_v(&self, u: f64, v: f64) -> Vector3 {
        ParametricSurface::derivative_v(self, u, v)
    }
    #[inline(always)]
    fn derivative_uu(&self, u: f64, v: f64) -> Vector3 {
        ParametricSurface::derivative_uu(self, u, v)
    }
    #[inline(always)]
    fn derivative_uv(&self, u: f64, v: f64) -> Vector3 {
        ParametricSurface::derivative_uv(self, u, v)
    }
    #[inline(always)]
    fn derivative_vv(&self, u: f64, v: f64) -> Vector3 {
        ParametricSurface::derivative_vv(self, u, v)
    }
    #[inline(always)]
    fn period_u(&self) -> Option<f64> {
        ParametricSurface::period_u(self)
    }
    #[inline(always)]
    fn period_v(&self) -> Option<f64> {
        ParametricSurface::period_v(self)
    }
}

impl<C: ParametricCurve3D + BoundedCurve> v2::BoundedSurface for RevolutionSurface<C> {
    #[inline(always)]
    fn range_tuple(&self) -> ((f64, f64), (f64, f64)) {
        BoundedSurface::range_tuple(self)
    }
}

impl<C: ParametricCurve3D + BoundedCurve> v2::ParametricSurface3D for RevolutionSurface<C> {
    #[inline(always)]
    fn normal(&self, u: f64, v: f64) -> Vector3 {
        ParametricSurface3D::normal(self, u, v)
    }
}

impl<C: ParametricCurve3D + BoundedCurve> v2::SearchParameter<v2::D2<f64>>
    for RevolutionSurface<C>
{
    type Point = Point3;
    #[inline(always)]
    fn search_parameter<H: Into<v2::SearchParameterHint2D<f64>>>(
        &self,
        pt: Point3,
        _: H,
        trials: usize,
    ) -> Option<(f64, f64)> {
        SearchParameter::<D2>::search_parameter(self, pt, None, trials)
    }
}

impl<C: ParametricCurve3D + BoundedCurve> v2::SearchNearestParameter<v2::D2<f64>>
    for RevolutionSurface<C>
{
    type Point = Point3;
    #[inline(always)]
    fn search_nearest_parameter<H: Into<v2::SearchParameterHint2D<f64>>>(
        &self,
        pt: Point3,
        _: H,
        trials: usize,
    ) -> Option<(f64, f64)> {
        SearchNearestParameter::<D2>::search_nearest_parameter(self, pt, None, trials)
    }
}

impl<C: Clone> Invertible for RevolutionSurface<C> {
    #[inline(always)]
    fn invert(&mut self) {
        self.revolution.invert()
    }
    #[inline(always)]
    fn inverse(&self) -> Self {
        RevolutionSurface {
            curve: self.curve.clone(),
            revolution: self.revolution.inverse(),
        }
    }
}

#[derive(Clone, Debug)]
struct ProjectedCurve<C> {
    curve: C,
    revolution: Revolution,
}

impl<C: ParametricCurve3D> ParametricCurveTrait for ProjectedCurve<C> {
    type Point = Point2;
    type Vector = Vector2;
    #[inline(always)]
    fn derivative_n(&self, n: usize, t: f64) -> Self::Vector {
        match n {
            0 => self.evaluate(t).to_vec(),
            1 => self.derivative(t),
            2 => self.derivative_2(t),
            _ => unimplemented!(),
        }
    }
    #[inline(always)]
    fn evaluate(&self, t: f64) -> Self::Point {
        self.revolution.proj_point(self.curve.evaluate(t))
    }
    #[inline(always)]
    fn derivative(&self, t: f64) -> Self::Vector {
        self.revolution
            .proj_vector(self.curve.evaluate(t), self.curve.derivative(t))
    }
    #[inline(always)]
    fn derivative_2(&self, t: f64) -> Self::Vector {
        self.revolution.proj_vector2(
            self.curve.evaluate(t),
            self.curve.derivative(t),
            self.curve.derivative_2(t),
        )
    }
    #[inline(always)]
    fn parameter_range(&self) -> ParameterRange {
        self.curve.parameter_range()
    }
    #[inline(always)]
    fn period(&self) -> Option<f64> {
        self.curve.period()
    }
}

impl<C: ParametricCurve3D + BoundedCurve> BoundedCurve for ProjectedCurve<C> {}

impl<C: ParametricCurve3D + BoundedCurve> ProjectedCurve<C> {
    /// Finds the parameter nearest `point` without relying on the projected
    /// derivative, which is singular where the profile curve meets the axis of
    /// revolution. The coarse scan brackets the global minimum and golden-section
    /// refinement converges to machine precision.
    fn nearest_parameter_robust(&self, point: Point2) -> Option<f64> {
        let (t0, t1) = self.range_tuple();
        if !t0.is_finite() || !t1.is_finite() {
            return None;
        }
        if t0 == t1 {
            return Some(t0);
        }
        const DIVISION: usize = 128;
        let span = t1 - t0;
        let mut best_index = 0usize;
        let mut best_distance = f64::INFINITY;
        for index in 0..=DIVISION {
            let t = t0 + span * index as f64 / DIVISION as f64;
            let distance = (self.evaluate(t) - point).magnitude2();
            if distance < best_distance {
                best_distance = distance;
                best_index = index;
            }
        }
        if !best_distance.is_finite() {
            return None;
        }
        let step = span / DIVISION as f64;
        let mut a = if best_index == 0 {
            t0
        } else {
            t0 + step * (best_index - 1) as f64
        };
        let mut b = if best_index == DIVISION {
            t1
        } else {
            t0 + step * (best_index + 1) as f64
        };
        let distance = |t: f64| (self.evaluate(t) - point).magnitude2();
        const INV_PHI: f64 = 0.6180339887498949;
        let mut c = b - INV_PHI * (b - a);
        let mut d = a + INV_PHI * (b - a);
        let mut fc = distance(c);
        let mut fd = distance(d);
        for _ in 0..96 {
            if (b - a).abs() <= 1.0e-15 * (1.0 + a.abs() + b.abs()) {
                break;
            }
            if fc < fd {
                b = d;
                d = c;
                fd = fc;
                c = b - INV_PHI * (b - a);
                fc = distance(c);
            } else {
                a = c;
                c = d;
                fc = fd;
                d = a + INV_PHI * (b - a);
                fd = distance(d);
            }
        }
        Some(0.5 * (a + b))
    }
}

impl<C: ParametricCurve3D + BoundedCurve> SearchParameter<CurveParameter> for ProjectedCurve<C> {
    type Point = Point2;
    fn search_parameter<H: Into<SearchParameterHint1D>>(
        &self,
        point: Self::Point,
        hint: H,
        trials: usize,
    ) -> Option<f64> {
        let hint = match hint.into() {
            SearchParameterHint1D::Parameter(t) => t,
            SearchParameterHint1D::Range(x, y) => {
                algo::curve::presearch(self, point, (x, y), PRESEARCH_DIVISION)
            }
            SearchParameterHint1D::None => {
                algo::curve::presearch(self, point, self.range_tuple(), PRESEARCH_DIVISION)
            }
        };
        algo::curve::search_parameter(self, point, hint, trials).or_else(|| {
            let t = self.nearest_parameter_robust(point)?;
            self.evaluate(t).to_vec().near(&point.to_vec()).then_some(t)
        })
    }
}

impl<C: ParametricCurve3D + BoundedCurve> SearchNearestParameter<CurveParameter>
    for ProjectedCurve<C>
{
    type Point = Point2;
    fn search_nearest_parameter<H: Into<SearchParameterHint1D>>(
        &self,
        point: Self::Point,
        hint: H,
        trials: usize,
    ) -> Option<f64> {
        let hint = match hint.into() {
            SearchParameterHint1D::Parameter(t) => t,
            SearchParameterHint1D::Range(x, y) => {
                algo::curve::presearch(self, point, (x, y), PRESEARCH_DIVISION)
            }
            SearchParameterHint1D::None => {
                algo::curve::presearch(self, point, self.range_tuple(), PRESEARCH_DIVISION)
            }
        };
        algo::curve::search_nearest_parameter(self, point, hint, trials)
            .or_else(|| self.nearest_parameter_robust(point))
    }
}

impl<C> RevolutionSurface<C> {
    /// Creates a surface by revoluting a curve.
    #[inline(always)]
    pub fn by_revolution(curve: C, origin: Point3, axis: Vector3) -> Self {
        RevolutionSurface {
            curve,
            revolution: Revolution::new(origin, axis),
        }
    }
    /// Returns the curve before revoluted.
    #[inline(always)]
    pub const fn entity_curve(&self) -> &C {
        &self.curve
    }
    /// Into the curve before revoluted.
    #[inline(always)]
    pub fn into_entity_curve(self) -> C {
        self.curve
    }
    /// Returns origin of revolution
    #[inline(always)]
    pub const fn origin(&self) -> Point3 {
        self.revolution.origin
    }
    /// Returns axis of revolution
    #[inline(always)]
    pub const fn axis(&self) -> Vector3 {
        self.revolution.axis
    }
}

impl<C: ParametricCurve3D + BoundedCurve> RevolutionSurface<C> {
    /// Returns true if the front point of the curve is on the axis of rotation.
    /// # Examples
    /// ```
    /// use truck_craft_geometry::prelude::*;
    /// let line = BsplineCurve::new(
    ///     KnotVector::bezier_knot(1),
    ///     vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, 1.0)],
    /// );
    /// let surface0 = RevolutionSurface::by_revolution(line.clone(), Point3::origin(), Vector3::unit_y());
    /// assert!(surface0.is_front_fixed());
    /// let surface1 = RevolutionSurface::by_revolution(line, Point3::new(1.0, 0.0, 0.0), Vector3::unit_y());
    /// assert!(!surface1.is_front_fixed());
    /// ```
    #[inline(always)]
    pub fn is_front_fixed(&self) -> bool {
        self.revolution.contains(self.curve.front())
    }
    /// Returns true if the back point of the curve is on the axis of rotation.
    /// # Examples
    /// ```
    /// use truck_craft_geometry::prelude::*;
    /// let line = BsplineCurve::new(
    ///     KnotVector::bezier_knot(1),
    ///     vec![Point3::new(0.0, 0.0, 1.0), Point3::new(0.0, 0.0, 0.0)],
    /// );
    /// let surface0 = RevolutionSurface::by_revolution(line.clone(), Point3::origin(), Vector3::unit_y());
    /// assert!(surface0.is_back_fixed());
    /// let surface1 = RevolutionSurface::by_revolution(line, Point3::new(1.0, 0.0, 0.0), Vector3::unit_y());
    /// assert!(!surface1.is_back_fixed());
    /// ```
    #[inline(always)]
    pub fn is_back_fixed(&self) -> bool {
        self.revolution.contains(self.curve.back())
    }
}

// Keeps consecutive parameter searches on one revolution angle branch.
// Face trims crossing the seam therefore stay continuous.
fn align_revolution_angle(angle: f64, hint: SearchParameterHint2D) -> f64 {
    if let SearchParameterHint2D::Parameter(_, y) = hint {
        angle + ((y - angle) / (2.0 * PI)).round() * (2.0 * PI)
    } else {
        angle
    }
}

fn curve_hint(hint: SearchParameterHint2D) -> SearchParameterHint1D {
    match hint {
        SearchParameterHint2D::Parameter(x, _) => SearchParameterHint1D::Parameter(x),
        SearchParameterHint2D::Range((x0, _), (x1, _)) => SearchParameterHint1D::Range(x0, x1),
        SearchParameterHint2D::None => SearchParameterHint1D::None,
    }
}

impl<C: ParametricCurve3D + BoundedCurve> RevolutionSurface<C> {
    // Affine profiles such as the nominal unit `Line` of STEP cylinders.
    // They keep their world-scale parameter beyond the nominal segment.
    fn profile_extrapolates(&self) -> bool {
        let (t0, t1) = self.curve.range_tuple();
        let d0 = self.curve.derivative(t0);
        let d1 = self.curve.derivative(t1);
        let scale = d0.magnitude().max(d1.magnitude()).max(1.0);
        (d1 - d0).magnitude() <= 1.0e-12 * scale
    }

    fn point_on_axis(&self, point: Point3) -> bool {
        let relative = point - self.revolution.origin;
        let axial = self.revolution.axis * relative.dot(self.revolution.axis);
        let radial = relative - axial;
        radial.magnitude() <= 1.0e-10 * relative.magnitude().max(1.0)
    }

    fn hint_angle(hint: SearchParameterHint2D) -> f64 {
        match hint {
            SearchParameterHint2D::Parameter(_, angle) => angle,
            SearchParameterHint2D::Range(_, (_, angle)) => angle,
            SearchParameterHint2D::None => 0.0,
        }
    }
}

impl<C: ParametricCurve3D + BoundedCurve> SearchParameter<SurfaceParameter>
    for RevolutionSurface<C>
{
    type Point = Point3;
    fn search_parameter<H: Into<SearchParameterHint2D>>(
        &self,
        point: Point3,
        hint: H,
        trials: usize,
    ) -> Option<(f64, f64)> {
        let hint = hint.into();
        let (t0, t1) = self.curve.range_tuple();
        if self.is_front_fixed() && self.curve.front().near(&point) {
            match hint {
                SearchParameterHint2D::Parameter(_, y) => Some((t0, y)),
                SearchParameterHint2D::Range((_, y), _) => Some((t0, y)),
                SearchParameterHint2D::None => Some((t0, 0.0)),
            }
        } else if self.is_back_fixed() && self.curve.back().near(&point) {
            match hint {
                SearchParameterHint2D::Parameter(_, y) => Some((t1, y)),
                SearchParameterHint2D::Range(_, (_, y)) => Some((t1, y)),
                SearchParameterHint2D::None => Some((t1, 2.0 * PI)),
            }
        } else {
            let proj_curve = ProjectedCurve {
                curve: &self.curve,
                revolution: self.revolution,
            };
            let p = self.revolution.proj_point(point);
            let hint0 = curve_hint(hint);
            let t = proj_curve
                .search_parameter(p, hint0, trials)
                .or_else(|| match hint0 {
                    SearchParameterHint1D::Parameter(_) => {
                        proj_curve.search_parameter(p, SearchParameterHint1D::None, trials)
                    }
                    _ => None,
                })
                .or_else(|| {
                    proj_curve.search_nearest_parameter(p, SearchParameterHint1D::None, trials)
                })?;
            let t = if self.profile_extrapolates() {
                t
            } else {
                t.clamp(t0.min(t1), t0.max(t1))
            };
            let p = self.curve.evaluate(t);
            if self.point_on_axis(point) && self.point_on_axis(p) {
                let ang = Self::hint_angle(hint);
                return match self.evaluate(t, ang).near(&point) {
                    true => Some((t, ang)),
                    false => None,
                };
            }
            let ang = align_revolution_angle(self.revolution.proj_angle(p, point), hint);
            match self.evaluate(t, ang).near(&point) {
                true => Some((t, ang)),
                false => None,
            }
        }
    }
}

impl<C: ParametricCurve3D + BoundedCurve> SearchNearestParameter<SurfaceParameter>
    for RevolutionSurface<C>
{
    type Point = Point3;
    fn search_nearest_parameter<H: Into<SearchParameterHint2D>>(
        &self,
        point: Point3,
        hint: H,
        trials: usize,
    ) -> Option<(f64, f64)> {
        let hint = hint.into();
        let (t0, t1) = self.curve.range_tuple();
        let on_axis = move |o: Point3, normal: Vector3| {
            let op = point - o;
            op.cross(self.revolution.axis).so_small() && op.dot(normal) >= 0.0
        };
        if self.is_front_fixed() && on_axis(self.curve.front(), self.normal(t0, 0.0)) {
            match hint {
                SearchParameterHint2D::Parameter(_, y) => Some((t0, y)),
                SearchParameterHint2D::Range((_, y), _) => Some((t0, y)),
                SearchParameterHint2D::None => Some((t0, 0.0)),
            }
        } else if self.is_back_fixed() && on_axis(self.curve.back(), self.normal(t1, 0.0)) {
            match hint {
                SearchParameterHint2D::Parameter(_, y) => Some((t1, y)),
                SearchParameterHint2D::Range(_, (_, y)) => Some((t1, y)),
                SearchParameterHint2D::None => Some((t1, 2.0 * PI)),
            }
        } else {
            let proj_curve = ProjectedCurve {
                curve: &self.curve,
                revolution: self.revolution,
            };
            let p = self.revolution.proj_point(point);
            let hint0 = curve_hint(hint);
            let t = proj_curve
                .search_nearest_parameter(p, hint0, trials)
                .or_else(|| match hint0 {
                    SearchParameterHint1D::Parameter(_) => {
                        proj_curve.search_nearest_parameter(p, SearchParameterHint1D::None, trials)
                    }
                    _ => None,
                })?;
            let t = if self.profile_extrapolates() {
                t
            } else {
                t.clamp(t0.min(t1), t0.max(t1))
            };
            let p = self.curve.evaluate(t);
            if self.point_on_axis(point) && self.point_on_axis(p) {
                return Some((t, Self::hint_angle(hint)));
            }
            Some((
                t,
                align_revolution_angle(self.revolution.proj_angle(p, point), hint),
            ))
        }
    }
}

fn sub_include<C0, C1>(
    surface: &RevolutionSurface<C0>,
    curve: &C1,
    knots: &[f64],
    degree: usize,
) -> bool
where
    C0: ParametricCurve3D + BoundedCurve,
    C1: ParametricCurve3D + BoundedCurve,
{
    let first = curve.evaluate(knots[0]);
    let mut hint = match surface.search_parameter(first, None, INCLUDE_CURVE_TRIALS) {
        Some(hint) => hint,
        None => return false,
    };
    knots
        .windows(2)
        .flat_map(move |knot| {
            (1..=degree).map(move |i| {
                let s = i as f64 / degree as f64;
                knot[0] * (1.0 - s) + knot[1] * s
            })
        })
        .all(move |t| {
            let pt = ParametricCurveTrait::evaluate(curve, t);
            surface
                .search_parameter(pt, Some(hint), INCLUDE_CURVE_TRIALS)
                .or_else(|| surface.search_parameter(pt, None, INCLUDE_CURVE_TRIALS))
                .map(|res| hint = res)
                .is_some()
        })
}

impl IncludeCurve<BsplineCurve<Point3>> for RevolutionSurface<&BsplineCurve<Point3>> {
    fn include(&self, curve: &BsplineCurve<Point3>) -> bool {
        let knots = curve.knot_vector().to_single_multi().0;
        let degree = usize::max(2, usize::max(curve.degree(), self.curve.degree()));
        sub_include(self, curve, &knots, degree)
    }
}

impl IncludeCurve<BsplineCurve<Point3>> for RevolutionSurface<BsplineCurve<Point3>> {
    fn include(&self, curve: &BsplineCurve<Point3>) -> bool {
        let knots = curve.knot_vector().to_single_multi().0;
        let degree = usize::max(2, usize::max(curve.degree(), self.curve.degree()));
        sub_include(self, curve, &knots, degree)
    }
}

impl IncludeCurve<BsplineCurve<Point3>> for RevolutionSurface<&NurbsCurve<Vector4>> {
    fn include(&self, curve: &BsplineCurve<Point3>) -> bool {
        let knots = curve.knot_vector().to_single_multi().0;
        let degree = curve.degree() + usize::max(2, self.curve.degree());
        sub_include(self, curve, &knots, degree)
    }
}

impl IncludeCurve<BsplineCurve<Point3>> for RevolutionSurface<NurbsCurve<Vector4>> {
    fn include(&self, curve: &BsplineCurve<Point3>) -> bool {
        let knots = curve.knot_vector().to_single_multi().0;
        let degree = curve.degree() + usize::max(2, self.curve.degree());
        sub_include(self, curve, &knots, degree)
    }
}

impl IncludeCurve<NurbsCurve<Vector4>> for RevolutionSurface<&BsplineCurve<Point3>> {
    fn include(&self, curve: &NurbsCurve<Vector4>) -> bool {
        let knots = curve.knot_vector().to_single_multi().0;
        let degree = curve.degree() + usize::max(2, self.curve.degree());
        sub_include(self, curve, &knots, degree)
    }
}

impl IncludeCurve<NurbsCurve<Vector4>> for RevolutionSurface<BsplineCurve<Point3>> {
    fn include(&self, curve: &NurbsCurve<Vector4>) -> bool {
        let knots = curve.knot_vector().to_single_multi().0;
        let degree = curve.degree() + usize::max(2, self.curve.degree());
        sub_include(self, curve, &knots, degree)
    }
}

impl IncludeCurve<NurbsCurve<Vector4>> for RevolutionSurface<&NurbsCurve<Vector4>> {
    fn include(&self, curve: &NurbsCurve<Vector4>) -> bool {
        let knots = curve.knot_vector().to_single_multi().0;
        let degree = curve.degree() + usize::max(2, self.curve.degree());
        sub_include(self, curve, &knots, degree)
    }
}

impl IncludeCurve<NurbsCurve<Vector4>> for RevolutionSurface<NurbsCurve<Vector4>> {
    fn include(&self, curve: &NurbsCurve<Vector4>) -> bool {
        let knots = curve.knot_vector().to_single_multi().0;
        let degree = curve.degree() + usize::max(2, self.curve.degree());
        sub_include(self, curve, &knots, degree)
    }
}

impl<C> ParameterDivision2D for RevolutionSurface<C>
where
    C: ParametricCurve3D + ParameterDivision1D<Point = Point3>,
{
    fn parameter_division(
        &self,
        (urange, vrange): ((f64, f64), (f64, f64)),
        tol: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let curve_division = self.curve.parameter_division(urange, tol);
        let max_radius = curve_division.1.into_iter().fold(0.0, |max_radius, pt| {
            let h = self.revolution.proj_point(pt).y;
            f64::max(max_radius, h)
        });
        let chord_ratio = if max_radius > 0.0 {
            (tol / max_radius).min(1.0)
        } else {
            1.0
        };
        const MAX_ANALYTIC_AXIS_DIVISIONS: usize = 2_048;
        let delta_angle = 2.0 * f64::acos(1.0 - chord_ratio);
        let raw_steps = if delta_angle.is_finite() && delta_angle > 0.0 && vrange.1 > vrange.0 {
            (vrange.1 - vrange.0) / delta_angle
        } else {
            0.0
        };
        let div = if raw_steps.is_finite() && raw_steps >= 0.0 {
            1usize
                .saturating_add(raw_steps.floor().min(MAX_ANALYTIC_AXIS_DIVISIONS as f64) as usize)
                .min(MAX_ANALYTIC_AXIS_DIVISIONS)
        } else {
            1
        };
        let mut circle_division = Vec::new();
        if circle_division.try_reserve_exact(div + 1).is_err() {
            return (Vec::new(), Vec::new());
        }
        circle_division
            .extend((0..=div).map(|j| vrange.0 + (vrange.1 - vrange.0) * j as f64 / div as f64));
        (curve_division.0, circle_division)
    }
}

fn from_axis_angle_derivation(n: usize, axis: Vector3, angle: Rad<f64>) -> Matrix3 {
    let (s, c) = Rad::sin_cos(angle);
    let (s, c) = match n % 4 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    };
    let _1subc = match n {
        0 => 1.0 - c,
        _ => -c,
    };

    #[allow(clippy::deprecated_cfg_attr)]
    #[cfg_attr(rustfmt, rustfmt_skip)]
    Matrix3::new(
        _1subc * axis.x * axis.x + c,
        _1subc * axis.x * axis.y + s * axis.z,
        _1subc * axis.x * axis.z - s * axis.y,

        _1subc * axis.x * axis.y - s * axis.z,
        _1subc * axis.y * axis.y + c,
        _1subc * axis.y * axis.z + s * axis.x,

        _1subc * axis.x * axis.z + s * axis.y,
        _1subc * axis.y * axis.z - s * axis.x,
        _1subc * axis.z * axis.z + c,
    )
}
