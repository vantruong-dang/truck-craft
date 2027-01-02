use super::{Result, *};
use truck_craft_geometry::prelude::*;
use truck_craft_mesh::PolylineCurve;
use truck_craft_modeling::{
    Conic2D as ModelingConic2D, Curve as ModelingCurve, Curve2D as ModelingCurve2D,
    Surface as ModelingSurface,
};

impl StepFormat for Point2 {
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        f.write_fmt(format_args!(
            "#{idx} = CARTESIAN_POINT('', {coordinates});\n",
            coordinates = SliceDisplay(AsRef::<[f64; 2]>::as_ref(self)),
        ))
    }
}
impl_const_step_length!(Point2, 1);

impl StepFormat for Point3 {
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        f.write_fmt(format_args!(
            "#{idx} = CARTESIAN_POINT('', {coordinates});\n",
            coordinates = SliceDisplay(AsRef::<[f64; 3]>::as_ref(self)),
        ))
    }

    #[inline(always)]
    fn step_point(&self) -> Option<Point3> {
        Some(*self)
    }
}
impl_const_step_length!(Point3, 1);

/// class for display `DIRECTION`.
#[derive(Clone, Debug, Copy)]
pub struct VectorAsDirection<V>(pub V);

impl StepFormat for VectorAsDirection<Vector2> {
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        f.write_fmt(format_args!(
            "#{idx} = DIRECTION('', {direction_ratios});\n",
            direction_ratios = SliceDisplay(AsRef::<[f64; 2]>::as_ref(&self.0)),
        ))
    }
}

impl StepFormat for VectorAsDirection<Vector3> {
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        f.write_fmt(format_args!(
            "#{idx} = DIRECTION('', {direction_ratios});\n",
            direction_ratios = SliceDisplay(AsRef::<[f64; 3]>::as_ref(&self.0)),
        ))
    }
}
impl_const_step_length!(VectorAsDirection<V>, 1, <V>);

impl<V> StepFormat for V
where
    V: InnerSpace<Scalar = f64>,
    VectorAsDirection<V>: StepFormat,
{
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        let magnitude = self.magnitude();
        let direction_idx = idx + 1;
        f.write_fmt(format_args!(
            "#{idx} = VECTOR('', #{direction_idx}, {magnitude});\n{direction}",
            direction = StepDisplay::new(VectorAsDirection(*self / magnitude), direction_idx),
            magnitude = FloatDisplay(magnitude),
        ))
    }
}
impl_const_step_length!(Vector2, 2);
impl_const_step_length!(Vector3, 2);

/// Wrapper that displays a transform matrix as a STEP `AXIS2_PLACEMENT_*` entity.
///
/// STEP encodes an oriented coordinate frame -- a placement -- as a
/// location point plus one (`AXIS2_PLACEMENT_2D`) or two
/// (`AXIS2_PLACEMENT_3D`) direction vectors. This wrapper takes a
/// transform matrix from `cgmath` (column-major) and emits the four
/// referenced entities: the placement itself, the location point, and
/// the direction(s).
#[derive(Clone, Copy, Debug)]
pub struct MatrixAsAxis<M>(pub M);

impl StepFormat for MatrixAsAxis<Matrix3> {
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        let location_idx = idx + 1;
        let ref_direction_idx = idx + 2;
        let location = self.0[2].to_point();
        let ref_direction = VectorAsDirection(self.0[0].truncate());
        f.write_fmt(format_args!(
            "#{idx} = AXIS2_PLACEMENT_2D('', #{location_idx}, #{ref_direction_idx});\n",
        ))?;
        StepFormat::fmt(&location, location_idx, f)?;
        StepFormat::fmt(&ref_direction, ref_direction_idx, f)
    }
}
impl_const_step_length!(MatrixAsAxis<Matrix3>, 3);

impl StepFormat for MatrixAsAxis<Matrix4> {
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        let location_idx = idx + 1;
        let axis_idx = idx + 2;
        let ref_direction_idx = idx + 3;
        let location = self.0[3].to_point();
        let axis = VectorAsDirection(self.0[2].truncate());
        let ref_direction = VectorAsDirection(self.0[0].truncate());
        f.write_fmt(format_args!(
            "#{idx} = AXIS2_PLACEMENT_3D('', #{location_idx}, #{axis_idx}, #{ref_direction_idx});\n",
        ))?;
        StepFormat::fmt(&location, location_idx, f)?;
        StepFormat::fmt(&axis, axis_idx, f)?;
        StepFormat::fmt(&ref_direction, ref_direction_idx, f)
    }
}
impl_const_step_length!(MatrixAsAxis<Matrix4>, 4);

impl<P> StepFormat for Line<P>
where
    P: EuclideanSpace + ConstStepLength + StepFormat,
    P::Diff: StepFormat,
{
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        let pnt_idx = idx + 1;
        let dir_idx = idx + 1 + P::LENGTH;
        f.write_fmt(format_args!(
            "#{idx} = LINE('', #{pnt_idx}, #{dir_idx});\n{pnt}{dir}",
            pnt = StepDisplay::new(self.0, pnt_idx),
            dir = StepDisplay::new(self.1 - self.0, dir_idx),
        ))
    }
}

impl<P> StepLength for Line<P>
where
    P: EuclideanSpace + ConstStepLength,
    P::Diff: ConstStepLength,
{
    #[inline(always)]
    fn step_length(&self) -> usize {
        <Self as ConstStepLength>::LENGTH
    }
}

impl<P> ConstStepLength for Line<P>
where
    P: EuclideanSpace + ConstStepLength,
    P::Diff: ConstStepLength,
{
    const LENGTH: usize = 1 + P::LENGTH + P::Diff::LENGTH;
}

impl<P> StepCurve for Line<P> {}

impl<P> StepFormat for PolylineCurve<P>
where
    P: Copy + ConstStepLength + StepFormat,
{
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        f.write_fmt(format_args!(
            "#{idx} = POLYLINE('', {range});\n",
            range = IndexSliceDisplay(idx + 1..=idx + self.0.len())
        ))?;
        let closure = |(i, p): (usize, &P)| p.fmt(idx + 1 + i * P::LENGTH, f);
        self.0.iter().enumerate().try_for_each(closure)
    }
}

impl<P: ConstStepLength> StepLength for PolylineCurve<P> {
    #[inline(always)]
    fn step_length(&self) -> usize {
        1 + self.0.len() * P::LENGTH
    }
}

impl<P> StepCurve for PolylineCurve<P> {}

impl<P> StepFormat for BsplineCurve<P>
where
    P: Copy + ConstStepLength + StepFormat,
{
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        let (knots, multi) = self.knot_vector().to_single_multi();
        let control_points_instances = self
            .control_points()
            .iter()
            .enumerate()
            .map(|(i, p)| StepDisplay::new(*p, idx + 1 + i * P::LENGTH))
            .collect::<Vec<_>>();
        f.write_fmt(format_args!(
            "#{idx} = B_SPLINE_CURVE_WITH_KNOTS('', {degree}, {control_points_list}, .UNSPECIFIED., .U., .U., {knot_multiplicities}, {knots}, .UNSPECIFIED.);\n{control_points_instances}",
            degree = self.degree(),
            control_points_list = IndexSliceDisplay((idx + 1..=idx + self.control_points().len() * P::LENGTH).step_by(P::LENGTH)),
			knot_multiplicities = SliceDisplay(&multi),
            knots = SliceDisplay(&knots),
            control_points_instances = SliceDisplay(&control_points_instances),
		))
    }
}

impl<P> StepLength for BsplineCurve<P> {
    #[inline(always)]
    fn step_length(&self) -> usize {
        self.control_points().len() + 1
    }
}

impl<P> StepCurve for BsplineCurve<P> {}

impl<V> StepFormat for NurbsCurve<V>
where
    V: Homogeneous<Scalar = f64>,
    V::Point: ConstStepLength + StepFormat,
{
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        let (knots, multi) = self.knot_vector().to_single_multi();
        let control_points_instances = self
            .control_points()
            .iter()
            .enumerate()
            .map(|(i, v)| StepDisplay::new(v.to_point(), idx + 1 + i * V::Point::LENGTH))
            .collect::<Vec<_>>();
        let weights = self
            .control_points()
            .iter()
            .map(|v| v.weight())
            .collect::<Vec<_>>();
        f.write_fmt(format_args!(
            "#{idx} = (
    BOUNDED_CURVE()
    B_SPLINE_CURVE({degree}, {control_points_list}, .UNSPECIFIED., .U., .U.)
    B_SPLINE_CURVE_WITH_KNOTS({knot_multiplicities}, {knots}, .UNSPECIFIED.)
    CURVE()
    GEOMETRIC_REPRESENTATION_ITEM()
    RATIONAL_B_SPLINE_CURVE({weights})
    REPRESENTATION_ITEM('')
);\n{control_points_instances}",
            degree = self.degree(),
            control_points_list = IndexSliceDisplay(
                (idx + 1..=idx + self.control_points().len() * V::Point::LENGTH)
                    .step_by(V::Point::LENGTH)
            ),
            knot_multiplicities = SliceDisplay(&multi),
            knots = SliceDisplay(&knots),
            weights = SliceDisplay(&weights),
            control_points_instances = SliceDisplay(&control_points_instances),
        ))
    }
}

impl<V> StepLength for NurbsCurve<V> {
    #[inline(always)]
    fn step_length(&self) -> usize {
        self.control_points().len() + 1
    }
}

impl<V> StepCurve for NurbsCurve<V> {}

impl StepFormat for Processor<TrimmedCurve<UnitCircle<Point2>>, Matrix3> {
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        let transform = *self.transform();
        let position_idx = idx + 1;
        let location_idx = idx + 2;
        let ref_direction_idx = idx + 3;
        let r0 = transform[0].magnitude();
        let r1 = transform[1].magnitude();
        let ref_direction = VectorAsDirection(transform[0].truncate() / r0);
        let location = transform[2].to_point();
        if r0.near(&r1) {
            let r = FloatDisplay(r0);
            f.write_fmt(format_args!("#{idx} = CIRCLE('', #{position_idx}, {r});\n"))?;
        } else {
            let (r0, r1) = (FloatDisplay(r0), FloatDisplay(r1));
            f.write_fmt(format_args!(
                "#{idx} = ELLIPSE('', #{position_idx}, {r0}, {r1});\n"
            ))?;
        }
        f.write_fmt(format_args!(
            "#{position_idx} = AXIS2_PLACEMENT_2D('', #{location_idx}, #{ref_direction_idx});\n",
        ))?;
        StepFormat::fmt(&location, location_idx, f)?;
        StepFormat::fmt(&ref_direction, ref_direction_idx, f)
    }
}
impl_const_step_length!(Processor<TrimmedCurve<UnitCircle<Point2>>, Matrix3>, 4);

impl StepFormat for Processor<TrimmedCurve<UnitCircle<Point3>>, Matrix4> {
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        let transform = self.transform();
        let position_idx = idx + 1;
        let location_idx = idx + 2;
        let axis_idx = idx + 3;
        let ref_direction_idx = idx + 4;
        let location = transform[3].to_point();
        let axis = VectorAsDirection(transform[2].truncate().normalize());
        let r0 = transform[0].magnitude();
        let r1 = transform[1].magnitude();
        let ref_direction = VectorAsDirection(transform[0].truncate() / r0);
        if r0.near(&r1) {
            let r = FloatDisplay(r0);
            f.write_fmt(format_args!("#{idx} = CIRCLE('', #{position_idx}, {r});\n"))?;
        } else {
            let (r0, r1) = (FloatDisplay(r0), FloatDisplay(r1));
            f.write_fmt(format_args!(
                "#{idx} = ELLIPSE('', #{position_idx}, {r0}, {r1});\n"
            ))?;
        }
        f.write_fmt(format_args!(
            "#{position_idx} = AXIS2_PLACEMENT_3D('', #{location_idx}, #{axis_idx}, #{ref_direction_idx});\n",
        ))?;
        StepFormat::fmt(&location, location_idx, f)?;
        StepFormat::fmt(&axis, axis_idx, f)?;
        StepFormat::fmt(&ref_direction, ref_direction_idx, f)
    }
}
impl_const_step_length!(Processor<TrimmedCurve<UnitCircle<Point3>>, Matrix4>, 5);

impl StepFormat for Processor<TrimmedCurve<UnitHyperbola<Point2>>, Matrix3> {
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        let transform = *self.transform();
        let position_idx = idx + 1;
        let location_idx = idx + 2;
        let ref_direction_idx = idx + 3;
        let r0 = transform[0].magnitude();
        let r1 = transform[1].magnitude();
        let ref_direction_raw = VectorAsDirection(transform[0].truncate() / r0);
        let ref_direction = StepDisplay::new(ref_direction_raw, ref_direction_idx);
        let location = StepDisplay::new(transform[2].to_point(), location_idx);
        let (r0, r1) = (FloatDisplay(r0), FloatDisplay(r1));
        f.write_fmt(format_args!(
            "#{idx} = HYPERBOLA('', #{position_idx}, {r0}, {r1});
#{position_idx} = AXIS2_PLACEMENT_2D('', #{location_idx}, #{ref_direction_idx});
{location}{ref_direction}"
        ))
    }
}
impl_const_step_length!(Processor<TrimmedCurve<UnitHyperbola<Point2>>, Matrix3>, 4);

impl StepFormat for Processor<TrimmedCurve<UnitHyperbola<Point3>>, Matrix4> {
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        let transform = self.transform();
        let position_idx = idx + 1;
        let location_idx = idx + 2;
        let axis_idx = idx + 3;
        let ref_direction_idx = idx + 4;
        let location = StepDisplay::new(transform[3].to_point(), location_idx);
        let axis_raw = VectorAsDirection(transform[2].truncate().normalize());
        let axis = StepDisplay::new(axis_raw, axis_idx);
        let r0 = transform[0].magnitude();
        let r1 = transform[1].magnitude();
        let ref_direction_raw = VectorAsDirection(transform[0].truncate() / r0);
        let ref_direction = StepDisplay::new(ref_direction_raw, ref_direction_idx);
        let (r0, r1) = (FloatDisplay(r0), FloatDisplay(r1));
        f.write_fmt(format_args!(
            "#{idx} = HYPERBOLA('', #{position_idx}, {r0}, {r1});
#{position_idx} = AXIS2_PLACEMENT_3D('', #{location_idx}, #{axis_idx}, #{ref_direction_idx});
{location}{axis}{ref_direction}"
        ))
    }
}
impl_const_step_length!(Processor<TrimmedCurve<UnitHyperbola<Point3>>, Matrix4>, 5);

impl StepFormat for Processor<TrimmedCurve<UnitParabola<Point2>>, Matrix3> {
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        let transform = *self.transform();
        let position_idx = idx + 1;
        let location_idx = idx + 2;
        let ref_direction_idx = idx + 3;
        let r0 = transform[0].magnitude();
        let r1 = transform[1].magnitude();
        let focal_dist = FloatDisplay(r1 * r1 / r0);
        let ref_direction_raw = VectorAsDirection(transform[0].truncate() / r0);
        let ref_direction = StepDisplay::new(ref_direction_raw, ref_direction_idx);
        let location = StepDisplay::new(transform[2].to_point(), location_idx);
        f.write_fmt(format_args!(
            "#{idx} = PARABOLA('', #{position_idx}, {focal_dist});
#{position_idx} = AXIS2_PLACEMENT_2D('', #{location_idx}, #{ref_direction_idx});
{location}{ref_direction}"
        ))
    }
}
impl_const_step_length!(Processor<TrimmedCurve<UnitParabola<Point2>>, Matrix3>, 4);

impl StepFormat for Processor<TrimmedCurve<UnitParabola<Point3>>, Matrix4> {
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        let transform = self.transform();
        let position_idx = idx + 1;
        let location_idx = idx + 2;
        let axis_idx = idx + 3;
        let ref_direction_idx = idx + 4;
        let location = StepDisplay::new(transform[3].to_point(), location_idx);
        let axis_raw = VectorAsDirection(transform[2].truncate().normalize());
        let axis = StepDisplay::new(axis_raw, axis_idx);
        let r0 = transform[0].magnitude();
        let r1 = transform[1].magnitude();
        let focal_dist = FloatDisplay(r1 * r1 / r0);
        let ref_direction_raw = VectorAsDirection(transform[0].truncate() / r0);
        let ref_direction = StepDisplay::new(ref_direction_raw, ref_direction_idx);
        f.write_fmt(format_args!(
            "#{idx} = PARABOLA('', #{position_idx}, {focal_dist});
#{position_idx} = AXIS2_PLACEMENT_3D('', #{location_idx}, #{axis_idx}, #{ref_direction_idx});
{location}{axis}{ref_direction}"
        ))
    }
}
impl_const_step_length!(Processor<TrimmedCurve<UnitParabola<Point3>>, Matrix4>, 5);

impl<C, M: One> StepCurve for Processor<C, M> {
    #[inline(always)]
    fn same_sense(&self) -> bool {
        self.orientation()
    }
}

impl<C, S0, S1> StepFormat for IntersectionCurve<C, S0, S1>
where
    C: StepLength + StepFormat,
    S0: StepLength + StepFormat,
    S1: StepLength + StepFormat,
{
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        let curve_idx = idx + 1;
        let surface0_idx = curve_idx + self.leader().step_length();
        let surface1_idx = surface0_idx + self.surface0().step_length();
        f.write_fmt(format_args!(
            "#{idx} = INTERSECTION_CURVE('', #{curve_idx}, (#{surface0_idx}, #{surface1_idx}), .CURVE_3D.);\n"
        ))?;
        self.leader().fmt(curve_idx, f)?;
        self.surface0().fmt(surface0_idx, f)?;
        self.surface1().fmt(surface1_idx, f)
    }
}

impl<C: StepLength, S0: StepLength, S1: StepLength> StepLength for IntersectionCurve<C, S0, S1> {
    #[inline(always)]
    fn step_length(&self) -> usize {
        1 + self.leader().step_length()
            + self.surface0().step_length()
            + self.surface1().step_length()
    }
}

impl<C, S0, S1, T0, T1> StepFormat for SurfaceCurve<C, S0, S1, T0, T1>
where
    C: StepLength + StepFormat,
    S0: StepLength + StepFormat,
    S1: StepLength + StepFormat,
    T0: StepLength + StepFormat,
    T1: StepLength + StepFormat,
{
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        let curve_idx = idx + 1;
        let boundary0_idx = curve_idx + self.leader().step_length();
        let boundary1_idx = boundary0_idx + self.boundary0().map_or(0, StepLength::step_length);
        let surface0_idx = boundary1_idx + self.boundary1().map_or(0, StepLength::step_length);
        let surface1_idx = surface0_idx + self.surface0().step_length();
        let assoc0 = self
            .boundary0()
            .map(|_| format!("#{boundary0_idx}"))
            .unwrap_or_else(|| format!("#{surface0_idx}"));
        let assoc1 = self
            .boundary1()
            .map(|_| format!("#{boundary1_idx}"))
            .unwrap_or_else(|| format!("#{surface1_idx}"));
        f.write_fmt(format_args!(
            "#{idx} = INTERSECTION_CURVE('', #{curve_idx}, ({assoc0}, {assoc1}), .CURVE_3D.);\n"
        ))?;
        self.leader().fmt(curve_idx, f)?;
        if let Some(boundary) = self.boundary0() {
            boundary.fmt(boundary0_idx, f)?;
        }
        if let Some(boundary) = self.boundary1() {
            boundary.fmt(boundary1_idx, f)?;
        }
        self.surface0().fmt(surface0_idx, f)?;
        self.surface1().fmt(surface1_idx, f)
    }
}

impl<C, S0, S1, T0, T1> StepLength for SurfaceCurve<C, S0, S1, T0, T1>
where
    C: StepLength,
    S0: StepLength,
    S1: StepLength,
    T0: StepLength,
    T1: StepLength,
{
    fn step_length(&self) -> usize {
        1 + self.leader().step_length()
            + self.boundary0().map_or(0, StepLength::step_length)
            + self.boundary1().map_or(0, StepLength::step_length)
            + self.surface0().step_length()
            + self.surface1().step_length()
    }
}

impl<C, S0, S1> ConstStepLength for IntersectionCurve<C, S0, S1>
where
    C: ConstStepLength,
    S0: ConstStepLength,
    S1: ConstStepLength,
{
    const LENGTH: usize = 1 + C::LENGTH + S0::LENGTH + S1::LENGTH;
}

impl<C: StepCurve, S0, S1> StepCurve for IntersectionCurve<C, S0, S1> {
    #[inline(always)]
    fn same_sense(&self) -> bool {
        self.leader().same_sense()
    }
}

impl<C, S> StepFormat for ParameterCurve<C, S>
where
    C: StepFormat,
    S: StepFormat + StepLength,
{
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        let surface_idx = idx + 1;
        let repr_idx = surface_idx + self.surface().step_length();
        let context_idx = repr_idx + 1;
        let curve_idx = repr_idx + 2;
        let curve = StepDisplay::new(self.curve(), curve_idx);
        let surface = StepDisplay::new(self.surface(), surface_idx);
        f.write_fmt(format_args!(
            "#{idx} = PCURVE('', #{surface_idx}, #{repr_idx});
{surface}#{repr_idx} = DEFINITIONAL_REPRESENTATION('', (#{curve_idx}), #{context_idx});
#{context_idx} = (
    GEOMETRIC_REPRESENTATION_CONTEXT(2)
    PARAMETRIC_REPRESENTATION_CONTEXT()
    REPRESENTATION_CONTEXT('2D SPACE', '')
);
{curve}"
        ))
    }
}

impl<C: StepLength, S: StepLength> StepLength for ParameterCurve<C, S> {
    fn step_length(&self) -> usize {
        3 + self.curve().step_length() + self.surface().step_length()
    }
}

impl<C, S> ConstStepLength for ParameterCurve<C, S>
where
    C: ConstStepLength,
    S: ConstStepLength,
{
    const LENGTH: usize = 3 + C::LENGTH + S::LENGTH;
}

impl<C: StepCurve, S> StepCurve for ParameterCurve<C, S> {
    #[inline(always)]
    fn same_sense(&self) -> bool {
        self.curve().same_sense()
    }
}

impl StepFormat for ModelingConic2D {
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        match self {
            ModelingConic2D::Ellipse(x) => StepFormat::fmt(x, idx, f),
            ModelingConic2D::Hyperbola(x) => StepFormat::fmt(x, idx, f),
            ModelingConic2D::Parabola(x) => StepFormat::fmt(x, idx, f),
        }
    }
}

impl StepLength for ModelingConic2D {
    fn step_length(&self) -> usize {
        match self {
            ModelingConic2D::Ellipse(x) => x.step_length(),
            ModelingConic2D::Hyperbola(x) => x.step_length(),
            ModelingConic2D::Parabola(x) => x.step_length(),
        }
    }
}

impl StepCurve for ModelingConic2D {}

impl StepFormat for ModelingCurve2D {
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        match self {
            ModelingCurve2D::Line(x) => StepFormat::fmt(x, idx, f),
            ModelingCurve2D::Polyline(x) => StepFormat::fmt(x, idx, f),
            ModelingCurve2D::Conic(x) => StepFormat::fmt(x, idx, f),
            ModelingCurve2D::BsplineCurve(x) => StepFormat::fmt(x, idx, f),
            ModelingCurve2D::NurbsCurve(x) => StepFormat::fmt(x, idx, f),
        }
    }
}

impl StepLength for ModelingCurve2D {
    fn step_length(&self) -> usize {
        match self {
            ModelingCurve2D::Line(_) => Line::<Point2>::LENGTH,
            ModelingCurve2D::Polyline(x) => x.step_length(),
            ModelingCurve2D::Conic(x) => x.step_length(),
            ModelingCurve2D::BsplineCurve(x) => x.step_length(),
            ModelingCurve2D::NurbsCurve(x) => x.step_length(),
        }
    }
}

impl StepCurve for ModelingCurve2D {}

/// Builds a 3-D B-spline curve for a face-local parameter curve.
///
/// A `ParameterCurve` only exists in a surface's parameter domain, so STEP
/// cannot use it as `SURFACE_CURVE.curve_3d` (the `PCURVE` entity would make
/// strict readers reject the face). Approximate its image on the carrier
/// surface with a cubic C1 B-spline, whose control points are shared by
/// `StepFormat` and `StepLength` so the entity count stays exact.
fn parameter_curve_as_step_bspline(
    curve: &ParameterCurve<ModelingCurve2D, Box<ModelingSurface>>,
) -> BsplineCurve<Point3> {
    let range = curve.range_tuple();
    let start = curve.evaluate(range.0);
    let end = curve.evaluate(range.1);
    let samples = 64usize;
    let points: Vec<Point3> = (0..=samples)
        .map(|index| {
            let t = range.0 + (range.1 - range.0) * index as f64 / samples as f64;
            curve.evaluate(t)
        })
        .collect();
    let min = points.iter().fold(
        Point3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
        |acc, p| Point3::new(acc.x.min(p.x), acc.y.min(p.y), acc.z.min(p.z)),
    );
    let max = points.iter().fold(
        Point3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
        |acc, p| Point3::new(acc.x.max(p.x), acc.y.max(p.y), acc.z.max(p.z)),
    );
    let scale = (max - min).magnitude().max(1.0e-9);
    let p_tol = scale * 1.0e-9;
    let d_tol = scale * 1.0e-7;
    // `cubic_approximation` may optimize knots within tolerance and drift the
    // end control points; restore the exact endpoints so STEP vertices match.
    if let Some(mut bspline) = BsplineCurve::cubic_approximation(curve, range, p_tol, d_tol, 18)
        && bspline.is_clamped()
        && !bspline.control_points().is_empty()
    {
        let last = bspline.control_points().len() - 1;
        *bspline.control_point_mut(0) = start;
        *bspline.control_point_mut(last) = end;
        return bspline;
    }
    let denom = samples as f64;
    let knot_vec = KnotVector::from(
        std::iter::once(0.0)
            .chain((0..=samples).map(|index| index as f64 / denom))
            .chain(std::iter::once(1.0))
            .collect::<Vec<_>>(),
    );
    let mut points = points;
    if let Some(first) = points.first_mut() {
        *first = start;
    }
    if let Some(last) = points.last_mut() {
        *last = end;
    }
    BsplineCurve::new(knot_vec, points)
}

/// Exact STEP `CIRCLE` geometry recovered from a circular modeling curve.
struct CircleData {
    center: Point3,
    axis: Vector3,
    ref_direction: Vector3,
    radius: f64,
}

impl StepFormat for CircleData {
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        let position_idx = idx + 1;
        let location_idx = idx + 2;
        let axis_idx = idx + 3;
        let ref_direction_idx = idx + 4;
        let radius = FloatDisplay(self.radius);
        f.write_fmt(format_args!(
            "#{idx} = CIRCLE('', #{position_idx}, {radius});
#{position_idx} = AXIS2_PLACEMENT_3D('', #{location_idx}, #{axis_idx}, #{ref_direction_idx});\n"
        ))?;
        StepFormat::fmt(&self.center, location_idx, f)?;
        StepFormat::fmt(&VectorAsDirection(self.axis), axis_idx, f)?;
        StepFormat::fmt(&VectorAsDirection(self.ref_direction), ref_direction_idx, f)
    }
}
impl_const_step_length!(CircleData, 5);

fn solve_3x3(mut matrix: [[f64; 3]; 3], mut rhs: [f64; 3]) -> Option<[f64; 3]> {
    for column in 0..3 {
        let mut pivot = column;
        for row in column + 1..3 {
            if matrix[row][column].abs() > matrix[pivot][column].abs() {
                pivot = row;
            }
        }
        if matrix[pivot][column].abs() <= 1.0e-18 {
            return None;
        }
        if pivot != column {
            matrix.swap(pivot, column);
            rhs.swap(pivot, column);
        }
        let diagonal = matrix[column][column];
        for row in column + 1..3 {
            let factor = matrix[row][column] / diagonal;
            for entry in column..3 {
                matrix[row][entry] -= factor * matrix[column][entry];
            }
            rhs[row] -= factor * rhs[column];
        }
    }
    let mut solution = [0.0; 3];
    for row in (0..3).rev() {
        let mut sum = rhs[row];
        for column in row + 1..3 {
            sum -= matrix[row][column] * solution[column];
        }
        solution[row] = sum / matrix[row][row];
    }
    Some(solution)
}

fn sample_curve_parameters(curve: &ModelingCurve) -> Option<Vec<f64>> {
    let knots = match curve {
        ModelingCurve::BsplineCurve(curve) => {
            let degree = curve.degree();
            let (knots, _) = curve.knot_vector().to_single_multi();
            if degree == 1 {
                return Some(knots);
            }
            Some(knots)
        }
        ModelingCurve::NurbsCurve(curve) => {
            let degree = curve.degree();
            let (knots, _) = curve.knot_vector().to_single_multi();
            if degree == 1 {
                return Some(knots);
            }
            Some(knots)
        }
        ModelingCurve::ParameterCurve(curve) => match curve.curve() {
            ModelingCurve2D::BsplineCurve(curve) => {
                let (knots, _) = curve.knot_vector().to_single_multi();
                Some(knots)
            }
            ModelingCurve2D::NurbsCurve(curve) => {
                let (knots, _) = curve.knot_vector().to_single_multi();
                Some(knots)
            }
            _ => None,
        },
        _ => None,
    };
    let (t0, t1) = curve.range_tuple();
    if !t0.is_finite() || !t1.is_finite() || t0 == t1 {
        return None;
    }
    let Some(knots) = knots else {
        return Some(
            (0..=16)
                .map(|index| t0 + (t1 - t0) * index as f64 / 16.0)
                .collect(),
        );
    };
    let mut parameters: Vec<f64> = knots
        .iter()
        .copied()
        .filter(|t| *t >= t0 && *t <= t1)
        .collect();
    if parameters.is_empty() {
        parameters = vec![t0, t1];
    }
    if parameters.len() < 5 {
        parameters = (0..=8)
            .map(|index| t0 + (t1 - t0) * index as f64 / 8.0)
            .collect();
    } else {
        let mut with_midpoints = Vec::with_capacity(parameters.len() * 2);
        for window in parameters.windows(2) {
            with_midpoints.push(window[0]);
            with_midpoints.push(0.5 * (window[0] + window[1]));
        }
        if let Some(&last) = parameters.last() {
            with_midpoints.push(last);
        }
        parameters = with_midpoints;
    }
    Some(parameters)
}

fn circle_data_for_modeling_curve(curve: &ModelingCurve) -> Option<CircleData> {
    let parameters = sample_curve_parameters(curve)?;
    if parameters.len() < 3 {
        return None;
    }
    let mut points: Vec<Point3> = parameters.into_iter().map(|t| curve.evaluate(t)).collect();
    if points
        .iter()
        .any(|p| !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite())
    {
        return None;
    }
    let bounds = BoundingBox::from_iter(points.iter().copied());
    let scale = bounds.diameter();
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    points.dedup_by(|lhs, rhs| lhs.distance2(*rhs) <= (scale * 1.0e-12).powi(2));
    if points.len() >= 2
        && points
            .last()
            .is_some_and(|last| points[0].distance2(*last) <= (scale * 1.0e-12).powi(2))
    {
        points.pop();
    }
    if points.len() < 3 {
        return None;
    }
    let mut newell = Vector3::zero();
    for (index, &a) in points.iter().enumerate() {
        let b = points[(index + 1) % points.len()];
        newell += (a - Point3::origin()).cross(b - Point3::origin());
    }
    if newell.magnitude() <= scale * scale * 1.0e-12 {
        return None;
    }
    let mut axis = newell.normalize();
    let origin = points
        .iter()
        .fold(Vector3::zero(), |sum, p| sum + (p - Point3::origin()))
        / points.len() as f64;
    let mut e1 = points[0] - Point3::from_vec(origin);
    e1 -= axis * e1.dot(axis);
    if e1.magnitude2() <= scale * scale * 1.0e-24 {
        return None;
    }
    let e1 = e1.normalize();
    let e2 = axis.cross(e1).normalize();
    let mut matrix = [[0.0; 3]; 3];
    let mut rhs = [0.0; 3];
    for &point in &points {
        let relative = point - Point3::origin() - origin;
        let x = relative.dot(e1);
        let y = relative.dot(e2);
        let row = [2.0 * x, 2.0 * y, 1.0];
        let value = x * x + y * y;
        for i in 0..3 {
            rhs[i] += row[i] * value;
            for j in 0..3 {
                matrix[i][j] += row[i] * row[j];
            }
        }
    }
    let solution = solve_3x3(matrix, rhs)?;
    let radius_squared = solution[2] + solution[0] * solution[0] + solution[1] * solution[1];
    if !radius_squared.is_finite() || radius_squared <= 0.0 {
        return None;
    }
    let radius = radius_squared.sqrt();
    let center = Point3::from_vec(origin + e1 * solution[0] + e2 * solution[1]);
    // Do not promote a nearly straight arc of huge radius to a STEP `CIRCLE`;
    // keep the circle fit only when its radius is commensurate with the curve.
    if radius > scale * 1.0e2 {
        return None;
    }
    // INVARIANT (WHY): Never promote a B-spline to a STEP `CIRCLE` whose fit
    // residual exceeds `TOLERANCE * 0.25` in world space; at `100x` scale an
    // un-capped relative tolerance (`1e-7 * scale ~ 1e-4`) promotes drifted
    // circles that fail `Edge::is_geometric_consistent` and
    // `Sphere::search_parameter` upon STEP reload. Guarded by
    // `sphere_chain_halfcut_generalized_3axis`.
    let tolerance = (1.0e-7 * radius.max(scale).max(1.0)).min(TOLERANCE * 0.25);
    let planar_and_round = points.iter().all(|&point| {
        let offset = point - center;
        ((offset.magnitude() - radius).abs() <= tolerance) && (offset.dot(axis).abs() <= tolerance)
    });
    if !planar_and_round {
        return None;
    }
    let ref_direction = (points[0] - center).normalize();
    let mut y = axis.cross(ref_direction).normalize();
    let mut total_angle = 0.0;
    let mut previous_angle = 0.0;
    for &point in points.iter().skip(1) {
        let offset = point - center;
        let angle = offset.dot(y).atan2(offset.dot(ref_direction));
        let mut delta = angle - previous_angle;
        while delta <= -std::f64::consts::PI {
            delta += 2.0 * std::f64::consts::PI;
        }
        while delta > std::f64::consts::PI {
            delta -= 2.0 * std::f64::consts::PI;
        }
        if delta < -1.0e-3 {
            total_angle = -1.0;
            break;
        }
        total_angle += delta;
        previous_angle = angle;
    }
    if total_angle < 0.0 {
        axis = -axis;
        y = -y;
        total_angle = 0.0;
        previous_angle = 0.0;
        for &point in points.iter().skip(1) {
            let offset = point - center;
            let angle = offset.dot(y).atan2(offset.dot(ref_direction));
            let mut delta = angle - previous_angle;
            while delta <= -std::f64::consts::PI {
                delta += 2.0 * std::f64::consts::PI;
            }
            while delta > std::f64::consts::PI {
                delta -= 2.0 * std::f64::consts::PI;
            }
            if delta < -1.0e-3 {
                return None;
            }
            total_angle += delta;
            previous_angle = angle;
        }
    }
    if total_angle <= 1.0e-9 || total_angle > 2.0 * std::f64::consts::PI + 1.0e-4 {
        return None;
    }
    Some(CircleData {
        center,
        axis,
        ref_direction,
        radius,
    })
}

impl StepFormat for ModelingCurve {
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        match self {
            ModelingCurve::Line(x) => StepFormat::fmt(x, idx, f),
            ModelingCurve::BsplineCurve(x) => {
                if let Some(circle) = circle_data_for_modeling_curve(self) {
                    StepFormat::fmt(&circle, idx, f)
                } else {
                    StepFormat::fmt(x, idx, f)
                }
            }
            ModelingCurve::NurbsCurve(x) => {
                if let Some(circle) = circle_data_for_modeling_curve(self) {
                    StepFormat::fmt(&circle, idx, f)
                } else {
                    StepFormat::fmt(x, idx, f)
                }
            }
            ModelingCurve::ParameterCurve(x) => {
                if let Some(circle) = circle_data_for_modeling_curve(self) {
                    StepFormat::fmt(&circle, idx, f)
                } else {
                    let bspline = parameter_curve_as_step_bspline(x);
                    StepFormat::fmt(&bspline, idx, f)
                }
            }
            ModelingCurve::IntersectionCurve(x) => StepFormat::fmt(x, idx, f),
        }
    }
}

impl StepLength for ModelingCurve {
    fn step_length(&self) -> usize {
        match self {
            ModelingCurve::Line(_) => Line::<Point3>::LENGTH,
            ModelingCurve::BsplineCurve(x) => {
                if circle_data_for_modeling_curve(self).is_some() {
                    CircleData::LENGTH
                } else {
                    x.step_length()
                }
            }
            ModelingCurve::NurbsCurve(x) => {
                if circle_data_for_modeling_curve(self).is_some() {
                    CircleData::LENGTH
                } else {
                    x.step_length()
                }
            }
            ModelingCurve::ParameterCurve(x) => {
                if circle_data_for_modeling_curve(self).is_some() {
                    CircleData::LENGTH
                } else {
                    parameter_curve_as_step_bspline(x).step_length()
                }
            }
            ModelingCurve::IntersectionCurve(x) => x.step_length(),
        }
    }
}

impl StepCurve for ModelingCurve {
    fn step_points(&self) -> Option<Vec<Point3>> {
        let (t0, t1) = self.range_tuple();
        if !t0.is_finite() || !t1.is_finite() || t0 == t1 {
            return None;
        }
        let p0 = self.evaluate(t0);
        let p1 = self.evaluate(t1);
        let pm = self.evaluate((t0 + t1) * 0.5);
        let scale = p0.distance(p1).max(p0.distance(pm)).max(TOLERANCE);
        let (_, points) = self.parameter_division((t0, t1), (scale * 1.0e-2).max(TOLERANCE));
        Some(if points.len() >= 2 {
            points
        } else {
            vec![p0, p1]
        })
    }
}

impl StepFormat for Plane {
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        let axis2_placement_idx = idx + 1;
        let location_idx = idx + 2;
        let z_axis_idx = idx + 3;
        let x_axis_idx = idx + 4;
        f.write_fmt(format_args!(
            "#{idx} = PLANE('', #{axis2_placement_idx});
#{axis2_placement_idx} = AXIS2_PLACEMENT_3D('', #{location_idx}, #{z_axis_idx}, #{x_axis_idx});
{location}{z_axis}{x_axis}",
            location = StepDisplay::new(self.origin(), location_idx),
            z_axis = StepDisplay::new(VectorAsDirection(self.normal()), z_axis_idx),
            x_axis = StepDisplay::new(VectorAsDirection(self.axis_u().normalize()), x_axis_idx)
        ))
    }
}
impl_const_step_length!(Plane, 5);

impl StepSurface for Plane {
    #[inline(always)]
    fn is_planar(&self) -> bool {
        true
    }
}

impl StepFormat for Processor<Sphere, Matrix4> {
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        let sphere = *self.entity();
        let transform = self.transform();
        let position_idx = idx + 1;
        let location_idx = idx + 2;
        let axis_idx = idx + 3;
        let ref_direction_idx = idx + 4;
        // INVARIANT (WHY): Applying `transform` to `sphere.center()` places
        // off-origin rotated/scaled spheres at their true world center rather
        // than adding the unrotated local center to the translation column.
        // Guarded by `sphere_chain_halfcut_generalized_3axis`.
        let location = transform.transform_point(sphere.center());
        let axis = VectorAsDirection(transform[2].truncate().normalize());
        let r0 = transform[0].magnitude();
        let r1 = transform[1].magnitude();
        if !r0.near(&r1) {
            f.write_str("The transform of sphere includes non-uniform scale.")?;
            return ERR;
        }
        let ref_direction = VectorAsDirection(transform[0].truncate() / r0);
        let r = FloatDisplay(r0 * sphere.radius());
        f.write_fmt(format_args!(
            "#{idx} = SPHERICAL_SURFACE('', #{position_idx}, {r});
#{position_idx} = AXIS2_PLACEMENT_3D('', #{location_idx}, #{axis_idx}, #{ref_direction_idx});\n"
        ))?;
        StepFormat::fmt(&location, location_idx, f)?;
        StepFormat::fmt(&axis, axis_idx, f)?;
        StepFormat::fmt(&ref_direction, ref_direction_idx, f)
    }
}
impl_const_step_length!(Processor<Sphere, Matrix4>, 5);

impl StepSurface for Processor<Sphere, Matrix4> {
    #[inline(always)]
    fn same_sense(&self) -> bool {
        self.orientation()
    }

    #[inline(always)]
    fn is_closed_periodic(&self) -> bool {
        true
    }

    fn periodic_surface(&self) -> Option<StepPeriodicSurface> {
        let sphere = *self.entity();
        let transform = self.transform();
        let r0 = transform[0].truncate().magnitude();
        let r1 = transform[1].truncate().magnitude();
        let r2 = transform[2].truncate().magnitude();
        if !r0.is_finite() || r0 <= 0.0 || !r0.near(&r1) || !r0.near(&r2) {
            return None;
        }
        let axis = transform[2].truncate().normalize();
        let ref_direction = transform[0].truncate() / r0;
        // INVARIANT (WHY): Match `StepFormat` by transforming the sphere's
        // local center through the full matrix so SE(3) periodic seams sit on
        // the transformed sphere. Guarded by
        // `sphere_chain_halfcut_generalized_3axis`.
        let center = transform.transform_point(sphere.center());
        let radius = r0 * sphere.radius();
        if !(radius.is_finite() && radius > 0.0)
            || !(axis.x.is_finite() && axis.y.is_finite() && axis.z.is_finite())
            || !(ref_direction.x.is_finite()
                && ref_direction.y.is_finite()
                && ref_direction.z.is_finite())
        {
            return None;
        }
        Some(StepPeriodicSurface::Sphere {
            center,
            axis,
            ref_direction,
            radius,
        })
    }
}

impl StepFormat for Sphere {
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        StepFormat::fmt(&Processor::new(*self), idx, f)
    }
}
impl_const_step_length!(Sphere, 5);
impl StepSurface for Sphere {
    #[inline(always)]
    fn is_closed_periodic(&self) -> bool {
        true
    }

    fn periodic_surface(&self) -> Option<StepPeriodicSurface> {
        Processor::new(*self).periodic_surface()
    }
}

impl StepFormat for Processor<Torus, Matrix4> {
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        let torus = *self.entity();
        let transform = self.transform();
        let position_idx = idx + 1;
        let location_idx = idx + 2;
        let axis_idx = idx + 3;
        let ref_direction_idx = idx + 4;
        // INVARIANT (WHY): Transform `torus.center()` through the full matrix
        // so rotated/scaled off-origin tori keep their exact world center in
        // STEP export. Guarded by `sphere_chain_halfcut_generalized_3axis`.
        let location = transform.transform_point(torus.center());
        let axis = VectorAsDirection(transform[2].truncate().normalize());
        let r0 = transform[0].magnitude();
        let r1 = transform[1].magnitude();
        if !r0.near(&r1) {
            f.write_str("The transform of sphere includes non-uniform scale.")?;
            return ERR;
        }
        let ref_direction = VectorAsDirection(transform[0].truncate() / r0);
        let greater = FloatDisplay(r0 * torus.large_radius());
        let lesser = FloatDisplay(r0 * torus.small_radius());
        f.write_fmt(format_args!(
            "#{idx} = TOROIDAL_SURFACE('', #{position_idx}, {greater}, {lesser});
#{position_idx} = AXIS2_PLACEMENT_3D('', #{location_idx}, #{axis_idx}, #{ref_direction_idx});\n",
        ))?;
        StepFormat::fmt(&location, location_idx, f)?;
        StepFormat::fmt(&axis, axis_idx, f)?;
        StepFormat::fmt(&ref_direction, ref_direction_idx, f)
    }
}
impl_const_step_length!(Processor<Torus, Matrix4>, 5);

impl StepSurface for Processor<Torus, Matrix4> {
    #[inline(always)]
    fn same_sense(&self) -> bool {
        self.orientation()
    }

    #[inline(always)]
    fn is_closed_periodic(&self) -> bool {
        true
    }

    fn periodic_surface(&self) -> Option<StepPeriodicSurface> {
        let torus = *self.entity();
        let transform = self.transform();
        let r0 = transform[0].truncate().magnitude();
        let r1 = transform[1].truncate().magnitude();
        let r2 = transform[2].truncate().magnitude();
        if !r0.is_finite() || r0 <= 0.0 || !r0.near(&r1) || !r0.near(&r2) {
            return None;
        }
        let axis = transform[2].truncate().normalize();
        let ref_direction = transform[0].truncate() / r0;
        let center = transform.transform_point(torus.center());
        let major_radius = r0 * torus.large_radius();
        let minor_radius = r0 * torus.small_radius();
        if !(major_radius.is_finite() && major_radius > 0.0)
            || !(minor_radius.is_finite() && minor_radius > 0.0)
            || !(axis.x.is_finite() && axis.y.is_finite() && axis.z.is_finite())
            || !(ref_direction.x.is_finite()
                && ref_direction.y.is_finite()
                && ref_direction.z.is_finite())
        {
            return None;
        }
        Some(StepPeriodicSurface::Torus {
            center,
            axis,
            ref_direction,
            major_radius,
            minor_radius,
        })
    }
}

impl StepFormat for Torus {
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        StepFormat::fmt(&Processor::new(*self), idx, f)
    }
}
impl_const_step_length!(Torus, 5);
impl StepSurface for Torus {
    #[inline(always)]
    fn is_closed_periodic(&self) -> bool {
        true
    }

    fn periodic_surface(&self) -> Option<StepPeriodicSurface> {
        Processor::new(*self).periodic_surface()
    }
}

impl<P> StepFormat for BsplineSurface<P>
where
    P: Copy + StepFormat,
{
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        let control_points = self.control_points();
        let control_points_instances = self
            .control_points()
            .iter()
            .flatten()
            .enumerate()
            .map(|(i, p)| StepDisplay::new(*p, idx + i + 1))
            .collect::<Vec<_>>();
        let mut counter = 0;
        let control_points_list = control_points
            .iter()
            .map(|slice| {
                counter += slice.len();
                IndexSliceDisplay(idx + counter - slice.len() + 1..=idx + counter)
            })
            .collect::<Vec<_>>();
        let (uknots, umulti) = self.knot_vector_u().to_single_multi();
        let (vknots, vmulti) = self.knot_vector_v().to_single_multi();
        f.write_fmt(format_args!(
            "#{idx} = B_SPLINE_SURFACE_WITH_KNOTS('', {u_degree}, {v_degree}, {control_points_list}, .UNSPECIFIED., .U., .U., .U., \
{u_multiplicities}, {v_multiplicities}, {u_knots}, {v_knots}, .UNSPECIFIED.);\n{control_points_instances}",
            u_degree = self.udegree(),
            v_degree = self.vdegree(),
            control_points_list = SliceDisplay(&control_points_list),
            u_multiplicities = SliceDisplay(&umulti),
            v_multiplicities = SliceDisplay(&vmulti),
            u_knots = SliceDisplay(&uknots),
            v_knots = SliceDisplay(&vknots),
            control_points_instances = SliceDisplay(&control_points_instances),
        ))
    }
}

impl<P> StepLength for BsplineSurface<P> {
    #[inline(always)]
    fn step_length(&self) -> usize {
        1 + self.control_points().iter().map(Vec::len).sum::<usize>()
    }
}
impl<P> StepSurface for BsplineSurface<P> {
    #[inline(always)]
    fn is_freeform(&self) -> bool {
        true
    }
}

impl<V> StepFormat for NurbsSurface<V>
where
    V: Homogeneous<Scalar = f64>,
    V::Point: Copy + StepFormat,
{
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        let control_points_instances = self
            .control_points()
            .iter()
            .flatten()
            .enumerate()
            .map(|(i, v)| StepDisplay::new(v.to_point(), idx + i + 1))
            .collect::<Vec<_>>();
        let mut counter = 0;
        let control_points_list = self
            .control_points()
            .iter()
            .map(|slice| {
                counter += slice.len();
                IndexSliceDisplay(idx + counter - slice.len() + 1..=idx + counter)
            })
            .collect::<Vec<_>>();
        let weights = self
            .control_points()
            .iter()
            .map(|slice| slice.iter().map(|v| v.weight()).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let weights = weights
            .iter()
            .map(|slice| SliceDisplay(slice))
            .collect::<Vec<_>>();
        let (uknots, umulti) = self.knot_vector_u().to_single_multi();
        let (vknots, vmulti) = self.knot_vector_v().to_single_multi();
        f.write_fmt(format_args!(
            "#{idx} = (
    BOUNDED_SURFACE()
    B_SPLINE_SURFACE({u_degree}, {v_degree}, {control_points_list}, .UNSPECIFIED., .U., .U., .U.)
    B_SPLINE_SURFACE_WITH_KNOTS({u_multiplicities}, {v_multiplicities}, {u_knots}, {v_knots}, .UNSPECIFIED.)
    GEOMETRIC_REPRESENTATION_ITEM()
    RATIONAL_B_SPLINE_SURFACE({weights})
    REPRESENTATION_ITEM('')
    SURFACE()
);\n{control_points_instances}",
            u_degree = self.udegree(),
            v_degree = self.vdegree(),
            control_points_list = SliceDisplay(&control_points_list),
            u_multiplicities = SliceDisplay(&umulti),
            v_multiplicities = SliceDisplay(&vmulti),
            u_knots = SliceDisplay(&uknots),
            v_knots = SliceDisplay(&vknots),
            control_points_instances = SliceDisplay(&control_points_instances),
            weights = SliceDisplay(&weights),
        ))
    }
}

impl<V> StepLength for NurbsSurface<V> {
    #[inline(always)]
    fn step_length(&self) -> usize {
        1 + self.control_points().iter().map(Vec::len).sum::<usize>()
    }
}
impl<V> StepSurface for NurbsSurface<V> {
    #[inline(always)]
    fn is_freeform(&self) -> bool {
        true
    }
}

impl<C> StepFormat for ExtrusionSurface<C, Vector3>
where
    C: StepLength + StepFormat,
{
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        let curve = self.entity_curve();
        let curve_idx = idx + 1;
        let vector_idx = idx + 1 + curve.step_length();
        let vector = self.extruding_vector();
        f.write_fmt(format_args!(
            "#{idx} = SURFACE_OF_LINEAR_EXTRUSION('', #{curve_idx}, #{vector_idx});\n{}{}",
            StepDisplay::new(curve, curve_idx),
            StepDisplay::new(vector, vector_idx),
        ))
    }
}
impl<C: StepLength> StepLength for ExtrusionSurface<C, Vector3> {
    fn step_length(&self) -> usize {
        1 + self.entity_curve().step_length() + Vector3::LENGTH
    }
}
impl<C: ConstStepLength> ConstStepLength for ExtrusionSurface<C, Vector3> {
    const LENGTH: usize = 1 + C::LENGTH + Vector3::LENGTH;
}
impl<C> StepSurface for ExtrusionSurface<C, Vector3> {}

impl<C, T: One> StepSurface for Processor<ExtrusionSurface<C, Vector3>, T> {
    #[inline(always)]
    fn same_sense(&self) -> bool {
        self.orientation()
    }
}

impl<C> StepFormat for RevolutionSurface<C>
where
    C: StepLength + StepFormat,
{
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        let curve = self.entity_curve();
        let curve_idx = idx + 1;
        let axis_idx = curve_idx + curve.step_length();
        let location_idx = axis_idx + 1;
        let dir_idx = location_idx + 1;
        f.write_fmt(format_args!(
            "#{idx} = SURFACE_OF_REVOLUTION('', #{curve_idx}, #{axis_idx});
{curve}#{axis_idx} = AXIS1_PLACEMENT('', #{location_idx}, #{dir_idx});\n{location}{dir}",
            curve = StepDisplay::new(curve, curve_idx),
            location = StepDisplay::new(self.origin(), location_idx),
            dir = StepDisplay::new(VectorAsDirection(self.axis()), dir_idx),
        ))
    }
}

impl<C: StepLength> StepLength for RevolutionSurface<C> {
    #[inline(always)]
    fn step_length(&self) -> usize {
        4 + self.entity_curve().step_length()
    }
}

impl<C: ConstStepLength> ConstStepLength for RevolutionSurface<C> {
    const LENGTH: usize = 4 + C::LENGTH;
}

impl<C> StepSurface for RevolutionSurface<C> {
    #[inline(always)]
    fn same_sense(&self) -> bool {
        false
    }
}

impl<C> StepFormat for Processor<RevolutionSurface<C>, Matrix4>
where
    C: StepLength + Transformed<Matrix4> + StepFormat,
{
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        let surface = self.entity();
        let transform = self.transform();
        let (k, a, _) = match transform.iwasawa_decomposition() {
            Some(x) => x,
            None => {
                f.write_str("Transform is not regular")?;
                return ERR;
            }
        };
        if !a[0][0].near(&a[1][1]) || !a[1][1].near(&a[2][2]) {
            f.write_str("Transform contains non-uniform scale.")?;
            return ERR;
        }
        let curve = surface.entity_curve().transformed(*transform);
        let axis = k.transform_vector(surface.axis());
        let origin = transform.transform_point(surface.origin());
        let surface = RevolutionSurface::by_revolution(curve, origin, axis);
        StepFormat::fmt(&surface, idx, f)
    }
}
impl<C: StepLength> StepLength for Processor<RevolutionSurface<C>, Matrix4> {
    fn step_length(&self) -> usize {
        self.entity().step_length()
    }
}

impl<C, T: One> StepSurface for Processor<RevolutionSurface<C>, T> {
    #[inline(always)]
    fn same_sense(&self) -> bool {
        !self.orientation()
    }
}

/// Length of a revolution generating curve written without promoting partial
/// arcs to full STEP `CIRCLE` entities.
fn revolution_curve_step_length(curve: &ModelingCurve) -> usize {
    match curve {
        ModelingCurve::Line(curve) => curve.step_length(),
        ModelingCurve::BsplineCurve(curve) => curve.step_length(),
        ModelingCurve::NurbsCurve(curve) => curve.step_length(),
        ModelingCurve::ParameterCurve(curve) => {
            parameter_curve_as_step_bspline(curve).step_length()
        }
        ModelingCurve::IntersectionCurve(curve) => curve.step_length(),
    }
}

/// Writes a revolution generating curve with its exact parameter range.
///
/// A STEP `CIRCLE` denotes the complete periodic circle. Promoting a partial
/// circular arc to a `CIRCLE` would silently extend the generating curve to a
/// full turn, so a surface of revolution built from it would sweep a different
/// (often complementary) sheet on reload. Only a genuinely closed circular
/// generating curve may be promoted; every partial arc stays in exact
/// rational B-spline form.
fn fmt_revolution_curve(curve: &ModelingCurve, idx: usize, f: &mut Formatter<'_>) -> Result {
    match curve {
        ModelingCurve::Line(curve) => StepFormat::fmt(curve, idx, f),
        ModelingCurve::BsplineCurve(curve) => StepFormat::fmt(curve, idx, f),
        ModelingCurve::NurbsCurve(curve) => StepFormat::fmt(curve, idx, f),
        ModelingCurve::ParameterCurve(curve) => {
            let bspline = parameter_curve_as_step_bspline(curve);
            StepFormat::fmt(&bspline, idx, f)
        }
        ModelingCurve::IntersectionCurve(curve) => StepFormat::fmt(curve, idx, f),
    }
}

fn modeling_revolution_surface_fmt(
    surface: &Processor<RevolutionSurface<ModelingCurve>, Matrix4>,
    idx: usize,
    f: &mut Formatter<'_>,
) -> Result {
    let transform = surface.transform();
    let (k, a, _) = match transform.iwasawa_decomposition() {
        Some(x) => x,
        None => {
            f.write_str("Transform is not regular")?;
            return ERR;
        }
    };
    if !a[0][0].near(&a[1][1]) || !a[1][1].near(&a[2][2]) {
        f.write_str("Transform contains non-uniform scale.")?;
        return ERR;
    }
    let entity = surface.entity();
    let curve = entity.entity_curve().transformed(*transform);
    let axis = k.transform_vector(entity.axis());
    let origin = transform.transform_point(entity.origin());
    let curve_idx = idx + 1;
    let axis_idx = curve_idx + revolution_curve_step_length(&curve);
    let location_idx = axis_idx + 1;
    let direction_idx = location_idx + 1;
    f.write_fmt(format_args!(
        "#{idx} = SURFACE_OF_REVOLUTION('', #{curve_idx}, #{axis_idx});\n"
    ))?;
    fmt_revolution_curve(&curve, curve_idx, f)?;
    f.write_fmt(format_args!(
        "#{axis_idx} = AXIS1_PLACEMENT('', #{location_idx}, #{direction_idx});\n"
    ))?;
    StepFormat::fmt(&origin, location_idx, f)?;
    StepFormat::fmt(&VectorAsDirection(axis), direction_idx, f)
}

fn modeling_revolution_surface_step_length(
    surface: &Processor<RevolutionSurface<ModelingCurve>, Matrix4>,
) -> usize {
    let curve = surface
        .entity()
        .entity_curve()
        .transformed(*surface.transform());
    4 + revolution_curve_step_length(&curve)
}

/// Placement of a STEP `CYLINDRICAL_SURFACE`, expressed in world coordinates.
struct CylindricalSurfaceData {
    location: Point3,
    axis: Vector3,
    ref_direction: Vector3,
    radius: f64,
    same_sense: bool,
}

impl StepFormat for CylindricalSurfaceData {
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        let position_idx = idx + 1;
        let location_idx = idx + 2;
        let axis_idx = idx + 3;
        let ref_direction_idx = idx + 4;
        let radius = FloatDisplay(self.radius);
        f.write_fmt(format_args!(
            "#{idx} = CYLINDRICAL_SURFACE('', #{position_idx}, {radius});
#{position_idx} = AXIS2_PLACEMENT_3D('', #{location_idx}, #{axis_idx}, #{ref_direction_idx});\n"
        ))?;
        StepFormat::fmt(&self.location, location_idx, f)?;
        StepFormat::fmt(&VectorAsDirection(self.axis), axis_idx, f)?;
        StepFormat::fmt(&VectorAsDirection(self.ref_direction), ref_direction_idx, f)
    }
}
impl_const_step_length!(CylindricalSurfaceData, 5);

/// Placement of a STEP `CONICAL_SURFACE`, expressed in world coordinates.
struct ConicalSurfaceData {
    location: Point3,
    axis: Vector3,
    ref_direction: Vector3,
    radius: f64,
    semi_angle: f64,
    same_sense: bool,
}

impl StepFormat for ConicalSurfaceData {
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        let position_idx = idx + 1;
        let location_idx = idx + 2;
        let axis_idx = idx + 3;
        let ref_direction_idx = idx + 4;
        let radius = FloatDisplay(self.radius);
        let semi_angle = FloatDisplay(self.semi_angle);
        f.write_fmt(format_args!(
            "#{idx} = CONICAL_SURFACE('', #{position_idx}, {radius}, {semi_angle});
#{position_idx} = AXIS2_PLACEMENT_3D('', #{location_idx}, #{axis_idx}, #{ref_direction_idx});\n"
        ))?;
        StepFormat::fmt(&self.location, location_idx, f)?;
        StepFormat::fmt(&VectorAsDirection(self.axis), axis_idx, f)?;
        StepFormat::fmt(&VectorAsDirection(self.ref_direction), ref_direction_idx, f)
    }
}
impl_const_step_length!(ConicalSurfaceData, 5);

/// Recognizes a right circular cone expressed as a surface of revolution of a
/// straight profile line oblique to the revolution axis, returning its STEP
/// `CONICAL_SURFACE` placement in world coordinates. A profile parallel to the
/// axis is a cylinder and is handled by the cylinder detector; a profile
/// perpendicular to the axis is a planar disk. Returns `None` for anything else.
fn conical_surface_from_revolution(
    surface: &Processor<RevolutionSurface<ModelingCurve>, Matrix4>,
) -> Option<ConicalSurfaceData> {
    let ModelingCurve::Line(profile) = surface.entity().entity_curve() else {
        return None;
    };
    let transform = surface.transform();
    let (_, scale, _) = transform.iwasawa_decomposition()?;
    let scale0 = scale[0][0];
    if scale0 <= 0.0 || !scale0.near(&scale[1][1]) || !scale0.near(&scale[2][2]) {
        return None;
    }
    let revolution = surface.entity();
    let axis = transform.transform_vector(revolution.axis()).normalize();
    let origin = transform.transform_point(revolution.origin());
    let raw_p0 = transform.transform_point(profile.0);
    let raw_p1 = transform.transform_point(profile.1);
    let raw_direction = raw_p1 - raw_p0;
    if raw_direction.so_small() {
        return None;
    }
    let p0_axial = (raw_p0 - origin).dot(axis);
    let p1_axial = (raw_p1 - origin).dot(axis);
    let (low, high, low_axial, high_axial) = if p0_axial <= p1_axial {
        (raw_p0, raw_p1, p0_axial, p1_axial)
    } else {
        (raw_p1, raw_p0, p1_axial, p0_axial)
    };
    let axial_step = high_axial - low_axial;
    if !(axial_step.is_finite() && axial_step > 0.0) {
        return None;
    }
    let low_foot = origin + axis * low_axial;
    let high_foot = origin + axis * high_axial;
    let low_radial = low - low_foot;
    let high_radial = high - high_foot;
    let low_radius = low_radial.magnitude();
    let high_radius = high_radial.magnitude();
    if !(low_radius.is_finite() && high_radius.is_finite()) {
        return None;
    }
    // The reference endpoint may be the apex on the revolution axis; use the
    // other endpoint (the one with the larger radial distance) to define the
    // cone radius, so a profile line that reaches the axis never falls back to
    // a raw `SURFACE_OF_REVOLUTION` with an unwrapped loop seam.
    let (foot, radius, ref_direction, radial_step) = if low_radius >= high_radius {
        if low_radius.so_small() {
            return None;
        }
        let ref_direction = low_radial / low_radius;
        let other_signed = high_radial.dot(ref_direction);
        (
            low_foot,
            low_radius,
            ref_direction,
            other_signed - low_radius,
        )
    } else {
        if high_radius.so_small() {
            return None;
        }
        let ref_direction = high_radial / high_radius;
        let other_signed = low_radial.dot(ref_direction);
        (
            high_foot,
            high_radius,
            ref_direction,
            high_radius - other_signed,
        )
    };
    if radial_step.abs() <= axial_step * 1.0e-12 {
        return None;
    }
    let semi_angle = f64::atan2(radial_step, axial_step);
    if !semi_angle.is_finite()
        || !(-std::f64::consts::FRAC_PI_2..std::f64::consts::FRAC_PI_2).contains(&semi_angle)
    {
        return None;
    }
    let det_sign = if transform.determinant() < 0.0 {
        -1.0
    } else {
        1.0
    };
    let direction_sign = if raw_direction.dot(axis) < 0.0 {
        -1.0
    } else {
        1.0
    };
    let base_same_sense = det_sign * direction_sign < 0.0;
    Some(ConicalSurfaceData {
        location: foot,
        axis,
        ref_direction,
        radius,
        semi_angle,
        same_sense: base_same_sense == surface.orientation(),
    })
}

/// Recognizes a right circular cylinder expressed as a surface of revolution of
/// a straight profile line parallel to the revolution axis, returning its STEP
/// `CYLINDRICAL_SURFACE` placement in world coordinates. Returns `None` for any
/// other revolution (cones, spheres, general profiles) or a transform that does
/// not preserve the circular cross-section.
fn cylindrical_surface_from_revolution(
    surface: &Processor<RevolutionSurface<ModelingCurve>, Matrix4>,
) -> Option<CylindricalSurfaceData> {
    let ModelingCurve::Line(profile) = surface.entity().entity_curve() else {
        return None;
    };
    let transform = surface.transform();
    // A cylinder stays a cylinder only under a similarity (uniform scale).
    let (_, scale, _) = transform.iwasawa_decomposition()?;
    if !scale[0][0].near(&scale[1][1]) || !scale[1][1].near(&scale[2][2]) {
        return None;
    }
    let revolution = surface.entity();
    let axis = revolution.axis().normalize();
    let direction = profile.1 - profile.0;
    // The profile must be parallel to the axis so the radius stays constant.
    if direction.so_small() || !direction.normalize().cross(axis).so_small() {
        return None;
    }
    let offset = profile.0 - revolution.origin();
    let radial = offset - axis * offset.dot(axis);
    if radial.so_small() {
        return None;
    }
    let foot = revolution.origin() + axis * offset.dot(axis);
    let radial = transform.transform_vector(radial);
    let det_sign = if transform.determinant() < 0.0 {
        -1.0
    } else {
        1.0
    };
    let direction_sign = if direction.dot(axis) < 0.0 { -1.0 } else { 1.0 };
    let base_same_sense = -det_sign * direction_sign > 0.0;
    Some(CylindricalSurfaceData {
        location: transform.transform_point(foot),
        axis: transform.transform_vector(axis).normalize(),
        ref_direction: radial.normalize(),
        radius: radial.magnitude(),
        same_sense: base_same_sense == surface.orientation(),
    })
}

fn is_uniform_sphere_transform(transform: &Matrix4) -> bool {
    let r0 = transform[0].truncate().magnitude();
    let r1 = transform[1].truncate().magnitude();
    let r2 = transform[2].truncate().magnitude();
    r0.is_finite() && r0 > 0.0 && r0.near(&r1) && r0.near(&r2)
}

/// Converts a transformed sphere (including non-uniformly scaled ellipsoids) to
/// an exact biquadratic rational [`NurbsSurface<Vector4>`] for STEP export.
fn ellipsoid_to_nurbs(surface: &Processor<Sphere, Matrix4>) -> NurbsSurface<Vector4> {
    let sphere = *surface.entity();
    let center = sphere.center();
    let radius = sphere.radius();
    let transform = *surface.transform();
    let w = std::f64::consts::FRAC_1_SQRT_2;

    // North-to-south latitude semicircle in (r, z) so `dS/du x dS/dv` points outward.
    let lat: [(f64, f64, f64); 5] = [
        (0.0, 1.0, 1.0),
        (1.0, 1.0, w),
        (1.0, 0.0, 1.0),
        (1.0, -1.0, w),
        (0.0, -1.0, 1.0),
    ];
    // Full CCW longitude circle in (x, y).
    let lon: [(f64, f64, f64); 9] = [
        (1.0, 0.0, 1.0),
        (1.0, 1.0, w),
        (0.0, 1.0, 1.0),
        (-1.0, 1.0, w),
        (-1.0, 0.0, 1.0),
        (-1.0, -1.0, w),
        (0.0, -1.0, 1.0),
        (1.0, -1.0, w),
        (1.0, 0.0, 1.0),
    ];
    let control_points: Vec<Vec<Vector4>> = lat
        .iter()
        .map(|&(r, z, wu)| {
            lon.iter()
                .map(|&(cx, cy, wv)| {
                    let local = Point3::new(
                        center.x + radius * r * cx,
                        center.y + radius * r * cy,
                        center.z + radius * z,
                    );
                    let world = transform.transform_point(local);
                    let weight = wu * wv;
                    Vector4::new(world.x * weight, world.y * weight, world.z * weight, weight)
                })
                .collect()
        })
        .collect();
    let knot_u = KnotVector::from(vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0]);
    let knot_v = KnotVector::from(vec![
        0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
    ]);
    let mut nurbs = NurbsSurface::new(BsplineSurface::new((knot_u, knot_v), control_points));
    if transform.determinant() < 0.0 {
        nurbs.invert();
    }
    nurbs
}

impl StepFormat for ModelingSurface {
    fn fmt(&self, idx: usize, f: &mut Formatter<'_>) -> Result {
        match self {
            ModelingSurface::Plane(x) => StepFormat::fmt(x, idx, f),
            ModelingSurface::BsplineSurface(x) => StepFormat::fmt(x, idx, f),
            ModelingSurface::NurbsSurface(x) => StepFormat::fmt(x, idx, f),
            ModelingSurface::RevolutionSurface(x) => {
                if let Some(cylinder) = cylindrical_surface_from_revolution(x) {
                    StepFormat::fmt(&cylinder, idx, f)
                } else if let Some(cone) = conical_surface_from_revolution(x) {
                    StepFormat::fmt(&cone, idx, f)
                } else {
                    modeling_revolution_surface_fmt(x, idx, f)
                }
            }
            ModelingSurface::TsplineSurface(t_mesh) => {
                let bsp = t_mesh.to_bspline_surface(4);
                StepFormat::fmt(&bsp, idx, f)
            }
            ModelingSurface::SphericalSurface(x) => {
                if is_uniform_sphere_transform(x.transform()) {
                    StepFormat::fmt(x, idx, f)
                } else {
                    let nurbs = ellipsoid_to_nurbs(x);
                    StepFormat::fmt(&nurbs, idx, f)
                }
            }
            ModelingSurface::ToroidalSurface(x) => StepFormat::fmt(x, idx, f),
        }
    }
}

impl StepLength for ModelingSurface {
    fn step_length(&self) -> usize {
        match self {
            ModelingSurface::Plane(_) => Plane::LENGTH,
            ModelingSurface::BsplineSurface(x) => x.step_length(),
            ModelingSurface::NurbsSurface(x) => x.step_length(),
            ModelingSurface::RevolutionSurface(x) => {
                if cylindrical_surface_from_revolution(x).is_some() {
                    CylindricalSurfaceData::LENGTH
                } else if conical_surface_from_revolution(x).is_some() {
                    ConicalSurfaceData::LENGTH
                } else {
                    modeling_revolution_surface_step_length(x)
                }
            }
            ModelingSurface::TsplineSurface(t_mesh) => {
                let bsp = t_mesh.to_bspline_surface(4);
                bsp.step_length()
            }
            ModelingSurface::SphericalSurface(x) => {
                if is_uniform_sphere_transform(x.transform()) {
                    <Processor<Sphere, Matrix4> as ConstStepLength>::LENGTH
                } else {
                    ellipsoid_to_nurbs(x).step_length()
                }
            }
            ModelingSurface::ToroidalSurface(_) => {
                <Processor<Torus, Matrix4> as ConstStepLength>::LENGTH
            }
        }
    }
}

impl StepSurface for ModelingSurface {
    fn same_sense(&self) -> bool {
        match self {
            ModelingSurface::RevolutionSurface(surface) => {
                if let Some(cylinder) = cylindrical_surface_from_revolution(surface) {
                    cylinder.same_sense
                } else if let Some(cone) = conical_surface_from_revolution(surface) {
                    cone.same_sense
                } else {
                    !surface.orientation()
                }
            }
            ModelingSurface::SphericalSurface(surface) => StepSurface::same_sense(surface),
            ModelingSurface::ToroidalSurface(surface) => StepSurface::same_sense(surface),
            _ => true,
        }
    }

    fn is_planar(&self) -> bool {
        matches!(self, ModelingSurface::Plane(_))
    }

    fn is_freeform(&self) -> bool {
        matches!(
            self,
            ModelingSurface::BsplineSurface(_)
                | ModelingSurface::NurbsSurface(_)
                | ModelingSurface::TsplineSurface(_)
        )
    }

    fn is_closed_periodic(&self) -> bool {
        matches!(
            self,
            ModelingSurface::SphericalSurface(_) | ModelingSurface::ToroidalSurface(_)
        )
    }

    fn periodic_surface(&self) -> Option<StepPeriodicSurface> {
        match self {
            ModelingSurface::SphericalSurface(surface) => surface.periodic_surface(),
            ModelingSurface::ToroidalSurface(surface) => surface.periodic_surface(),
            _ => None,
        }
    }
}
