//! Analytic curve identities extracted from parametric carriers.

use crate::prelude::*;

/// A canonical circle or circular arc supporting a curve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnalyticCircle {
    /// Center of the supporting circle.
    pub center: Point3,
    /// Unit normal of the supporting circle plane.
    pub axis: Vector3,
    /// Circle radius.
    pub radius: f64,
    /// Reference direction for zero angle in the circle plane.
    pub x_direction: Vector3,
    /// Reference direction for positive quarter angle in the circle plane.
    pub y_direction: Vector3,
    /// Start angle in radians.
    pub start_angle: f64,
    /// End angle in radians (may exceed `2*pi` for a closed circle).
    pub end_angle: f64,
    /// Whether the curve closes back onto its start point.
    pub closed: bool,
}

impl AnalyticCircle {
    /// Returns the circle center.
    pub const fn center(&self) -> Point3 {
        self.center
    }

    /// Returns the unit circle-plane normal.
    pub const fn axis(&self) -> Vector3 {
        self.axis
    }

    /// Returns the circle radius.
    pub const fn radius(&self) -> f64 {
        self.radius
    }

    /// Returns whether the curve is a complete circle.
    pub const fn is_closed(&self) -> bool {
        self.closed
    }

    /// Returns the point at a given angle in radians.
    pub fn point_at(&self, angle: f64) -> Point3 {
        self.center
            + self.x_direction * (self.radius * angle.cos())
            + self.y_direction * (self.radius * angle.sin())
    }

    /// Returns the start point.
    pub fn start_point(&self) -> Point3 {
        self.point_at(self.start_angle)
    }

    /// Returns the end point.
    pub fn end_point(&self) -> Point3 {
        self.point_at(self.end_angle)
    }
}

/// A canonical planar elliptical arc supporting a curve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnalyticEllipse {
    /// Center of the supporting ellipse.
    pub center: Point3,
    /// Unit normal of the ellipse plane.
    pub axis: Vector3,
    /// Unit direction of the major axis.
    pub major_direction: Vector3,
    /// Semi-major radius.
    pub major_radius: f64,
    /// Unit direction of the minor axis (`axis x major_direction`).
    pub minor_direction: Vector3,
    /// Semi-minor radius.
    pub minor_radius: f64,
    /// Start angle in radians.
    pub start_angle: f64,
    /// End angle in radians.
    pub end_angle: f64,
    /// Whether the curve is a complete closed ellipse.
    pub closed: bool,
}

impl AnalyticEllipse {
    /// Returns the ellipse center.
    pub const fn center(&self) -> Point3 {
        self.center
    }

    /// Returns the unit ellipse-plane normal.
    pub const fn axis(&self) -> Vector3 {
        self.axis
    }

    /// Returns the semi-major radius.
    pub const fn major_radius(&self) -> f64 {
        self.major_radius
    }

    /// Returns the semi-minor radius.
    pub const fn minor_radius(&self) -> f64 {
        self.minor_radius
    }

    /// Returns whether the curve is a complete ellipse.
    pub const fn is_closed(&self) -> bool {
        self.closed
    }

    /// Returns the point at a given angle in radians.
    pub fn point_at(&self, angle: f64) -> Point3 {
        self.center
            + self.major_direction * (self.major_radius * angle.cos())
            + self.minor_direction * (self.minor_radius * angle.sin())
    }

    /// Returns the start point.
    pub fn start_point(&self) -> Point3 {
        self.point_at(self.start_angle)
    }

    /// Returns the end point.
    pub fn end_point(&self) -> Point3 {
        self.point_at(self.end_angle)
    }
}

/// Analytic classification of a three-dimensional curve.
#[derive(Clone, Debug, PartialEq)]
pub enum AnalyticCurveKind {
    /// Straight line segment.
    Line(Line<Point3>),
    /// Full circle or circular arc.
    Circle(AnalyticCircle),
    /// Open circular arc (used for planar sections).
    Arc(AnalyticCircle),
    /// Elliptical curve or arc.
    Ellipse(AnalyticEllipse),
    /// General non-analytic B-spline curve.
    BSpline(BsplineCurve<Point3>),
}

impl AnalyticCurveKind {
    /// Returns the curve start point.
    pub fn start(&self) -> Point3 {
        match self {
            Self::Line(line) => line.subs(0.0),
            Self::Circle(circle) | Self::Arc(circle) => {
                circle.center
                    + circle.x_direction * (circle.radius * circle.start_angle.cos())
                    + circle.y_direction * (circle.radius * circle.start_angle.sin())
            }
            Self::Ellipse(ellipse) => {
                ellipse.center
                    + ellipse.major_direction * (ellipse.major_radius * ellipse.start_angle.cos())
                    + ellipse.minor_direction * (ellipse.minor_radius * ellipse.start_angle.sin())
            }
            Self::BSpline(curve) => {
                let range = curve.range_tuple();
                curve.evaluate(range.0)
            }
        }
    }

    /// Returns the curve end point.
    pub fn end(&self) -> Point3 {
        match self {
            Self::Line(line) => line.subs(1.0),
            Self::Circle(circle) | Self::Arc(circle) => {
                circle.center
                    + circle.x_direction * (circle.radius * circle.end_angle.cos())
                    + circle.y_direction * (circle.radius * circle.end_angle.sin())
            }
            Self::Ellipse(ellipse) => {
                ellipse.center
                    + ellipse.major_direction * (ellipse.major_radius * ellipse.end_angle.cos())
                    + ellipse.minor_direction * (ellipse.minor_radius * ellipse.end_angle.sin())
            }
            Self::BSpline(curve) => {
                let range = curve.range_tuple();
                curve.evaluate(range.1)
            }
        }
    }

    /// Converts an open circular result into [`AnalyticCurveKind::Arc`].
    pub fn with_arc_kind(self) -> Self {
        match self {
            Self::Circle(circle) if !circle.closed => Self::Arc(circle),
            other => other,
        }
    }
}
