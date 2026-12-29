//! Independent ISO 10303-21 (STEP AP203/AP214) orientation audit.
//!
//! This parser deliberately does not use `truck-craft-step` or any STEP reader
//! from the workspace. It decodes the closed-shell B-rep topology and analytic
//! surface definitions needed to verify the signed volume and outward face
//! orientation of exported solids.

use serde::Serialize;
use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::fmt;

/// Failure raised by the independent STEP orientation audit.
#[derive(Clone, Debug, PartialEq)]
pub enum StepOrientationError {
    /// The ISO 10303-21 text could not be parsed.
    Parse(String),
    /// The file did not contain a recoverable closed shell.
    NoClosedShell,
    /// The topology or geometry referenced an unsupported STEP entity.
    Unsupported(String),
    /// A shell, face, loop, or edge is topologically invalid.
    InvalidTopology(String),
    /// Face and bound orientation flags disagree with the loop winding.
    OrientationInconsistent(String),
    /// The total signed volume is non-positive, meaning the shell is inside-out.
    InsideOut {
        /// Signed volume computed from the decoded B-rep.
        signed_volume: f64,
    },
}

impl StepOrientationError {
    /// Returns `true` when the failure is only an unsupported STEP entity kind.
    ///
    /// Callers that audit a broad corpus can skip unsupported face geometry
    /// without weakening fail-closed checks on supported analytic shapes.
    pub fn is_unsupported(&self) -> bool {
        matches!(self, Self::Unsupported(_))
    }
}

impl fmt::Display for StepOrientationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(message) => write!(formatter, "STEP parse failed: {message}"),
            Self::NoClosedShell => formatter.write_str("STEP file contains no CLOSED_SHELL"),
            Self::Unsupported(message) => write!(formatter, "unsupported STEP entity: {message}"),
            Self::InvalidTopology(message) => write!(formatter, "invalid STEP topology: {message}"),
            Self::OrientationInconsistent(message) => write!(
                formatter,
                "[STEP_INVERTED] independent STEP audit found inside-out or flipped face orientation: {message}"
            ),
            Self::InsideOut { signed_volume } => write!(
                formatter,
                "[STEP_INVERTED] independent STEP audit: solid is inside-out (signed volume {signed_volume:.12e} <= 0)"
            ),
        }
    }
}

impl std::error::Error for StepOrientationError {}

/// Summary of an independent STEP orientation audit.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct StepOrientationReport {
    /// Number of closed shells audited.
    pub shells: usize,
    /// Number of advanced faces decoded.
    pub faces: usize,
    /// Number of face bounds decoded.
    pub bounds: usize,
    /// Signed volume computed from the decoded B-rep.
    pub signed_volume: f64,
    /// Alias of [`StepOrientationReport::signed_volume`] for callers that use `volume`.
    pub volume: f64,
}

impl StepOrientationReport {
    /// Returns the signed volume computed by the independent parser.
    pub fn volume(&self) -> f64 {
        self.volume
    }

    /// Returns whether the shell has positive outward-oriented volume.
    pub fn passed(&self) -> bool {
        self.signed_volume > 0.0
    }
}

/// Entity-kind counts decoded from a STEP file by the independent parser.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct StepEntityFidelityReport {
    /// Counts for every top-level or complex-component entity kind.
    pub counts: BTreeMap<String, usize>,
    /// Required analytic entity kinds that were present.
    pub required: Vec<String>,
}

/// Audits that a STEP export actually contains the requested analytic entity
/// kinds, catching a silent downgrade to B-spline or polyline entities.
///
/// # Errors
///
/// Returns a `[STEP_ENTITY_LOSS]` message when the text cannot be parsed or
/// any requested entity kind is absent.
pub fn audit_step_analytic_entities(
    step_text: &str,
    required: &[&str],
) -> Result<StepEntityFidelityReport, String> {
    let entities = parse_entities(step_text).map_err(|error| error.to_string())?;
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for entity in entities.values() {
        *counts.entry(entity.kind.clone()).or_default() += 1;
        for argument in &entity.args {
            if let Value::Typed(name, _) = argument {
                *counts.entry(name.clone()).or_default() += 1;
            }
        }
    }
    let mut normalized_required = Vec::with_capacity(required.len());
    let mut missing = Vec::new();
    for kind in required {
        let normalized = kind.trim().to_ascii_uppercase();
        normalized_required.push(normalized.clone());
        if counts.get(&normalized).copied().unwrap_or(0) == 0 {
            missing.push(normalized);
        }
    }
    if !missing.is_empty() {
        return Err(format!(
            "[STEP_ENTITY_LOSS] STEP export missing required analytic entities: {}",
            missing.join(", ")
        ));
    }
    Ok(StepEntityFidelityReport {
        counts,
        required: normalized_required,
    })
}

/// Audits a STEP AP203/AP214 string with an independent ISO 10303-21 parser.
///
/// The parser decodes `CLOSED_SHELL`, `ADVANCED_FACE`, `FACE_OUTER_BOUND` /
/// `FACE_BOUND`, `EDGE_LOOP`, `ORIENTED_EDGE`, `EDGE_CURVE`, `VERTEX_POINT`
/// and the analytic surfaces `PLANE`, `SPHERICAL_SURFACE`,
/// `CYLINDRICAL_SURFACE`, `CONICAL_SURFACE` and `TOROIDAL_SURFACE`.
///
/// # Errors
///
/// Returns [`StepOrientationError::Unsupported`] for entities outside the
/// supported analytic subset, [`StepOrientationError::InvalidTopology`] when
/// the closed-shell topology or edge pairing is damaged,
/// [`StepOrientationError::OrientationInconsistent`] when face and bound
/// orientation flags disagree, and [`StepOrientationError::InsideOut`] when
/// the total signed volume is non-positive.
pub fn audit_step_independent_orientation(
    step_text: &str,
) -> Result<StepOrientationReport, StepOrientationError> {
    let entities = parse_entities(step_text)?;
    let mut model = Model {
        entities,
        vertices: BTreeMap::new(),
        edges: BTreeMap::new(),
    };
    let shells = model.closed_shell_ids()?;
    if shells.is_empty() {
        return Err(StepOrientationError::NoClosedShell);
    }
    let mut total_volume = 0.0_f64;
    let mut total_faces = 0usize;
    let mut total_bounds = 0usize;
    for shell_id in &shells {
        let face_ids = model.shell_face_ids(*shell_id)?;
        if face_ids.is_empty() {
            return Err(StepOrientationError::InvalidTopology(format!(
                "CLOSED_SHELL #{shell_id} has no faces"
            )));
        }
        let mut edge_uses: BTreeMap<u32, (usize, usize)> = BTreeMap::new();
        for face_id in face_ids {
            let (volume, bounds) = model.audit_face(face_id, &mut edge_uses)?;
            total_volume += volume;
            total_faces += 1;
            total_bounds += bounds;
        }
        for (edge_id, (forward, backward)) in edge_uses {
            if forward != 1 || backward != 1 {
                return Err(StepOrientationError::InvalidTopology(format!(
                    "CLOSED_SHELL #{shell_id} edge #{edge_id} has {forward} forward and {backward} reverse uses"
                )));
            }
        }
    }
    if !(total_volume.is_finite() && total_volume > 0.0) {
        return Err(StepOrientationError::InsideOut {
            signed_volume: total_volume,
        });
    }
    Ok(StepOrientationReport {
        shells: shells.len(),
        faces: total_faces,
        bounds: total_bounds,
        signed_volume: total_volume,
        volume: total_volume,
    })
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Vec3 {
    x: f64,
    y: f64,
    z: f64,
}

impl Vec3 {
    const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    fn add(self, other: Self) -> Self {
        Self::new(self.x + other.x, self.y + other.y, self.z + other.z)
    }

    fn sub(self, other: Self) -> Self {
        Self::new(self.x - other.x, self.y - other.y, self.z - other.z)
    }

    fn scale(self, factor: f64) -> Self {
        Self::new(self.x * factor, self.y * factor, self.z * factor)
    }

    fn dot(self, other: Self) -> f64 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    fn cross(self, other: Self) -> Self {
        Self::new(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )
    }

    fn norm(self) -> f64 {
        self.dot(self).sqrt()
    }

    fn distance(self, other: Self) -> f64 {
        self.sub(other).norm()
    }

    fn normalized(self) -> Option<Self> {
        let length = self.norm();
        (length.is_finite() && length > 1.0e-15).then(|| self.scale(1.0 / length))
    }
}

#[derive(Clone, Copy, Debug)]
struct Frame {
    origin: Vec3,
    x: Vec3,
    y: Vec3,
    z: Vec3,
}

#[derive(Clone, Copy, Debug)]
enum AnalyticSurface {
    Plane {
        frame: Frame,
    },
    Sphere {
        frame: Frame,
        radius: f64,
        natural_sign: f64,
    },
    Cylinder {
        frame: Frame,
        radius: f64,
    },
    Cone {
        frame: Frame,
        radius: f64,
        semi_angle: f64,
    },
    Torus {
        frame: Frame,
        major: f64,
        minor: f64,
    },
}

impl AnalyticSurface {
    fn point(&self, u: f64, v: f64) -> Vec3 {
        let (sin_u, cos_u) = u.sin_cos();
        match *self {
            Self::Plane { frame } => frame.origin.add(frame.x.scale(u)).add(frame.y.scale(v)),
            Self::Sphere { frame, radius, .. } => {
                let (sin_v, cos_v) = v.sin_cos();
                frame.origin.add(
                    frame
                        .x
                        .scale(radius * cos_v * cos_u)
                        .add(frame.y.scale(radius * cos_v * sin_u))
                        .add(frame.z.scale(radius * sin_v)),
                )
            }
            Self::Cylinder { frame, radius } => frame
                .origin
                .add(
                    frame
                        .x
                        .scale(radius * cos_u)
                        .add(frame.y.scale(radius * sin_u)),
                )
                .add(frame.z.scale(v)),
            Self::Cone {
                frame,
                radius,
                semi_angle,
            } => {
                let rho = radius + v * semi_angle.tan();
                frame
                    .origin
                    .add(frame.x.scale(rho * cos_u).add(frame.y.scale(rho * sin_u)))
                    .add(frame.z.scale(v))
            }
            Self::Torus {
                frame,
                major,
                minor,
            } => {
                let (sin_v, cos_v) = v.sin_cos();
                let rho = major + minor * cos_v;
                frame
                    .origin
                    .add(frame.x.scale(rho * cos_u).add(frame.y.scale(rho * sin_u)))
                    .add(frame.z.scale(minor * sin_v))
            }
        }
    }

    fn normal_area(&self, u: f64, v: f64) -> Vec3 {
        let (sin_u, cos_u) = u.sin_cos();
        let radial = frame_radial(self.frame(), u);
        let _ = (sin_u, cos_u);
        match *self {
            Self::Plane { frame } => frame.z,
            Self::Sphere { frame, radius, .. } => {
                let (sin_v, cos_v) = v.sin_cos();
                radial
                    .scale(cos_v)
                    .add(frame.z.scale(sin_v))
                    .scale(radius * radius * cos_v)
            }
            Self::Cylinder { radius, .. } => radial.scale(radius),
            Self::Cone {
                frame,
                radius,
                semi_angle,
            } => {
                let rho = radius + v * semi_angle.tan();
                radial.sub(frame.z.scale(semi_angle.tan())).scale(rho)
            }
            Self::Torus {
                frame,
                major,
                minor,
            } => {
                let (sin_v, cos_v) = v.sin_cos();
                radial
                    .scale(cos_v)
                    .add(frame.z.scale(sin_v))
                    .scale(minor * (major + minor * cos_v))
            }
        }
    }

    fn frame(&self) -> Frame {
        match *self {
            Self::Plane { frame }
            | Self::Sphere { frame, .. }
            | Self::Cylinder { frame, .. }
            | Self::Cone { frame, .. }
            | Self::Torus { frame, .. } => frame,
        }
    }

    fn inverse(&self, point: Vec3) -> Option<(f64, f64)> {
        match *self {
            Self::Plane { frame } => {
                let offset = point.sub(frame.origin);
                Some((offset.dot(frame.x), offset.dot(frame.y)))
            }
            Self::Sphere { frame, radius, .. } => {
                if radius <= 0.0 {
                    return None;
                }
                let direction = point.sub(frame.origin).scale(1.0 / radius);
                let latitude = direction.dot(frame.z).clamp(-1.0, 1.0).asin();
                let longitude = direction.dot(frame.y).atan2(direction.dot(frame.x));
                Some((normalize_angle(longitude), latitude))
            }
            Self::Cylinder { frame, .. } | Self::Cone { frame, .. } => {
                let offset = point.sub(frame.origin);
                let longitude = offset.dot(frame.y).atan2(offset.dot(frame.x));
                Some((normalize_angle(longitude), offset.dot(frame.z)))
            }
            Self::Torus { frame, major, .. } => {
                let offset = point.sub(frame.origin);
                let axial = offset.dot(frame.z);
                let planar = offset.sub(frame.z.scale(axial));
                let radial = planar.dot(frame.x).hypot(planar.dot(frame.y));
                let longitude = planar.dot(frame.y).atan2(planar.dot(frame.x));
                let minor_angle = axial.atan2(radial - major);
                Some((normalize_angle(longitude), minor_angle))
            }
        }
    }

    fn periodic_u(&self) -> bool {
        !matches!(self, Self::Plane { .. })
    }

    fn periodic_v(&self) -> bool {
        matches!(self, Self::Torus { .. })
    }

    fn is_linear(&self) -> bool {
        matches!(self, Self::Plane { .. })
    }

    fn full_surface_volume(&self) -> Option<f64> {
        match *self {
            Self::Sphere { radius, .. } => Some(4.0 / 3.0 * PI * radius.powi(3)),
            Self::Torus { major, minor, .. } => Some(2.0 * PI * PI * major * minor * minor),
            _ => None,
        }
    }

    fn natural_sign(&self) -> f64 {
        match *self {
            Self::Sphere { natural_sign, .. } => natural_sign,
            _ => 1.0,
        }
    }
}

fn normalize_angle(angle: f64) -> f64 {
    let normalized = angle.rem_euclid(TAU);
    if normalized >= TAU { 0.0 } else { normalized }
}

fn frame_radial(frame: Frame, u: f64) -> Vec3 {
    let (sin_u, cos_u) = u.sin_cos();
    frame.x.scale(cos_u).add(frame.y.scale(sin_u))
}

fn radial_length(point: Vec3, origin: Vec3, axis: Vec3) -> f64 {
    let offset = point.sub(origin);
    offset.sub(axis.scale(offset.dot(axis))).norm()
}

#[derive(Clone, Debug, PartialEq)]
enum Value {
    Ref(u32),
    Number(f64),
    Text(String),
    Enum(String),
    Typed(String, Vec<Value>),
    List(Vec<Value>),
    Null,
}

impl Value {
    fn as_ref(&self) -> Option<u32> {
        match self {
            Self::Ref(id) => Some(*id),
            _ => None,
        }
    }

    fn as_list(&self) -> Option<&[Value]> {
        match self {
            Self::List(items) => Some(items),
            _ => None,
        }
    }

    fn as_number(&self) -> Option<f64> {
        match self {
            Self::Number(value) => Some(*value),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Enum(text) => {
                if text.eq_ignore_ascii_case("T") || text.eq_ignore_ascii_case("TRUE") {
                    Some(true)
                } else if text.eq_ignore_ascii_case("F") || text.eq_ignore_ascii_case("FALSE") {
                    Some(false)
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

fn number_list_arg(
    args: &[Value],
    index: usize,
    owner_id: u32,
) -> Result<Vec<f64>, StepOrientationError> {
    let items = args.get(index).and_then(Value::as_list).ok_or_else(|| {
        StepOrientationError::Parse(format!(
            "entity #{owner_id} argument {index} is not a numeric list"
        ))
    })?;
    items
        .iter()
        .map(|value| {
            value
                .as_number()
                .filter(|number| number.is_finite())
                .ok_or_else(|| {
                    StepOrientationError::Parse(format!(
                        "entity #{owner_id} argument {index} contains a non-number"
                    ))
                })
        })
        .collect()
}

#[derive(Clone, Debug)]
struct BsplineCurve {
    degree: usize,
    control_points: Vec<Vec3>,
    weights: Vec<f64>,
    knots: Vec<f64>,
}

impl BsplineCurve {
    fn parameter_range(&self) -> (f64, f64) {
        let low = self.knots.get(self.degree).copied().unwrap_or(0.0);
        let high = self
            .knots
            .get(self.control_points.len())
            .copied()
            .unwrap_or(1.0);
        (low, high)
    }

    fn evaluate(&self, u: f64) -> Vec3 {
        let (low, high) = self.parameter_range();
        let span = (high - low).max(1.0e-12);
        let clamped = u.clamp(low, high - span * 1.0e-9);
        let mut numerator = Vec3::default();
        let mut denominator = 0.0_f64;
        for index in 0..self.control_points.len() {
            let basis = bspline_basis(index, self.degree, clamped, &self.knots);
            let weight = basis * self.weights[index];
            numerator = numerator.add(self.control_points[index].scale(weight));
            denominator += weight;
        }
        if denominator.abs() <= 1.0e-15 {
            self.control_points[0]
        } else {
            numerator.scale(1.0 / denominator)
        }
    }
}

fn bspline_basis(index: usize, degree: usize, u: f64, knots: &[f64]) -> f64 {
    if degree == 0 {
        let next = index + 1;
        if next < knots.len() && knots[index] <= u && u < knots[next] {
            1.0
        } else {
            0.0
        }
    } else {
        let left_denominator = knots[index + degree] - knots[index];
        let right_denominator = knots[index + degree + 1] - knots[index + 1];
        let left = if left_denominator.abs() > 1.0e-15 {
            (u - knots[index]) / left_denominator * bspline_basis(index, degree - 1, u, knots)
        } else {
            0.0
        };
        let right = if right_denominator.abs() > 1.0e-15 {
            (knots[index + degree + 1] - u) / right_denominator
                * bspline_basis(index + 1, degree - 1, u, knots)
        } else {
            0.0
        };
        left + right
    }
}

#[derive(Clone, Debug)]
struct Entity {
    kind: String,
    args: Vec<Value>,
}

impl Entity {
    fn arg(&self, index: usize) -> Option<&Value> {
        self.args.get(index)
    }

    fn ref_arg(&self, index: usize) -> Option<u32> {
        self.arg(index).and_then(Value::as_ref)
    }

    fn number_arg(&self, index: usize) -> Result<f64, StepOrientationError> {
        self.arg(index)
            .and_then(Value::as_number)
            .filter(|value| value.is_finite())
            .ok_or_else(|| {
                StepOrientationError::Parse(format!(
                    "{} argument {index} is not a finite number",
                    self.kind
                ))
            })
    }

    fn bool_arg(&self, index: usize) -> Result<bool, StepOrientationError> {
        self.arg(index).and_then(Value::as_bool).ok_or_else(|| {
            StepOrientationError::Parse(format!(
                "{} argument {index} is not a STEP boolean",
                self.kind
            ))
        })
    }

    fn ref_list_arg(&self, index: usize) -> Result<Vec<u32>, StepOrientationError> {
        let items = self.arg(index).and_then(Value::as_list).ok_or_else(|| {
            StepOrientationError::Parse(format!("{} argument {index} is not a list", self.kind))
        })?;
        items
            .iter()
            .map(|item| {
                item.as_ref().ok_or_else(|| {
                    StepOrientationError::Parse(format!(
                        "{} argument {index} contains a non-reference",
                        self.kind
                    ))
                })
            })
            .collect()
    }

    fn component(&self, name: &str) -> Option<&[Value]> {
        self.args.iter().find_map(|value| match value {
            Value::Typed(component, args) if component == name => Some(args.as_slice()),
            _ => None,
        })
    }
}

fn parse_entities(text: &str) -> Result<BTreeMap<u32, Entity>, StepOrientationError> {
    let mut parser = Parser {
        bytes: text.as_bytes(),
        pos: 0,
    };
    let mut entities = BTreeMap::new();
    while {
        parser.skip_ws_comments();
        parser.pos < parser.bytes.len()
    } {
        let byte = parser.bytes[parser.pos];
        if byte == b'#' {
            let (id, entity) = parser.parse_entity()?;
            entities.insert(id, entity);
        } else if byte == b'\'' {
            parser.skip_string()?;
        } else {
            parser.pos += 1;
        }
    }
    Ok(entities)
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Parser<'_> {
    fn skip_ws_comments(&mut self) {
        loop {
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
                self.pos += 1;
            }
            if self.pos + 1 < self.bytes.len()
                && self.bytes[self.pos] == b'/'
                && self.bytes[self.pos + 1] == b'*'
            {
                self.pos += 2;
                while self.pos + 1 < self.bytes.len() {
                    if self.bytes[self.pos] == b'*' && self.bytes[self.pos + 1] == b'/' {
                        self.pos += 2;
                        break;
                    }
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    fn expect(&mut self, byte: u8) -> Result<(), StepOrientationError> {
        self.skip_ws_comments();
        if self.pos < self.bytes.len() && self.bytes[self.pos] == byte {
            self.pos += 1;
            Ok(())
        } else {
            Err(StepOrientationError::Parse(format!(
                "expected '{}' at byte {}",
                byte as char, self.pos
            )))
        }
    }

    fn parse_unsigned(&mut self) -> Result<u32, StepOrientationError> {
        self.skip_ws_comments();
        let start = self.pos;
        let mut value = 0u32;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            value = value
                .checked_mul(10)
                .and_then(|acc| {
                    acc.checked_add(u32::from(self.bytes[self.pos].saturating_sub(b'0')))
                })
                .ok_or_else(|| StepOrientationError::Parse("entity id overflow".to_owned()))?;
            self.pos += 1;
        }
        if self.pos == start {
            return Err(StepOrientationError::Parse(format!(
                "expected digits at byte {start}"
            )));
        }
        Ok(value)
    }

    fn parse_identifier(&mut self) -> Result<String, StepOrientationError> {
        self.skip_ws_comments();
        let start = self.pos;
        while self.pos < self.bytes.len()
            && (self.bytes[self.pos].is_ascii_alphanumeric() || self.bytes[self.pos] == b'_')
        {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(StepOrientationError::Parse(format!(
                "expected identifier at byte {start}"
            )));
        }
        Ok(String::from_utf8_lossy(&self.bytes[start..self.pos]).to_ascii_uppercase())
    }

    fn skip_string(&mut self) -> Result<(), StepOrientationError> {
        self.expect(b'\'')?;
        while self.pos < self.bytes.len() {
            if self.bytes[self.pos] == b'\'' {
                if self.pos + 1 < self.bytes.len() && self.bytes[self.pos + 1] == b'\'' {
                    self.pos += 2;
                } else {
                    self.pos += 1;
                    return Ok(());
                }
            } else {
                self.pos += 1;
            }
        }
        Err(StepOrientationError::Parse(
            "unterminated STEP string".to_owned(),
        ))
    }

    fn parse_string(&mut self) -> Result<String, StepOrientationError> {
        self.expect(b'\'')?;
        let mut text = String::new();
        while self.pos < self.bytes.len() {
            if self.bytes[self.pos] == b'\'' {
                if self.pos + 1 < self.bytes.len() && self.bytes[self.pos + 1] == b'\'' {
                    text.push('\'');
                    self.pos += 2;
                } else {
                    self.pos += 1;
                    return Ok(text);
                }
            } else {
                text.push(self.bytes[self.pos] as char);
                self.pos += 1;
            }
        }
        Err(StepOrientationError::Parse(
            "unterminated STEP string".to_owned(),
        ))
    }

    fn parse_entity(&mut self) -> Result<(u32, Entity), StepOrientationError> {
        self.expect(b'#')?;
        let id = self.parse_unsigned()?;
        self.expect(b'=')?;
        self.skip_ws_comments();
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'(' {
            let components = self.parse_complex_entity()?;
            return Ok((
                id,
                Entity {
                    kind: "COMPLEX".to_owned(),
                    args: components,
                },
            ));
        }
        let kind = self.parse_identifier()?;
        let args = self.parse_paren_values()?;
        self.expect(b';')?;
        Ok((id, Entity { kind, args }))
    }

    fn parse_complex_entity(&mut self) -> Result<Vec<Value>, StepOrientationError> {
        self.expect(b'(')?;
        let mut components = Vec::new();
        loop {
            self.skip_ws_comments();
            if self.pos >= self.bytes.len() {
                return Err(StepOrientationError::Parse(
                    "unterminated complex entity".to_owned(),
                ));
            }
            if self.bytes[self.pos] == b')' {
                self.pos += 1;
                self.expect(b';')?;
                return Ok(components);
            }
            let name = self.parse_identifier()?;
            let args = self.parse_paren_values()?;
            components.push(Value::Typed(name, args));
        }
    }

    fn parse_paren_values(&mut self) -> Result<Vec<Value>, StepOrientationError> {
        self.expect(b'(')?;
        let mut values = Vec::new();
        self.skip_ws_comments();
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b')' {
            self.pos += 1;
            return Ok(values);
        }
        loop {
            values.push(self.parse_value()?);
            self.skip_ws_comments();
            if self.pos >= self.bytes.len() {
                return Err(StepOrientationError::Parse(
                    "unterminated argument list".to_owned(),
                ));
            }
            match self.bytes[self.pos] {
                b',' => self.pos += 1,
                b')' => {
                    self.pos += 1;
                    return Ok(values);
                }
                other => {
                    return Err(StepOrientationError::Parse(format!(
                        "unexpected byte '{}' in argument list at {}",
                        other as char, self.pos
                    )));
                }
            }
        }
    }

    fn parse_value(&mut self) -> Result<Value, StepOrientationError> {
        self.skip_ws_comments();
        if self.pos >= self.bytes.len() {
            return Err(StepOrientationError::Parse(
                "unexpected end of STEP value".to_owned(),
            ));
        }
        let byte = self.bytes[self.pos];
        match byte {
            b'#' => {
                self.pos += 1;
                Ok(Value::Ref(self.parse_unsigned()?))
            }
            b'\'' => Ok(Value::Text(self.parse_string()?)),
            b'$' | b'*' => {
                self.pos += 1;
                Ok(Value::Null)
            }
            b'(' => Ok(Value::List(self.parse_paren_values()?)),
            b'.' if !(self.pos + 1 < self.bytes.len()
                && self.bytes[self.pos + 1].is_ascii_digit()) =>
            {
                self.pos += 1;
                let start = self.pos;
                while self.pos < self.bytes.len() && self.bytes[self.pos] != b'.' {
                    self.pos += 1;
                }
                if self.pos >= self.bytes.len() {
                    return Err(StepOrientationError::Parse(
                        "unterminated STEP enumeration".to_owned(),
                    ));
                }
                let text =
                    String::from_utf8_lossy(&self.bytes[start..self.pos]).to_ascii_uppercase();
                self.pos += 1;
                Ok(Value::Enum(text))
            }
            b'+' | b'-' | b'0'..=b'9' | b'.' => self.parse_number(),
            _ if byte.is_ascii_alphabetic() || byte == b'_' => {
                let name = self.parse_identifier()?;
                self.skip_ws_comments();
                if self.pos < self.bytes.len() && self.bytes[self.pos] == b'(' {
                    Ok(Value::Typed(name, self.parse_paren_values()?))
                } else {
                    Ok(Value::Typed(name, Vec::new()))
                }
            }
            other => Err(StepOrientationError::Parse(format!(
                "unexpected byte '{}' at {}",
                other as char, self.pos
            ))),
        }
    }

    fn parse_number(&mut self) -> Result<Value, StepOrientationError> {
        let start = self.pos;
        if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'+' | b'-') {
            self.pos += 1;
        }
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'.' {
            self.pos += 1;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'e' | b'E') {
            self.pos += 1;
            if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'+' | b'-') {
                self.pos += 1;
            }
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|error| StepOrientationError::Parse(error.to_string()))?;
        let value = text.parse::<f64>().map_err(|error| {
            StepOrientationError::Parse(format!("invalid number '{text}': {error}"))
        })?;
        Ok(Value::Number(value))
    }
}

#[derive(Clone, Debug)]
struct MappedLoop {
    uv: Vec<(f64, f64)>,
    k_u: i32,
    k_v: i32,
    signed_area: f64,
}

struct LoopFunction {
    u_start: f64,
    k: i32,
    samples: Vec<(f64, f64)>,
}

impl LoopFunction {
    fn new(mapped: &MappedLoop) -> Result<Self, StepOrientationError> {
        if mapped.k_u.abs() != 1 {
            return Err(StepOrientationError::Unsupported(format!(
                "periodic boundary loop winds {}-fold around the surface axis",
                mapped.k_u
            )));
        }
        let u_start = mapped.uv[0].0;
        let k = mapped.k_u;
        let mut samples: Vec<(f64, f64)> = mapped
            .uv
            .iter()
            .map(|&(u, v)| {
                let phase = (((u - u_start) * f64::from(k)) / TAU).rem_euclid(1.0);
                (phase, v)
            })
            .collect();
        samples.sort_by(|left, right| left.0.total_cmp(&right.0));
        if samples.is_empty() {
            return Err(StepOrientationError::InvalidTopology(
                "empty periodic boundary loop".to_owned(),
            ));
        }
        Ok(Self {
            u_start,
            k,
            samples,
        })
    }

    fn eval(&self, global_u: f64) -> f64 {
        if self.samples.len() == 1 {
            return self.samples[0].1;
        }
        let mut phase = (((global_u - self.u_start) * f64::from(self.k)) / TAU).rem_euclid(1.0);
        let first = self.samples[0];
        let last = self.samples[self.samples.len() - 1];
        if phase < first.0 {
            phase += 1.0;
        }
        if phase >= last.0 {
            let span = first.0 + 1.0 - last.0;
            let t = if span.abs() > 1.0e-15 {
                (phase - last.0) / span
            } else {
                0.0
            };
            return last.1 + (first.1 - last.1) * t;
        }
        let upper = self
            .samples
            .partition_point(|&(sample_phase, _)| sample_phase <= phase);
        if upper == 0 {
            return first.1;
        }
        if upper >= self.samples.len() {
            return last.1;
        }
        let (p0, v0) = self.samples[upper - 1];
        let (p1, v1) = self.samples[upper];
        let span = p1 - p0;
        if span.abs() <= 1.0e-15 {
            v0
        } else {
            v0 + (v1 - v0) * ((phase - p0) / span)
        }
    }
}

struct Model {
    entities: BTreeMap<u32, Entity>,
    vertices: BTreeMap<u32, Vec3>,
    edges: BTreeMap<u32, Vec<Vec3>>,
}

impl Model {
    fn entity(&self, id: u32) -> Result<&Entity, StepOrientationError> {
        self.entities.get(&id).ok_or_else(|| {
            StepOrientationError::InvalidTopology(format!("missing STEP entity #{id}"))
        })
    }

    fn closed_shell_ids(&self) -> Result<Vec<u32>, StepOrientationError> {
        let mut preserving_shells = BTreeMap::new();
        for (&id, entity) in &self.entities {
            if entity.kind == "ORIENTED_CLOSED_SHELL" {
                let face_shell = entity.ref_arg(2).ok_or_else(|| {
                    StepOrientationError::InvalidTopology(format!(
                        "ORIENTED_CLOSED_SHELL #{id} has no shell reference"
                    ))
                })?;
                let orientation = entity.bool_arg(3).unwrap_or(true);
                if !orientation {
                    return Err(StepOrientationError::Unsupported(format!(
                        "ORIENTED_CLOSED_SHELL #{id} reverses its shell"
                    )));
                }
                preserving_shells.insert(id, face_shell);
            }
        }
        let mut shells = Vec::new();
        let mut found_solid = false;
        for (&id, entity) in &self.entities {
            if entity.kind != "MANIFOLD_SOLID_BREP" && entity.kind != "BREP_WITH_VOIDS" {
                continue;
            }
            found_solid = true;
            let mut shell_ref = entity.ref_arg(1).ok_or_else(|| {
                StepOrientationError::InvalidTopology(format!(
                    "{} #{id} has no shell reference",
                    entity.kind
                ))
            })?;
            if let Some(&inner) = preserving_shells.get(&shell_ref) {
                shell_ref = inner;
            }
            let shell = self.entity(shell_ref)?;
            if shell.kind != "CLOSED_SHELL" {
                return Err(StepOrientationError::InvalidTopology(format!(
                    "{} #{id} references {} #{shell_ref}, expected CLOSED_SHELL",
                    entity.kind, shell.kind
                )));
            }
            if !shells.contains(&shell_ref) {
                shells.push(shell_ref);
            }
            if entity.kind == "BREP_WITH_VOIDS" {
                let voids = entity.ref_list_arg(2).map_err(|_| {
                    StepOrientationError::InvalidTopology(format!(
                        "BREP_WITH_VOIDS #{id} has no void shell list"
                    ))
                })?;
                for void_ref in voids {
                    let mut void_shell = void_ref;
                    if let Some(&inner) = preserving_shells.get(&void_shell) {
                        void_shell = inner;
                    }
                    if !shells.contains(&void_shell) {
                        shells.push(void_shell);
                    }
                }
            }
        }
        if !found_solid {
            for (&id, entity) in &self.entities {
                if entity.kind == "CLOSED_SHELL" && !shells.contains(&id) {
                    shells.push(id);
                }
            }
        }
        shells.sort_unstable();
        Ok(shells)
    }

    fn shell_face_ids(&self, shell_id: u32) -> Result<Vec<u32>, StepOrientationError> {
        let shell = self.entity(shell_id)?;
        if shell.kind != "CLOSED_SHELL" {
            return Err(StepOrientationError::InvalidTopology(format!(
                "entity #{shell_id} is {}, expected CLOSED_SHELL",
                shell.kind
            )));
        }
        shell.ref_list_arg(1)
    }

    fn parse_point(&self, point_id: u32) -> Result<Vec3, StepOrientationError> {
        let point = self.entity(point_id)?;
        match point.kind.as_str() {
            "CARTESIAN_POINT" => {
                let coordinates = point.arg(1).and_then(Value::as_list).ok_or_else(|| {
                    StepOrientationError::Parse(format!(
                        "CARTESIAN_POINT #{point_id} has no coordinate list"
                    ))
                })?;
                if coordinates.len() < 3 {
                    return Err(StepOrientationError::Parse(format!(
                        "CARTESIAN_POINT #{point_id} has fewer than three coordinates"
                    )));
                }
                Ok(Vec3::new(
                    coordinates[0].as_number().unwrap_or(f64::NAN),
                    coordinates[1].as_number().unwrap_or(f64::NAN),
                    coordinates[2].as_number().unwrap_or(f64::NAN),
                ))
            }
            "POINT_ON_SURFACE" => {
                let surface_ref = point.ref_arg(1).ok_or_else(|| {
                    StepOrientationError::Parse(format!(
                        "POINT_ON_SURFACE #{point_id} has no surface reference"
                    ))
                })?;
                let u = point.number_arg(2)?;
                let v = point.number_arg(3)?;
                let surface = self.parse_surface(surface_ref)?;
                Ok(surface.point(u, v))
            }
            other => Err(StepOrientationError::Unsupported(format!(
                "point entity {other} (#{point_id})"
            ))),
        }
    }

    fn parse_direction(&self, direction_id: u32) -> Result<Vec3, StepOrientationError> {
        let direction = self.entity(direction_id)?;
        if direction.kind != "DIRECTION" {
            return Err(StepOrientationError::Parse(format!(
                "entity #{direction_id} is {}, expected DIRECTION",
                direction.kind
            )));
        }
        let coordinates = direction.arg(1).and_then(Value::as_list).ok_or_else(|| {
            StepOrientationError::Parse(format!("DIRECTION #{direction_id} has no ratio list"))
        })?;
        if coordinates.len() < 3 {
            return Err(StepOrientationError::Parse(format!(
                "DIRECTION #{direction_id} has fewer than three ratios"
            )));
        }
        let raw = Vec3::new(
            coordinates[0].as_number().unwrap_or(f64::NAN),
            coordinates[1].as_number().unwrap_or(f64::NAN),
            coordinates[2].as_number().unwrap_or(f64::NAN),
        );
        raw.normalized().ok_or_else(|| {
            StepOrientationError::Parse(format!("DIRECTION #{direction_id} is degenerate"))
        })
    }

    fn parse_placement(&self, placement_id: u32) -> Result<Frame, StepOrientationError> {
        let placement = self.entity(placement_id)?;
        if placement.kind != "AXIS2_PLACEMENT_3D" {
            return Err(StepOrientationError::Parse(format!(
                "entity #{placement_id} is {}, expected AXIS2_PLACEMENT_3D",
                placement.kind
            )));
        }
        let location = placement.ref_arg(1).ok_or_else(|| {
            StepOrientationError::Parse(format!(
                "AXIS2_PLACEMENT_3D #{placement_id} has no location"
            ))
        })?;
        let origin = self.parse_point(location)?;
        let axis = match placement.arg(2) {
            Some(Value::Ref(id)) => self.parse_direction(*id)?,
            _ => Vec3::new(0.0, 0.0, 1.0),
        };
        let reference = match placement.arg(3) {
            Some(Value::Ref(id)) => self.parse_direction(*id)?,
            _ => {
                let helper = if axis.x.abs() < 0.9 {
                    Vec3::new(1.0, 0.0, 0.0)
                } else {
                    Vec3::new(0.0, 1.0, 0.0)
                };
                axis.cross(helper)
                    .normalized()
                    .unwrap_or(Vec3::new(1.0, 0.0, 0.0))
            }
        };
        let projected = reference.sub(axis.scale(reference.dot(axis)));
        let x = projected.normalized().unwrap_or_else(|| {
            let helper = if axis.x.abs() < 0.9 {
                Vec3::new(1.0, 0.0, 0.0)
            } else {
                Vec3::new(0.0, 1.0, 0.0)
            };
            axis.cross(helper)
                .normalized()
                .unwrap_or(Vec3::new(1.0, 0.0, 0.0))
        });
        let y = axis.cross(x);
        Ok(Frame {
            origin,
            x,
            y,
            z: axis,
        })
    }

    fn parse_surface(&self, surface_id: u32) -> Result<AnalyticSurface, StepOrientationError> {
        let entity = self.entity(surface_id)?;
        match entity.kind.as_str() {
            "PLANE" => {
                let placement = entity.ref_arg(1).ok_or_else(|| {
                    StepOrientationError::Parse(format!("PLANE #{surface_id} has no placement"))
                })?;
                Ok(AnalyticSurface::Plane {
                    frame: self.parse_placement(placement)?,
                })
            }
            "SPHERICAL_SURFACE" => {
                let placement = entity.ref_arg(1).ok_or_else(|| {
                    StepOrientationError::Parse(format!(
                        "SPHERICAL_SURFACE #{surface_id} has no placement"
                    ))
                })?;
                let radius = entity.number_arg(2)?;
                Ok(AnalyticSurface::Sphere {
                    frame: self.parse_placement(placement)?,
                    radius,
                    natural_sign: 1.0,
                })
            }
            "CYLINDRICAL_SURFACE" => {
                let placement = entity.ref_arg(1).ok_or_else(|| {
                    StepOrientationError::Parse(format!(
                        "CYLINDRICAL_SURFACE #{surface_id} has no placement"
                    ))
                })?;
                let radius = entity.number_arg(2)?;
                Ok(AnalyticSurface::Cylinder {
                    frame: self.parse_placement(placement)?,
                    radius,
                })
            }
            "CONICAL_SURFACE" => {
                let placement = entity.ref_arg(1).ok_or_else(|| {
                    StepOrientationError::Parse(format!(
                        "CONICAL_SURFACE #{surface_id} has no placement"
                    ))
                })?;
                let radius = entity.number_arg(2)?;
                let semi_angle = entity.number_arg(3)?;
                Ok(AnalyticSurface::Cone {
                    frame: self.parse_placement(placement)?,
                    radius,
                    semi_angle,
                })
            }
            "TOROIDAL_SURFACE" => {
                let placement = entity.ref_arg(1).ok_or_else(|| {
                    StepOrientationError::Parse(format!(
                        "TOROIDAL_SURFACE #{surface_id} has no placement"
                    ))
                })?;
                let major = entity.number_arg(2)?;
                let minor = entity.number_arg(3)?;
                Ok(AnalyticSurface::Torus {
                    frame: self.parse_placement(placement)?,
                    major,
                    minor,
                })
            }
            "SURFACE_OF_REVOLUTION" => self.parse_revolution_surface(surface_id, entity),
            other => Err(StepOrientationError::Unsupported(format!(
                "surface {other} (#{surface_id})"
            ))),
        }
    }

    fn parse_axis1_placement(
        &self,
        placement_id: u32,
    ) -> Result<(Vec3, Vec3), StepOrientationError> {
        let placement = self.entity(placement_id)?;
        if placement.kind != "AXIS1_PLACEMENT" {
            return Err(StepOrientationError::Parse(format!(
                "entity #{placement_id} is {}, expected AXIS1_PLACEMENT",
                placement.kind
            )));
        }
        let location = placement.ref_arg(1).ok_or_else(|| {
            StepOrientationError::Parse(format!("AXIS1_PLACEMENT #{placement_id} has no location"))
        })?;
        let direction = placement.ref_arg(2).ok_or_else(|| {
            StepOrientationError::Parse(format!("AXIS1_PLACEMENT #{placement_id} has no direction"))
        })?;
        Ok((
            self.parse_point(location)?,
            self.parse_direction(direction)?,
        ))
    }

    fn parse_revolution_surface(
        &self,
        surface_id: u32,
        entity: &Entity,
    ) -> Result<AnalyticSurface, StepOrientationError> {
        let curve_id = entity.ref_arg(1).ok_or_else(|| {
            StepOrientationError::Parse(format!(
                "SURFACE_OF_REVOLUTION #{surface_id} has no generating curve"
            ))
        })?;
        let axis_id = entity.ref_arg(2).ok_or_else(|| {
            StepOrientationError::Parse(format!(
                "SURFACE_OF_REVOLUTION #{surface_id} has no axis placement"
            ))
        })?;
        let (origin, axis) = self.parse_axis1_placement(axis_id)?;
        let profile = self.sample_generating_curve(curve_id)?;
        if profile.is_empty() {
            return Err(StepOrientationError::Unsupported(format!(
                "SURFACE_OF_REVOLUTION #{surface_id} has an empty profile"
            )));
        }
        let radius = profile[0].sub(origin).norm();
        if !(radius.is_finite() && radius > 1.0e-9) {
            return Err(StepOrientationError::Unsupported(format!(
                "SURFACE_OF_REVOLUTION #{surface_id} has a degenerate profile"
            )));
        }
        let radial_tolerance = 1.0e-3 * radius;
        let radial_dot_ok = profile.iter().all(|point| {
            let offset = point.sub(origin);
            (offset.norm() - radius).abs() <= radial_tolerance
        });
        let first_radial = {
            let offset = profile[0].sub(origin);
            offset.sub(axis.scale(offset.dot(axis)))
        };
        let first_radial_unit = first_radial
            .normalized()
            .unwrap_or(Vec3::new(1.0, 0.0, 0.0));
        let meridional_ok = profile.iter().all(|point| {
            let offset = point.sub(origin);
            let radial = offset.sub(axis.scale(offset.dot(axis)));
            radial.norm() <= radius * 1.0e-6
                || radial
                    .normalized()
                    .is_none_or(|unit| unit.dot(first_radial_unit).abs() >= 0.999)
        });
        if radial_dot_ok && meridional_ok {
            let projected = first_radial_unit.sub(axis.scale(first_radial_unit.dot(axis)));
            let x = projected.normalized().unwrap_or_else(|| {
                let helper = if axis.x.abs() < 0.9 {
                    Vec3::new(1.0, 0.0, 0.0)
                } else {
                    Vec3::new(0.0, 1.0, 0.0)
                };
                axis.cross(helper)
                    .normalized()
                    .unwrap_or(Vec3::new(1.0, 0.0, 0.0))
            });
            let y = axis.cross(x);
            let sample_index = profile
                .iter()
                .enumerate()
                .max_by(|left, right| {
                    radial_length(*left.1, origin, axis)
                        .total_cmp(&radial_length(*right.1, origin, axis))
                })
                .map(|(index, _)| index)
                .unwrap_or(0);
            let prev = profile[sample_index.saturating_sub(1)];
            let next = profile[(sample_index + 1).min(profile.len() - 1)];
            let parameter_tangent = next.sub(prev);
            let offset = profile[sample_index].sub(origin);
            let radial = offset.sub(axis.scale(offset.dot(axis)));
            let rotation_tangent = axis.cross(radial);
            let natural = rotation_tangent.cross(parameter_tangent);
            let outward = offset.normalized().unwrap_or(Vec3::new(1.0, 0.0, 0.0));
            let natural_sign = if natural.dot(outward) >= 0.0 {
                1.0
            } else {
                -1.0
            };
            return Ok(AnalyticSurface::Sphere {
                frame: Frame {
                    origin,
                    x,
                    y,
                    z: axis,
                },
                radius,
                natural_sign,
            });
        }
        Err(StepOrientationError::Unsupported(format!(
            "SURFACE_OF_REVOLUTION #{surface_id} profile is not a spherical meridian"
        )))
    }

    fn sample_generating_curve(&self, curve_id: u32) -> Result<Vec<Vec3>, StepOrientationError> {
        let entity = self.entity(curve_id)?;
        match entity.kind.as_str() {
            "LINE" => {
                let point_ref = entity.ref_arg(1).ok_or_else(|| {
                    StepOrientationError::Parse(format!("LINE #{curve_id} has no point"))
                })?;
                let vector_ref = entity.ref_arg(2).ok_or_else(|| {
                    StepOrientationError::Parse(format!("LINE #{curve_id} has no vector"))
                })?;
                let origin = self.parse_point(point_ref)?;
                let vector = self.entity(vector_ref)?;
                if vector.kind != "VECTOR" {
                    return Err(StepOrientationError::Parse(format!(
                        "entity #{vector_ref} is {}, expected VECTOR",
                        vector.kind
                    )));
                }
                let direction_ref = vector.ref_arg(1).ok_or_else(|| {
                    StepOrientationError::Parse(format!("VECTOR #{vector_ref} has no direction"))
                })?;
                let direction = self.parse_direction(direction_ref)?;
                let magnitude = vector.number_arg(2)?;
                Ok((0..=8)
                    .map(|index| origin.add(direction.scale(magnitude * index as f64 / 8.0)))
                    .collect())
            }
            "CIRCLE" | "ELLIPSE" => {
                let placement = entity.ref_arg(1).ok_or_else(|| {
                    StepOrientationError::Parse(format!(
                        "{} #{curve_id} has no placement",
                        entity.kind
                    ))
                })?;
                let frame = self.parse_placement(placement)?;
                Ok((0..=16)
                    .map(|index| {
                        let angle = TAU * index as f64 / 16.0;
                        let (sin, cos) = angle.sin_cos();
                        let a = entity.number_arg(2).unwrap_or(1.0);
                        let b = if entity.kind == "ELLIPSE" {
                            entity.number_arg(3).unwrap_or(a)
                        } else {
                            a
                        };
                        frame
                            .origin
                            .add(frame.x.scale(a * cos).add(frame.y.scale(b * sin)))
                    })
                    .collect())
            }
            "B_SPLINE_CURVE_WITH_KNOTS" | "COMPLEX" => {
                let curve = self.parse_bspline_curve(curve_id)?;
                let (low, high) = curve.parameter_range();
                let span = (high - low).max(1.0e-12);
                Ok((0..=12)
                    .map(|index| {
                        let fraction = (index as f64 + 0.5) / 13.0;
                        curve.evaluate(low + span * fraction)
                    })
                    .collect())
            }
            "SURFACE_CURVE" | "INTERSECTION_CURVE" | "SEAM_CURVE" | "TRIMMED_CURVE" => {
                let base = entity.ref_arg(1).ok_or_else(|| {
                    StepOrientationError::Parse(format!(
                        "{} #{curve_id} has no base curve",
                        entity.kind
                    ))
                })?;
                self.sample_generating_curve(base)
            }
            other => Err(StepOrientationError::Unsupported(format!(
                "generating curve {other} (#{curve_id})"
            ))),
        }
    }

    fn parse_bspline_curve(&self, curve_id: u32) -> Result<BsplineCurve, StepOrientationError> {
        let entity = self.entity(curve_id)?;
        let (degree_value, control_refs, multiplicities, knots, weights) = if entity.kind
            == "COMPLEX"
        {
            let spline = entity.component("B_SPLINE_CURVE").ok_or_else(|| {
                StepOrientationError::Unsupported(format!(
                    "complex curve #{curve_id} without B_SPLINE_CURVE"
                ))
            })?;
            let degree = spline.first().and_then(Value::as_number).ok_or_else(|| {
                StepOrientationError::Parse(format!("B_SPLINE_CURVE #{curve_id} has no degree"))
            })?;
            let control_refs = spline
                .get(1)
                .and_then(Value::as_list)
                .ok_or_else(|| {
                    StepOrientationError::Parse(format!(
                        "B_SPLINE_CURVE #{curve_id} has no control point list"
                    ))
                })?
                .iter()
                .map(|value| {
                    value.as_ref().ok_or_else(|| {
                        StepOrientationError::Parse(format!(
                            "B_SPLINE_CURVE #{curve_id} has a non-reference control point"
                        ))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let knot_component =
                entity
                    .component("B_SPLINE_CURVE_WITH_KNOTS")
                    .ok_or_else(|| {
                        StepOrientationError::Unsupported(format!(
                            "B_SPLINE_CURVE #{curve_id} has no knot vector"
                        ))
                    })?;
            let multiplicities = number_list_arg(knot_component, 0, curve_id)?;
            let knots = number_list_arg(knot_component, 1, curve_id)?;
            let weights = entity
                .component("RATIONAL_B_SPLINE_CURVE")
                .map(|component| number_list_arg(component, 0, curve_id))
                .transpose()?;
            (degree, control_refs, multiplicities, knots, weights)
        } else if entity.kind == "B_SPLINE_CURVE_WITH_KNOTS" {
            let degree = entity.number_arg(1)?;
            let control_refs = entity
                    .arg(2)
                    .and_then(Value::as_list)
                    .ok_or_else(|| {
                        StepOrientationError::Parse(format!(
                            "B_SPLINE_CURVE_WITH_KNOTS #{curve_id} has no control point list"
                        ))
                    })?
                    .iter()
                    .map(|value| {
                        value.as_ref().ok_or_else(|| {
                            StepOrientationError::Parse(format!(
                                "B_SPLINE_CURVE_WITH_KNOTS #{curve_id} has a non-reference control point"
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            let multiplicities = number_list_arg(entity.args.as_slice(), 6, curve_id)?;
            let knots = number_list_arg(entity.args.as_slice(), 7, curve_id)?;
            (degree, control_refs, multiplicities, knots, None)
        } else {
            return Err(StepOrientationError::Unsupported(format!(
                "curve entity {} (#{curve_id}) is not a supported B-spline",
                entity.kind
            )));
        };
        let degree = degree_value as usize;
        let control_points = control_refs
            .iter()
            .map(|&point_ref| self.parse_point(point_ref))
            .collect::<Result<Vec<_>, _>>()?;
        let weights = match weights {
            Some(weights) => {
                if weights.len() != control_points.len() {
                    return Err(StepOrientationError::Parse(format!(
                        "B_SPLINE_CURVE #{curve_id} weights/control point count mismatch"
                    )));
                }
                weights
            }
            None => vec![1.0; control_points.len()],
        };
        if multiplicities.len() != knots.len() {
            return Err(StepOrientationError::Parse(format!(
                "B_SPLINE_CURVE #{curve_id} multiplicity/knot count mismatch"
            )));
        }
        let mut expanded_knots = Vec::new();
        for (&knot, &multiplicity) in knots.iter().zip(multiplicities.iter()) {
            let count = multiplicity.max(0.0).round() as usize;
            for _ in 0..count {
                expanded_knots.push(knot);
            }
        }
        if expanded_knots.len() < control_points.len() + degree + 1 {
            return Err(StepOrientationError::Parse(format!(
                "B_SPLINE_CURVE #{curve_id} has too few knots"
            )));
        }
        Ok(BsplineCurve {
            degree,
            control_points,
            weights,
            knots: expanded_knots,
        })
    }

    fn vertex_point(&mut self, vertex_id: u32) -> Result<Vec3, StepOrientationError> {
        if let Some(point) = self.vertices.get(&vertex_id) {
            return Ok(*point);
        }
        let vertex = self.entity(vertex_id)?.clone();
        if vertex.kind != "VERTEX_POINT" {
            return Err(StepOrientationError::InvalidTopology(format!(
                "entity #{vertex_id} is {}, expected VERTEX_POINT",
                vertex.kind
            )));
        }
        let point_ref = vertex.ref_arg(1).ok_or_else(|| {
            StepOrientationError::InvalidTopology(format!(
                "VERTEX_POINT #{vertex_id} has no point geometry"
            ))
        })?;
        let point = self.parse_point(point_ref)?;
        self.vertices.insert(vertex_id, point);
        Ok(point)
    }

    fn resolve_curve(&self, curve_id: u32) -> Result<CurveGeometry, StepOrientationError> {
        let entity = self.entity(curve_id)?;
        match entity.kind.as_str() {
            "LINE" => Ok(CurveGeometry::Line),
            "CIRCLE" => {
                let placement = entity.ref_arg(1).ok_or_else(|| {
                    StepOrientationError::Parse(format!("CIRCLE #{curve_id} has no placement"))
                })?;
                let radius = entity.number_arg(2)?;
                Ok(CurveGeometry::Circle {
                    frame: self.parse_placement(placement)?,
                    radius,
                })
            }
            "ELLIPSE" => {
                let placement = entity.ref_arg(1).ok_or_else(|| {
                    StepOrientationError::Parse(format!("ELLIPSE #{curve_id} has no placement"))
                })?;
                let semi_axis_1 = entity.number_arg(2)?;
                let semi_axis_2 = entity.number_arg(3)?;
                Ok(CurveGeometry::Ellipse {
                    frame: self.parse_placement(placement)?,
                    semi_axis_1,
                    semi_axis_2,
                })
            }
            "SURFACE_CURVE" | "INTERSECTION_CURVE" | "SEAM_CURVE" | "TRIMMED_CURVE" => {
                let base = entity.ref_arg(1).ok_or_else(|| {
                    StepOrientationError::Parse(format!(
                        "{} #{curve_id} has no base curve",
                        entity.kind
                    ))
                })?;
                self.resolve_curve(base)
            }
            other => Err(StepOrientationError::Unsupported(format!(
                "edge curve {other} (#{curve_id})"
            ))),
        }
    }

    fn sample_edge(&mut self, edge_id: u32) -> Result<Vec<Vec3>, StepOrientationError> {
        if let Some(samples) = self.edges.get(&edge_id) {
            return Ok(samples.clone());
        }
        let edge = self.entity(edge_id)?.clone();
        if edge.kind != "EDGE_CURVE" {
            return Err(StepOrientationError::InvalidTopology(format!(
                "entity #{edge_id} is {}, expected EDGE_CURVE",
                edge.kind
            )));
        }
        let start_vertex = edge.ref_arg(1).ok_or_else(|| {
            StepOrientationError::InvalidTopology(format!("EDGE_CURVE #{edge_id} has no start"))
        })?;
        let end_vertex = edge.ref_arg(2).ok_or_else(|| {
            StepOrientationError::InvalidTopology(format!("EDGE_CURVE #{edge_id} has no end"))
        })?;
        let curve_ref = edge.ref_arg(3).ok_or_else(|| {
            StepOrientationError::InvalidTopology(format!("EDGE_CURVE #{edge_id} has no curve"))
        })?;
        let same_sense = edge.bool_arg(4)?;
        let start = self.vertex_point(start_vertex)?;
        let end = self.vertex_point(end_vertex)?;
        let curve = self.resolve_curve(curve_ref)?;
        let samples = match curve {
            CurveGeometry::Line => vec![start, end],
            CurveGeometry::Circle { frame, radius } => sample_conic_edge(
                start,
                end,
                frame,
                radius,
                radius,
                same_sense,
                |angle, frame| {
                    let (sin, cos) = angle.sin_cos();
                    frame
                        .origin
                        .add(frame.x.scale(radius * cos).add(frame.y.scale(radius * sin)))
                },
            ),
            CurveGeometry::Ellipse {
                frame,
                semi_axis_1,
                semi_axis_2,
            } => sample_conic_edge(
                start,
                end,
                frame,
                semi_axis_1,
                semi_axis_2,
                same_sense,
                |angle, frame| {
                    let (sin, cos) = angle.sin_cos();
                    frame.origin.add(
                        frame
                            .x
                            .scale(semi_axis_1 * cos)
                            .add(frame.y.scale(semi_axis_2 * sin)),
                    )
                },
            ),
        };
        self.edges.insert(edge_id, samples.clone());
        Ok(samples)
    }

    fn audit_face(
        &mut self,
        face_id: u32,
        edge_uses: &mut BTreeMap<u32, (usize, usize)>,
    ) -> Result<(f64, usize), StepOrientationError> {
        let face = self.entity(face_id)?.clone();
        if face.kind != "ADVANCED_FACE" {
            return Err(StepOrientationError::Unsupported(format!(
                "shell face entity {} (#{face_id})",
                face.kind
            )));
        }
        let bound_ids = face.ref_list_arg(1)?;
        let surface_id = face.ref_arg(2).ok_or_else(|| {
            StepOrientationError::InvalidTopology(format!(
                "ADVANCED_FACE #{face_id} has no surface"
            ))
        })?;
        let same_sense = face.bool_arg(3)?;
        let surface = self.parse_surface(surface_id)?;
        let face_sign = if same_sense { 1.0 } else { -1.0 } * surface.natural_sign();
        let mut loops = Vec::new();
        let mut full_surface = bound_ids.is_empty();
        for bound_id in &bound_ids {
            let bound = self.entity(*bound_id)?.clone();
            if bound.kind != "FACE_OUTER_BOUND" && bound.kind != "FACE_BOUND" {
                return Err(StepOrientationError::Unsupported(format!(
                    "face bound entity {} (#{bound_id})",
                    bound.kind
                )));
            }
            let loop_ref = bound.ref_arg(1).ok_or_else(|| {
                StepOrientationError::InvalidTopology(format!(
                    "{} #{bound_id} has no loop",
                    bound.kind
                ))
            })?;
            let bound_orientation = bound.bool_arg(2)?;
            let loop_entity = self.entity(loop_ref)?.clone();
            match loop_entity.kind.as_str() {
                "VERTEX_LOOP" => {
                    full_surface = true;
                }
                "EDGE_LOOP" => {
                    let oriented_edge_ids = loop_entity.ref_list_arg(1)?;
                    let mut points: Vec<Vec3> = Vec::new();
                    for oriented_edge_id in oriented_edge_ids {
                        let oriented = self.entity(oriented_edge_id)?.clone();
                        if oriented.kind != "ORIENTED_EDGE" {
                            return Err(StepOrientationError::InvalidTopology(format!(
                                "entity #{oriented_edge_id} is {}, expected ORIENTED_EDGE",
                                oriented.kind
                            )));
                        }
                        let edge_ref = oriented.ref_arg(3).ok_or_else(|| {
                            StepOrientationError::InvalidTopology(format!(
                                "ORIENTED_EDGE #{oriented_edge_id} has no edge element"
                            ))
                        })?;
                        let edge_orientation = oriented.bool_arg(4)?;
                        let effective_forward = edge_orientation == bound_orientation;
                        let usage = edge_uses.entry(edge_ref).or_insert((0, 0));
                        if effective_forward {
                            usage.0 += 1;
                        } else {
                            usage.1 += 1;
                        }
                        let samples = self.sample_edge(edge_ref)?;
                        let mut segment: Vec<Vec3> = if edge_orientation {
                            samples
                        } else {
                            samples.into_iter().rev().collect()
                        };
                        if let Some(last) = points.last().copied()
                            && let Some(first) = segment.first().copied()
                            && last.distance(first) <= 1.0e-7 * 1.0
                        {
                            segment.remove(0);
                        }
                        points.extend(segment);
                    }
                    if points.len() >= 2 && points[0].distance(points[points.len() - 1]) <= 1.0e-7 {
                        points.pop();
                    }
                    if !bound_orientation {
                        points.reverse();
                    }
                    if points.len() < 2 {
                        return Err(StepOrientationError::InvalidTopology(format!(
                            "EDGE_LOOP #{loop_ref} has fewer than two distinct points"
                        )));
                    }
                    loops.push(points);
                }
                other => {
                    return Err(StepOrientationError::Unsupported(format!(
                        "face loop {other} (#{loop_ref})"
                    )));
                }
            }
        }
        if full_surface && !loops.is_empty() {
            return Err(StepOrientationError::InvalidTopology(format!(
                "ADVANCED_FACE #{face_id} mixes VERTEX_LOOP and EDGE_LOOP bounds"
            )));
        }
        let volume = if full_surface {
            let natural = surface.full_surface_volume().ok_or_else(|| {
                StepOrientationError::Unsupported(format!(
                    "closed full-surface face for non-closed surface on ADVANCED_FACE #{face_id}"
                ))
            })?;
            face_sign * natural
        } else {
            self.face_loop_volume(face_id, &surface, &loops, face_sign)?
        };
        Ok((volume, bound_ids.len()))
    }

    fn map_loop(
        &self,
        surface: &AnalyticSurface,
        face_id: u32,
        points: &[Vec3],
    ) -> Result<MappedLoop, StepOrientationError> {
        let mut raw = Vec::with_capacity(points.len());
        for point in points {
            let uv = surface.inverse(*point).ok_or_else(|| {
                StepOrientationError::InvalidTopology(format!(
                    "ADVANCED_FACE #{face_id} boundary point cannot be parameterized on its surface"
                ))
            })?;
            raw.push(uv);
        }
        if raw.len() < 2 {
            return Err(StepOrientationError::InvalidTopology(format!(
                "ADVANCED_FACE #{face_id} boundary loop has fewer than two points"
            )));
        }
        let periodic_u = surface.periodic_u();
        let periodic_v = surface.periodic_v();
        let mut uv = Vec::with_capacity(raw.len());
        let mut prev_u = raw[0].0;
        let mut prev_v = raw[0].1;
        let u_start = prev_u;
        let v_start = prev_v;
        for (index, &(raw_u, raw_v)) in raw.iter().enumerate() {
            let (u, v) = if index == 0 {
                (raw_u, raw_v)
            } else {
                let next_u = if periodic_u {
                    raw_u + TAU * ((prev_u - raw_u) / TAU).round()
                } else {
                    raw_u
                };
                let next_v = if periodic_v {
                    raw_v + TAU * ((prev_v - raw_v) / TAU).round()
                } else {
                    raw_v
                };
                (next_u, next_v)
            };
            prev_u = u;
            prev_v = v;
            uv.push((u, v));
        }
        let close_u = if periodic_u {
            raw[0].0 + TAU * ((prev_u - raw[0].0) / TAU).round()
        } else {
            raw[0].0
        };
        let close_v = if periodic_v {
            raw[0].1 + TAU * ((prev_v - raw[0].1) / TAU).round()
        } else {
            raw[0].1
        };
        let k_u = ((close_u - u_start) / TAU).round() as i32;
        let k_v = ((close_v - v_start) / TAU).round() as i32;
        let signed_area = polygon_signed_area(&uv);
        Ok(MappedLoop {
            uv,
            k_u,
            k_v,
            signed_area,
        })
    }

    fn face_loop_volume(
        &mut self,
        _face_id: u32,
        surface: &AnalyticSurface,
        loops: &[Vec<Vec3>],
        sign: f64,
    ) -> Result<f64, StepOrientationError> {
        let mapped: Vec<MappedLoop> = loops
            .iter()
            .map(|points| self.map_loop(surface, _face_id, points))
            .collect::<Result<_, _>>()?;
        if mapped.iter().any(|loop_info| loop_info.k_v != 0) {
            return Err(StepOrientationError::Unsupported(format!(
                "closed loop winding in the toroidal minor parameter on ADVANCED_FACE #{_face_id}"
            )));
        }
        if mapped.iter().all(|loop_info| loop_info.k_u == 0) {
            self.contractible_loop_volume(surface, &mapped, sign, _face_id)
        } else if mapped.iter().all(|loop_info| loop_info.k_u.abs() == 1) {
            self.periodic_loop_volume(surface, &mapped, sign, _face_id)
        } else {
            let windings: Vec<i32> = mapped.iter().map(|loop_info| loop_info.k_u).collect();
            Err(StepOrientationError::Unsupported(format!(
                "mixed contractible and periodic boundary loops {windings:?} on ADVANCED_FACE #{_face_id}"
            )))
        }
    }

    fn contractible_loop_volume(
        &mut self,
        surface: &AnalyticSurface,
        loops: &[MappedLoop],
        sign: f64,
        face_id: u32,
    ) -> Result<f64, StepOrientationError> {
        if let Some(full_surface_volume) = surface.full_surface_volume() {
            // On a closed sphere/torus a face with only negative loops is the
            // full surface minus several cap/disk holes, e.g. an exposed ball
            // patch from a union with two overlapping neighbors removed.
            let mut has_positive = false;
            for loop_info in loops {
                let area = loop_info.signed_area;
                if area.abs() <= 1.0e-16 {
                    return Err(StepOrientationError::InvalidTopology(format!(
                        "ADVANCED_FACE #{face_id} has a zero-area parameter-space loop"
                    )));
                }
                has_positive |= (area > 0.0) == (sign > 0.0);
            }
            let mut natural_volume = if has_positive {
                0.0
            } else {
                full_surface_volume
            };
            for loop_info in loops {
                let area = loop_info.signed_area;
                let integral = integrate_uv_polygon(surface, &loop_info.uv, area > 0.0)?;
                if (area > 0.0) == (sign > 0.0) {
                    natural_volume += integral;
                } else {
                    natural_volume -= integral;
                }
            }
            return Ok(sign * natural_volume);
        }
        let mut outer_flags = Vec::with_capacity(loops.len());
        for (index, loop_info) in loops.iter().enumerate() {
            let probe = loop_info.uv[0];
            let containing = loops
                .iter()
                .enumerate()
                .filter(|(other_index, other)| {
                    *other_index != index && point_in_polygon(probe, &other.uv)
                })
                .count();
            outer_flags.push(containing.is_multiple_of(2));
        }
        let mut natural_volume = 0.0_f64;
        for (loop_info, is_outer) in loops.iter().zip(outer_flags) {
            let area = loop_info.signed_area;
            if area.abs() <= 1.0e-16 {
                return Err(StepOrientationError::InvalidTopology(format!(
                    "ADVANCED_FACE #{face_id} has a zero-area parameter-space loop"
                )));
            }
            let expected_positive = if is_outer { sign > 0.0 } else { sign < 0.0 };
            if (area > 0.0) != expected_positive {
                return Err(StepOrientationError::OrientationInconsistent(format!(
                    "ADVANCED_FACE #{face_id} loop orientation sign disagrees with same_sense and bound flags"
                )));
            }
            let integral = integrate_uv_polygon(surface, &loop_info.uv, area > 0.0)?;
            if is_outer {
                natural_volume += integral;
            } else {
                natural_volume -= integral;
            }
        }
        Ok(sign * natural_volume)
    }

    fn periodic_loop_volume(
        &mut self,
        surface: &AnalyticSurface,
        loops: &[MappedLoop],
        sign: f64,
        face_id: u32,
    ) -> Result<f64, StepOrientationError> {
        if loops.len() == 1 {
            let loop_info = &loops[0];
            if !matches!(surface, AnalyticSurface::Sphere { .. }) {
                return Err(StepOrientationError::Unsupported(format!(
                    "single periodic boundary loop on non-spherical surface at ADVANCED_FACE #{face_id}"
                )));
            }
            let boundary = LoopFunction::new(loop_info)?;
            let side_up = f64::from(loop_info.k_u) * sign > 0.0;
            let natural_volume = integrate_polar_cap(surface, &boundary, side_up);
            return Ok(sign * natural_volume);
        }
        if loops.len() != 2 {
            return Err(StepOrientationError::Unsupported(format!(
                "periodic boundary configuration with {} loops on ADVANCED_FACE #{face_id}",
                loops.len()
            )));
        }
        let mut lower = None;
        let mut upper = None;
        for loop_info in loops {
            let boundary = LoopFunction::new(loop_info)?;
            if f64::from(loop_info.k_u) * sign > 0.0 {
                if lower.replace(boundary).is_some() {
                    return Err(StepOrientationError::OrientationInconsistent(format!(
                        "ADVANCED_FACE #{face_id} has two lower periodic boundary loops"
                    )));
                }
            } else if upper.replace(boundary).is_some() {
                return Err(StepOrientationError::OrientationInconsistent(format!(
                    "ADVANCED_FACE #{face_id} has two upper periodic boundary loops"
                )));
            }
        }
        let (Some(lower), Some(upper)) = (lower, upper) else {
            return Err(StepOrientationError::OrientationInconsistent(format!(
                "ADVANCED_FACE #{face_id} periodic boundary loops do not have opposite winding"
            )));
        };
        let natural_volume = integrate_periodic_band(surface, &lower, &upper)?;
        Ok(sign * natural_volume)
    }
}

enum CurveGeometry {
    Line,
    Circle {
        frame: Frame,
        radius: f64,
    },
    Ellipse {
        frame: Frame,
        semi_axis_1: f64,
        semi_axis_2: f64,
    },
}

fn sample_conic_edge(
    start: Vec3,
    end: Vec3,
    frame: Frame,
    _semi_axis_1: f64,
    _semi_axis_2: f64,
    same_sense: bool,
    sample: impl Fn(f64, Frame) -> Vec3,
) -> Vec<Vec3> {
    let offset_start = start.sub(frame.origin);
    let offset_end = end.sub(frame.origin);
    let start_angle = if _semi_axis_1 == _semi_axis_2 {
        offset_start.dot(frame.y).atan2(offset_start.dot(frame.x))
    } else {
        (offset_start.dot(frame.y) / _semi_axis_2).atan2(offset_start.dot(frame.x) / _semi_axis_1)
    };
    let end_angle = if _semi_axis_1 == _semi_axis_2 {
        offset_end.dot(frame.y).atan2(offset_end.dot(frame.x))
    } else {
        (offset_end.dot(frame.y) / _semi_axis_2).atan2(offset_end.dot(frame.x) / _semi_axis_1)
    };
    let mut delta = if same_sense {
        (end_angle - start_angle).rem_euclid(TAU)
    } else {
        -((start_angle - end_angle).rem_euclid(TAU))
    };
    if delta.abs() <= 1.0e-10 {
        delta = if same_sense { TAU } else { -TAU };
    }
    let count = ((delta.abs() / TAU * 96.0).ceil() as usize).max(4);
    let mut points = Vec::with_capacity(count + 1);
    for index in 0..=count {
        let ratio = index as f64 / count as f64;
        let angle = start_angle + delta * ratio;
        points.push(sample(angle, frame));
    }
    points[0] = start;
    points[count] = end;
    points
}

fn polygon_signed_area(points: &[(f64, f64)]) -> f64 {
    if points.len() < 3 {
        return 0.0;
    }
    let mut area = 0.0_f64;
    for index in 0..points.len() {
        let (x0, y0) = points[index];
        let (x1, y1) = points[(index + 1) % points.len()];
        area += x0 * y1 - x1 * y0;
    }
    0.5 * area
}

fn point_in_polygon(point: (f64, f64), polygon: &[(f64, f64)]) -> bool {
    let mut inside = false;
    let count = polygon.len();
    for index in 0..count {
        let (x0, y0) = polygon[index];
        let (x1, y1) = polygon[(index + 1) % count];
        if (y0 > point.1) != (y1 > point.1) {
            let intersection = x0 + (point.1 - y0) * (x1 - x0) / (y1 - y0);
            if point.0 < intersection {
                inside = !inside;
            }
        }
    }
    inside
}

fn integrate_uv_polygon(
    surface: &AnalyticSurface,
    uv: &[(f64, f64)],
    positive_orientation: bool,
) -> Result<f64, StepOrientationError> {
    let mut points = deduplicate_polygon(uv);
    if !positive_orientation {
        points.reverse();
    }
    let triangles = triangulate_polygon(&points)?;
    let mut integral = 0.0_f64;
    for triangle in triangles {
        let p0 = points[triangle[0]];
        let p1 = points[triangle[1]];
        let p2 = points[triangle[2]];
        integral += integrate_uv_triangle(surface, p0, p1, p2, 0);
    }
    Ok(integral)
}

fn deduplicate_polygon(uv: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut points = Vec::with_capacity(uv.len());
    for &point in uv {
        if points.last().is_none_or(|previous: &(f64, f64)| {
            (previous.0 - point.0).hypot(previous.1 - point.1) > 1.0e-12
        }) {
            points.push(point);
        }
    }
    if points.len() > 1
        && (points[0].0 - points[points.len() - 1].0)
            .hypot(points[0].1 - points[points.len() - 1].1)
            <= 1.0e-12
    {
        points.pop();
    }
    points
}

fn triangulate_polygon(points: &[(f64, f64)]) -> Result<Vec<[usize; 3]>, StepOrientationError> {
    if points.len() < 3 {
        return Err(StepOrientationError::InvalidTopology(
            "parameter-space polygon has fewer than three vertices".to_owned(),
        ));
    }
    let mut indices: Vec<usize> = (0..points.len()).collect();
    let mut triangles = Vec::with_capacity(points.len() - 2);
    let mut guard = 0usize;
    while indices.len() > 3 {
        guard += 1;
        if guard > points.len() * points.len() + 64 {
            return Err(StepOrientationError::InvalidTopology(
                "parameter-space polygon could not be triangulated".to_owned(),
            ));
        }
        let count = indices.len();
        let mut clipped = false;
        for position in 0..count {
            let prev = indices[(position + count - 1) % count];
            let current = indices[position];
            let next = indices[(position + 1) % count];
            let a = points[prev];
            let b = points[current];
            let c = points[next];
            let cross = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
            if cross <= 1.0e-14 {
                continue;
            }
            let contains = indices.iter().any(|&other| {
                other != prev
                    && other != current
                    && other != next
                    && point_in_triangle(points[other], a, b, c, 1.0e-12)
            });
            if !contains {
                triangles.push([prev, current, next]);
                indices.remove(position);
                clipped = true;
                break;
            }
        }
        if !clipped {
            let mut removed = false;
            for position in 0..count {
                let prev = indices[(position + count - 1) % count];
                let current = indices[position];
                let next = indices[(position + 1) % count];
                let a = points[prev];
                let b = points[current];
                let c = points[next];
                let cross = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
                if cross.abs() <= 1.0e-12 {
                    indices.remove(position);
                    removed = true;
                    break;
                }
            }
            if !removed {
                return Err(StepOrientationError::InvalidTopology(
                    "parameter-space polygon is self-intersecting or degenerate".to_owned(),
                ));
            }
        }
    }
    if indices.len() == 3 {
        triangles.push([indices[0], indices[1], indices[2]]);
    }
    Ok(triangles)
}

fn point_in_triangle(
    point: (f64, f64),
    a: (f64, f64),
    b: (f64, f64),
    c: (f64, f64),
    epsilon: f64,
) -> bool {
    let sign = |p0: (f64, f64), p1: (f64, f64)| {
        (p1.0 - p0.0) * (point.1 - p0.1) - (p1.1 - p0.1) * (point.0 - p0.0)
    };
    let d0 = sign(a, b);
    let d1 = sign(b, c);
    let d2 = sign(c, a);
    (d0 >= -epsilon && d1 >= -epsilon && d2 >= -epsilon)
        || (d0 <= epsilon && d1 <= epsilon && d2 <= epsilon)
}

fn surface_integrand(surface: &AnalyticSurface, u: f64, v: f64) -> f64 {
    let point = surface.point(u, v);
    let normal_area = surface.normal_area(u, v);
    point.dot(normal_area) / 3.0
}

fn integrate_uv_triangle(
    surface: &AnalyticSurface,
    p0: (f64, f64),
    p1: (f64, f64),
    p2: (f64, f64),
    depth: usize,
) -> f64 {
    let du = (p1.0 - p0.0)
        .abs()
        .max((p2.0 - p0.0).abs())
        .max((p2.0 - p1.0).abs());
    let dv = (p1.1 - p0.1)
        .abs()
        .max((p2.1 - p0.1).abs())
        .max((p2.1 - p1.1).abs());
    if !surface.is_linear() && depth < 4 && du.max(dv) > 0.35 {
        let m01 = (0.5 * (p0.0 + p1.0), 0.5 * (p0.1 + p1.1));
        let m12 = (0.5 * (p1.0 + p2.0), 0.5 * (p1.1 + p2.1));
        let m20 = (0.5 * (p2.0 + p0.0), 0.5 * (p2.1 + p0.1));
        return integrate_uv_triangle(surface, p0, m01, m20, depth + 1)
            + integrate_uv_triangle(surface, m01, p1, m12, depth + 1)
            + integrate_uv_triangle(surface, m20, m12, p2, depth + 1)
            + integrate_uv_triangle(surface, m01, m12, m20, depth + 1);
    }
    let area = 0.5 * ((p1.0 - p0.0) * (p2.1 - p0.1) - (p1.1 - p0.1) * (p2.0 - p0.0));
    let barycentric = [
        ((2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0), 1.0 / 3.0),
        ((1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0), 1.0 / 3.0),
        ((1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0), 1.0 / 3.0),
    ];
    let mut value = 0.0_f64;
    for ((wa, wb, wc), weight) in barycentric {
        let u = wa * p0.0 + wb * p1.0 + wc * p2.0;
        let v = wa * p0.1 + wb * p1.1 + wc * p2.1;
        value += weight * surface_integrand(surface, u, v);
    }
    area * value
}

const GAUSS_NODES: [f64; 8] = [
    -0.960_289_856_497_536_3,
    -0.796_666_477_413_626_7,
    -0.525_532_409_916_329,
    -0.183_434_642_495_649_8,
    0.183_434_642_495_649_8,
    0.525_532_409_916_329,
    0.796_666_477_413_626_7,
    0.960_289_856_497_536_3,
];
const GAUSS_WEIGHTS: [f64; 8] = [
    0.101_228_536_290_376_3,
    0.222_381_034_453_374_5,
    0.313_706_645_877_887_3,
    0.362_683_783_378_362,
    0.362_683_783_378_362,
    0.313_706_645_877_887_3,
    0.222_381_034_453_374_5,
    0.101_228_536_290_376_3,
];
const GAUSS_REDUCTION_CHUNK: usize = 64;

// INVARIANT (WHY): Floating-point quadrature reductions must be bit-identical
// across repeated audits and thread counts, so fixed chunked reduction is used
// instead of an order-sensitive iterator fold. Guarded by
// `periodic_band_quadrature_matches_analytic_torus_volume`.
fn deterministic_sum<I>(values: I) -> f64
where
    I: IntoIterator<Item = f64>,
{
    let mut chunks = Vec::new();
    let mut iter = values.into_iter();
    loop {
        let mut chunk = [0.0_f64; GAUSS_REDUCTION_CHUNK];
        let mut len = 0_usize;
        for slot in &mut chunk {
            match iter.next() {
                Some(value) => {
                    *slot = value;
                    len += 1;
                }
                None => break,
            }
        }
        if len == 0 {
            break;
        }
        let mut sum = 0.0_f64;
        for value in &chunk[..len] {
            sum += *value;
        }
        chunks.push(sum);
        if len < GAUSS_REDUCTION_CHUNK {
            break;
        }
    }
    while chunks.len() > 1 {
        let mut merged = Vec::new();
        let mut index = 0_usize;
        while index < chunks.len() {
            if index + 1 < chunks.len() {
                merged.push(chunks[index] + chunks[index + 1]);
            } else {
                merged.push(chunks[index]);
            }
            index += 2;
        }
        chunks = merged;
    }
    let mut total = 0.0_f64;
    for value in chunks {
        total += value;
    }
    total
}

fn integrate_interval(surface: &AnalyticSurface, u: f64, v0: f64, v1: f64) -> f64 {
    let mid = 0.5 * (v0 + v1);
    let half = 0.5 * (v1 - v0);
    let sum = deterministic_sum(
        GAUSS_NODES
            .iter()
            .zip(GAUSS_WEIGHTS.iter())
            .map(|(&node, &weight)| weight * surface_integrand(surface, u, mid + half * node)),
    );
    sum * half
}

fn integrate_polar_cap(surface: &AnalyticSurface, boundary: &LoopFunction, side_up: bool) -> f64 {
    const U_STEPS: usize = 40;
    let step = TAU / U_STEPS as f64;
    let contributions: Vec<f64> = (0..U_STEPS)
        .map(|index| {
            let u = (index as f64 + 0.5) * step;
            let v_loop = boundary.eval(u).clamp(-FRAC_PI_2, FRAC_PI_2);
            let (v0, v1) = if side_up {
                (v_loop, FRAC_PI_2)
            } else {
                (-FRAC_PI_2, v_loop)
            };
            if v1 > v0 {
                integrate_interval(surface, u, v0, v1) * step
            } else {
                0.0
            }
        })
        .collect();
    deterministic_sum(contributions)
}

// INVARIANT (WHY): Periodic torus/revolution band faces need Gauss-Legendre
// quadrature accurate to below 1e-8 relative error across both ring and horn
// torus parameter spans of length pi; the previous 4-point rule had a 3.56e-4
// quadrature bias on horn tori. Guarded by
// `periodic_band_quadrature_matches_analytic_torus_volume`.
fn integrate_periodic_band(
    surface: &AnalyticSurface,
    lower: &LoopFunction,
    upper: &LoopFunction,
) -> Result<f64, StepOrientationError> {
    const U_STEPS: usize = 48;
    let step = TAU / U_STEPS as f64;
    let mut contributions = Vec::with_capacity(U_STEPS);
    let periodic_v = surface.periodic_v();
    for index in 0..U_STEPS {
        let u = (index as f64 + 0.5) * step;
        let v_lower = lower.eval(u);
        let mut v_upper = upper.eval(u);
        if periodic_v {
            let span = (v_upper - v_lower).rem_euclid(TAU);
            if span <= 1.0e-9 || span >= TAU - 1.0e-9 {
                return Err(StepOrientationError::OrientationInconsistent(
                    "periodic toroidal face has degenerate boundary span".to_owned(),
                ));
            }
            v_upper = v_lower + span;
        } else if v_upper <= v_lower {
            return Err(StepOrientationError::OrientationInconsistent(
                "periodic face boundary loops are reversed in the surface parameter".to_owned(),
            ));
        }
        contributions.push(integrate_interval(surface, u, v_lower, v_upper) * step);
    }
    Ok(deterministic_sum(contributions))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn torus_surface(major: f64, minor: f64) -> AnalyticSurface {
        AnalyticSurface::Torus {
            frame: Frame {
                origin: Vec3::new(0.0, 0.0, 0.0),
                x: Vec3::new(1.0, 0.0, 0.0),
                y: Vec3::new(0.0, 1.0, 0.0),
                z: Vec3::new(0.0, 0.0, 1.0),
            },
            major,
            minor,
        }
    }

    fn latitude_loop(v: f64) -> LoopFunction {
        let sampled: usize = 96;
        let uv: Vec<(f64, f64)> = (0..sampled)
            .map(|index| (TAU * index as f64 / sampled as f64, v))
            .collect();
        let mapped = MappedLoop {
            uv,
            k_u: 1,
            k_v: 0,
            signed_area: TAU,
        };
        match LoopFunction::new(&mapped) {
            Ok(loop_function) => loop_function,
            Err(error) => panic!("latitude loop construction failed: {error}"),
        }
    }

    // INVARIANT (WHY): Independent STEP volume auditing must integrate the
    // analytic torus surface with quadrature error below 1e-8 relative for both
    // ring (R > r) and horn (R == r) regimes on pi-length periodic bands.
    // Guarded by periodic_band_quadrature_matches_analytic_torus_volume.
    /// WHAT: Integrates complementary periodic bands of an origin-centered
    /// analytic torus for ring `(R=10, r=2)` and horn `(R=3, r=3)` regimes and
    /// compares the summed band volumes with `2*pi^2*R*r^2`.
    /// WHY: The C1c STEP writer represents closed toroidal faces as periodic
    /// bands; the independent orientation audit must recover the analytic
    /// torus volume without quadrature bias.
    /// ROOT CAUSE: The previous 4-point Gauss rule over a pi-length band
    /// produced a 3.56e-4 relative volume error on the horn torus despite
    /// exact STEP geometry.
    /// INVARIANT: For both ring and horn tori the summed band volume matches
    /// `2*pi^2*R*r^2` with relative error strictly below `1e-8`, using
    /// deterministic reduction.
    /// GENERALIZATION: Applies to all periodic band spans of length pi on
    /// analytic torus and revolved surfaces, independent of radius regime,
    /// sample orientation, or thread count.
    #[test]
    fn periodic_band_quadrature_matches_analytic_torus_volume() {
        for (label, major, minor) in [("ring", 10.0_f64, 2.0_f64), ("horn", 3.0, 3.0)] {
            let surface = torus_surface(major, minor);
            let outer = match integrate_periodic_band(
                &surface,
                &latitude_loop(-FRAC_PI_2),
                &latitude_loop(FRAC_PI_2),
            ) {
                Ok(volume) => volume,
                Err(error) => panic!("{label} outer band failed: {error}"),
            };
            let inner = match integrate_periodic_band(
                &surface,
                &latitude_loop(FRAC_PI_2),
                &latitude_loop(3.0 * FRAC_PI_2),
            ) {
                Ok(volume) => volume,
                Err(error) => panic!("{label} inner band failed: {error}"),
            };
            let measured = outer + inner;
            let expected = 2.0 * PI * PI * major * minor * minor;
            let relative_error = (measured - expected).abs() / expected;
            assert!(
                relative_error < 1.0e-8,
                "{label} torus R={major} r={minor}: measured {measured:.12} vs analytic {expected:.12}, rel_err {relative_error:.3e}"
            );
        }
    }
}
