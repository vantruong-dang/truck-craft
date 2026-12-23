//! Deterministic parameterized family matrix and holdout probes.
//!
//! Each family splits fixed public probes from a fixed-seed holdout set and
//! routes every point through `audit_fail_closed_sweep`: an explicit `Err` is
//! valid fail-closed output, while `Ok` must match the analytic measures at
//! 1e-6 with positive signed volume and a clean antipodal GWN report.

use super::super::check::{PLANAR_TOL, cuboid, describe_error, sphere, unique_edges};
use super::suite_h::{open_cone_solid, planar_face_on_plane};
use super::suite_i::{v011_boolean_tolerance, v011_cylinder, v011_sphere};
use crate::check::{
    boolean_and as and, boolean_difference as difference, solid_boundary_candidate,
};
use crate::{BenchCase, Suite};
use std::f64::consts::PI;
use std::fmt;
use std::result::Result;
use truck_craft_geometry::prelude::{InnerSpace, Point3, Vector3};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::shell_solid;
use truck_craft_topology::FaceId;
use truck_craft_verify::{
    BoundarySweepReport, STEP_MEASUREMENT_TOLERANCE, audit_fail_closed_sweep,
};

macro_rules! case {
    ($name:literal, $description:literal, $run:expr) => {
        BenchCase {
            id: concat!("matrix/", $name),
            suite: Suite::Matrix,
            description: $description,
            run: $run,
        }
    };
}

/// Returns the three parameterized matrix cases.
pub fn cases() -> Vec<BenchCase> {
    vec![
        case!(
            "boolean_slant_and_overlap",
            "parameterized slant-drill tilt/turn grid, fixed-seed holdouts and shallow sphere-lens overlap sweep",
            boolean_slant_and_overlap
        ),
        case!(
            "shell_offset_boundaries",
            "parameterized shell offset sweep on boxes, L-block, hole and revolved shapes through 1.01x limit",
            shell_offset_boundaries
        ),
        case!(
            "fillet_radius_boundaries",
            "parameterized fillet radius sweep on one edge, three unequal edges, twelve edges and an L-block",
            fillet_radius_boundaries
        ),
    ]
}

const HOLDOUT_SEED: u64 = 0x4d41_5452_4958_3031;

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1_u64 << 53) as f64
    }
}

#[derive(Clone, Copy, Debug)]
enum BooleanProbe {
    Slant {
        tilt_deg: f64,
        turn_deg: f64,
        radius: f64,
    },
    Lens {
        penetration: f64,
    },
}

impl fmt::Display for BooleanProbe {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Slant {
                tilt_deg,
                turn_deg,
                radius,
            } => write!(
                formatter,
                "slant(tilt={tilt_deg:.5},turn={turn_deg:.5},r={radius:.9})"
            ),
            Self::Lens { penetration } => write!(formatter, "lens(penetration={penetration:.9e})"),
        }
    }
}

const MATRIX_RADIUS: f64 = 1.926_118_566;
const LENS_OUTER_RADIUS: f64 = 5.511;
const LENS_INNER_RADIUS: f64 = 3.317;

fn boolean_public_probes() -> Vec<BooleanProbe> {
    let mut probes = Vec::new();
    for tilt_deg in [0.0_f64, 18.0, 45.0] {
        for turn_deg in [0.0_f64, 37.0, 89.999_91, 90.0, 90.000_09] {
            probes.push(BooleanProbe::Slant {
                tilt_deg,
                turn_deg,
                radius: MATRIX_RADIUS,
            });
        }
    }
    let radius = LENS_OUTER_RADIUS;
    for penetration in [
        0.5 * radius,
        0.1 * radius,
        0.01 * radius,
        0.001 * radius,
        1.0e-4,
        1.0e-6,
    ] {
        probes.push(BooleanProbe::Lens { penetration });
    }
    probes
}

fn boolean_holdout_probes() -> Vec<BooleanProbe> {
    let mut rng = SplitMix64::new(HOLDOUT_SEED);
    (0..4)
        .map(|_| {
            let tilt_deg = 5.0 + rng.unit() * 40.0;
            let turn_deg = rng.unit() * 360.0;
            let tilt = tilt_deg.to_radians();
            let max_radius = (10.0 - 5.0 * tilt.tan()) * tilt.cos();
            let radius = (0.25 + 0.5 * rng.unit()) * max_radius.max(0.5);
            BooleanProbe::Slant {
                tilt_deg,
                turn_deg,
                radius,
            }
        })
        .collect()
}

fn lens_expected(penetration: f64) -> (f64, f64) {
    let distance = (LENS_OUTER_RADIUS + LENS_INNER_RADIUS - penetration).max(1.0e-12);
    let t = (distance * distance + LENS_OUTER_RADIUS * LENS_OUTER_RADIUS
        - LENS_INNER_RADIUS * LENS_INNER_RADIUS)
        / (2.0 * distance);
    let h1 = (LENS_OUTER_RADIUS - t).clamp(0.0, 2.0 * LENS_OUTER_RADIUS);
    let h2 = (LENS_INNER_RADIUS - (distance - t)).clamp(0.0, 2.0 * LENS_INNER_RADIUS);
    let volume = PI * h1 * h1 * (3.0 * LENS_OUTER_RADIUS - h1) / 3.0
        + PI * h2 * h2 * (3.0 * LENS_INNER_RADIUS - h2) / 3.0;
    let area = 2.0 * PI * LENS_OUTER_RADIUS * h1 + 2.0 * PI * LENS_INNER_RADIUS * h2;
    (volume, area)
}

fn slant_expected(radius: f64, tilt_deg: f64) -> (f64, f64) {
    let tilt = tilt_deg.to_radians();
    let (length, width, height) = (20.0, 20.0, 10.0);
    let cos_tilt = tilt.cos().max(1.0e-12);
    let volume = length * width * height - PI * radius * radius * height / cos_tilt;
    let area = 2.0 * (length * width + width * height + height * length)
        - 2.0 * PI * radius * radius / cos_tilt
        + 2.0 * PI * radius * height / cos_tilt;
    (volume, area)
}

fn boolean_probe_candidate(
    probe: BooleanProbe,
) -> Result<(truck_craft_verify::BoundaryCandidate, (f64, f64)), String> {
    match probe {
        BooleanProbe::Slant {
            tilt_deg,
            turn_deg,
            radius,
        } => {
            let block = cuboid([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]);
            let tilt = tilt_deg.to_radians();
            let turn = turn_deg.to_radians();
            let axis = [tilt.sin() * turn.cos(), tilt.sin() * turn.sin(), tilt.cos()];
            let height = 10.0_f64;
            let length =
                2.0 * ((height / 2.0 + radius * tilt.sin()) / tilt.cos().max(1.0e-12) + 1.0);
            let center = [10.0_f64, 10.0, height / 2.0];
            let origin = [
                center[0] - axis[0] * length / 2.0,
                center[1] - axis[1] * length / 2.0,
                center[2] - axis[2] * length / 2.0,
            ];
            let drill = v011_cylinder(origin, axis, radius, length)?;
            let tolerance = v011_boolean_tolerance(&block, &drill);
            let solid = difference(&block, &drill, tolerance).map_err(|error| {
                format!("slant drill {probe} refused: {}", describe_error(&error))
            })?;
            let expected = slant_expected(radius, tilt_deg);
            Ok(solid_boundary_candidate(&solid, expected))
        }
        BooleanProbe::Lens { penetration } => {
            let outer = v011_sphere([0.0, 0.0, 0.0], LENS_OUTER_RADIUS)?;
            let direction = Vector3::new(4.231, 3.467, 2.653).normalize();
            let distance = LENS_OUTER_RADIUS + LENS_INNER_RADIUS - penetration;
            let center = direction * distance;
            let inner = v011_sphere([center.x, center.y, center.z], LENS_INNER_RADIUS)?;
            let tolerance = v011_boolean_tolerance(&outer, &inner);
            let solid = and(&outer, &inner, tolerance)
                .map_err(|error| format!("lens {probe} refused: {}", describe_error(&error)))?;
            let expected = lens_expected(penetration);
            Ok(solid_boundary_candidate(&solid, expected))
        }
    }
}

fn boolean_probe_report(
    probes: &[BooleanProbe],
) -> Result<BoundarySweepReport<BooleanProbe>, String> {
    audit_fail_closed_sweep(probes, STEP_MEASUREMENT_TOLERANCE, boolean_probe_candidate)
}

fn boolean_slant_and_overlap() -> Result<(), String> {
    let mut probes = boolean_public_probes();
    probes.extend(boolean_holdout_probes());
    boolean_probe_report(&probes)?.into_result("matrix boolean slant and overlap")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShellShape {
    BoxOpenOne,
    BoxOpenOpposite,
    BoxOpenAdjacent,
    LBlock,
    Cylinder,
    Cone,
    Hemisphere,
    BoxWithHole,
}

impl fmt::Display for ShellShape {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::BoxOpenOne => "box-open-1",
            Self::BoxOpenOpposite => "box-open-2-opposite",
            Self::BoxOpenAdjacent => "box-open-2-adjacent",
            Self::LBlock => "l-block",
            Self::Cylinder => "cylinder",
            Self::Cone => "cone",
            Self::Hemisphere => "hemisphere",
            Self::BoxWithHole => "box-hole",
        };
        formatter.write_str(name)
    }
}

const SHELL_SHAPES: [ShellShape; 8] = [
    ShellShape::BoxOpenOne,
    ShellShape::BoxOpenOpposite,
    ShellShape::BoxOpenAdjacent,
    ShellShape::LBlock,
    ShellShape::Cylinder,
    ShellShape::Cone,
    ShellShape::Hemisphere,
    ShellShape::BoxWithHole,
];
const SHELL_RATIOS: [f64; 6] = [0.01, 0.25, 0.5, 0.99, 1.0, 1.01];

#[derive(Clone, Copy, Debug)]
struct ShellProbe {
    shape: ShellShape,
    ratio: f64,
}

impl fmt::Display for ShellProbe {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}(ratio={:.4})", self.shape, self.ratio)
    }
}

fn shell_public_probes() -> Vec<ShellProbe> {
    SHELL_SHAPES
        .into_iter()
        .flat_map(|shape| {
            SHELL_RATIOS
                .into_iter()
                .map(move |ratio| ShellProbe { shape, ratio })
        })
        .collect()
}

fn shell_holdout_probes() -> Vec<ShellProbe> {
    let mut rng = SplitMix64::new(HOLDOUT_SEED ^ 0x5348_454c_4c00_0001);
    (0..4)
        .map(|index| ShellProbe {
            shape: SHELL_SHAPES[(rng.next_u64() as usize + index) % SHELL_SHAPES.len()],
            ratio: 0.93 + 0.10 * rng.unit(),
        })
        .collect()
}

fn shell_limit(shape: ShellShape) -> f64 {
    match shape {
        ShellShape::BoxOpenOne | ShellShape::BoxOpenOpposite | ShellShape::BoxOpenAdjacent => 4.0,
        ShellShape::LBlock => 2.5,
        ShellShape::Cylinder => 5.0,
        ShellShape::Cone => 4.8,
        ShellShape::Hemisphere => 5.0,
        ShellShape::BoxWithHole => 7.0,
    }
}

fn shell_expected(probe: ShellProbe) -> (f64, f64) {
    let limit = shell_limit(probe.shape);
    let t = probe.ratio * limit;
    if probe.ratio >= 1.0 {
        return (f64::NAN, f64::NAN);
    }
    match probe.shape {
        ShellShape::BoxOpenOne => {
            let (a, b, c) = (10.0 - 2.0 * t, 8.0 - 2.0 * t, 6.0 - t);
            (480.0 - a * b * c, 376.0 + 2.0 * b * c + 2.0 * c * a)
        }
        ShellShape::BoxOpenOpposite => {
            let (a, b) = (10.0 - 2.0 * t, 8.0 - 2.0 * t);
            (
                480.0 - a * b * 6.0,
                216.0 + 2.0 * (a + b) * 6.0 + 2.0 * (80.0 - a * b),
            )
        }
        ShellShape::BoxOpenAdjacent => {
            let (a, b, c) = (10.0 - 2.0 * t, 8.0 - t, 6.0 - t);
            (480.0 - a * b * c, 376.0 + 2.0 * b * c)
        }
        ShellShape::LBlock => {
            let area_q = 175.0 - 65.0 * t + 4.0 * t * t;
            let height = 20.0 - 2.0 * t;
            let volume = 3500.0 - area_q * height;
            let rim = 300.0 - (15.0 - t) * height;
            let inside = (65.0 - 7.0 * t) * height + 2.0 * area_q;
            (volume, 1650.0 + rim + inside)
        }
        ShellShape::Cylinder => {
            let (radius, height) = (5.0, 10.0);
            let (inner_r, inner_h) = (radius - t, height - t);
            let volume = PI * radius * radius * height - PI * inner_r * inner_r * inner_h;
            let area = 2.0 * PI * radius * height
                + PI * radius * radius
                + PI * (radius * radius - inner_r * inner_r)
                + 2.0 * PI * inner_r * inner_h
                + PI * inner_r * inner_r;
            (volume, area)
        }
        ShellShape::Cone => {
            let (radius, height) = (6.0_f64, 8.0_f64);
            let slant = (radius * radius + height * height).sqrt();
            let cos_alpha = height / slant;
            let sin_alpha = radius / slant;
            let inner_r = radius - t / cos_alpha;
            let inner_h = height - t / sin_alpha;
            let inner_slant = (inner_r * inner_r + inner_h * inner_h).sqrt();
            let volume =
                PI * radius * radius * height / 3.0 - PI * inner_r * inner_r * inner_h / 3.0;
            let area = PI * radius * slant
                + PI * inner_r * inner_slant
                + PI * (radius * radius - inner_r * inner_r);
            (volume, area)
        }
        ShellShape::Hemisphere => {
            let radius = 5.0_f64;
            let height = radius;
            let inner = radius - t;
            let inner_height = (height - t).min(2.0 * inner);
            let volume = PI * height * height * (3.0 * radius - height) / 3.0
                - PI * inner_height * inner_height * (3.0 * inner - inner_height) / 3.0;
            let area = 2.0 * PI * radius * height
                + 2.0 * PI * inner * inner_height
                + PI * (height * (2.0 * radius - height)
                    - inner_height * (2.0 * inner - inner_height));
            (volume, area)
        }
        ShellShape::BoxWithHole => {
            let (length, width, height, hole_radius) = (60.0, 40.0, 20.0, 6.0);
            let outer_volume = length * width * height - PI * hole_radius * hole_radius * height;
            let inner_box = (length - 2.0 * t) * (width - 2.0 * t);
            let inner_hole = PI * (hole_radius + t) * (hole_radius + t);
            let inner_height = height - t;
            let volume = outer_volume - (inner_box - inner_hole) * inner_height;
            let top_rim =
                (length * width - PI * hole_radius * hole_radius) - (inner_box - inner_hole);
            let area = 2.0 * (length + width) * height
                + (length * width - PI * hole_radius * hole_radius)
                + 2.0 * PI * hole_radius * height
                + top_rim
                + 2.0 * ((length - 2.0 * t) + (width - 2.0 * t)) * inner_height
                + (inner_box - inner_hole)
                + 2.0 * PI * (hole_radius + t) * inner_height;
            (volume, area)
        }
    }
}

fn extruded_l_block() -> Result<Solid, String> {
    let points = [
        [0.0, 0.0],
        [20.0, 0.0],
        [20.0, 20.0],
        [15.0, 20.0],
        [15.0, 5.0],
        [0.0, 5.0],
    ];
    let vertices: Vec<Vertex> = points
        .iter()
        .map(|point| builder::vertex(Point3::new(point[0], point[1], 0.0)))
        .collect();
    let edges: Vec<Edge> = (0..vertices.len())
        .map(|index| builder::line(&vertices[index], &vertices[(index + 1) % vertices.len()]))
        .collect();
    let wire: Wire = Wire::from(edges);
    profile::solid_from_planar_profile(vec![wire], Vector3::new(0.0, 0.0, 20.0))
        .map_err(|error| format!("matrix l-block extrusion failed: {error}"))
}

fn box_with_through_hole() -> Result<Solid, String> {
    let block = cuboid([0.0, 0.0, 0.0], [60.0, 40.0, 20.0]);
    let drill = super::super::check::cylinder_z(30.0, 20.0, -1.0, 6.0, 22.0, 16)?;
    let tolerance = v011_boolean_tolerance(&block, &drill);
    difference(&block, &drill, tolerance)
        .map_err(|error| format!("matrix box-hole drill refused: {}", describe_error(&error)))
}

fn build_shell_shape(shape: ShellShape) -> Result<(Solid, Vec<FaceId<Surface>>), String> {
    match shape {
        ShellShape::BoxOpenOne => {
            let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
            let top = planar_face_on_plane(&block, "matrix box top", 2, 6.0)?;
            Ok((block, vec![top]))
        }
        ShellShape::BoxOpenOpposite => {
            let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
            let top = planar_face_on_plane(&block, "matrix box top", 2, 6.0)?;
            let bottom = planar_face_on_plane(&block, "matrix box bottom", 2, 0.0)?;
            Ok((block, vec![top, bottom]))
        }
        ShellShape::BoxOpenAdjacent => {
            let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
            let top = planar_face_on_plane(&block, "matrix box top", 2, 6.0)?;
            let front = planar_face_on_plane(&block, "matrix box front", 1, 0.0)?;
            Ok((block, vec![top, front]))
        }
        ShellShape::LBlock => {
            let block = extruded_l_block()?;
            let step = planar_face_on_plane(&block, "matrix l-block step", 1, 5.0)?;
            Ok((block, vec![step]))
        }
        ShellShape::Cylinder => {
            let cylinder = super::super::check::cylinder_z(0.0, 0.0, 0.0, 5.0, 10.0, 16)?;
            let top = planar_face_on_plane(&cylinder, "matrix cylinder top", 2, 10.0)?;
            Ok((cylinder, vec![top]))
        }
        ShellShape::Cone => {
            let cone = open_cone_solid(6.0, 8.0, 16)?;
            let base = planar_face_on_plane(&cone, "matrix cone base", 2, 0.0)?;
            Ok((cone, vec![base]))
        }
        ShellShape::Hemisphere => {
            let ball = sphere(Point3::origin(), 5.0, 16)?;
            let lower = cuboid([-6.0, -6.0, -6.0], [6.0, 6.0, 0.0]);
            let hemisphere = and(&ball, &lower, PLANAR_TOL).map_err(|error| {
                format!("matrix hemisphere cut refused: {}", describe_error(&error))
            })?;
            let flat = planar_face_on_plane(&hemisphere, "matrix hemisphere flat", 2, 0.0)?;
            Ok((hemisphere, vec![flat]))
        }
        ShellShape::BoxWithHole => {
            let block = box_with_through_hole()?;
            let top = planar_face_on_plane(&block, "matrix box-hole top", 2, 20.0)?;
            Ok((block, vec![top]))
        }
    }
}

fn shell_probe_candidate(
    probe: ShellProbe,
) -> Result<(truck_craft_verify::BoundaryCandidate, (f64, f64)), String> {
    let (source, open_faces) = build_shell_shape(probe.shape)?;
    let thickness = probe.ratio * shell_limit(probe.shape);
    let shelled = shell_solid(&source, &open_faces, thickness)
        .map_err(|error| format!("{probe}: shell_solid refused: {error}"))?;
    let expected = shell_expected(probe);
    Ok(solid_boundary_candidate(&shelled, expected))
}

fn shell_probe_report(probes: &[ShellProbe]) -> Result<BoundarySweepReport<ShellProbe>, String> {
    audit_fail_closed_sweep(probes, STEP_MEASUREMENT_TOLERANCE, shell_probe_candidate)
}

fn shell_offset_boundaries() -> Result<(), String> {
    let mut probes = shell_public_probes();
    probes.extend(shell_holdout_probes());
    shell_probe_report(&probes)?.into_result("matrix shell offset boundaries")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FilletShape {
    OneEdge,
    ThreeUnequal,
    AllTwelve,
    LBlock,
}

impl fmt::Display for FilletShape {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::OneEdge => "one-edge",
            Self::ThreeUnequal => "three-unequal",
            Self::AllTwelve => "all-twelve",
            Self::LBlock => "l-block",
        };
        formatter.write_str(name)
    }
}

const FILLET_SHAPES: [FilletShape; 4] = [
    FilletShape::OneEdge,
    FilletShape::ThreeUnequal,
    FilletShape::AllTwelve,
    FilletShape::LBlock,
];
const FILLET_RATIOS: [f64; 5] = [0.01, 0.25, 0.5, 0.99, 1.01];

#[derive(Clone, Copy, Debug)]
struct FilletProbe {
    shape: FilletShape,
    ratio: f64,
}

impl fmt::Display for FilletProbe {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}(ratio={:.4})", self.shape, self.ratio)
    }
}

fn fillet_public_probes() -> Vec<FilletProbe> {
    FILLET_SHAPES
        .into_iter()
        .flat_map(|shape| {
            FILLET_RATIOS
                .into_iter()
                .map(move |ratio| FilletProbe { shape, ratio })
        })
        .collect()
}

fn fillet_holdout_probes() -> Vec<FilletProbe> {
    let mut rng = SplitMix64::new(HOLDOUT_SEED ^ 0x4649_4c4c_4554_0001);
    (0..4)
        .map(|index| FilletProbe {
            shape: FILLET_SHAPES[(rng.next_u64() as usize + index) % FILLET_SHAPES.len()],
            ratio: 0.02 + 1.00 * rng.unit(),
        })
        .collect()
}

fn fillet_limit(shape: FilletShape) -> f64 {
    match shape {
        FilletShape::OneEdge | FilletShape::LBlock => 10.0,
        FilletShape::ThreeUnequal => 10.0 / 1.75,
        FilletShape::AllTwelve => 5.0,
    }
}

fn fillet_expected(probe: FilletProbe) -> (f64, f64) {
    let r = probe.ratio * fillet_limit(probe.shape);
    let corner_removed = r * r * (1.0 - PI / 4.0);
    let curved_strip = r * (2.0 - PI / 2.0);
    match probe.shape {
        FilletShape::OneEdge => {
            if probe.ratio > 1.0 {
                return (f64::NAN, f64::NAN);
            }
            (
                1000.0 - 10.0 * corner_removed,
                600.0 - 10.0 * curved_strip - 2.0 * corner_removed,
            )
        }
        FilletShape::ThreeUnequal => {
            if probe.ratio > 1.0 {
                return (f64::NAN, f64::NAN);
            }
            let radii = [0.5 * r, 0.75 * r, r];
            let sum_sq: f64 = radii.iter().map(|value| value * value).sum();
            let sum: f64 = radii.iter().sum();
            (
                1000.0 - 10.0 * (1.0 - PI / 4.0) * sum_sq,
                600.0 - 10.0 * (2.0 - PI / 2.0) * sum - 2.0 * (1.0 - PI / 4.0) * sum_sq,
            )
        }
        FilletShape::AllTwelve => {
            if probe.ratio > 1.0 {
                return (f64::NAN, f64::NAN);
            }
            let a = 10.0 - 2.0 * r;
            (
                a * a * a + 6.0 * a * a * r + 3.0 * PI * a * r * r + 4.0 / 3.0 * PI * r * r * r,
                6.0 * a * a + 6.0 * PI * a * r + 4.0 * PI * r * r,
            )
        }
        FilletShape::LBlock => (
            3500.0 - 20.0 * r * r * (1.0 - PI / 4.0),
            1950.0 - 20.0 * r * (2.0 - PI / 2.0) - 2.0 * r * r * (1.0 - PI / 4.0),
        ),
    }
}

fn vertical_corner(edge: &Edge) -> (f64, f64) {
    let point = edge.front().point();
    (point.x, point.y)
}

fn fillet_probe_candidate(
    probe: FilletProbe,
) -> Result<(truck_craft_verify::BoundaryCandidate, (f64, f64)), String> {
    let expected = fillet_expected(probe);
    let r = probe.ratio * fillet_limit(probe.shape);
    match probe.shape {
        FilletShape::OneEdge => {
            let block = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
            let mut shell = block
                .boundaries()
                .first()
                .cloned()
                .ok_or_else(|| "matrix one-edge cube has no shell".to_owned())?;
            let edges: Vec<Edge> = unique_edges(&shell)
                .into_iter()
                .filter(|edge| {
                    let (x, y) = vertical_corner(edge);
                    x.abs() < 1.0e-9 && y.abs() < 1.0e-9
                })
                .collect();
            if edges.len() != 1 {
                return Err(format!("matrix one-edge selected {} edges", edges.len()));
            }
            fillet_edges(&mut shell, &edges, Some(&FilletOptions::constant(r)))
                .map_err(|error| format!("{probe}: fillet refused: {error}"))?;
            let solid = Solid::try_new(vec![shell])
                .map_err(|error| format!("{probe}: fillet output invalid: {error:?}"))?;
            Ok(solid_boundary_candidate(&solid, expected))
        }
        FilletShape::ThreeUnequal => {
            let block = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
            let mut shell = block
                .boundaries()
                .first()
                .cloned()
                .ok_or_else(|| "matrix three-unequal cube has no shell".to_owned())?;
            let mut edges: Vec<Edge> = unique_edges(&shell)
                .into_iter()
                .filter(|edge| {
                    let (a, b) = (edge.front().point(), edge.back().point());
                    (a.z - b.z).abs() > 9.0
                })
                .collect();
            edges.sort_by(|left, right| {
                let (lx, ly) = vertical_corner(left);
                let (rx, ry) = vertical_corner(right);
                lx.total_cmp(&rx).then_with(|| ly.total_cmp(&ry))
            });
            edges.retain(|edge| {
                let (x, y) = vertical_corner(edge);
                !((x.abs() < 1.0e-9) && ((y - 10.0).abs() < 1.0e-9))
            });
            if edges.len() != 3 {
                return Err(format!(
                    "matrix three-unequal selected {} edges",
                    edges.len()
                ));
            }
            let radii = vec![0.5 * r, 0.75 * r, r];
            let options = FilletOptions {
                radius: RadiusSpec::PerEdge(radii),
                ..Default::default()
            };
            fillet_edges(&mut shell, &edges, Some(&options))
                .map_err(|error| format!("{probe}: fillet refused: {error}"))?;
            let solid = Solid::try_new(vec![shell])
                .map_err(|error| format!("{probe}: fillet output invalid: {error:?}"))?;
            Ok(solid_boundary_candidate(&solid, expected))
        }
        FilletShape::AllTwelve => {
            let block = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
            let mut shell = block
                .boundaries()
                .first()
                .cloned()
                .ok_or_else(|| "matrix all-twelve cube has no shell".to_owned())?;
            let edges = unique_edges(&shell);
            if edges.len() != 12 {
                return Err(format!("matrix all-twelve selected {} edges", edges.len()));
            }
            fillet_edges(&mut shell, &edges, Some(&FilletOptions::constant(r)))
                .map_err(|error| format!("{probe}: fillet refused: {error}"))?;
            let solid = Solid::try_new(vec![shell])
                .map_err(|error| format!("{probe}: fillet output invalid: {error:?}"))?;
            Ok(solid_boundary_candidate(&solid, expected))
        }
        FilletShape::LBlock => {
            let block = extruded_l_block()?;
            let mut shell = block
                .boundaries()
                .first()
                .cloned()
                .ok_or_else(|| "matrix l-block has no shell".to_owned())?;
            let edges: Vec<Edge> = unique_edges(&shell)
                .into_iter()
                .filter(|edge| {
                    let (a, b) = (edge.front().point(), edge.back().point());
                    (a.z - b.z).abs() > 19.0 && (a.x - 20.0).abs() < 1.0e-9 && (a.y).abs() < 1.0e-9
                })
                .collect();
            if edges.len() != 1 {
                return Err(format!(
                    "matrix l-block fillet selected {} edges",
                    edges.len()
                ));
            }
            fillet_edges(&mut shell, &edges, Some(&FilletOptions::constant(r)))
                .map_err(|error| format!("{probe}: fillet refused: {error}"))?;
            let solid = Solid::try_new(vec![shell])
                .map_err(|error| format!("{probe}: fillet output invalid: {error:?}"))?;
            Ok(solid_boundary_candidate(&solid, expected))
        }
    }
}

fn fillet_probe_report(probes: &[FilletProbe]) -> Result<BoundarySweepReport<FilletProbe>, String> {
    audit_fail_closed_sweep(probes, STEP_MEASUREMENT_TOLERANCE, fillet_probe_candidate)
}

fn fillet_radius_boundaries() -> Result<(), String> {
    let mut probes = fillet_public_probes();
    probes.extend(fillet_holdout_probes());
    fillet_probe_report(&probes)?.into_result("matrix fillet radius boundaries")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_and_holdout_probe_generators_are_deterministic() {
        let first = boolean_holdout_probes();
        let second = boolean_holdout_probes();
        assert_eq!(first.len(), 4);
        for (left, right) in first.iter().zip(&second) {
            assert_eq!(format!("{left}"), format!("{right}"));
        }
        assert_eq!(boolean_public_probes().len(), 21);
        assert_eq!(shell_public_probes().len(), 48);
        assert_eq!(shell_holdout_probes().len(), 4);
        assert_eq!(fillet_public_probes().len(), 20);
        assert_eq!(fillet_holdout_probes().len(), 4);
    }
}
