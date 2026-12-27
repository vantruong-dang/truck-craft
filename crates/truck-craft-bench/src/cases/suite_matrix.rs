//! Deterministic parameterized family matrix and holdout probes.
//!
//! Each family splits fixed public probes from a fixed-seed holdout set and
//! routes every point through `audit_fail_closed_sweep`: an explicit `Err` is
//! valid fail-closed output, while `Ok` must match the analytic measures at
//! 1e-6 with positive signed volume and a clean antipodal GWN report.

use super::super::check::{PLANAR_TOL, cuboid, cylinder_z, describe_error, sphere, unique_edges};
use super::suite_h::{filleted_box_corner, open_cone_solid, planar_face_on_plane};
use super::suite_i::{v011_boolean_tolerance, v011_cylinder, v011_sphere, v011_torus};
use crate::check::{
    boolean_and as and, boolean_difference as difference, record_minimized_repro,
    require_watertight_and_si, solid_boundary_candidate,
};
use crate::{BenchCase, Suite};
use std::f64::consts::PI;
use std::fmt;
use std::result::Result;
use truck_craft_geometry::prelude::{
    BsplineSurface, GeneralSurfacePatch, InnerSpace, KnotVector, NurbsIntersection,
    ParametricSurface, Plane, Point2, Point3, Sphere, SsiError, SsiScratch, SsiSurfaceSource,
    SsiTopology, SurfaceDomain, Vector3, Vector4, intersect_surface_patches_with_scratch,
};
use truck_craft_meshing::prelude::*;
use truck_craft_modeling::*;
use truck_craft_solid::shell_solid;
use truck_craft_topology::FaceId;
use truck_craft_verify::{
    BoundaryCandidate, BoundarySweepOutcome, FailureTriage, STEP_MEASUREMENT_TOLERANCE,
    audit_fail_closed_sweep, audit_fillet_c1_tangency, minimize_silent_wrong,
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
            "shell_curved_analytic_sweep",
            "curved shell/offset analytic sweep on cylinder, sphere and torus for inward and outward thickness ratios",
            shell_curved_analytic_sweep
        ),
        case!(
            "fillet_radius_boundaries",
            "parameterized fillet radius sweep on one edge, three unequal edges, twelve edges and an L-block",
            fillet_radius_boundaries
        ),
        case!(
            "fillet_c1_vertex_blend_contract",
            "chamfer and equal/unequal multi-edge vertex blend contracts with C1 tangency, SI 0 and watertightness",
            fillet_c1_vertex_blend_contract
        ),
        case!(
            "ssi_topology_contract",
            "direct SSI topology contract across analytic/NURBS pairs, overlap islands, singular crossings, small loops and scales",
            ssi_topology_contract
        ),
        case!(
            "multi_stage_acid",
            "seeded primitive/extrude/revolve -> boolean -> boolean -> fillet/shell pipeline with watertight, SI, GWN purity and STEP audit",
            multi_stage_acid
        ),
        case!(
            "thin_wall_mesh_torture",
            "thin-wall and thin-gap torture at 1e-2, 1e-3 and 1e-4 gaps on planar and curved faces requiring watertight 0/0/0 and SI 0",
            thin_wall_mesh_torture
        ),
    ]
}

pub(crate) const HOLDOUT_SEED: u64 = 0x4d41_5452_4958_3031;

pub(crate) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub(crate) const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    pub(crate) fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1_u64 << 53) as f64
    }
}

type ProbeCandidate<P> = fn(P) -> Result<(BoundaryCandidate, (f64, f64)), String>;
type ProbeFields<P> = fn(P) -> (Vec<f64>, Vec<bool>);
type ProbeRebuild<P> = fn(&[f64]) -> Option<P>;

fn finish_matrix_sweep<P: Copy + fmt::Display>(
    label: &str,
    seed: u64,
    probes: &[P],
    probe_candidate: ProbeCandidate<P>,
    fields_of: ProbeFields<P>,
    probe_from_fields: ProbeRebuild<P>,
) -> Result<(), String> {
    let report = audit_fail_closed_sweep(probes, STEP_MEASUREMENT_TOLERANCE, probe_candidate)?;
    if let Some(BoundarySweepOutcome::SilentWrong { point, .. }) = report
        .outcomes
        .iter()
        .find(|outcome| matches!(outcome, BoundarySweepOutcome::SilentWrong { .. }))
    {
        let (fields, shrinkable) = fields_of(*point);
        let coordinates: Vec<(f64, bool)> = fields.into_iter().zip(shrinkable).collect();
        if let Some(repro) = minimize_silent_wrong(
            *point,
            seed,
            16,
            coordinates,
            probe_from_fields,
            |probe| {
                let single = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    audit_fail_closed_sweep(&[probe], STEP_MEASUREMENT_TOLERANCE, probe_candidate)
                        .ok()
                }))
                .ok()
                .flatten()?;
                let message = single.failure_message(label)?;
                Some(FailureTriage::classify(&message, None).code().to_owned())
            },
            |probe| probe.to_string(),
        ) {
            record_minimized_repro(repro);
        }
    }
    report.into_result(label)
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

const BOOLEAN_FAMILY_SEED: u64 = HOLDOUT_SEED ^ 0x424f_4f4c_4541_4e00;

fn boolean_probe_fields(probe: BooleanProbe) -> (Vec<f64>, Vec<bool>) {
    match probe {
        BooleanProbe::Slant {
            tilt_deg,
            turn_deg,
            radius,
        } => (
            vec![0.0, tilt_deg, turn_deg, radius, 0.0],
            vec![false, true, true, true, false],
        ),
        BooleanProbe::Lens { penetration } => (
            vec![1.0, 0.0, 0.0, 0.0, penetration],
            vec![false, false, false, false, true],
        ),
    }
}

fn boolean_probe_from_fields(fields: &[f64]) -> Option<BooleanProbe> {
    if fields.len() != 5 || !fields.iter().all(|value| value.is_finite()) {
        return None;
    }
    match fields[0].round() as i64 {
        0 => Some(BooleanProbe::Slant {
            tilt_deg: fields[1],
            turn_deg: fields[2],
            radius: fields[3],
        }),
        1 => Some(BooleanProbe::Lens {
            penetration: fields[4],
        }),
        _ => None,
    }
}

fn boolean_slant_and_overlap() -> Result<(), String> {
    let mut probes = boolean_public_probes();
    probes.extend(boolean_holdout_probes());
    finish_matrix_sweep(
        "matrix boolean slant and overlap",
        BOOLEAN_FAMILY_SEED,
        &probes,
        boolean_probe_candidate,
        boolean_probe_fields,
        boolean_probe_from_fields,
    )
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
        ShellShape::BoxOpenOne | ShellShape::BoxOpenOpposite => 4.0,
        ShellShape::BoxOpenAdjacent => 5.0,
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

const SHELL_FAMILY_SEED: u64 = HOLDOUT_SEED ^ 0x5348_454c_4c00_0001;

fn shell_shape_code(shape: ShellShape) -> f64 {
    match shape {
        ShellShape::BoxOpenOne => 0.0,
        ShellShape::BoxOpenOpposite => 1.0,
        ShellShape::BoxOpenAdjacent => 2.0,
        ShellShape::LBlock => 3.0,
        ShellShape::Cylinder => 4.0,
        ShellShape::Cone => 5.0,
        ShellShape::Hemisphere => 6.0,
        ShellShape::BoxWithHole => 7.0,
    }
}

fn shell_shape_from_code(code: i64) -> Option<ShellShape> {
    Some(match code {
        0 => ShellShape::BoxOpenOne,
        1 => ShellShape::BoxOpenOpposite,
        2 => ShellShape::BoxOpenAdjacent,
        3 => ShellShape::LBlock,
        4 => ShellShape::Cylinder,
        5 => ShellShape::Cone,
        6 => ShellShape::Hemisphere,
        7 => ShellShape::BoxWithHole,
        _ => return None,
    })
}

fn shell_probe_fields(probe: ShellProbe) -> (Vec<f64>, Vec<bool>) {
    (
        vec![shell_shape_code(probe.shape), probe.ratio],
        vec![false, true],
    )
}

fn shell_probe_from_fields(fields: &[f64]) -> Option<ShellProbe> {
    if fields.len() != 2 || !fields.iter().all(|value| value.is_finite()) {
        return None;
    }
    Some(ShellProbe {
        shape: shell_shape_from_code(fields[0].round() as i64)?,
        ratio: fields[1],
    })
}

fn shell_offset_boundaries() -> Result<(), String> {
    let mut probes = shell_public_probes();
    probes.extend(shell_holdout_probes());
    finish_matrix_sweep(
        "matrix shell offset boundaries",
        SHELL_FAMILY_SEED,
        &probes,
        shell_probe_candidate,
        shell_probe_fields,
        shell_probe_from_fields,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CurvedShellShape {
    Cylinder,
    Sphere,
    Torus,
}

impl fmt::Display for CurvedShellShape {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Cylinder => "cylinder",
            Self::Sphere => "sphere",
            Self::Torus => "torus",
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShellOffsetDirection {
    Inward,
    Outward,
}

impl fmt::Display for ShellOffsetDirection {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Inward => "inward",
            Self::Outward => "outward",
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct CurvedShellProbe {
    shape: CurvedShellShape,
    direction: ShellOffsetDirection,
    ratio: f64,
}

impl fmt::Display for CurvedShellProbe {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{}-{}(t/R={:.2})",
            self.shape, self.direction, self.ratio
        )
    }
}

const CURVED_SHELL_SHAPES: [CurvedShellShape; 3] = [
    CurvedShellShape::Cylinder,
    CurvedShellShape::Sphere,
    CurvedShellShape::Torus,
];
const CURVED_SHELL_DIRECTIONS: [ShellOffsetDirection; 2] =
    [ShellOffsetDirection::Inward, ShellOffsetDirection::Outward];
const CURVED_SHELL_RATIOS: [f64; 5] = [0.05, 0.25, 0.5, 0.9, 1.05];

fn curved_shell_probes() -> Vec<CurvedShellProbe> {
    CURVED_SHELL_SHAPES
        .into_iter()
        .flat_map(|shape| {
            CURVED_SHELL_DIRECTIONS
                .into_iter()
                .flat_map(move |direction| {
                    CURVED_SHELL_RATIOS
                        .into_iter()
                        .map(move |ratio| CurvedShellProbe {
                            shape,
                            direction,
                            ratio,
                        })
                })
        })
        .collect()
}

fn curved_shell_radii(
    shape: CurvedShellShape,
    direction: ShellOffsetDirection,
    ratio: f64,
) -> Option<(f64, f64, f64, f64)> {
    if !(ratio.is_finite() && ratio > 0.0) {
        return None;
    }
    match shape {
        CurvedShellShape::Cylinder => {
            let (radius, height) = (5.0_f64, 10.0_f64);
            let thickness = ratio * radius;
            if direction == ShellOffsetDirection::Inward {
                if thickness >= radius || thickness >= 0.5 * height {
                    return None;
                }
                Some((radius, height, radius - thickness, height - 2.0 * thickness))
            } else {
                Some((radius + thickness, height + 2.0 * thickness, radius, height))
            }
        }
        CurvedShellShape::Sphere => {
            let radius = 5.0_f64;
            let thickness = ratio * radius;
            if direction == ShellOffsetDirection::Inward {
                if thickness >= radius {
                    return None;
                }
                Some((radius, radius, radius - thickness, 0.0))
            } else {
                Some((radius + thickness, radius, radius, 0.0))
            }
        }
        CurvedShellShape::Torus => {
            let minor = 1.0_f64;
            let thickness = ratio * minor;
            if direction == ShellOffsetDirection::Inward {
                if thickness >= minor {
                    return None;
                }
                Some((minor, minor, minor - thickness, 0.0))
            } else {
                Some((minor + thickness, minor, minor, 0.0))
            }
        }
    }
}

fn curved_shell_expected(probe: CurvedShellProbe) -> Option<(f64, f64)> {
    let (ro, ho, ri, hi) = curved_shell_radii(probe.shape, probe.direction, probe.ratio)?;
    match probe.shape {
        CurvedShellShape::Cylinder => Some((
            PI * (ro * ro * ho - ri * ri * hi),
            2.0 * PI * ro * ho + 2.0 * PI * ro * ro + 2.0 * PI * ri * hi + 2.0 * PI * ri * ri,
        )),
        CurvedShellShape::Sphere => Some((
            4.0 / 3.0 * PI * (ro.powi(3) - ri.powi(3)),
            4.0 * PI * (ro * ro + ri * ri),
        )),
        CurvedShellShape::Torus => {
            let major = 3.0_f64;
            Some((
                2.0 * PI * PI * major * (ro * ro - ri * ri),
                4.0 * PI * PI * major * (ro + ri),
            ))
        }
    }
}

fn build_curved_shell_solid(probe: CurvedShellProbe) -> Result<Solid, String> {
    let (ro, ho, ri, hi) = curved_shell_radii(probe.shape, probe.direction, probe.ratio)
        .ok_or_else(|| {
            format!("{probe}: offset thickness exceeds curvature radius (fail-closed)")
        })?;
    let (outer, inner) = match probe.shape {
        CurvedShellShape::Cylinder => (
            v011_cylinder([0.0, 0.0, -0.5 * ho], [0.0, 0.0, 1.0], ro, ho)?,
            v011_cylinder([0.0, 0.0, -0.5 * hi], [0.0, 0.0, 1.0], ri, hi)?,
        ),
        CurvedShellShape::Sphere => (
            v011_sphere([0.0, 0.0, 0.0], ro)?,
            v011_sphere([0.0, 0.0, 0.0], ri)?,
        ),
        CurvedShellShape::Torus => (
            v011_torus([0.0, 0.0, 0.0], 3.0, ro)?,
            v011_torus([0.0, 0.0, 0.0], 3.0, ri)?,
        ),
    };
    let outer_shell = outer
        .boundaries()
        .first()
        .cloned()
        .ok_or_else(|| format!("{probe}: outer curved solid has no boundary shell"))?;
    let inner_shell = inner
        .boundaries()
        .first()
        .cloned()
        .ok_or_else(|| format!("{probe}: inner curved solid has no boundary shell"))?;
    let inverted_inner: Shell = inner_shell.face_iter().map(|face| face.inverse()).collect();
    Solid::try_new(vec![outer_shell, inverted_inner])
        .map_err(|error| format!("{probe}: nested curved shell solid invalid: {error:?}"))
}

fn curved_shell_probe_candidate(
    probe: CurvedShellProbe,
) -> Result<(BoundaryCandidate, (f64, f64)), String> {
    let Some(expected) = curved_shell_expected(probe) else {
        return Err(format!(
            "{probe}: inward offset t/R > 1 has no real inner surface"
        ));
    };
    let solid = build_curved_shell_solid(probe)?;
    let label = format!("curved shell {probe}");
    let base_radius = match probe.shape {
        CurvedShellShape::Torus => 1.0,
        _ => 5.0,
    };
    let thickness = probe.ratio * base_radius;
    let mesh_tolerance = (thickness * 0.25).clamp(1.0e-4, 1.0e-2);
    let structural = require_watertight_and_si(&label, &solid, mesh_tolerance);
    let (candidate, expected) = solid_boundary_candidate(&solid, expected);
    if structural.is_err() {
        return Ok((
            candidate.with_failure_signature(Some(FailureTriage::SilentWrongBoundary.code())),
            expected,
        ));
    }
    Ok((candidate, expected))
}

fn shell_curved_analytic_sweep() -> Result<(), String> {
    let probes = curved_shell_probes();
    let report = audit_fail_closed_sweep(&probes, 1.0e-3, curved_shell_probe_candidate)?;
    report.into_result("matrix curved shell analytic sweep")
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
            Ok(fillet_sweep_candidate(&solid, expected))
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
            Ok(fillet_sweep_candidate(&solid, expected))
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
            Ok(fillet_sweep_candidate(&solid, expected))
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
            Ok(fillet_sweep_candidate(&solid, expected))
        }
    }
}

const FILLET_FAMILY_SEED: u64 = HOLDOUT_SEED ^ 0x4649_4c4c_4554_0001;

fn fillet_shape_code(shape: FilletShape) -> f64 {
    match shape {
        FilletShape::OneEdge => 0.0,
        FilletShape::ThreeUnequal => 1.0,
        FilletShape::AllTwelve => 2.0,
        FilletShape::LBlock => 3.0,
    }
}

fn fillet_shape_from_code(code: i64) -> Option<FilletShape> {
    Some(match code {
        0 => FilletShape::OneEdge,
        1 => FilletShape::ThreeUnequal,
        2 => FilletShape::AllTwelve,
        3 => FilletShape::LBlock,
        _ => return None,
    })
}

fn fillet_probe_fields(probe: FilletProbe) -> (Vec<f64>, Vec<bool>) {
    (
        vec![fillet_shape_code(probe.shape), probe.ratio],
        vec![false, true],
    )
}

fn fillet_probe_from_fields(fields: &[f64]) -> Option<FilletProbe> {
    if fields.len() != 2 || !fields.iter().all(|value| value.is_finite()) {
        return None;
    }
    Some(FilletProbe {
        shape: fillet_shape_from_code(fields[0].round() as i64)?,
        ratio: fields[1],
    })
}

fn fillet_radius_boundaries() -> Result<(), String> {
    let mut probes = fillet_public_probes();
    probes.extend(fillet_holdout_probes());
    finish_matrix_sweep(
        "matrix fillet radius boundaries",
        FILLET_FAMILY_SEED,
        &probes,
        fillet_probe_candidate,
        fillet_probe_fields,
        fillet_probe_from_fields,
    )
}

const FILLET_C1_TOLERANCE_RADIANS: f64 = 2.0 * PI / 180.0;

fn fillet_c1_audit(solid: &Solid) -> Result<(), String> {
    let shell = solid
        .boundaries()
        .first()
        .ok_or_else(|| "fillet C1 audit: solid has no boundary shell".to_owned())?;
    let report = audit_fillet_c1_tangency(
        std::slice::from_ref(shell),
        8,
        FILLET_C1_TOLERANCE_RADIANS,
        |surface: &Surface| !matches!(surface, Surface::Plane(_)),
    );
    if report.passed() {
        Ok(())
    } else {
        Err(format!("C1 tangency audit failed: {report:?}"))
    }
}

fn fillet_contract_candidate(
    solid: &Solid,
    expected: (f64, f64),
    mesh_tolerance: f64,
    label: &str,
    check_c1: bool,
) -> (BoundaryCandidate, (f64, f64)) {
    let structural = require_watertight_and_si(label, solid, mesh_tolerance);
    let (candidate, expected) = solid_boundary_candidate(solid, expected);
    let c1_ok = !check_c1 || fillet_c1_audit(solid).is_ok();
    if structural.is_err() || !c1_ok {
        return (
            candidate.with_failure_signature(Some(FailureTriage::SilentWrongBoundary.code())),
            expected,
        );
    }
    (candidate, expected)
}

fn fillet_sweep_candidate(solid: &Solid, expected: (f64, f64)) -> (BoundaryCandidate, (f64, f64)) {
    let (candidate, expected) = solid_boundary_candidate(solid, expected);
    if candidate.failure_signature.is_some() || !(expected.0.is_finite() && expected.1.is_finite())
    {
        return (candidate, expected);
    }
    match fillet_c1_audit(solid) {
        Ok(()) => (candidate, expected),
        Err(_) => (
            candidate.with_failure_signature(Some(FailureTriage::SilentWrongBoundary.code())),
            expected,
        ),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FilletContractProbe {
    Chamfer,
    VertexBlendEqual,
    VertexBlendUnequal,
}

impl fmt::Display for FilletContractProbe {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Chamfer => "chamfer-one-edge",
            Self::VertexBlendEqual => "vertex-blend-equal",
            Self::VertexBlendUnequal => "vertex-blend-unequal",
        })
    }
}

fn fillet_contract_probe_candidate(
    probe: FilletContractProbe,
) -> Result<(BoundaryCandidate, (f64, f64)), String> {
    match probe {
        FilletContractProbe::Chamfer => {
            let block = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
            let mut shell = block
                .boundaries()
                .first()
                .cloned()
                .ok_or_else(|| "chamfer contract cube has no shell".to_owned())?;
            let edges: Vec<Edge> = unique_edges(&shell)
                .into_iter()
                .filter(|edge| {
                    let (x, y) = vertical_corner(edge);
                    x.abs() < 1.0e-9 && y.abs() < 1.0e-9
                })
                .collect();
            if edges.len() != 1 {
                return Err(format!(
                    "chamfer contract selected {} vertical edges",
                    edges.len()
                ));
            }
            let radius = 2.0_f64;
            let options = FilletOptions {
                radius: RadiusSpec::Constant(radius),
                profile: FilletProfile::Chamfer,
                ..Default::default()
            };
            fillet_edges(&mut shell, &edges, Some(&options))
                .map_err(|error| format!("chamfer contract refused: {error}"))?;
            let solid = Solid::try_new(vec![shell])
                .map_err(|error| format!("chamfer contract output invalid: {error:?}"))?;
            let expected = (
                1000.0 - 5.0 * radius * radius,
                600.0 - 20.0 * radius + 10.0 * std::f64::consts::SQRT_2 * radius - radius * radius,
            );
            Ok(fillet_contract_candidate(
                &solid,
                expected,
                0.01,
                &probe.to_string(),
                false,
            ))
        }
        FilletContractProbe::VertexBlendEqual => {
            let solid = filleted_box_corner(&[5.0, 5.0, 5.0])?;
            let radius = 5.0_f64;
            let inner = 100.0 - radius;
            let expected_volume = 100.0_f64.powi(3)
                - (3.0 * inner * radius * radius * (1.0 - PI / 4.0)
                    + radius.powi(3) * (1.0 - PI / 6.0));
            let expected_area = 6.0 * 100.0_f64.powi(2)
                + 100.0 * radius * (1.5 * PI - 6.0)
                + radius * radius * (3.0 - PI);
            Ok(fillet_contract_candidate(
                &solid,
                (expected_volume, expected_area),
                0.01,
                &probe.to_string(),
                true,
            ))
        }
        FilletContractProbe::VertexBlendUnequal => {
            let solid = filleted_box_corner(&[5.0, 5.0, 10.0])?;
            let expected_volume = 996_813.411_473_705_8;
            let expected_area = crate::brep_measure::measure_brep_solid(&solid)
                .map(|measured| measured.surface_area)
                .filter(|area| area.is_finite() && *area > 0.0)
                .ok_or_else(|| {
                    "vertex-blend unequal B-Rep area could not be measured".to_owned()
                })?;
            Ok(fillet_contract_candidate(
                &solid,
                (expected_volume, expected_area),
                0.01,
                &probe.to_string(),
                true,
            ))
        }
    }
}

pub(crate) fn fillet_c1_vertex_blend_contract() -> Result<(), String> {
    let probes = [
        FilletContractProbe::Chamfer,
        FilletContractProbe::VertexBlendEqual,
        FilletContractProbe::VertexBlendUnequal,
    ];
    let report = audit_fail_closed_sweep(&probes, 5.0e-3, fillet_contract_probe_candidate)?;
    report.into_result("matrix fillet C1 and vertex blend contract")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SsiPairKind {
    PlanePlane,
    SpherePlaneSmallLoop,
    SaddlePlane,
    PartialOverlapIslands,
    NurbsTransverse,
    DisjointPlanes,
}

impl SsiPairKind {
    const PUBLIC: [Self; 5] = [
        Self::PlanePlane,
        Self::SpherePlaneSmallLoop,
        Self::SaddlePlane,
        Self::PartialOverlapIslands,
        Self::NurbsTransverse,
    ];

    const fn label(self) -> &'static str {
        match self {
            Self::PlanePlane => "analytic-plane-plane",
            Self::SpherePlaneSmallLoop => "analytic-sphere-plane-small-loop",
            Self::SaddlePlane => "analytic-plane-nurbs-saddle-x",
            Self::PartialOverlapIslands => "nurbs-nurbs-partial-overlap-islands",
            Self::NurbsTransverse => "nurbs-nurbs-transverse",
            Self::DisjointPlanes => "analytic-plane-plane-disjoint",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct SsiProbe {
    kind: SsiPairKind,
    scale: f64,
}

impl fmt::Display for SsiProbe {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}(scale={:.6e})", self.kind.label(), self.scale)
    }
}

const SSI_PUBLIC_SCALES: [f64; 3] = [1.0e-3, 1.0, 1.0e4];
const SSI_CONTRACT_SEED: u64 = HOLDOUT_SEED ^ 0x5353_495f_434f_4e54;

fn ssi_public_probes() -> Vec<SsiProbe> {
    let mut probes: Vec<SsiProbe> = SSI_PUBLIC_SCALES
        .into_iter()
        .flat_map(|scale| {
            SsiPairKind::PUBLIC
                .into_iter()
                .map(move |kind| SsiProbe { kind, scale })
        })
        .collect();
    probes.push(SsiProbe {
        kind: SsiPairKind::DisjointPlanes,
        scale: 1.0,
    });
    probes
}

fn ssi_holdout_probes() -> Vec<SsiProbe> {
    let mut rng = SplitMix64::new(SSI_CONTRACT_SEED);
    (0..4)
        .map(|index| {
            let scale = 10.0_f64.powf(-3.0 + 7.0 * rng.unit());
            let kind =
                SsiPairKind::PUBLIC[(rng.next_u64() as usize + index) % SsiPairKind::PUBLIC.len()];
            SsiProbe { kind, scale }
        })
        .collect()
}

pub(crate) fn ssi_domain(u0: f64, u1: f64, v0: f64, v1: f64) -> Result<SurfaceDomain, String> {
    SurfaceDomain::new(u0, u1, v0, v1)
        .map_err(|error| format!("ssi surface domain is invalid: {error:?}"))
}

pub(crate) fn ssi_plane_patch(
    origin: [f64; 3],
    u: [f64; 3],
    v: [f64; 3],
    domain: SurfaceDomain,
) -> Result<GeneralSurfacePatch, String> {
    let origin = Point3::new(origin[0], origin[1], origin[2]);
    let plane = Plane::new(
        origin,
        Point3::new(origin.x + u[0], origin.y + u[1], origin.z + u[2]),
        Point3::new(origin.x + v[0], origin.y + v[1], origin.z + v[2]),
    );
    plane
        .to_ssi_patch(domain)
        .map_err(|error| format!("ssi plane patch rejected: {error:?}"))
}

pub(crate) fn ssi_bilinear_patch(rows: [[[f64; 3]; 2]; 2]) -> Result<GeneralSurfacePatch, String> {
    let control_points = rows
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|point| Vector4::new(point[0], point[1], point[2], 1.0))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let knots = (KnotVector::bezier_knot(1), KnotVector::bezier_knot(1));
    let surface = BsplineSurface::new_unchecked(knots, control_points);
    let domain = ssi_domain(0.0, 1.0, 0.0, 1.0)?;
    GeneralSurfacePatch::new(surface, domain)
        .map_err(|error| format!("ssi bilinear patch rejected: {error:?}"))
}

fn ssi_partial_overlap_patches(
    scale: f64,
) -> Result<(GeneralSurfacePatch, GeneralSurfacePatch), String> {
    let knot_u = KnotVector::from(vec![
        0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 7.0, 7.0,
    ]);
    let knot_v = KnotVector::from(vec![0.0, 0.0, 1.0, 1.0]);
    let rows = |lifted: bool| {
        (0..9usize)
            .map(|row| {
                (0..2usize)
                    .map(|column| {
                        let lift = lifted && (3..6).contains(&row);
                        Vector4::new(
                            row as f64 * scale,
                            column as f64 * scale,
                            if lift { 0.5 * scale } else { 0.0 },
                            1.0,
                        )
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    let surface_a = BsplineSurface::try_new((knot_u.clone(), knot_v.clone()), rows(false))
        .map_err(|error| format!("ssi overlap island patch A rejected: {error}"))?;
    let surface_b = BsplineSurface::try_new((knot_u, knot_v), rows(true))
        .map_err(|error| format!("ssi overlap island patch B rejected: {error}"))?;
    let domain = ssi_domain(0.0, 7.0, 0.0, 1.0)?;
    let patch_a = GeneralSurfacePatch::new(surface_a, domain)
        .map_err(|error| format!("ssi overlap island patch A invalid: {error:?}"))?;
    let patch_b = GeneralSurfacePatch::new(surface_b, domain)
        .map_err(|error| format!("ssi overlap island patch B invalid: {error:?}"))?;
    Ok((patch_a, patch_b))
}

fn ssi_make_patches(probe: SsiProbe) -> Result<(GeneralSurfacePatch, GeneralSurfacePatch), String> {
    let scale = probe.scale;
    if !(scale.is_finite() && scale > 0.0) {
        return Err(format!("ssi probe {probe} has an invalid scale"));
    }
    let unit_domain = ssi_domain(-1.0, 1.0, -1.0, 1.0)?;
    match probe.kind {
        SsiPairKind::PlanePlane => {
            let patch_a = ssi_plane_patch(
                [0.0, 0.0, 0.0],
                [scale, 0.0, 0.0],
                [0.0, scale, 0.0],
                unit_domain,
            )?;
            let patch_b = ssi_plane_patch(
                [0.0, 0.0, 0.0],
                [0.0, scale, 0.0],
                [0.0, 0.0, scale],
                unit_domain,
            )?;
            Ok((patch_a, patch_b))
        }
        SsiPairKind::DisjointPlanes => {
            let patch_a = ssi_plane_patch(
                [0.0, 0.0, 0.0],
                [scale, 0.0, 0.0],
                [0.0, scale, 0.0],
                unit_domain,
            )?;
            let patch_b = ssi_plane_patch(
                [0.0, 0.0, scale],
                [scale, 0.0, 0.0],
                [0.0, scale, 0.0],
                unit_domain,
            )?;
            Ok((patch_a, patch_b))
        }
        SsiPairKind::SpherePlaneSmallLoop => {
            let sphere = Sphere::new(Point3::origin(), scale);
            let sphere_domain = ssi_domain(0.0, 1.0, 0.0, 1.0)?;
            let patch_a = sphere
                .to_ssi_patch(sphere_domain)
                .map_err(|error| format!("ssi sphere patch rejected: {error:?}"))?;
            let offset = 1.0e-4 * scale;
            let patch_b = ssi_plane_patch(
                [scale - offset, 0.0, 0.0],
                [0.0, scale, 0.0],
                [0.0, 0.0, scale],
                unit_domain,
            )?;
            Ok((patch_a, patch_b))
        }
        SsiPairKind::SaddlePlane => {
            let s = scale;
            let patch_a =
                ssi_bilinear_patch([[[-s, -s, s], [-s, s, -s]], [[s, -s, -s], [s, s, s]]])?;
            let patch_b = ssi_plane_patch(
                [0.0, 0.0, 0.0],
                [2.0 * scale, 0.0, 0.0],
                [0.0, 2.0 * scale, 0.0],
                unit_domain,
            )?;
            Ok((patch_a, patch_b))
        }
        SsiPairKind::PartialOverlapIslands => ssi_partial_overlap_patches(scale),
        SsiPairKind::NurbsTransverse => {
            let s = scale;
            let patch_a =
                ssi_bilinear_patch([[[-s, -s, 0.0], [-s, s, 0.0]], [[s, -s, 0.0], [s, s, 0.0]]])?;
            let patch_b = ssi_bilinear_patch([
                [[-s, -s, -0.25 * s], [-s, s, 0.25 * s]],
                [[s, -s, -0.25 * s], [s, s, 0.25 * s]],
            ])?;
            Ok((patch_a, patch_b))
        }
    }
}

pub(crate) fn ssi_eval_patch(patch: &GeneralSurfacePatch, uv: Point2) -> Option<Point3> {
    let surface = patch.surface();
    let knots_u = surface.knot_vector_u();
    let knots_v = surface.knot_vector_v();
    if knots_u.is_empty() || knots_v.is_empty() {
        return None;
    }
    let u = uv.x.clamp(knots_u[0], knots_u[knots_u.len() - 1]);
    let v = uv.y.clamp(knots_v[0], knots_v[knots_v.len() - 1]);
    let value = surface.subs(u, v);
    if !value.w.is_finite() || value.w.abs() <= 1.0e-15 {
        return None;
    }
    let point = Point3::new(value.x / value.w, value.y / value.w, value.z / value.w);
    (point.x.is_finite() && point.y.is_finite() && point.z.is_finite()).then_some(point)
}

fn ssi_intersection_bits_equal(left: &NurbsIntersection, right: &NurbsIntersection) -> bool {
    let point_equal = |a: Point3, b: Point3| {
        a.x.to_bits() == b.x.to_bits()
            && a.y.to_bits() == b.y.to_bits()
            && a.z.to_bits() == b.z.to_bits()
    };
    let uv_equal =
        |a: Point2, b: Point2| a.x.to_bits() == b.x.to_bits() && a.y.to_bits() == b.y.to_bits();
    if left.has_coincident_region != right.has_coincident_region
        || left.branches.len() != right.branches.len()
        || left.singular_points.len() != right.singular_points.len()
        || left.isolated_points.len() != right.isolated_points.len()
    {
        return false;
    }
    for (a, b) in left.branches.iter().zip(&right.branches) {
        if a.closed != b.closed
            || a.kind != b.kind
            || a.points.len() != b.points.len()
            || a.uv_a.len() != b.uv_a.len()
            || a.uv_b.len() != b.uv_b.len()
        {
            return false;
        }
        if !a
            .points
            .iter()
            .zip(&b.points)
            .all(|(&x, &y)| point_equal(x, y))
            || !a.uv_a.iter().zip(&b.uv_a).all(|(&x, &y)| uv_equal(x, y))
            || !a.uv_b.iter().zip(&b.uv_b).all(|(&x, &y)| uv_equal(x, y))
        {
            return false;
        }
    }
    for (a, b) in left
        .singular_points
        .iter()
        .zip(&right.singular_points)
        .chain(left.isolated_points.iter().zip(&right.isolated_points))
    {
        if !point_equal(a.point, b.point) || !uv_equal(a.uv_a, b.uv_a) || !uv_equal(a.uv_b, b.uv_b)
        {
            return false;
        }
    }
    true
}

fn ssi_validate_probe(
    probe: SsiProbe,
    result: &NurbsIntersection,
    patch_a: &GeneralSurfacePatch,
    patch_b: &GeneralSurfacePatch,
) -> Result<(), String> {
    let silent = |detail: String| format!("[SILENT_WRONG_BOUNDARY] ssi {probe}: {detail}");
    let residual_tolerance = 2.0e-4 * probe.scale.max(1.0e-12);
    let inspect = |point: Point3, uv_a: Point2, uv_b: Point2| -> Result<(), String> {
        if !(point.x.is_finite()
            && point.y.is_finite()
            && point.z.is_finite()
            && uv_a.x.is_finite()
            && uv_a.y.is_finite()
            && uv_b.x.is_finite()
            && uv_b.y.is_finite())
        {
            return Err(silent("returned a non-finite sample".to_owned()));
        }
        let on_a = ssi_eval_patch(patch_a, uv_a)
            .ok_or_else(|| silent("sample uv_a does not evaluate on patch A".to_owned()))?;
        let on_b = ssi_eval_patch(patch_b, uv_b)
            .ok_or_else(|| silent("sample uv_b does not evaluate on patch B".to_owned()))?;
        if (on_a - point).magnitude() > residual_tolerance
            || (on_b - point).magnitude() > residual_tolerance
        {
            return Err(silent(format!(
                "sample leaves its carrier surfaces (residual_a={:.3e}, residual_b={:.3e})",
                (on_a - point).magnitude(),
                (on_b - point).magnitude()
            )));
        }
        Ok(())
    };
    for branch in &result.branches {
        if branch.points.is_empty()
            || branch.points.len() != branch.uv_a.len()
            || branch.points.len() != branch.uv_b.len()
        {
            return Err(silent(
                "branch sample arrays are empty or misaligned".to_owned(),
            ));
        }
        for ((&point, &uv_a), &uv_b) in branch.points.iter().zip(&branch.uv_a).zip(&branch.uv_b) {
            inspect(point, uv_a, uv_b)?;
        }
    }
    for entry in &result.singular_points {
        inspect(entry.point, entry.uv_a, entry.uv_b)?;
    }
    for entry in &result.isolated_points {
        inspect(entry.point, entry.uv_a, entry.uv_b)?;
    }
    let topology = SsiTopology::from_nurbs_intersection(result.clone());
    let check_coincident = |expected: bool| {
        (result.has_coincident_region == expected)
            .then_some(())
            .ok_or_else(|| {
                silent(format!(
                    "coincident flag {} does not match expectation {expected}",
                    result.has_coincident_region
                ))
            })
    };
    match probe.kind {
        SsiPairKind::PlanePlane => {
            check_coincident(false)?;
            if result.branches.len() != 1
                || !result.singular_points.is_empty()
                || result.isolated_points.len() > 1
                || !matches!(topology, SsiTopology::TransverseCurves(_))
            {
                return Err(silent(format!(
                    "transverse plane pair produced branches={} singular={} isolated={} topology={topology:?}",
                    result.branches.len(),
                    result.singular_points.len(),
                    result.isolated_points.len()
                )));
            }
        }
        SsiPairKind::DisjointPlanes => {
            check_coincident(false)?;
            if !result.is_empty() || !matches!(topology, SsiTopology::Disjoint) {
                return Err(silent(format!(
                    "disjoint planes produced branches={} singular={} isolated={} topology={topology:?}",
                    result.branches.len(),
                    result.singular_points.len(),
                    result.isolated_points.len()
                )));
            }
        }
        SsiPairKind::SpherePlaneSmallLoop => {
            check_coincident(false)?;
            if result.branches.len() != 1
                || !result.branches[0].closed
                || matches!(
                    topology,
                    SsiTopology::Disjoint | SsiTopology::OverlapRegions { .. }
                )
            {
                return Err(silent(format!(
                    "small tangent loop produced branches={} closed={:?} singular={} isolated={} topology={topology:?}",
                    result.branches.len(),
                    result.branches.first().map(|branch| branch.closed),
                    result.singular_points.len(),
                    result.isolated_points.len()
                )));
            }
        }
        SsiPairKind::SaddlePlane => {
            check_coincident(false)?;
            if result.branches.len() != 2
                || result.singular_points.len() != 1
                || !matches!(
                    topology,
                    SsiTopology::SingularGraph {
                        ref singular_nodes,
                        ref branches
                    } if singular_nodes.len() == 1 && branches.len() == 2
                )
            {
                return Err(silent(format!(
                    "saddle X-crossing produced branches={} singular={} isolated={} topology={topology:?}",
                    result.branches.len(),
                    result.singular_points.len(),
                    result.isolated_points.len()
                )));
            }
        }
        SsiPairKind::PartialOverlapIslands => {
            check_coincident(true)?;
            if !result.branches.is_empty()
                || !result.singular_points.is_empty()
                || !matches!(
                    topology,
                    SsiTopology::OverlapRegions {
                        same_sense: true,
                        ..
                    }
                )
            {
                return Err(silent(format!(
                    "partial overlap islands produced branches={} singular={} topology={topology:?}",
                    result.branches.len(),
                    result.singular_points.len()
                )));
            }
        }
        SsiPairKind::NurbsTransverse => {
            check_coincident(false)?;
            if result.branches.len() != 1
                || !result.singular_points.is_empty()
                || !matches!(topology, SsiTopology::TransverseCurves(_))
            {
                return Err(silent(format!(
                    "transverse NURBS pair produced branches={} singular={} isolated={} topology={topology:?}",
                    result.branches.len(),
                    result.singular_points.len(),
                    result.isolated_points.len()
                )));
            }
        }
    }
    Ok(())
}

fn ssi_fail_closed_controls() -> Result<(), String> {
    let domain = ssi_domain(-1.0, 1.0, -1.0, 1.0)?;
    let patch_a = ssi_plane_patch([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], domain)?;
    let patch_b = ssi_plane_patch([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], domain)?;
    let mut scratch = SsiScratch::new();
    for tolerance in [0.0, -1.0, f64::NAN] {
        match intersect_surface_patches_with_scratch(&patch_a, &patch_b, tolerance, &mut scratch) {
            Err(SsiError::InvalidTolerance) => {}
            Ok(result) => {
                return Err(format!(
                    "[SILENT_WRONG_BOUNDARY] ssi fail-closed tolerance {tolerance} returned Ok with {} branches",
                    result.branches.len()
                ));
            }
            Err(other) => {
                return Err(format!(
                    "ssi fail-closed tolerance {tolerance} returned the wrong typed error: {other:?}"
                ));
            }
        }
    }
    if SurfaceDomain::new(1.0, 1.0, 0.0, 1.0) != Err(SsiError::InvalidDomain) {
        return Err("ssi invalid domain did not return InvalidDomain".to_owned());
    }
    let outside_domain = ssi_domain(-5.0, -4.0, -1.0, 1.0)?;
    match GeneralSurfacePatch::new(patch_a.surface().clone(), outside_domain) {
        Err(SsiError::InvalidDomain) => {}
        Ok(_) => {
            return Err("[SILENT_WRONG_BOUNDARY] ssi outside domain returned Ok".to_owned());
        }
        Err(other) => {
            return Err(format!(
                "ssi outside domain returned the wrong typed error: {other:?}"
            ));
        }
    }
    let zero_knots = KnotVector::from(vec![0.0, 1.0]);
    let zero_surface = BsplineSurface::new_unchecked(
        (zero_knots.clone(), zero_knots),
        vec![vec![Vector4::new(0.0, 0.0, 0.0, 1.0)]],
    );
    let zero_patch = GeneralSurfacePatch::new(zero_surface, domain)
        .map_err(|error| format!("ssi degree-zero patch could not be built: {error:?}"))?;
    match intersect_surface_patches_with_scratch(&zero_patch, &patch_a, 1.0e-7, &mut scratch) {
        Err(SsiError::UnsupportedSurface) => {}
        Ok(result) => {
            return Err(format!(
                "[SILENT_WRONG_BOUNDARY] ssi unsupported degree-zero surface returned Ok with {} branches instead of a typed error",
                result.branches.len()
            ));
        }
        Err(other) => {
            return Err(format!(
                "ssi unsupported surface returned the wrong typed error: {other:?}"
            ));
        }
    }
    let recovered =
        intersect_surface_patches_with_scratch(&patch_a, &patch_b, 1.0e-7, &mut scratch)
            .map_err(|error| format!("ssi scratch recovery after error failed: {error:?}"))?;
    if recovered.is_empty() {
        return Err(
            "[SILENT_WRONG_BOUNDARY] ssi scratch recovery returned Ok(Disjoint)".to_owned(),
        );
    }
    Ok(())
}

fn ssi_topology_contract() -> Result<(), String> {
    let mut probes = ssi_public_probes();
    probes.extend(ssi_holdout_probes());
    let mut scratch = SsiScratch::new();
    for probe in &probes {
        let (patch_a, patch_b) = ssi_make_patches(*probe)?;
        let first =
            intersect_surface_patches_with_scratch(&patch_a, &patch_b, 1.0e-7, &mut scratch)
                .map_err(|error| format!("ssi {probe} returned typed error {error:?}"))?;
        let second =
            intersect_surface_patches_with_scratch(&patch_a, &patch_b, 1.0e-7, &mut scratch)
                .map_err(|error| format!("ssi {probe} repeat returned typed error {error:?}"))?;
        if !ssi_intersection_bits_equal(&first, &second) {
            return Err(format!(
                "[SILENT_WRONG_BOUNDARY] ssi {probe}: repeated run was not bit-exact"
            ));
        }
        ssi_validate_probe(*probe, &first, &patch_a, &patch_b)?;
    }
    ssi_fail_closed_controls()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AcidChain {
    Fillet,
    Shell,
}

#[derive(Clone, Copy, Debug)]
struct AcidProbe {
    chain: AcidChain,
    first_radius: f64,
    second_radius: f64,
    finish_size: f64,
}

impl fmt::Display for AcidProbe {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let chain = match self.chain {
            AcidChain::Fillet => "fillet",
            AcidChain::Shell => "shell",
        };
        write!(
            formatter,
            "{chain}(r1={:.5},r2={:.5},size={:.5})",
            self.first_radius, self.second_radius, self.finish_size
        )
    }
}

const ACID_SEED: u64 = HOLDOUT_SEED ^ 0x4143_4944_5f41_4349;

fn acid_public_probes() -> Vec<AcidProbe> {
    let mut probes = Vec::new();
    for (first_radius, second_radius, finish_size) in [
        (2.0, 1.5, 0.5),
        (2.5, 2.0, 1.0),
        (3.0, 2.5, 2.0),
        (1.5, 3.0, 2.5),
    ] {
        probes.push(AcidProbe {
            chain: AcidChain::Fillet,
            first_radius,
            second_radius,
            finish_size,
        });
    }
    for (thickness, first_radius, second_radius) in [
        (0.5, 3.0, 3.5),
        (1.0, 2.5, 4.0),
        (2.0, 3.5, 3.0),
        (2.5, 4.0, 4.0),
    ] {
        probes.push(AcidProbe {
            chain: AcidChain::Shell,
            first_radius,
            second_radius,
            finish_size: thickness,
        });
    }
    probes
}

fn acid_holdout_probes() -> Vec<AcidProbe> {
    let mut rng = SplitMix64::new(ACID_SEED);
    (0..4)
        .map(|index| {
            let chain = if index % 2 == 0 {
                AcidChain::Fillet
            } else {
                AcidChain::Shell
            };
            match chain {
                AcidChain::Fillet => AcidProbe {
                    chain,
                    first_radius: 1.5 + 1.4 * rng.unit(),
                    second_radius: 1.5 + 1.4 * rng.unit(),
                    finish_size: 0.5 + 1.9 * rng.unit(),
                },
                AcidChain::Shell => AcidProbe {
                    chain,
                    first_radius: 2.2 + 2.0 * rng.unit(),
                    second_radius: 2.2 + 2.0 * rng.unit(),
                    finish_size: 0.4 + 2.2 * rng.unit(),
                },
            }
        })
        .collect()
}

fn acid_expected(probe: AcidProbe) -> (f64, f64) {
    match probe.chain {
        AcidChain::Fillet => {
            let height = 10.0_f64;
            let (r1, r2, rf) = (probe.first_radius, probe.second_radius, probe.finish_size);
            let removed_volume =
                PI * (r1 * r1 + r2 * r2) * height + height * rf * rf * (1.0 - PI / 4.0);
            let removed_area = 2.0 * PI * (r1 * r1 + r2 * r2) - 2.0 * PI * (r1 + r2) * height
                + height * rf * (2.0 - PI / 2.0)
                + 2.0 * rf * rf * (1.0 - PI / 4.0);
            (4000.0 - removed_volume, 1600.0 - removed_area)
        }
        AcidChain::Shell => {
            let (length, width, height) = (40.0_f64, 10.0_f64, 6.0_f64);
            let t = probe.finish_size;
            let inner_length = length - 2.0 * t;
            let inner_width = width - 2.0 * t;
            let inner_height = height - t;
            let volume = length * width * height - inner_length * inner_width * inner_height;
            let outer_area = 2.0 * (length * width + width * height + height * length);
            let area =
                outer_area + 2.0 * inner_width * inner_height + 2.0 * inner_height * inner_length;
            (volume, area)
        }
    }
}

fn acid_step_name(probe: AcidProbe) -> String {
    let mut name = String::from("matrix_acid_");
    for character in probe.to_string().chars() {
        if character.is_ascii_alphanumeric() {
            name.push(character);
        } else {
            name.push('_');
        }
    }
    name
}

fn acid_probe_candidate(probe: AcidProbe) -> Result<(BoundaryCandidate, (f64, f64)), String> {
    let expected = acid_expected(probe);
    let label = format!("matrix acid {probe}");
    let name = acid_step_name(probe);
    let solid = match probe.chain {
        AcidChain::Fillet => {
            let block = cuboid([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]);
            let first_drill = cylinder_z(8.0, 12.0, -1.0, probe.first_radius, 12.0, 4)?;
            let second_drill = cylinder_z(13.0, 7.0, -1.0, probe.second_radius, 12.0, 4)?;
            let after_first = difference(&block, &first_drill, PLANAR_TOL).map_err(|error| {
                format!("{label}: first hole refused: {}", describe_error(&error))
            })?;
            let after_second =
                difference(&after_first, &second_drill, PLANAR_TOL).map_err(|error| {
                    format!("{label}: second hole refused: {}", describe_error(&error))
                })?;
            let mut shell = after_second
                .boundaries()
                .first()
                .cloned()
                .ok_or_else(|| format!("{label}: drilled block has no shell"))?;
            let edges: Vec<Edge> = unique_edges(&shell)
                .into_iter()
                .filter(|edge| {
                    let (a, b) = (edge.front().point(), edge.back().point());
                    (a.z - b.z).abs() > 9.0
                        && a.x.abs() < 1.0e-9
                        && a.y.abs() < 1.0e-9
                        && b.x.abs() < 1.0e-9
                        && b.y.abs() < 1.0e-9
                })
                .collect();
            if edges.len() != 1 {
                return Err(format!(
                    "{label}: expected one vertical corner edge, found {}",
                    edges.len()
                ));
            }
            fillet_edges(
                &mut shell,
                &edges,
                Some(&FilletOptions::constant(probe.finish_size)),
            )
            .map_err(|error| format!("{label}: fillet refused: {error}"))?;
            Solid::try_new(vec![shell])
                .map_err(|error| format!("{label}: filleted solid invalid: {error:?}"))?
        }
        AcidChain::Shell => {
            let block = cuboid([0.0, 0.0, 0.0], [40.0, 10.0, 6.0]);
            let first_tool = cuboid([100.0, 0.0, 0.0], [105.0, 5.0, 5.0]);
            let second_tool = cuboid([-20.0, 0.0, 0.0], [-10.0, 5.0, 5.0]);
            let after_first = difference(&block, &first_tool, PLANAR_TOL).map_err(|error| {
                format!("{label}: first boolean refused: {}", describe_error(&error))
            })?;
            let after_second =
                difference(&after_first, &second_tool, PLANAR_TOL).map_err(|error| {
                    format!(
                        "{label}: second boolean refused: {}",
                        describe_error(&error)
                    )
                })?;
            let top = planar_face_on_plane(&after_second, &format!("{label} top"), 2, 6.0)?;
            shell_solid(&after_second, &[top], probe.finish_size)
                .map_err(|error| format!("{label}: shell refused: {error}"))?
        }
    };
    let expected_pair = expected;
    let in_memory_ok = require_watertight_and_si(&label, &solid, 0.005).is_ok();
    let expected_faces = Some(match probe.chain {
        AcidChain::Fillet => 15,
        AcidChain::Shell => 11,
    });
    match crate::check::step_reload_boundary_candidate_with_mesh_tolerance(
        &label,
        &name,
        &solid,
        expected,
        0.005,
        expected_faces,
    ) {
        Ok((candidate, expected)) => {
            let candidate = if in_memory_ok || candidate.failure_signature.is_some() {
                candidate
            } else {
                candidate.with_failure_signature(Some(FailureTriage::SilentWrongBoundary.code()))
            };
            Ok((candidate, expected))
        }
        Err(_) => Ok((
            BoundaryCandidate::new(f64::NAN, f64::NAN, false),
            expected_pair,
        )),
    }
}

fn acid_probe_fields(probe: AcidProbe) -> (Vec<f64>, Vec<bool>) {
    (
        vec![
            match probe.chain {
                AcidChain::Fillet => 0.0,
                AcidChain::Shell => 1.0,
            },
            probe.first_radius,
            probe.second_radius,
            probe.finish_size,
        ],
        vec![false, true, true, true],
    )
}

fn acid_probe_from_fields(fields: &[f64]) -> Option<AcidProbe> {
    if fields.len() != 4 || !fields.iter().all(|value| value.is_finite()) {
        return None;
    }
    let chain = match fields[0].round() as i64 {
        0 => AcidChain::Fillet,
        1 => AcidChain::Shell,
        _ => return None,
    };
    Some(AcidProbe {
        chain,
        first_radius: fields[1],
        second_radius: fields[2],
        finish_size: fields[3],
    })
}

fn multi_stage_acid() -> Result<(), String> {
    let mut probes = acid_public_probes();
    probes.extend(acid_holdout_probes());
    finish_matrix_sweep(
        "matrix multi-stage acid",
        ACID_SEED,
        &probes,
        acid_probe_candidate,
        acid_probe_fields,
        acid_probe_from_fields,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ThinWallKind {
    PlanarBox,
    CurvedCylinder,
}

impl ThinWallKind {
    const fn label(self) -> &'static str {
        match self {
            Self::PlanarBox => "planar-shell",
            Self::CurvedCylinder => "curved-cylinder-shell",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ThinWallProbe {
    kind: ThinWallKind,
    gap: f64,
}

impl fmt::Display for ThinWallProbe {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}(gap={:.6e})", self.kind.label(), self.gap)
    }
}

const THIN_WALL_SEED: u64 = HOLDOUT_SEED ^ 0x5448_494e_5741_4c4c;
const THIN_WALL_GAPS: [f64; 3] = [1.0e-2, 1.0e-3, 1.0e-4];

fn thin_wall_public_probes() -> Vec<ThinWallProbe> {
    [ThinWallKind::PlanarBox, ThinWallKind::CurvedCylinder]
        .into_iter()
        .flat_map(|kind| {
            THIN_WALL_GAPS
                .into_iter()
                .map(move |gap| ThinWallProbe { kind, gap })
        })
        .collect()
}

fn thin_wall_holdout_probes() -> Vec<ThinWallProbe> {
    let mut rng = SplitMix64::new(THIN_WALL_SEED);
    (0..2)
        .map(|index| {
            let kind = if index % 2 == 0 {
                ThinWallKind::PlanarBox
            } else {
                ThinWallKind::CurvedCylinder
            };
            let gap = 10.0_f64.powf(-4.0 + 2.0 * rng.unit());
            ThinWallProbe { kind, gap }
        })
        .collect()
}

fn thin_wall_expected(probe: ThinWallProbe) -> (f64, f64) {
    let gap = probe.gap;
    match probe.kind {
        ThinWallKind::PlanarBox => {
            let a = 10.0 - 2.0 * gap;
            let b = 8.0 - 2.0 * gap;
            let c = 6.0 - gap;
            (480.0 - a * b * c, 376.0 + 2.0 * b * c + 2.0 * c * a)
        }
        ThinWallKind::CurvedCylinder => {
            let (radius, height) = (2.0_f64, 1.0_f64);
            let inner_radius = radius - gap;
            let volume = PI * (radius * radius - inner_radius * inner_radius) * height;
            let area = 2.0 * PI * (radius + inner_radius) * height
                + 2.0 * PI * (radius * radius - inner_radius * inner_radius);
            (volume, area)
        }
    }
}

fn thin_wall_mesh_tolerance(gap: f64) -> f64 {
    (gap * 0.25).clamp(1.0e-6, 1.0e-2)
}

fn thin_wall_step_name(probe: ThinWallProbe) -> String {
    let mut name = String::from("matrix_thin_wall_");
    for character in probe.to_string().chars() {
        if character.is_ascii_alphanumeric() {
            name.push(character);
        } else {
            name.push('_');
        }
    }
    name
}

fn thin_wall_probe_candidate(
    probe: ThinWallProbe,
) -> Result<(BoundaryCandidate, (f64, f64)), String> {
    let expected = thin_wall_expected(probe);
    let label = format!("matrix thin wall {probe}");
    let name = thin_wall_step_name(probe);
    let solid = match probe.kind {
        ThinWallKind::PlanarBox => {
            let block = cuboid([0.0, 0.0, 0.0], [10.0, 8.0, 6.0]);
            let top = planar_face_on_plane(&block, "thin wall box top", 2, 6.0)?;
            shell_solid(&block, &[top], probe.gap)
                .map_err(|error| format!("{label}: shell refused: {error}"))?
        }
        ThinWallKind::CurvedCylinder => {
            let radius = 2.0_f64;
            let height = 1.0_f64;
            let inner_radius = radius - probe.gap;
            let outer: Wire = primitive::circle(
                Point3::new(radius, 0.0, 0.0),
                Point3::origin(),
                Vector3::unit_z(),
                4,
            );
            let inner: Wire = primitive::circle(
                Point3::new(inner_radius, 0.0, 0.0),
                Point3::origin(),
                Vector3::unit_z(),
                4,
            )
            .inverse();
            let plane = Plane::new(
                Point3::origin(),
                Point3::new(1.0, 0.0, 0.0),
                Point3::new(0.0, 1.0, 0.0),
            );
            let face = Face::new(vec![outer, inner], plane.into());
            builder::extrude(&face, Vector3::unit_z() * height)
        }
    };
    let mesh_tolerance = thin_wall_mesh_tolerance(probe.gap);
    let in_memory_ok = require_watertight_and_si(&label, &solid, mesh_tolerance).is_ok();
    let expected_faces = Some(match probe.kind {
        ThinWallKind::PlanarBox => 11,
        ThinWallKind::CurvedCylinder => 10,
    });
    match crate::check::step_reload_boundary_candidate_with_mesh_tolerance(
        &label,
        &name,
        &solid,
        expected,
        mesh_tolerance,
        expected_faces,
    ) {
        Ok((candidate, expected)) => {
            let candidate = if in_memory_ok || candidate.failure_signature.is_some() {
                candidate
            } else {
                candidate.with_failure_signature(Some(FailureTriage::SilentWrongBoundary.code()))
            };
            Ok((candidate, expected))
        }
        Err(_) => Ok((BoundaryCandidate::new(f64::NAN, f64::NAN, false), expected)),
    }
}

fn thin_wall_probe_fields(probe: ThinWallProbe) -> (Vec<f64>, Vec<bool>) {
    (
        vec![
            match probe.kind {
                ThinWallKind::PlanarBox => 0.0,
                ThinWallKind::CurvedCylinder => 1.0,
            },
            probe.gap,
        ],
        vec![false, true],
    )
}

fn thin_wall_probe_from_fields(fields: &[f64]) -> Option<ThinWallProbe> {
    if fields.len() != 2 || !fields.iter().all(|value| value.is_finite()) {
        return None;
    }
    let kind = match fields[0].round() as i64 {
        0 => ThinWallKind::PlanarBox,
        1 => ThinWallKind::CurvedCylinder,
        _ => return None,
    };
    Some(ThinWallProbe {
        kind,
        gap: fields[1],
    })
}

fn thin_wall_mesh_torture() -> Result<(), String> {
    let mut probes = thin_wall_public_probes();
    probes.extend(thin_wall_holdout_probes());
    finish_matrix_sweep(
        "matrix thin-wall mesh torture",
        THIN_WALL_SEED,
        &probes,
        thin_wall_probe_candidate,
        thin_wall_probe_fields,
        thin_wall_probe_from_fields,
    )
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
        assert_eq!(ssi_public_probes().len(), 16);
        assert_eq!(ssi_holdout_probes().len(), 4);
        assert_eq!(acid_public_probes().len(), 8);
        assert_eq!(acid_holdout_probes().len(), 4);
        assert_eq!(thin_wall_public_probes().len(), 6);
        assert_eq!(thin_wall_holdout_probes().len(), 2);
    }

    #[test]
    fn probe_minimizer_fields_round_trip() {
        let boolean = BooleanProbe::Slant {
            tilt_deg: 18.0,
            turn_deg: 90.0,
            radius: 1.926,
        };
        let (fields, _) = boolean_probe_fields(boolean);
        let rebuilt = boolean_probe_from_fields(&fields).expect("boolean rebuild");
        assert_eq!(format!("{rebuilt}"), format!("{boolean}"));

        let shell = ShellProbe {
            shape: ShellShape::BoxWithHole,
            ratio: 0.5,
        };
        let (fields, _) = shell_probe_fields(shell);
        let rebuilt = shell_probe_from_fields(&fields).expect("shell rebuild");
        assert_eq!(format!("{rebuilt}"), format!("{shell}"));

        let fillet = FilletProbe {
            shape: FilletShape::AllTwelve,
            ratio: 0.25,
        };
        let (fields, _) = fillet_probe_fields(fillet);
        let rebuilt = fillet_probe_from_fields(&fields).expect("fillet rebuild");
        assert_eq!(format!("{rebuilt}"), format!("{fillet}"));

        let acid = AcidProbe {
            chain: AcidChain::Fillet,
            first_radius: 2.0,
            second_radius: 1.5,
            finish_size: 0.5,
        };
        let (fields, _) = acid_probe_fields(acid);
        let rebuilt = acid_probe_from_fields(&fields).expect("acid rebuild");
        assert_eq!(format!("{rebuilt}"), format!("{acid}"));

        let thin = ThinWallProbe {
            kind: ThinWallKind::CurvedCylinder,
            gap: 1.0e-4,
        };
        let (fields, _) = thin_wall_probe_fields(thin);
        let rebuilt = thin_wall_probe_from_fields(&fields).expect("thin rebuild");
        assert_eq!(format!("{rebuilt}"), format!("{thin}"));
    }

    #[test]
    fn over_faceted_guard_uses_face_and_triangle_expectations() {
        use crate::check::over_faceted_signature;
        assert_eq!(over_faceted_signature(12, 200, Some(6)), None);
        assert_eq!(
            over_faceted_signature(600, 1_000, Some(6)),
            Some("OVER_FACETED")
        );
        assert_eq!(over_faceted_signature(1, 5_000, None), Some("OVER_FACETED"));
    }
}
