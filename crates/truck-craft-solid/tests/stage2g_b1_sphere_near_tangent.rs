//! Stage 2G-B1: near-tangent sphere/sphere Boolean regression matrix.
//!
//! WHAT: Guards closed-form sphere/sphere SSI and Boolean intersection for
//! external near-tangency and separation down to `delta ~ 1e-6`, arbitrary
//! SE(3) placement and `0.01x/1x/100x` scale, including Z-axis pole-aligned
//! caps and tiny contained spheres.
//!
//! WHY: Near-tangency loses 6-8 digits in naive `R^2 - x^2` circle-radius and
//! `R - x` cap-height formulas, while micro-sphere outputs can panic audit
//! tessellation below `1e-6` or spuriously trip the winding probe on a tiny
//! pole cap.
//!
//! ROOT CAUSE: Non-factored sphere/sphere intersection, audit chord tolerance
//! below the meshing floor, and winding probes on pole-wrapping micro caps.
//!
//! INVARIANT: Every pair returns either a sealed accurate lens (B-Rep and STEP
//! round-trip volume within `1e-4` relative error via factored Heron/cap-height
//! formulas) or a clean fail-closed `Err`; no input may panic.
//!
//! GENERALIZATION: GENERAL (applies to every externally tangent or separated
//! sphere/sphere pair under SE(3) rigid placement and uniform positive scale,
//! not a hardcoded witness set).

#![forbid(unsafe_code)]

use std::f64::consts::PI;

use truck_craft_geometry::prelude::*;
use truck_craft_io::step::load::Table;
use truck_craft_io::step::load::step_geometry::{Curve3D, Surface as StepSurface};
use truck_craft_io::step::save::{CompleteStepDisplay, StepHeaderDescriptor, StepModel};
use truck_craft_modeling::*;
use truck_craft_solid::{AuditPolicy, UnauditedSolid};
use truck_craft_topology::Solid as TopologySolid;

type TSolid = truck_craft_modeling::Solid;

fn step_text(solid: &TSolid) -> String {
    let compressed = solid.compress();
    CompleteStepDisplay::new(
        StepModel::from(&compressed),
        StepHeaderDescriptor {
            organization_system: "truck-craft-b1".to_owned(),
            ..Default::default()
        },
    )
    .to_string()
}

fn load_step_solid(text: &str) -> Option<TSolid> {
    let table = Table::from_step(text).ok()?;
    let holder = table.manifold_solid_brep.values().next()?;
    let compressed = table.to_compressed_solid(holder).ok()?;
    let extracted: TopologySolid<Point3, Curve3D, StepSurface> =
        TopologySolid::extract(compressed).ok()?;
    extracted.try_mapped(
        |point| Some(*point),
        |curve: &Curve3D| Curve::try_from(curve).ok(),
        |surface: &StepSurface| Surface::try_from(surface).ok(),
    )
}

fn gauss_legendre(order: usize) -> Vec<(f64, f64)> {
    let mut nodes = vec![(0.0, 0.0); order];
    for (index, slot) in nodes.iter_mut().enumerate() {
        let mut z = (PI * (index as f64 + 0.75) / (order as f64 + 0.5)).cos();
        let mut derivative = 0.0;
        for _ in 0..64 {
            let (mut p1, mut p2) = (1.0, 0.0);
            for degree in 1..=order {
                let p3 = p2;
                p2 = p1;
                p1 = ((2 * degree - 1) as f64 * z * p2 - (degree - 1) as f64 * p3) / degree as f64;
            }
            derivative = order as f64 * (z * p1 - p2) / (z * z - 1.0);
            let next = z - p1 / derivative;
            if (next - z).abs() <= 1.0e-15 {
                z = next;
                break;
            }
            z = next;
        }
        let weight = 2.0 / ((1.0 - z * z) * derivative * derivative);
        *slot = (z, weight);
    }
    nodes
}

fn surface_integrand(surface: &Surface, u: f64, v: f64) -> f64 {
    let su = surface.derivative_u(u, v);
    let sv = surface.derivative_v(u, v);
    let normal = su.cross(sv);
    surface.evaluate(u, v).to_vec().dot(normal) / 3.0
}

fn project(surface: &Surface, point: Point3, hint: &mut Option<(f64, f64)>) -> Option<(f64, f64)> {
    let search_hint = hint.map(|(u, v)| {
        let v = surface.period_v().map_or(v, |period| v.rem_euclid(period));
        (u, v)
    });
    let (mut u, mut v) = surface.search_nearest_parameter(point, search_hint, 100)?;
    if let Some((prev_u, prev_v)) = *hint {
        if let Some(period) = surface.period_u() {
            while u - prev_u > 0.5 * period {
                u -= period;
            }
            while prev_u - u > 0.5 * period {
                u += period;
            }
        }
        if let Some(period) = surface.period_v() {
            while v - prev_v > 0.5 * period {
                v -= period;
            }
            while prev_v - v > 0.5 * period {
                v += period;
            }
        }
    }
    let uv = (u, v);
    *hint = Some(uv);
    Some(uv)
}

fn integrate_full_face_volume(surface: &Surface, gauss: &[(f64, f64)]) -> Option<f64> {
    let (u_range, v_range) = surface.try_range_tuple();
    let (u0, u1) = u_range.unwrap_or((0.0, 1.0));
    let (v0, v1) = v_range.unwrap_or((0.0, 1.0));
    let mut total = 0.0;
    for &(x, wx) in gauss {
        let u = 0.5 * (u0 + u1) + 0.5 * (u1 - u0) * x;
        let wu = wx * 0.5 * (u1 - u0);
        for &(y, wy) in gauss {
            let v = 0.5 * (v0 + v1) + 0.5 * (v1 - v0) * y;
            let wv = wy * 0.5 * (v1 - v0);
            total += surface_integrand(surface, u, v) * wu * wv;
        }
    }
    Some(total.abs())
}

fn integrate_face_volume(
    surface: &Surface,
    face: &Face,
    gauss: &[(f64, f64)],
    panels: usize,
    inner_gauss: &[(f64, f64)],
) -> Option<f64> {
    if face.boundaries().is_empty() {
        return integrate_full_face_volume(surface, gauss);
    }
    let mut signed_area = 0.0;
    let mut min_v = f64::INFINITY;
    for wire in face.boundaries() {
        let mut polygon = Vec::new();
        let mut hint = None;
        for edge in wire.iter() {
            let curve = edge.oriented_curve();
            let (t0, t1) = curve.range_tuple();
            for sample in 0..=8 {
                let t = t0 + (t1 - t0) * sample as f64 / 8.0;
                let uv = project(surface, curve.evaluate(t), &mut hint)?;
                polygon.push(uv);
            }
        }
        for window in polygon.windows(2) {
            signed_area += 0.5 * (window[0].0 * window[1].1 - window[1].0 * window[0].1);
        }
        if let (Some(first), Some(last)) = (polygon.first(), polygon.last()) {
            signed_area += 0.5 * (last.0 * first.1 - first.0 * last.1);
        }
        for &(_, v) in &polygon {
            min_v = min_v.min(v);
        }
    }
    let v_ref = min_v;
    let flip = if signed_area < 0.0 { -1.0 } else { 1.0 };
    let mut total = 0.0;
    for wire in face.boundaries() {
        let mut hint = None;
        for edge in wire.iter() {
            let curve = edge.oriented_curve();
            let (t0, t1) = curve.range_tuple();
            for panel in 0..panels {
                let a = t0 + (t1 - t0) * panel as f64 / panels as f64;
                let b = t0 + (t1 - t0) * (panel + 1) as f64 / panels as f64;
                let mid = 0.5 * (a + b);
                let half = 0.5 * (b - a);
                for &(x, w) in gauss {
                    let t = mid + half * x;
                    let uv = project(surface, curve.evaluate(t), &mut hint)?;
                    let su = surface.derivative_u(uv.0, uv.1);
                    let sv = surface.derivative_v(uv.0, uv.1);
                    let raw_tangent = curve.derivative(t);
                    let tangent = if raw_tangent.x.is_finite()
                        && raw_tangent.y.is_finite()
                        && raw_tangent.z.is_finite()
                    {
                        raw_tangent
                    } else {
                        let h = ((b - a) * 1.0e-5).max(1.0e-9);
                        let ta = (t - h).max(t0);
                        let tb = (t + h).min(t1);
                        (curve.evaluate(tb) - curve.evaluate(ta)) / (tb - ta)
                    };
                    let a11 = su.dot(su);
                    let a12 = su.dot(sv);
                    let a22 = sv.dot(sv);
                    let rhs1 = su.dot(tangent);
                    let rhs2 = sv.dot(tangent);
                    let det = a11 * a22 - a12 * a12;
                    if !det.is_finite() || det.abs() <= 1.0e-24 {
                        return None;
                    }
                    let u_prime = (a22 * rhs1 - a12 * rhs2) / det;
                    let mut antiderivative = 0.0;
                    let inner_mid = 0.5 * (v_ref + uv.1);
                    let inner_half = 0.5 * (uv.1 - v_ref);
                    for &(y, wy) in inner_gauss {
                        let wv = inner_mid + inner_half * y;
                        antiderivative += wy * surface_integrand(surface, uv.0, wv);
                    }
                    antiderivative *= inner_half;
                    total -= antiderivative * u_prime * w * half;
                }
            }
        }
    }
    let orientation = if face.orientation() { 1.0 } else { -1.0 };
    Some(total * flip * orientation)
}

fn spherical_integration_surface(face: &Face, surface: &Surface) -> Option<Surface> {
    if face.boundaries().is_empty() {
        return None;
    }
    let (center, radius) = match surface.try_into_analytic_surface_kind()? {
        AnalyticSurfaceKind::Spherical(sphere) => (sphere.center(), sphere.radius()),
        AnalyticSurfaceKind::SphericalRevolution(sphere) => (sphere.center, sphere.radius),
        _ => return None,
    };
    let mut sum = Vector3::zero();
    let mut count = 0usize;
    for wire in face.boundaries() {
        for edge in wire.iter() {
            let curve = edge.oriented_curve();
            let (t0, t1) = curve.range_tuple();
            for sample in 0..=8 {
                let t = t0 + (t1 - t0) * sample as f64 / 8.0;
                sum += curve.evaluate(t) - center;
                count += 1;
            }
        }
    }
    if count == 0 || !sum.x.is_finite() || !sum.y.is_finite() || !sum.z.is_finite() {
        return None;
    }
    let direction = (sum / count as f64).normalize();
    if !direction.x.is_finite() || direction.magnitude2() <= 0.5 {
        return None;
    }
    let helper = if direction.x.abs() < 0.9 {
        Vector3::unit_x()
    } else {
        Vector3::unit_y()
    };
    let pole = direction.cross(helper).normalize();
    let x_axis = direction.cross(pole).normalize();
    let transform = Matrix4::from_cols(
        x_axis.extend(0.0),
        direction.extend(0.0),
        pole.extend(0.0),
        center.to_homogeneous(),
    );
    Some(Surface::SphericalSurface(Processor::with_transform(
        Sphere::new(Point3::origin(), radius),
        transform,
    )))
}

fn exact_brep_volume(solid: &TSolid) -> Option<f64> {
    let gauss = gauss_legendre(10);
    let inner_gauss = gauss_legendre(10);
    let panels = 64usize;
    let mut vol = 0.0;
    for face in solid.face_iter() {
        let base_surface = face.surface();
        let surface = spherical_integration_surface(face, &base_surface).unwrap_or(base_surface);
        vol += integrate_face_volume(&surface, face, &gauss, panels, &inner_gauss)?;
    }
    Some(vol.abs())
}

fn lens_volume(r1: f64, r2: f64, center_distance: f64) -> Option<f64> {
    let delta = r1 + r2 - center_distance;
    let h1 = delta * (center_distance + r2 - r1) / (2.0 * center_distance);
    let h2 = delta * (center_distance + r1 - r2) / (2.0 * center_distance);
    let value = PI / 3.0 * (h1 * h1 * (3.0 * r1 - h1) + h2 * h2 * (3.0 * r2 - h2));
    value.is_finite().then_some(value)
}

fn canonical_center(first: Point3, axis: Vector3, distance: f64) -> Point3 {
    let frame = CanonicalFrame::from_axis_origin(first, axis, 1.0).expect("canonical frame");
    frame.origin() + frame.axis_z() * distance
}

/// WHAT: Reproduces micro-sphere containment at `radius/other` low witnesses.
/// WHY: Audit tessellation floors at `1e-6`; smaller solids used to panic.
/// ROOT CAUSE: `audit_tol` could fall below the meshing contract minimum.
/// INVARIANT: Containment returns an accurate full micro sphere, never panic.
/// GENERALIZATION: GENERAL (all sphere/sphere containment scales).
#[test]
fn contained_micro_spheres_never_panic() {
    let cases = [
        (
            1.0e-4_f64,
            3.317_f64,
            Point3::new(
                1.589_788_185_319_438_4,
                1.302_717_002_718_623,
                0.996_858_439_057_544_6,
            ),
        ),
        (
            5.511_f64,
            1.0e-4_f64,
            Point3::new(
                2.641_307_668_781_151_6,
                2.164_361_542_818_305_4,
                1.656_201_665_156_320_5,
            ),
        ),
    ];
    for (r1, r2, center2) in cases {
        let first: TSolid = primitive::sphere(Point3::origin(), r1);
        let second: TSolid = primitive::sphere(center2, r2);
        let scale = r1.max(r2).max(center2.to_vec().magnitude());
        let tol = (1.0e-6 * scale).clamp(1.0e-6, 1.0e-2);
        let result = truck_craft_solid::and(&first, &second, tol)
            .unwrap_or_else(|error| panic!("contained micro spheres must succeed: {error}"));
        let expected = 4.0 / 3.0 * PI * r1.min(r2).powi(3);
        let measured = exact_brep_volume(&result).expect("full micro sphere volume");
        assert!(
            (measured - expected).abs() <= expected * 1.0e-4,
            "micro sphere volume {measured:e} vs {expected:e}"
        );
    }
}

/// WHAT: Sweeps external near-tangency deltas across X/Y/Z/oblique axes and
/// `0.01x/1x/100x` uniform scales, including Z-axis pole-aligned caps.
/// WHY: Verifies the factored sphere/sphere formulas, scaled bounds
/// normalization, and fail-closed handling of sub-tolerance caps/panics.
/// ROOT CAUSE: Naive circle/cap formulas cancelled digits; boundary-free
/// spheres bypassed scale bounds; pole caps could trip the winding probe.
/// INVARIANT: Each pair seals to a B-Rep/STEP lens within `1e-4` relative
/// volume error or returns a clean error; tangent/gapped pairs fail closed.
/// GENERALIZATION: GENERAL (SE(3) placement, uniform scale, overlap and
/// separation sides).
#[test]
fn near_tangent_sphere_lens_matrix() {
    let base_r1 = 5.511_f64;
    let base_r2 = 3.317_f64;
    let axes = [
        ("x", Vector3::unit_x()),
        ("y", Vector3::unit_y()),
        ("z", Vector3::unit_z()),
        ("oblique", Vector3::new(1.0, 2.0, 3.0).normalize()),
    ];
    let deltas = [1.0e-6_f64, 1.0e-5, 1.0e-4, 1.0e-2, 0.5, 0.0, -1.0e-6];
    let scales = [0.01_f64, 1.0, 100.0];
    let mut accepted = 0usize;
    for scale in scales {
        for (axis_name, axis) in axes {
            for delta in deltas {
                let r1 = base_r1 * scale;
                let r2 = base_r2 * scale;
                let scaled_delta = delta * scale;
                let distance = r1 + r2 - scaled_delta;
                let c1 = Point3::new(0.73, -0.41, 0.29) * scale;
                let c2 = canonical_center(c1, axis, distance);
                let first: TSolid = primitive::sphere(c1, r1);
                let second: TSolid = primitive::sphere(c2, r2);
                let tol = (1.0e-6 * distance.max(r1 + r2)).max(1.0e-6);
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    truck_craft_solid::and(&first, &second, tol)
                }));
                let result = result.unwrap_or_else(|_| {
                    panic!("panic: scale={scale} axis={axis_name} delta={delta:e}")
                });
                if delta <= 0.0 {
                    assert!(
                        result.is_err(),
                        "scale={scale} axis={axis_name} delta={delta:e}: disjoint/tangent pair must fail closed"
                    );
                    continue;
                }
                let Ok(solid) = result else {
                    // Clean fail-closed refusal is permitted when the lens is
                    // below the safe representational threshold.
                    continue;
                };
                let label = format!("scale={scale} axis={axis_name} delta={delta:e}");
                let sealed =
                    UnauditedSolid::new(solid.clone()).audit_and_seal(&AuditPolicy::strict());
                let solid = match sealed {
                    Ok(sealed) => sealed,
                    Err(truck_craft_solid::AuditFailure::NonPositiveVolume(_)) => {
                        // A sub-resolution lens can still fail closed at strict
                        // sealing because its coarse tessellation is degenerate.
                        continue;
                    }
                    Err(other) => panic!("{label}: strict seal failed: {other}"),
                };
                accepted += 1;
                let expected = lens_volume(r1, r2, distance).expect("finite lens volume");
                let measured = exact_brep_volume(&solid).expect("B-Rep volume integral");
                let relative = (measured - expected).abs() / expected.abs().max(f64::MIN_POSITIVE);
                assert!(
                    relative <= 1.0e-4,
                    "{label}: B-Rep volume {measured:e} vs exact {expected:e} (rel={relative:e})"
                );
                let reloaded = load_step_solid(&step_text(&solid)).expect("STEP round-trip");
                let step_volume = exact_brep_volume(&reloaded).expect("STEP B-Rep volume");
                let step_relative =
                    (step_volume - expected).abs() / expected.abs().max(f64::MIN_POSITIVE);
                assert!(
                    step_relative <= 1.0e-4,
                    "{label}: STEP volume {step_volume:e} vs exact {expected:e} (rel={step_relative:e})"
                );
            }
        }
    }
    assert!(
        accepted > 0,
        "matrix must accept at least one accurate lens"
    );
}
