//! Suite M: MassingCraft architectural massing cases.
//!
//! These are the shapes an architectural massing adapter (`.mscraft`) sends to
//! the kernel: stacked floors with coplanar joints, a spherical dome cut flat,
//! and a B-spline lofted tower with a lift core. Each case measures the TCB
//! volume checks, the Antipodal winding probes and its own release wall time
//! (recorded by the harness as `duration`).

use super::super::check::{
    PLANAR_TOL, audit_solid, audit_winding, cuboid, cylinder_z, describe_error, sphere,
};
use crate::{BenchCase, Suite};
use monstertruck_geometry::prelude::{Point3, Vector3};
use monstertruck_meshing::prelude::*;
use monstertruck_modeling::*;
use monstertruck_solid::{and, difference, or};
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::result::Result;

macro_rules! case {
    ($name:literal, $description:literal, $run:expr) => {
        BenchCase {
            id: concat!("m/", $name),
            suite: Suite::M,
            description: $description,
            run: $run,
        }
    };
}

/// Returns all Suite M cases.
pub fn cases() -> Vec<BenchCase> {
    vec![
        case!(
            "stepped_tower_coplanar_union",
            "four coplanar stacked floors unioned into one tower",
            stepped_tower_coplanar_union
        ),
        case!(
            "cut_spherical_dome_roof",
            "spherical dome roof cut flat, analytic carrier must survive",
            cut_spherical_dome_roof
        ),
        case!(
            "bspline_loft_core_cut",
            "B-spline lofted tower ring with a through lift core",
            bspline_loft_core_cut
        ),
    ]
}

/// Four floors stacked on coplanar faces. The union must keep every tier and
/// the total volume is the exact sum (the tiers only share faces).
fn stepped_tower_coplanar_union() -> Result<(), String> {
    let tiers = [
        ([-20.0, -20.0, 0.0], [20.0, 20.0, 10.0]),
        ([-15.0, -15.0, 10.0], [15.0, 15.0, 20.0]),
        ([-10.0, -10.0, 20.0], [10.0, 10.0, 30.0]),
        ([-5.0, -5.0, 30.0], [5.0, 5.0, 40.0]),
    ];
    let mut tower = cuboid(tiers[0].0, tiers[0].1);
    for (index, (min, max)) in tiers.iter().enumerate().skip(1) {
        tower = or(&tower, &cuboid(*min, *max), PLANAR_TOL).map_err(|error| {
            format!(
                "stepped tower union failed at tier {index}: {}",
                describe_error(&error)
            )
        })?;
    }
    let audit = audit_solid("stepped tower", &tower, 0.01)?;
    let expected = tiers
        .iter()
        .map(|(min, max)| (max[0] - min[0]) * (max[1] - min[1]) * (max[2] - min[2]))
        .sum::<f64>();
    let allowed = 1.0e-3 * expected;
    if (audit.volume - expected).abs() > allowed {
        return Err(format!(
            "stepped tower: volume {:.6}, expected {expected:.6} (a tier was lost or duplicated)",
            audit.volume
        ));
    }
    audit_winding("stepped tower", &tower, 0.01).map(|_| ())
}

/// A hemisphere-like dome roof cut flat at `z = 10`. The cut must keep the
/// analytic spherical carrier instead of replacing it with a spline net.
fn cut_spherical_dome_roof() -> Result<(), String> {
    let radius = 20.0;
    let cut_height = 10.0;
    let ball = sphere(Point3::origin(), radius, 12)?;
    let upper_half_space = cuboid(
        [-radius - 1.0, -radius - 1.0, cut_height],
        [radius + 1.0, radius + 1.0, radius + 1.0],
    );
    let dome = and(&ball, &upper_half_space, PLANAR_TOL)
        .map_err(|error| format!("dome roof flat cut failed: {}", describe_error(&error)))?;
    let audit = audit_solid("dome roof", &dome, 0.01)?;
    let expected = PI * cut_height * cut_height * (3.0 * radius - cut_height) / 3.0;
    let allowed = 5.0e-3 * expected;
    if (audit.volume - expected).abs() > allowed {
        return Err(format!(
            "dome roof: volume {:.6}, expected {expected:.6}",
            audit.volume
        ));
    }
    let carriers = carrier_summary(&dome);
    let analytic = carriers.get("revolution").copied().unwrap_or(0)
        + carriers.get("spherical").copied().unwrap_or(0);
    let spline =
        carriers.get("bspline").copied().unwrap_or(0) + carriers.get("nurbs").copied().unwrap_or(0);
    if analytic == 0 {
        return Err(format!(
            "dome roof: the analytic spherical carrier was lost ({carriers:?})"
        ));
    }
    if spline > 0 {
        return Err(format!(
            "dome roof: the spherical carrier was converted to a spline net ({carriers:?})"
        ));
    }
    audit_winding("dome roof", &dome, 0.01).map(|_| ())
}

/// A lofted tower ring (radii 10, 6, 8 at z 0, 15, 30) with a 3 mm-radius lift
/// core cut through it. The loft's NURBS carrier must survive the cut.
fn bspline_loft_core_cut() -> Result<(), String> {
    let sections = [(10.0, 0.0), (6.0, 15.0), (8.0, 30.0)];
    let wires: Vec<Wire> = sections
        .iter()
        .map(|(radius, z)| {
            primitive::circle(
                Point3::new(*radius, 0.0, *z),
                Point3::new(0.0, 0.0, *z),
                Vector3::unit_z(),
                16,
            )
        })
        .collect();
    let side: Shell =
        builder::try_skin_wires(&wires).map_err(|error| format!("loft skin failed: {error:?}"))?;
    let bottom = builder::try_attach_plane(&[wires[0].clone()])
        .map_err(|error| format!("loft bottom cap failed: {error:?}"))?;
    let top = builder::try_attach_plane(&[wires[2].clone()])
        .map_err(|error| format!("loft top cap failed: {error:?}"))?;
    let solid = [false, true]
        .into_iter()
        .flat_map(|invert_bottom| {
            [false, true]
                .into_iter()
                .map(move |invert_top| (invert_bottom, invert_top))
        })
        .find_map(|(invert_bottom, invert_top)| {
            let mut shell = side.clone();
            let mut bottom = bottom.clone();
            let mut top = top.clone();
            if invert_bottom {
                bottom.invert();
            }
            if invert_top {
                top.invert();
            }
            shell.push(bottom);
            shell.push(top);
            Solid::try_new(vec![shell]).ok()
        })
        .ok_or_else(|| {
            "loft shell with caps is not closed and oriented in any cap orientation".to_owned()
        })?;
    let before = carrier_summary(&solid);
    if before.get("bspline").copied().unwrap_or(0) + before.get("nurbs").copied().unwrap_or(0) == 0
    {
        return Err(format!("loft body has no NURBS carrier: {before:?}"));
    }
    let core = cylinder_z(0.0, 0.0, -1.0, 3.0, 32.0, 16)?;
    let result = difference(&solid, &core, PLANAR_TOL)
        .map_err(|error| format!("lift core cut failed: {}", describe_error(&error)))?;
    let audit = audit_solid("lofted tower with lift core", &result, 0.01)?;
    // Exact ring volume from the linear section radii, minus the core.
    let expected = PI * 1720.0 - PI * 9.0 * 30.0;
    let allowed = 2.0e-2 * expected;
    if (audit.volume - expected).abs() > allowed {
        return Err(format!(
            "lofted tower with lift core: volume {:.6}, expected {expected:.6}",
            audit.volume
        ));
    }
    let after = carrier_summary(&result);
    if after.get("bspline").copied().unwrap_or(0) + after.get("nurbs").copied().unwrap_or(0) == 0 {
        return Err(format!(
            "lift core cut lost the loft NURBS carrier: before={before:?} after={after:?}"
        ));
    }
    audit_winding("lofted tower with lift core", &result, 0.01).map(|_| ())
}

/// Counts faces by the kind of carrier surface they keep.
fn carrier_summary(solid: &Solid) -> BTreeMap<&'static str, usize> {
    solid
        .face_iter()
        .fold(BTreeMap::new(), |mut summary, face| {
            *summary.entry(carrier_name(&face.surface())).or_default() += 1;
            summary
        })
}

/// Short stable name of a surface carrier kind.
fn carrier_name(surface: &Surface) -> &'static str {
    match surface {
        Surface::Plane(_) => "plane",
        Surface::BsplineSurface(_) => "bspline",
        Surface::NurbsSurface(_) => "nurbs",
        Surface::RevolutionSurface(_) => "revolution",
        Surface::TsplineSurface(_) => "tspline",
        Surface::SphericalSurface(_) => "spherical",
        Surface::ToroidalSurface(_) => "torus",
    }
}
