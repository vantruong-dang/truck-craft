use std::f64::consts::{FRAC_PI_2, PI};
use truck_craft_assembly::kinematics::{
    GearConstraint, GearMesh, GearTrain, KinematicError, RevoluteJoint,
};
use truck_craft_core::cgmath64::{
    InnerSpace, Matrix3, Matrix4, Point3, Rad, SquareMatrix, Vector3,
};

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    let error = (actual - expected).abs();
    assert!(
        error <= tolerance,
        "expected {expected}, got {actual}, error {error}"
    );
}

fn rotation(m: Matrix4) -> Matrix3 {
    Matrix3::from_cols(m.x.truncate(), m.y.truncate(), m.z.truncate())
}

fn transform_point(m: Matrix4, p: Point3) -> Point3 {
    let h = m * p.to_homogeneous();
    Point3::new(h.x / h.w, h.y / h.w, h.z / h.w)
}

fn assert_rigid_orientation(m: Matrix4) {
    let r = rotation(m);
    assert_close(r.determinant(), 1.0, 1.0e-10);
    let columns = [r.x, r.y, r.z];
    for (i, a) in columns.iter().enumerate() {
        assert_close(a.dot(*a), 1.0, 1.0e-10);
        for b in columns.iter().skip(i + 1) {
            assert_close(a.dot(*b), 0.0, 1.0e-10);
        }
    }
}

fn angle_difference_mod_tau_degrees(a: f64, b: f64) -> f64 {
    let diff = (a - b).rem_euclid(2.0 * PI);
    diff.min(2.0 * PI - diff).to_degrees()
}

// WHY: A revolute joint must support an arbitrary SE(3) axis, continuous angles, and bounded angles without distorting rigid orientation.
// ENTRY: RevoluteJoint::new, with_limits, transform_at, set_angle, pose_at.
// HOW: Rotate points about an off-origin skewed axis through many turns, verify fixed axis/origin and orthonormal det=+1 poses, then check limit and validation errors.
#[test]
fn revolute_arbitrary_se3_axis_and_limits() {
    let origin = Point3::new(13.5, -4.25, 30.0);
    let raw_axis = Vector3::new(2.0, -1.0, 0.5);
    let unit_axis = raw_axis / raw_axis.magnitude();
    let joint = RevoluteJoint::new(origin, raw_axis).unwrap();
    assert_close(joint.axis().magnitude(), 1.0, 1.0e-15);
    assert_eq!(joint.limits(), None);

    let probe = Point3::new(-3.0, 8.0, 12.0);
    let probe2 = Point3::new(7.0, -2.0, 5.0);
    let distance = (probe - probe2).magnitude();
    for angle in [0.0, 0.37, -2.1, 4.0 * PI + 0.25, -13.75 * PI] {
        let m = joint.transform_at(angle).unwrap();
        let moved_origin = transform_point(m, origin);
        assert_close((moved_origin - origin).magnitude(), 0.0, 1.0e-9);
        assert_close(
            (rotation(m) * unit_axis - unit_axis).magnitude(),
            0.0,
            1.0e-12,
        );
        assert_rigid_orientation(m);
        let moved_probe = transform_point(m, probe);
        let moved_probe2 = transform_point(m, probe2);
        assert_close((moved_probe - moved_probe2).magnitude(), distance, 1.0e-9);
    }

    let initial_pose = Matrix4::from_translation(Vector3::new(-7.0, 11.0, 2.0))
        * Matrix4::from_axis_angle(Vector3::new(0.0, 1.0, 0.0), Rad(0.6));
    let posed = joint.pose_at(2.75, initial_pose).unwrap();
    assert_rigid_orientation(posed);

    let limited = RevoluteJoint::new(origin, raw_axis)
        .unwrap()
        .with_limits(-FRAC_PI_2, FRAC_PI_2)
        .unwrap();
    assert!(limited.transform_at(FRAC_PI_2).is_ok());
    assert_eq!(
        limited.transform_at(FRAC_PI_2 + 0.001),
        Err(KinematicError::AngleOutOfLimits)
    );
    assert_eq!(
        limited.transform_at(-FRAC_PI_2 - 0.001),
        Err(KinematicError::AngleOutOfLimits)
    );
    let mut mutable = limited;
    assert_eq!(
        mutable.set_angle(f64::NAN),
        Err(KinematicError::InvalidAngle)
    );
    assert!(mutable.set_angle(0.25).is_ok());
    assert!(joint.transform_at(100.0 * PI).is_ok());

    assert_eq!(
        RevoluteJoint::new(origin, Vector3::new(0.0, 0.0, 0.0)).unwrap_err(),
        KinematicError::InvalidAxis
    );
    assert_eq!(
        RevoluteJoint::new(Point3::new(f64::INFINITY, 0.0, 0.0), raw_axis).unwrap_err(),
        KinematicError::InvalidOrigin
    );
    assert_eq!(
        limited.with_limits(1.0, -1.0).unwrap_err(),
        KinematicError::InvalidLimits
    );
}

// WHY: Gear constraints must use an arbitrary ratio and encode external/internal mesh reversal without assuming 1:3 or a Z axis.
// ENTRY: GearConstraint::new, effective_ratio, driven_angle, driver_angle.
// HOW: Sweep multiple signed ratios and both mesh kinds over positive, negative, and multi-turn angles, checking forward/inverse consistency and rejected inputs.
#[test]
fn gear_constraints_arbitrary_ratios_and_mesh_directions() {
    let cases = [
        (3.0, GearMesh::External, -3.0),
        (3.0, GearMesh::Internal, 3.0),
        (-2.0 / 5.0, GearMesh::External, 2.0 / 5.0),
        (-2.0 / 5.0, GearMesh::Internal, -2.0 / 5.0),
        (5.0 / 2.0, GearMesh::External, -5.0 / 2.0),
        (7.0 / 3.0, GearMesh::Internal, 7.0 / 3.0),
    ];
    for (ratio, mesh, expected_effective) in cases {
        let gear = GearConstraint::new("driver", "driven", ratio, mesh).unwrap();
        assert_close(gear.effective_ratio(), expected_effective, 1.0e-15);
        for angle in [0.0, 0.01, PI, -3.5 * PI, 12.25] {
            let driven = gear.driven_angle(angle).unwrap();
            assert_close(driven, angle * expected_effective, 1.0e-12);
            let inverse = gear.driver_angle(driven).unwrap();
            assert_close(inverse, angle, 1.0e-11);
        }
    }

    assert_eq!(
        GearConstraint::new("a", "a", 2.0, GearMesh::External).unwrap_err(),
        KinematicError::SelfConstraint
    );
    assert_eq!(
        GearConstraint::new("a", "b", 0.0, GearMesh::External).unwrap_err(),
        KinematicError::InvalidRatio
    );
    assert_eq!(
        GearConstraint::new("a", "b", f64::INFINITY, GearMesh::Internal).unwrap_err(),
        KinematicError::InvalidRatio
    );
    let gear = GearConstraint::new("a", "b", 2.0, GearMesh::External).unwrap();
    assert_eq!(
        gear.driven_angle(f64::NAN),
        Err(KinematicError::InvalidAngle)
    );
}

// WHY: The acid-11 orrery requires a ring-to-cam 1:3 external gear to hold -3x through a full 36-step turn around two distinct parallel axes.
// ENTRY: GearTrain::solve, add_constraint, transforms.
// HOW: Drive the ring joint from 0 to 350 degrees in 10-degree steps, compare cam angle modulo 360 to -3x within 1e-6 degrees, and verify both SE(3) transforms stay rigid around their pins.
#[test]
fn acid11_orrery_ring_and_cam_36_steps() {
    let ring_origin = Point3::new(-40.0, 0.0, 30.0);
    let cam_origin = Point3::new(13.5, 0.0, 30.0);
    let z_axis = Vector3::new(0.0, 0.0, 1.0);
    let mut train = GearTrain::new();
    train.insert_joint("ring", RevoluteJoint::new(ring_origin, z_axis).unwrap());
    train.insert_joint("cam", RevoluteJoint::new(cam_origin, z_axis).unwrap());
    train
        .add_constraint(GearConstraint::new("ring", "cam", 3.0, GearMesh::External).unwrap())
        .unwrap();

    for step in 0..36 {
        let ring_degrees = (step * 10) as f64;
        let ring_radians = ring_degrees.to_radians();
        let angles = train.solve(&"ring", ring_radians).unwrap();
        let cam_radians = angles["cam"];
        let expected = -3.0 * ring_radians;
        let error = angle_difference_mod_tau_degrees(cam_radians, expected);
        assert!(
            error <= 1.0e-6,
            "step {step}: cam angle error {error} degrees"
        );

        let transforms = train.transforms();
        let ring_transform = transforms["ring"];
        let cam_transform = transforms["cam"];
        assert_rigid_orientation(ring_transform);
        assert_rigid_orientation(cam_transform);
        assert_close(
            (transform_point(ring_transform, ring_origin) - ring_origin).magnitude(),
            0.0,
            1.0e-9,
        );
        assert_close(
            (transform_point(cam_transform, cam_origin) - cam_origin).magnitude(),
            0.0,
            1.0e-9,
        );
    }
}

// WHY: A gear train solver must propagate arbitrary ratios along arbitrary SE(3) axes, reject inconsistent cycles, and roll back when a driven joint violates limits.
// ENTRY: GearTrain::add_constraint, solve, joint, joint_mut, pose.
// HOW: Chain three skewed-axis joints with nontrivial ratios, verify composed angle and rigid transforms, then probe duplicate, unknown, inconsistent-cycle, and transactional limit errors.
#[test]
fn gear_train_general_chain_and_transactional_errors() {
    let mut train = GearTrain::new();
    let a_axis = Vector3::new(1.0, 2.0, 3.0);
    let b_axis = Vector3::new(-2.0, 1.0, 0.5);
    let c_axis = Vector3::new(0.3, -0.7, 1.1);
    train.insert_joint(
        "a",
        RevoluteJoint::new(Point3::new(1.0, -2.0, 3.0), a_axis).unwrap(),
    );
    train.insert_joint(
        "b",
        RevoluteJoint::new(Point3::new(-4.0, 5.0, -6.0), b_axis).unwrap(),
    );
    train.insert_joint(
        "c",
        RevoluteJoint::new(Point3::new(7.0, 8.0, -9.0), c_axis)
            .unwrap()
            .with_limits(-1.0, 1.0)
            .unwrap(),
    );
    let ab = GearConstraint::new("a", "b", 3.0, GearMesh::External).unwrap();
    let bc = GearConstraint::new("b", "c", -2.0 / 5.0, GearMesh::Internal).unwrap();
    train.add_constraint(ab).unwrap();
    train.add_constraint(bc).unwrap();
    assert_eq!(train.constraints().len(), 2);

    let angles = train.solve(&"a", 0.5).unwrap();
    assert_close(angles["a"], 0.5, 1.0e-15);
    assert_close(angles["b"], -1.5, 1.0e-15);
    assert_close(angles["c"], 0.6, 1.0e-15);
    let transform_a = train.joint(&"a").unwrap().transform();
    let transform_c = train.joint(&"c").unwrap().transform();
    assert_rigid_orientation(transform_a);
    assert_rigid_orientation(transform_c);
    let initial = Matrix4::from_translation(Vector3::new(2.0, 4.0, 6.0));
    assert!(train.pose(&"c", initial).is_some());

    assert_eq!(
        train.solve(&"a", 1.0),
        Err(KinematicError::AngleOutOfLimits)
    );
    assert_close(train.joint(&"a").unwrap().angle(), 0.5, 1.0e-15);
    assert_close(train.joint(&"b").unwrap().angle(), -1.5, 1.0e-15);
    assert_close(train.joint(&"c").unwrap().angle(), 0.6, 1.0e-15);

    assert_eq!(
        train.add_constraint(GearConstraint::new("b", "a", 2.0, GearMesh::External).unwrap()),
        Err(KinematicError::DuplicateConstraint)
    );
    assert_eq!(
        train.add_constraint(GearConstraint::new("a", "missing", 2.0, GearMesh::External).unwrap()),
        Err(KinematicError::UnknownJoint)
    );
    assert_eq!(
        train.solve(&"missing", 0.0),
        Err(KinematicError::UnknownJoint)
    );

    let mut cyclic = GearTrain::new();
    for id in ["a", "b", "c"] {
        cyclic.insert_joint(
            id,
            RevoluteJoint::new(Point3::new(0.0, 0.0, 0.0), Vector3::new(0.0, 0.0, 1.0)).unwrap(),
        );
    }
    cyclic
        .add_constraint(GearConstraint::new("a", "b", 3.0, GearMesh::External).unwrap())
        .unwrap();
    cyclic
        .add_constraint(GearConstraint::new("b", "c", -0.4, GearMesh::Internal).unwrap())
        .unwrap();
    cyclic
        .add_constraint(GearConstraint::new("c", "a", 1.0, GearMesh::Internal).unwrap())
        .unwrap();
    assert_eq!(
        cyclic.solve(&"a", 0.25),
        Err(KinematicError::InconsistentGearTrain)
    );
}

fn determinism_trace() -> Vec<u64> {
    let mut train = GearTrain::new();
    train.insert_joint(
        "ring",
        RevoluteJoint::new(Point3::new(-40.0, 0.0, 30.0), Vector3::new(0.2, -0.3, 1.0)).unwrap(),
    );
    train.insert_joint(
        "cam",
        RevoluteJoint::new(Point3::new(13.5, 0.0, 30.0), Vector3::new(-0.4, 0.6, 1.0))
            .unwrap()
            .with_limits(-20.0, 20.0)
            .unwrap(),
    );
    train.insert_joint(
        "idler",
        RevoluteJoint::new(Point3::new(2.0, -5.0, 8.0), Vector3::new(1.0, 1.0, -2.0)).unwrap(),
    );
    train
        .add_constraint(GearConstraint::new("ring", "cam", 3.0, GearMesh::External).unwrap())
        .unwrap();
    train
        .add_constraint(
            GearConstraint::new("cam", "idler", -2.0 / 5.0, GearMesh::Internal).unwrap(),
        )
        .unwrap();

    let mut trace = Vec::new();
    for step in 0..36 {
        let angle = (step as f64 * 10.0).to_radians();
        let angles = train.solve(&"ring", angle).unwrap();
        for value in angles.values() {
            trace.push(value.to_bits());
        }
        for transform in train.transforms().values() {
            let elements = [
                transform.x.x,
                transform.x.y,
                transform.x.z,
                transform.x.w,
                transform.y.x,
                transform.y.y,
                transform.y.z,
                transform.y.w,
                transform.z.x,
                transform.z.y,
                transform.z.z,
                transform.z.w,
                transform.w.x,
                transform.w.y,
                transform.w.z,
                transform.w.w,
            ];
            trace.extend(elements.into_iter().map(f64::to_bits));
        }
    }
    trace
}

// WHY: Kinematic solving must be bit-exact deterministic across repeated runs for arbitrary gears, axes, and angle sequences.
// ENTRY: GearTrain::solve and GearTrain::transforms.
// HOW: Run an identical 36-step skewed-axis gear train three times and compare every angle and Matrix4 element bit pattern exactly.
#[test]
fn gear_train_three_runs_are_bit_exact() {
    let first = determinism_trace();
    let second = determinism_trace();
    let third = determinism_trace();
    assert!(!first.is_empty());
    assert_eq!(first, second);
    assert_eq!(second, third);
}
