//! General revolute joints and gear constraints for assembly kinematics.
//!
//! The types in this module are independent of the DAG storage in [`crate::dag`].
//! A [`RevoluteJoint`] describes rotation about an arbitrary line in `SE(3)`,
//! while [`GearConstraint`] couples two joint identifiers with an arbitrary
//! transmission ratio and external or internal mesh direction. [`GearTrain`]
//! solves the coupled angles deterministically using ordered maps.

use std::cmp::Ordering;
use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use truck_craft_core::cgmath64::{InnerSpace, Matrix4, Point3, Rad, Vector3};

const AXIS_EPSILON: f64 = 1.0e-12;
const ANGLE_TOLERANCE: f64 = 1.0e-9;

/// Errors produced by revolute joint and gear train operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KinematicError {
    /// The joint origin contains a non-finite coordinate.
    InvalidOrigin,
    /// The joint axis is non-finite or has zero length.
    InvalidAxis,
    /// The angle is non-finite or the resulting angle overflows.
    InvalidAngle,
    /// Joint limits are non-finite or reversed.
    InvalidLimits,
    /// The requested angle lies outside the joint's configured limits.
    AngleOutOfLimits,
    /// A gear ratio is zero, non-finite, or produces a non-finite angle.
    InvalidRatio,
    /// A gear constraint links a joint to itself.
    SelfConstraint,
    /// A constraint references a joint identifier that is not in the train.
    UnknownJoint,
    /// The same unordered joint pair already has a constraint.
    DuplicateConstraint,
    /// A cycle in the gear graph disagrees with the propagated angles.
    InconsistentGearTrain,
}

impl fmt::Display for KinematicError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::InvalidOrigin => "joint origin must have finite coordinates",
            Self::InvalidAxis => "joint axis must be finite and non-zero",
            Self::InvalidAngle => "joint angle must be finite",
            Self::InvalidLimits => "joint limits must be finite with min <= max",
            Self::AngleOutOfLimits => "joint angle is outside its configured limits",
            Self::InvalidRatio => "gear ratio must be finite and non-zero",
            Self::SelfConstraint => "gear constraint cannot link a joint to itself",
            Self::UnknownJoint => "joint identifier is not present in the gear train",
            Self::DuplicateConstraint => {
                "a gear constraint already exists between these two joints"
            }
            Self::InconsistentGearTrain => "gear constraints disagree on the propagated angle",
        };
        f.write_str(message)
    }
}

impl std::error::Error for KinematicError {}

/// A revolute joint rotating about an arbitrary axis line in `SE(3)`.
///
/// The joint stores an origin point on the axis, a unit axis direction, a
/// continuous angle in radians, and optional angular limits. The transform
/// rotates rigidly about the line through `origin` along `axis`, so it preserves
/// orientation (rotation determinant `+1`) and keeps the axis fixed.
///
/// # Examples
/// ```
/// use truck_craft_assembly::kinematics::{KinematicError, RevoluteJoint};
/// use truck_craft_core::cgmath64::{InnerSpace, Point3, Vector3};
///
/// let joint = RevoluteJoint::new(Point3::new(1.0, 2.0, 3.0), Vector3::new(0.0, 0.0, 2.0))?
///     .with_limits(-1.0, 1.0)?;
/// assert!((joint.axis().magnitude() - 1.0).abs() < 1.0e-12);
/// assert!(matches!(
///     joint.transform_at(2.0),
///     Err(KinematicError::AngleOutOfLimits)
/// ));
/// # Ok::<(), KinematicError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RevoluteJoint {
    origin: Point3,
    axis: Vector3,
    angle: f64,
    limits: Option<(f64, f64)>,
}

impl RevoluteJoint {
    /// Creates an unlimited joint about the line through `origin` along `axis`.
    pub fn new(origin: Point3, axis: Vector3) -> Result<Self, KinematicError> {
        let origin_finite = origin.x.is_finite() && origin.y.is_finite() && origin.z.is_finite();
        if !origin_finite {
            return Err(KinematicError::InvalidOrigin);
        }
        let axis_finite = axis.x.is_finite() && axis.y.is_finite() && axis.z.is_finite();
        let length = axis.magnitude();
        if !axis_finite || !length.is_finite() || length <= AXIS_EPSILON {
            return Err(KinematicError::InvalidAxis);
        }
        Ok(Self {
            origin,
            axis: axis / length,
            angle: 0.0,
            limits: None,
        })
    }

    /// Adds inclusive angular limits in radians.
    ///
    /// The limits must be finite, ordered, and contain the current angle.
    pub fn with_limits(mut self, min: f64, max: f64) -> Result<Self, KinematicError> {
        if !min.is_finite() || !max.is_finite() || min.total_cmp(&max) == Ordering::Greater {
            return Err(KinematicError::InvalidLimits);
        }
        self.validate_angle(self.angle)?;
        if self.angle.total_cmp(&min) == Ordering::Less
            || self.angle.total_cmp(&max) == Ordering::Greater
        {
            return Err(KinematicError::AngleOutOfLimits);
        }
        self.limits = Some((min, max));
        Ok(self)
    }

    /// Removes angular limits while keeping the current angle.
    pub fn without_limits(mut self) -> Self {
        self.limits = None;
        self
    }

    /// Returns the point on the rotation axis in parent coordinates.
    pub fn origin(&self) -> Point3 {
        self.origin
    }

    /// Returns the normalized rotation axis in parent coordinates.
    pub fn axis(&self) -> Vector3 {
        self.axis
    }

    /// Returns the current angle in radians.
    pub fn angle(&self) -> f64 {
        self.angle
    }

    /// Returns the inclusive angular limits in radians, if any.
    pub fn limits(&self) -> Option<(f64, f64)> {
        self.limits
    }

    /// Validates `angle` against finiteness and the configured limits.
    pub fn validate_angle(&self, angle: f64) -> Result<(), KinematicError> {
        if !angle.is_finite() {
            return Err(KinematicError::InvalidAngle);
        }
        if let Some((min, max)) = self.limits
            && (angle.total_cmp(&min) == Ordering::Less
                || angle.total_cmp(&max) == Ordering::Greater)
        {
            return Err(KinematicError::AngleOutOfLimits);
        }
        Ok(())
    }

    /// Sets the current angle in radians after validation.
    pub fn set_angle(&mut self, angle: f64) -> Result<(), KinematicError> {
        self.validate_angle(angle)?;
        self.angle = angle;
        Ok(())
    }

    /// Returns the rigid transform for the current angle.
    pub fn transform(&self) -> Matrix4 {
        self.rigid_transform(self.angle)
    }

    /// Returns the rigid transform for `angle` after validation.
    pub fn transform_at(&self, angle: f64) -> Result<Matrix4, KinematicError> {
        self.validate_angle(angle)?;
        Ok(self.rigid_transform(angle))
    }

    /// Applies the current rotation to an initial `SE(3)` pose.
    pub fn pose(&self, initial_pose: Matrix4) -> Matrix4 {
        self.transform() * initial_pose
    }

    /// Applies the rotation at `angle` to an initial `SE(3)` pose.
    pub fn pose_at(&self, angle: f64, initial_pose: Matrix4) -> Result<Matrix4, KinematicError> {
        Ok(self.transform_at(angle)? * initial_pose)
    }

    fn rigid_transform(&self, angle: f64) -> Matrix4 {
        let origin = Vector3::new(self.origin.x, self.origin.y, self.origin.z);
        Matrix4::from_translation(origin)
            * Matrix4::from_axis_angle(self.axis, Rad(angle))
            * Matrix4::from_translation(-origin)
    }
}

/// Direction convention for a gear mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum GearMesh {
    /// External mesh: the driven gear rotates opposite to the driver.
    External,
    /// Internal mesh: the driven gear rotates in the same direction as the driver.
    Internal,
}

impl GearMesh {
    /// Returns the multiplicative sign of this mesh type.
    pub const fn sign(self) -> f64 {
        match self {
            Self::External => -1.0,
            Self::Internal => 1.0,
        }
    }
}

/// A gear relation between two joint identifiers.
///
/// `ratio` is the signed magnitude of driven angle per driver angle before the
/// mesh sign is applied. The effective relation is
/// `driven_angle = driver_angle * ratio * mesh.sign()`. Any finite non-zero
/// `ratio` is accepted, including negative ratios.
///
/// # Examples
/// ```
/// use truck_craft_assembly::kinematics::{GearConstraint, GearMesh, KinematicError};
///
/// let gear = GearConstraint::new("ring", "cam", 3.0, GearMesh::External)?;
/// let cam = gear.driven_angle(std::f64::consts::FRAC_PI_2)?;
/// assert!((cam + 3.0 * std::f64::consts::FRAC_PI_2).abs() < 1.0e-12);
/// # Ok::<(), KinematicError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct GearConstraint<Id> {
    driver: Id,
    driven: Id,
    ratio: f64,
    mesh: GearMesh,
}

impl<Id: Ord> GearConstraint<Id> {
    /// Creates a gear constraint from `driver` to `driven`.
    pub fn new(driver: Id, driven: Id, ratio: f64, mesh: GearMesh) -> Result<Self, KinematicError> {
        if driver == driven {
            return Err(KinematicError::SelfConstraint);
        }
        if !ratio.is_finite() || ratio == 0.0 {
            return Err(KinematicError::InvalidRatio);
        }
        Ok(Self {
            driver,
            driven,
            ratio,
            mesh,
        })
    }

    /// Returns the driver joint identifier.
    pub fn driver(&self) -> &Id {
        &self.driver
    }

    /// Returns the driven joint identifier.
    pub fn driven(&self) -> &Id {
        &self.driven
    }

    /// Returns the raw ratio before applying the mesh sign.
    pub fn ratio(&self) -> f64 {
        self.ratio
    }

    /// Returns the mesh direction convention.
    pub fn mesh(&self) -> GearMesh {
        self.mesh
    }

    /// Returns the signed ratio from driver to driven.
    pub fn effective_ratio(&self) -> f64 {
        self.ratio * self.mesh.sign()
    }

    /// Computes the driven angle from a driver angle.
    pub fn driven_angle(&self, driver_angle: f64) -> Result<f64, KinematicError> {
        if !driver_angle.is_finite() {
            return Err(KinematicError::InvalidAngle);
        }
        let result = driver_angle * self.effective_ratio();
        if !result.is_finite() {
            return Err(KinematicError::InvalidRatio);
        }
        Ok(result)
    }

    /// Computes the driver angle from a driven angle.
    pub fn driver_angle(&self, driven_angle: f64) -> Result<f64, KinematicError> {
        if !driven_angle.is_finite() {
            return Err(KinematicError::InvalidAngle);
        }
        let result = driven_angle / self.effective_ratio();
        if !result.is_finite() {
            return Err(KinematicError::InvalidRatio);
        }
        Ok(result)
    }
}

/// A set of revolute joints coupled by gear constraints.
///
/// Joints and constraints are stored in ordered maps or deterministic vectors,
/// and graph propagation visits identifiers in sorted order. Calling [`solve`]
/// with the same inputs always produces bit-identical angles and transforms.
///
/// [`solve`]: Self::solve
///
/// # Examples
/// ```
/// use truck_craft_assembly::kinematics::{
///     GearConstraint, GearMesh, GearTrain, KinematicError, RevoluteJoint,
/// };
/// use truck_craft_core::cgmath64::{Point3, Vector3};
///
/// let mut train = GearTrain::new();
/// train.insert_joint(
///     "ring",
///     RevoluteJoint::new(Point3::new(-40.0, 0.0, 30.0), Vector3::new(0.0, 0.0, 1.0))?,
/// );
/// train.insert_joint(
///     "cam",
///     RevoluteJoint::new(Point3::new(13.5, 0.0, 30.0), Vector3::new(0.0, 0.0, 1.0))?,
/// );
/// train.add_constraint(GearConstraint::new("ring", "cam", 3.0, GearMesh::External)?)?;
/// let angles = train.solve(&"ring", 0.1)?;
/// assert!((angles["cam"] + 0.3).abs() < 1.0e-12);
/// # Ok::<(), KinematicError>(())
/// ```
#[derive(Clone, Debug)]
pub struct GearTrain<Id> {
    joints: BTreeMap<Id, RevoluteJoint>,
    constraints: Vec<GearConstraint<Id>>,
}

impl<Id: Ord + Clone> Default for GearTrain<Id> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Id: Ord + Clone> GearTrain<Id> {
    /// Creates an empty gear train.
    pub const fn new() -> Self {
        Self {
            joints: BTreeMap::new(),
            constraints: Vec::new(),
        }
    }

    /// Inserts or replaces a joint and returns the previous joint, if any.
    pub fn insert_joint(&mut self, id: Id, joint: RevoluteJoint) -> Option<RevoluteJoint> {
        self.joints.insert(id, joint)
    }

    /// Returns a joint by identifier.
    pub fn joint(&self, id: &Id) -> Option<&RevoluteJoint> {
        self.joints.get(id)
    }

    /// Returns a mutable joint by identifier.
    pub fn joint_mut(&mut self, id: &Id) -> Option<&mut RevoluteJoint> {
        self.joints.get_mut(id)
    }

    /// Returns the registered constraints in insertion order.
    pub fn constraints(&self) -> &[GearConstraint<Id>] {
        &self.constraints
    }

    /// Adds a gear constraint between two already registered joints.
    pub fn add_constraint(&mut self, constraint: GearConstraint<Id>) -> Result<(), KinematicError> {
        if !self.joints.contains_key(constraint.driver())
            || !self.joints.contains_key(constraint.driven())
        {
            return Err(KinematicError::UnknownJoint);
        }
        let duplicate = self.constraints.iter().any(|existing| {
            (existing.driver() == constraint.driver() && existing.driven() == constraint.driven())
                || (existing.driver() == constraint.driven()
                    && existing.driven() == constraint.driver())
        });
        if duplicate {
            return Err(KinematicError::DuplicateConstraint);
        }
        self.constraints.push(constraint);
        Ok(())
    }

    /// Sets `driver` to `driver_angle` and propagates angles through all gears.
    ///
    /// The solve is transactional: if any joint rejects its propagated angle
    /// (for example because of limits), no joint angle is modified.
    pub fn solve(
        &mut self,
        driver: &Id,
        driver_angle: f64,
    ) -> Result<BTreeMap<Id, f64>, KinematicError> {
        let Some(driver_joint) = self.joints.get(driver) else {
            return Err(KinematicError::UnknownJoint);
        };
        driver_joint.validate_angle(driver_angle)?;

        let mut adjacency: BTreeMap<Id, BTreeMap<Id, f64>> = BTreeMap::new();
        for constraint in &self.constraints {
            let ratio = constraint.effective_ratio();
            if !ratio.is_finite() || ratio == 0.0 {
                return Err(KinematicError::InvalidRatio);
            }
            adjacency
                .entry(constraint.driver().clone())
                .or_default()
                .insert(constraint.driven().clone(), ratio);
            adjacency
                .entry(constraint.driven().clone())
                .or_default()
                .insert(constraint.driver().clone(), 1.0 / ratio);
        }

        let mut angles: BTreeMap<Id, f64> = BTreeMap::new();
        angles.insert(driver.clone(), driver_angle);
        let mut queue = VecDeque::new();
        queue.push_back(driver.clone());
        while let Some(current) = queue.pop_front() {
            let Some(current_angle) = angles.get(&current).copied() else {
                continue;
            };
            let Some(neighbors) = adjacency.get(&current) else {
                continue;
            };
            for (neighbor, multiplier) in neighbors {
                let candidate = current_angle * *multiplier;
                if !candidate.is_finite() {
                    return Err(KinematicError::InvalidAngle);
                }
                if let Some(existing) = angles.get(neighbor).copied() {
                    if !angles_consistent(existing, candidate) {
                        return Err(KinematicError::InconsistentGearTrain);
                    }
                } else {
                    angles.insert(neighbor.clone(), candidate);
                    queue.push_back(neighbor.clone());
                }
            }
        }

        for (id, angle) in &angles {
            let Some(joint) = self.joints.get(id) else {
                return Err(KinematicError::UnknownJoint);
            };
            joint.validate_angle(*angle)?;
        }
        for (id, angle) in &angles {
            if let Some(joint) = self.joints.get_mut(id) {
                joint.set_angle(*angle)?;
            }
        }
        Ok(angles)
    }

    /// Returns transforms for all joints in identifier order.
    pub fn transforms(&self) -> BTreeMap<Id, Matrix4>
    where
        Id: Clone,
    {
        self.joints
            .iter()
            .map(|(id, joint)| (id.clone(), joint.transform()))
            .collect()
    }

    /// Applies a joint's current rotation to an initial pose.
    pub fn pose(&self, id: &Id, initial_pose: Matrix4) -> Option<Matrix4> {
        self.joints.get(id).map(|joint| joint.pose(initial_pose))
    }
}

fn angles_consistent(a: f64, b: f64) -> bool {
    let scale = a.abs().max(b.abs()).max(1.0);
    let tolerance = ANGLE_TOLERANCE * scale;
    (a - b).abs().total_cmp(&tolerance) != Ordering::Greater
}
