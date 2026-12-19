//! Small topology checks with explicit limits and machine-readable receipts.

use monstertruck_topology::{Shell as TopologyShell, shell::ShellCondition};
use serde::Serialize;
use std::{collections::HashSet, fmt::Debug};

/// One measured verification check.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CheckRecord {
    /// Stable check name.
    pub name: String,
    /// Tolerance supplied for the check, when relevant.
    pub tolerance: Option<f64>,
    /// Measured value, when the check produces one.
    pub measured_value: Option<f64>,
    /// Whether the check passed.
    pub passed: bool,
}

/// Counts of unique topology elements encountered across the supplied shells.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct TopologyCounts {
    /// Number of unique vertices.
    pub vertices: usize,
    /// Number of unique edges.
    pub edges: usize,
    /// Number of faces.
    pub faces: usize,
    /// Number of supplied shells.
    pub shells: usize,
    /// Aggregate Euler characteristic `V - E + F` across supplied shells.
    pub euler_characteristic: i128,
}

/// Honest report from the currently implemented topology checks.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct VerificationReceipt {
    /// Human-readable state; this crate never emits `Certified`.
    pub status: String,
    /// Checks executed and their measured outcomes.
    pub checks_run: Vec<CheckRecord>,
    /// Topology counts for the supplied shells.
    pub topology: TopologyCounts,
    /// Aggregate closedness result.
    pub closed: bool,
    /// Aggregate orientation result.
    pub oriented: bool,
    /// Geometry properties not established by this small TCB.
    pub unchecked_limits: Vec<String>,
}

/// Failure category recorded with a rejected receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyFailure {
    /// The caller supplied a non-positive or non-finite tolerance.
    InvalidTolerance,
    /// No shells were provided.
    EmptyShellSet,
    /// At least one supplied shell contains no faces.
    EmptyShell,
    /// At least one shell is not oriented and closed.
    InvalidTopology,
}

/// Rejected verification and its measurements.
#[derive(Clone, Debug, PartialEq)]
pub struct VerifyError {
    /// Primary reason verification was rejected.
    pub reason: VerifyFailure,
    /// Failed and passed checks observed before rejection.
    pub receipt: Box<VerificationReceipt>,
}

impl std::fmt::Display for VerifyError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.reason {
            VerifyFailure::InvalidTolerance => {
                formatter.write_str("tolerance must be finite and positive")
            }
            VerifyFailure::EmptyShellSet => formatter.write_str("no shells were supplied"),
            VerifyFailure::EmptyShell => formatter.write_str("an empty shell was supplied"),
            VerifyFailure::InvalidTopology => {
                formatter.write_str("shell topology is not closed and oriented")
            }
        }
    }
}

impl std::error::Error for VerifyError {}

/// Verifies non-emptiness, orientation and closedness of a shell set.
///
/// The tolerance is validated and recorded as context. No geometric deviation
/// check currently consumes it; that limitation is listed in the receipt.
pub fn verify_shells<P: Debug, C: Debug, S: Debug>(
    shells: &[TopologyShell<P, C, S>],
    tolerance: f64,
) -> Result<VerificationReceipt, VerifyError> {
    let edge_uses: Vec<_> = shells.iter().flat_map(TopologyShell::edge_iter).collect();
    let edges: HashSet<_> = edge_uses.iter().map(|edge| edge.id()).collect();
    let vertices: HashSet<_> = edge_uses
        .iter()
        .flat_map(|edge| [edge.front().id(), edge.back().id()])
        .collect();
    let counts = TopologyCounts {
        vertices: vertices.len(),
        edges: edges.len(),
        faces: shells.iter().map(|shell| shell.face_iter().count()).sum(),
        shells: shells.len(),
        euler_characteristic: vertices.len() as i128 - edges.len() as i128
            + shells
                .iter()
                .map(|shell| shell.face_iter().count() as i128)
                .sum::<i128>(),
    };
    let conditions: Vec<_> = shells.iter().map(TopologyShell::shell_condition).collect();
    let non_empty_shell_count = shells
        .iter()
        .filter(|shell| shell.face_iter().next().is_some())
        .count();
    let closed_count = conditions
        .iter()
        .filter(|condition| **condition == ShellCondition::Closed)
        .count();
    let oriented_count = conditions
        .iter()
        .filter(|condition| matches!(condition, ShellCondition::Oriented | ShellCondition::Closed))
        .count();
    let tolerance_valid = tolerance.is_finite() && tolerance > 0.0;
    let non_empty_set = !shells.is_empty();
    let non_empty_shells = non_empty_shell_count == counts.shells;
    let closed = non_empty_set && closed_count == counts.shells;
    let oriented = non_empty_set && oriented_count == counts.shells;
    let euler_characteristic_is_surface_like = counts.euler_characteristic
        <= 2 * counts.shells as i128
        && counts.euler_characteristic.rem_euclid(2) == 0;
    let passed = tolerance_valid
        && non_empty_set
        && non_empty_shells
        && closed
        && oriented
        && euler_characteristic_is_surface_like;

    let receipt = VerificationReceipt {
        status: if passed {
            "TopologyChecked"
        } else {
            "Rejected"
        }
        .to_owned(),
        checks_run: vec![
            CheckRecord {
                name: "positive_finite_tolerance".to_owned(),
                tolerance: tolerance.is_finite().then_some(tolerance),
                measured_value: tolerance.is_finite().then_some(tolerance),
                passed: tolerance_valid,
            },
            CheckRecord {
                name: "non_empty_shell_set".to_owned(),
                tolerance: None,
                measured_value: Some(counts.shells as f64),
                passed: non_empty_set,
            },
            CheckRecord {
                name: "non_empty_shells".to_owned(),
                tolerance: None,
                measured_value: Some(non_empty_shell_count as f64),
                passed: non_empty_shells,
            },
            CheckRecord {
                name: "closed_shells".to_owned(),
                tolerance: None,
                measured_value: Some(closed_count as f64),
                passed: closed,
            },
            CheckRecord {
                name: "oriented_shells".to_owned(),
                tolerance: None,
                measured_value: Some(oriented_count as f64),
                passed: oriented,
            },
            CheckRecord {
                name: "euler_characteristic_surface_constraint".to_owned(),
                tolerance: None,
                measured_value: Some(counts.euler_characteristic as f64),
                passed: euler_characteristic_is_surface_like,
            },
        ],
        topology: counts,
        closed,
        oriented,
        unchecked_limits: vec![
            "self_intersection".to_owned(),
            "edge_face_deviation".to_owned(),
            "volume_bounds".to_owned(),
            "geometric_consistency".to_owned(),
        ],
    };
    if passed {
        Ok(receipt)
    } else {
        let reason = if !tolerance_valid {
            VerifyFailure::InvalidTolerance
        } else if !non_empty_set {
            VerifyFailure::EmptyShellSet
        } else if !non_empty_shells {
            VerifyFailure::EmptyShell
        } else {
            VerifyFailure::InvalidTopology
        };
        Err(VerifyError {
            reason,
            receipt: Box::new(receipt),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use monstertruck_topology::{Edge, Face, Vertex, wire};

    fn tetrahedron() -> TopologyShell<(), (), ()> {
        let vertices = Vertex::from_points([(); 4]);
        let edges = [
            Edge::new(&vertices[0], &vertices[1], ()),
            Edge::new(&vertices[0], &vertices[2], ()),
            Edge::new(&vertices[0], &vertices[3], ()),
            Edge::new(&vertices[1], &vertices[2], ()),
            Edge::new(&vertices[1], &vertices[3], ()),
            Edge::new(&vertices[2], &vertices[3], ()),
        ];
        let boundaries = vec![
            wire![&edges[0], &edges[3], &edges[1].inverse()],
            wire![&edges[1], &edges[5], &edges[2].inverse()],
            wire![&edges[2], &edges[4].inverse(), &edges[0].inverse()],
            wire![&edges[3], &edges[5], &edges[4].inverse()],
        ];
        let mut faces: Vec<_> = boundaries
            .into_iter()
            .map(|wire| Face::new(vec![wire], ()))
            .collect();
        faces[3].invert();
        faces.into()
    }

    #[test]
    fn receipt_never_claims_blanket_certification() {
        let receipt = verify_shells(&[tetrahedron()], 1.0e-6).expect("valid topology");
        assert_eq!(receipt.status, "TopologyChecked");
        assert!(receipt.closed && receipt.oriented);
        assert!(
            receipt
                .unchecked_limits
                .contains(&"self_intersection".to_owned())
        );
        assert_eq!(receipt.topology.shells, 1);
        assert_eq!(receipt.topology.faces, 4);
        assert_eq!(receipt.topology.euler_characteristic, 2);
        let json = serde_json::to_string_pretty(&receipt).expect("receipt serializes");
        println!("{json}");
        assert!(json.contains("TopologyChecked"));
        assert!(json.contains("edge_face_deviation"));
    }

    #[test]
    fn open_and_empty_shells_fail_closed() {
        let vertices = Vertex::from_points([(); 3]);
        let edges = [
            Edge::new(&vertices[0], &vertices[1], ()),
            Edge::new(&vertices[1], &vertices[2], ()),
            Edge::new(&vertices[2], &vertices[0], ()),
        ];
        let open: TopologyShell<(), (), ()> =
            vec![Face::new(vec![wire![&edges[0], &edges[1], &edges[2]]], ())].into();
        let open_error = verify_shells(&[open], 1.0e-6).expect_err("open shell rejected");
        assert_eq!(open_error.reason, VerifyFailure::InvalidTopology);
        assert!(
            open_error
                .receipt
                .checks_run
                .iter()
                .any(|check| !check.passed)
        );
        let empty_error = verify_shells(&[TopologyShell::<(), (), ()>::new()], 1.0e-6)
            .expect_err("empty shell rejected");
        assert_eq!(empty_error.reason, VerifyFailure::EmptyShell);
        let no_shell_error =
            verify_shells::<(), (), ()>(&[], 1.0e-6).expect_err("empty shell set rejected");
        assert_eq!(no_shell_error.reason, VerifyFailure::EmptyShellSet);
    }

    #[test]
    fn non_manifold_broken_shell_fails_closed() {
        let vertices = Vertex::from_points([(); 5]);
        let shared = Edge::new(&vertices[0], &vertices[1], ());
        let edges = [
            Edge::new(&vertices[1], &vertices[2], ()),
            Edge::new(&vertices[2], &vertices[0], ()),
            Edge::new(&vertices[1], &vertices[3], ()),
            Edge::new(&vertices[3], &vertices[0], ()),
            Edge::new(&vertices[1], &vertices[4], ()),
            Edge::new(&vertices[4], &vertices[0], ()),
        ];
        let broken: TopologyShell<(), (), ()> = vec![
            Face::new(vec![wire![&shared, &edges[0], &edges[1]]], ()),
            Face::new(vec![wire![&shared, &edges[2], &edges[3]]], ()),
            Face::new(vec![wire![&shared, &edges[4], &edges[5]]], ()),
        ]
        .into();
        let error = verify_shells(&[broken], 1.0e-6).expect_err("non-manifold shell rejected");
        assert_eq!(error.reason, VerifyFailure::InvalidTopology);
        assert!(error.receipt.checks_run.iter().any(|check| !check.passed));
    }

    #[test]
    fn non_positive_and_nan_tolerances_fail_closed() {
        let shell = tetrahedron();
        [-1.0, 0.0, f64::NAN, f64::INFINITY]
            .into_iter()
            .for_each(|tolerance| {
                let error = verify_shells(std::slice::from_ref(&shell), tolerance)
                    .expect_err("invalid tolerance rejected");
                assert_eq!(error.reason, VerifyFailure::InvalidTolerance);
                assert!(!error.receipt.checks_run[0].passed);
                assert!(serde_json::to_string(&error.receipt).is_ok());
            });
    }
}
