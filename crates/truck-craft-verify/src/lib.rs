//! Small topology checks with explicit limits and machine-readable receipts.

use monstertruck_topology::{Shell as TopologyShell, shell::ShellCondition};
use serde::Serialize;
use std::fmt::Debug;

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

/// Counts of topology elements encountered in the shell boundary walks.
///
/// Counts are incidences (edge uses and their endpoint uses), not globally
/// deduplicated entity counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct TopologyCounts {
    /// Number of vertex endpoint incidences.
    pub vertices: usize,
    /// Number of edge incidences.
    pub edges: usize,
    /// Number of faces.
    pub faces: usize,
    /// Number of supplied shells.
    pub shells: usize,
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

/// Reasons a topology receipt could not be produced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyError {
    /// The caller supplied a non-positive or non-finite tolerance.
    InvalidTolerance,
    /// No shells were provided.
    EmptyShellSet,
    /// At least one supplied shell contains no faces.
    EmptyShell,
    /// At least one shell is not oriented and closed.
    InvalidTopology,
}

impl std::fmt::Display for VerifyError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidTolerance => formatter.write_str("tolerance must be finite and positive"),
            Self::EmptyShellSet => formatter.write_str("no shells were supplied"),
            Self::EmptyShell => formatter.write_str("an empty shell was supplied"),
            Self::InvalidTopology => {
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
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(VerifyError::InvalidTolerance);
    }
    if shells.is_empty() {
        return Err(VerifyError::EmptyShellSet);
    }
    if shells
        .iter()
        .any(|shell| shell.face_iter().next().is_none())
    {
        return Err(VerifyError::EmptyShell);
    }

    let counts = shells
        .iter()
        .fold(TopologyCounts::default(), |mut counts, shell| {
            counts.shells += 1;
            counts.faces += shell.face_iter().count();
            shell.edge_iter().for_each(|_| {
                counts.edges += 1;
                counts.vertices += 2;
            });
            counts
        });
    let conditions: Vec<_> = shells.iter().map(TopologyShell::shell_condition).collect();
    let closed = conditions
        .iter()
        .all(|condition| *condition == ShellCondition::Closed);
    let oriented = conditions
        .iter()
        .all(|condition| matches!(condition, ShellCondition::Oriented | ShellCondition::Closed));
    let passed = closed && oriented;
    if !passed {
        return Err(VerifyError::InvalidTopology);
    }

    Ok(VerificationReceipt {
        status: "TopologyChecked".to_owned(),
        checks_run: vec![
            CheckRecord {
                name: "positive_finite_tolerance".to_owned(),
                tolerance: Some(tolerance),
                measured_value: Some(tolerance),
                passed: true,
            },
            CheckRecord {
                name: "non_empty_shells".to_owned(),
                tolerance: None,
                measured_value: Some(counts.shells as f64),
                passed: true,
            },
            CheckRecord {
                name: "closed_and_oriented".to_owned(),
                tolerance: None,
                measured_value: Some(1.0),
                passed: true,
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
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use monstertruck_topology::{Edge, Face, Vertex, wire};

    fn tetrahedron() -> TopologyShell<(), (), ()> {
        let vertices = Vertex::from_points(&[(); 4]);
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
    }

    #[test]
    fn open_and_empty_shells_fail_closed() {
        let vertices = Vertex::from_points(&[(); 3]);
        let edges = [
            Edge::new(&vertices[0], &vertices[1], ()),
            Edge::new(&vertices[1], &vertices[2], ()),
            Edge::new(&vertices[2], &vertices[0], ()),
        ];
        let open: TopologyShell<(), (), ()> =
            vec![Face::new(vec![wire![&edges[0], &edges[1], &edges[2]]], ())].into();
        assert_eq!(
            verify_shells(&[open], 1.0e-6),
            Err(VerifyError::InvalidTopology)
        );
        assert_eq!(
            verify_shells(&[TopologyShell::<(), (), ()>::new()], 1.0e-6),
            Err(VerifyError::EmptyShell)
        );
        assert_eq!(
            verify_shells::<(), (), ()>(&[], 1.0e-6),
            Err(VerifyError::EmptyShellSet)
        );
    }

    #[test]
    fn non_positive_and_nan_tolerances_fail_closed() {
        let shell = tetrahedron();
        [-1.0, 0.0, f64::NAN, f64::INFINITY]
            .into_iter()
            .for_each(|tolerance| {
                assert_eq!(
                    verify_shells(std::slice::from_ref(&shell), tolerance),
                    Err(VerifyError::InvalidTolerance)
                );
            });
    }
}
