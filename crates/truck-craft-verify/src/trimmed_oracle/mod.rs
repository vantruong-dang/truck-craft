//! Trimmed-surface oracle helpers for 2D parameter-space trim loops.
//!
//! The first layer is a purely 2D winding-number and self-intersection oracle
//! for polynomial and rational Bezier loops. Higher layers (covering-space
//! lifting and trim-versus-mesh agreement) are built on top of these 2D
//! primitives.

pub mod bao_2d;

pub use bao_2d::{
    BaoWindingStats, Bezier2D, Containment2D, Loop2D, PcurveSelfIntersectionReport, Point2,
    TrimOracleError, bao_winding_number, bao_winding_number_with_stats,
    detect_pcurve_self_intersection,
};
