//! Consolidated integration test binary for `truck-craft-meshing`.

#![forbid(unsafe_code)]

mod closed_trim_projection;
mod on_plane_interference;
#[cfg(all(not(target_arch = "wasm32"), feature = "vtk"))]
mod vtk;
