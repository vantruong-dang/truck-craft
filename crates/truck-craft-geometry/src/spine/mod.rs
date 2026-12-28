//! Kernel spine primitives: canonical coordinate frames and deterministic
//! compute budgets.
//!
//! [`CanonicalFrame`] enforces compile-time separation between world-space
//! coordinates and normalized local coordinates via [`LocalPoint`] and
//! [`LocalVector`]. [`ComputeBudget`], [`BudgetGuard`],
//! [`try_reserve_budgeted`], and [`ScratchVec`] bound recursion depth,
//! iteration steps, and fallible heap growth across SSI, Boolean, and meshing
//! passes.

/// Bounded step, recursion-depth, and fallible-allocation budgets.
pub mod budget;
/// Orthonormal right-handed canonical frames with world/local type safety.
pub mod frame;

pub use budget::{BudgetError, BudgetGuard, ComputeBudget, ScratchVec, try_reserve_budgeted};
pub use frame::{CanonicalFrame, LocalPoint, LocalVector};
