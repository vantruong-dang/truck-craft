//! Deterministic compute budgets, RAII recursion-depth guards, and budgeted
//! scratch buffers.
//!
//! Long-running SSI, Boolean, and meshing passes must fail closed before
//! exhausting the 8 MiB native/WASM stack or unbounded heap memory.
//! [`ComputeBudget`] enforces hard caps on steps, recursion depth, and
//! allocated bytes; [`BudgetGuard`] guarantees depth counters are restored on
//! normal exit and unwind; [`try_reserve_budgeted`] and [`ScratchVec`] route
//! heap growth through [`Vec::try_reserve`].

use std::fmt;
use std::mem::{DropGuard, size_of};
use std::ops::{Deref, DerefMut};
use thiserror::Error;

/// Default maximum heap budget in bytes for SSI and meshing passes (64 MiB).
const DEFAULT_MAX_BYTES: usize = 64 * 1024 * 1024;
/// Default maximum recursion depth safe within an 8 MiB native or WASM stack.
const DEFAULT_MAX_DEPTH: usize = 64;

/// Failure returned when a budgeted kernel operation hits a resource ceiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum BudgetError {
    /// The operation exceeded [`ComputeBudget::max_steps`].
    #[error("compute budget step limit exceeded.")]
    StepsExceeded,
    /// The operation exceeded [`ComputeBudget::max_depth`].
    #[error("compute budget recursion depth limit exceeded.")]
    DepthExceeded,
    /// The operation exceeded [`ComputeBudget::max_bytes`].
    #[error("compute budget memory limit exceeded.")]
    MemoryExceeded,
    /// The underlying allocator refused a fallible [`Vec::try_reserve`] request.
    #[error("fallible buffer allocation failed.")]
    AllocFailed,
}

/// Hard step, recursion-depth, and byte-allocation budget for kernel passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComputeBudget {
    /// Maximum subdivision cells permitted in a single pass.
    pub max_subdivisions: usize,
    /// Maximum iterative steps permitted before failing closed.
    pub max_steps: usize,
    /// Maximum active recursion depth guarded by [`BudgetGuard`].
    pub max_depth: usize,
    /// Maximum heap bytes charged through [`ComputeBudget::charge_bytes`] or
    /// [`try_reserve_budgeted`].
    pub max_bytes: usize,
    /// Number of iterative steps charged so far.
    pub used_steps: usize,
    /// Number of heap bytes charged so far.
    pub used_bytes: usize,
    /// Current active recursion depth.
    pub depth: usize,
}

impl ComputeBudget {
    /// Constructs a budget with explicit ceilings and zeroed usage counters.
    pub const fn new(
        max_subdivisions: usize,
        max_steps: usize,
        max_depth: usize,
        max_bytes: usize,
    ) -> Self {
        Self {
            max_subdivisions,
            max_steps,
            max_depth,
            max_bytes,
            used_steps: 0,
            used_bytes: 0,
            depth: 0,
        }
    }

    /// Default budget preset for surface/surface intersection passes, capped at
    /// 64 MiB and 64 recursion levels.
    pub const fn ssi_default() -> Self {
        Self::new(16_384, 65_536, DEFAULT_MAX_DEPTH, DEFAULT_MAX_BYTES)
    }

    /// Default budget preset for meshing and tessellation passes, capped at
    /// 64 MiB and 64 recursion levels.
    pub const fn meshing_default() -> Self {
        Self::new(32_768, 131_072, DEFAULT_MAX_DEPTH, DEFAULT_MAX_BYTES)
    }

    /// Returns the number of steps charged so far.
    pub const fn used_steps(&self) -> usize {
        self.used_steps
    }

    /// Returns the number of bytes charged so far.
    pub const fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    /// Returns the current active recursion depth.
    pub const fn depth(&self) -> usize {
        self.depth
    }

    /// Resets the step and byte usage counters while leaving limits and active
    /// depth unchanged.
    pub fn reset_usage(&mut self) {
        self.used_steps = 0;
        self.used_bytes = 0;
    }

    /// Charges one iterative step against [`ComputeBudget::max_steps`].
    #[must_use = "step budget exhaustion must be propagated to fail closed"]
    pub fn charge_step(&mut self) -> Result<(), BudgetError> {
        if self.used_steps >= self.max_steps {
            return Err(BudgetError::StepsExceeded);
        }
        self.used_steps += 1;
        Ok(())
    }

    /// Charges `bytes` against [`ComputeBudget::max_bytes`] using checked
    /// arithmetic so overflow cannot bypass the ceiling.
    #[must_use = "memory budget exhaustion must be propagated before allocating"]
    pub fn charge_bytes(&mut self, bytes: usize) -> Result<(), BudgetError> {
        let next = self
            .used_bytes
            .checked_add(bytes)
            .ok_or(BudgetError::MemoryExceeded)?;
        if next > self.max_bytes {
            return Err(BudgetError::MemoryExceeded);
        }
        self.used_bytes = next;
        Ok(())
    }

    /// Enters a new recursion level and returns an RAII [`BudgetGuard`] that
    /// decrements [`ComputeBudget::depth`] on drop or unwind.
    #[must_use = "bind the returned `BudgetGuard` for the scope of the recursive call"]
    pub fn enter_depth(&mut self) -> Result<BudgetGuard<'_>, BudgetError> {
        // INVARIANT (WHY): Checking `depth >= max_depth` strictly before
        // incrementing guarantees recursion halts at or below `max_depth` and
        // cannot overflow the 8 MiB native/WASM stack. Guarded by
        // `kernel_spine_invariants::compute_budget_blocks_runaway_recursion_and_restores_depth`.
        if self.depth >= self.max_depth {
            return Err(BudgetError::DepthExceeded);
        }
        self.depth += 1;
        let on_drop: fn(&mut ComputeBudget) = decrement_budget_depth;
        Ok(BudgetGuard {
            inner: DropGuard::new(self, on_drop),
        })
    }
}

fn decrement_budget_depth(budget: &mut ComputeBudget) {
    budget.depth = budget.depth.saturating_sub(1);
}

/// RAII recursion-depth guard returned by [`ComputeBudget::enter_depth`].
///
/// Dereferences to the underlying [`ComputeBudget`] while active and
/// automatically decrements `depth` when dropped, including during unwinding.
#[must_use = "dropping a `BudgetGuard` immediately exits the depth frame"]
pub struct BudgetGuard<'a> {
    inner: DropGuard<&'a mut ComputeBudget, fn(&'a mut ComputeBudget)>,
}

impl fmt::Debug for BudgetGuard<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BudgetGuard")
            .field("depth", &self.inner.depth)
            .field("max_depth", &self.inner.max_depth)
            .finish()
    }
}

impl Deref for BudgetGuard<'_> {
    type Target = ComputeBudget;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl DerefMut for BudgetGuard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

/// Reserves capacity for at least `additional` more elements in `buf` through
/// [`Vec::try_reserve`], enforcing `budget` before touching the allocator.
///
/// Only the newly required capacity deficit beyond `buf.capacity() - buf.len()`
/// is charged against `budget`, so reusing a cleared buffer incurs zero
/// additional byte charge until it grows.
pub fn try_reserve_budgeted<T>(
    buf: &mut Vec<T>,
    additional: usize,
    budget: &mut ComputeBudget,
) -> Result<(), BudgetError> {
    let spare = buf.capacity().saturating_sub(buf.len());
    let deficit = additional.saturating_sub(spare);
    if deficit == 0 {
        return Ok(());
    }

    // INVARIANT (WHY): Computing byte cost with checked multiplication and
    // validating against `budget.max_bytes` BEFORE calling `Vec::try_reserve`
    // guarantees over-budget requests fail closed without asking the global
    // allocator for unbounded memory. Guarded by
    // `kernel_spine_invariants::compute_budget_blocks_over_budget_allocation_fast`.
    let bytes = deficit
        .checked_mul(size_of::<T>())
        .ok_or(BudgetError::MemoryExceeded)?;
    let next_bytes = budget
        .used_bytes
        .checked_add(bytes)
        .ok_or(BudgetError::MemoryExceeded)?;
    if next_bytes > budget.max_bytes {
        return Err(BudgetError::MemoryExceeded);
    }

    buf.try_reserve(additional)
        .map_err(|_| BudgetError::AllocFailed)?;
    budget.charge_bytes(bytes)
}

/// Reusable scratch buffer backed by [`Vec`] supporting zero-allocation
/// [`ScratchVec::clear`] reuse and in-place [`ScratchVec::into_boxed_slice`]
/// conversion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScratchVec<T> {
    buf: Vec<T>,
}

impl<T> Default for ScratchVec<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> ScratchVec<T> {
    /// Creates an empty [`ScratchVec`] without allocating.
    pub const fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// Creates an empty [`ScratchVec`] with pre-allocated capacity checked
    /// against `budget`.
    pub fn try_with_capacity(
        capacity: usize,
        budget: &mut ComputeBudget,
    ) -> Result<Self, BudgetError> {
        let mut buf = Vec::new();
        try_reserve_budgeted(&mut buf, capacity, budget)?;
        Ok(Self { buf })
    }

    /// Clears all elements while retaining allocated capacity for subsequent
    /// passes.
    pub fn clear(&mut self) {
        self.buf.clear();
    }

    /// Reserves space for at least `additional` more elements against `budget`.
    pub fn try_reserve(
        &mut self,
        additional: usize,
        budget: &mut ComputeBudget,
    ) -> Result<(), BudgetError> {
        try_reserve_budgeted(&mut self.buf, additional, budget)
    }

    /// Reserves room for one element against `budget` and appends `value`.
    pub fn try_push(&mut self, value: T, budget: &mut ComputeBudget) -> Result<(), BudgetError> {
        self.try_reserve(1, budget)?;
        self.buf.push(value);
        Ok(())
    }

    /// Appends `value` to the scratch buffer.
    pub fn push(&mut self, value: T) {
        self.buf.push(value);
    }

    /// Returns the number of elements currently stored.
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Returns `true` when the scratch buffer contains no elements.
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Returns the currently allocated element capacity.
    pub fn capacity(&self) -> usize {
        self.buf.capacity()
    }

    /// Borrows the contents as a shared slice.
    pub fn as_slice(&self) -> &[T] {
        self.buf.as_slice()
    }

    /// Borrows the contents as a mutable slice.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.buf.as_mut_slice()
    }

    /// Borrows the underlying [`Vec`].
    pub fn as_vec(&self) -> &Vec<T> {
        &self.buf
    }

    /// Mutably borrows the underlying [`Vec`].
    pub fn as_vec_mut(&mut self) -> &mut Vec<T> {
        &mut self.buf
    }

    /// Unwraps the underlying [`Vec`].
    pub fn into_vec(self) -> Vec<T> {
        self.buf
    }

    /// Converts the scratch buffer into a `Box<[T]>`, shrinking in place on
    /// Rust 1.101+.
    pub fn into_boxed_slice(self) -> Box<[T]> {
        self.buf.into_boxed_slice()
    }
}

impl<T> AsRef<[T]> for ScratchVec<T> {
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T> AsMut<[T]> for ScratchVec<T> {
    fn as_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T> From<Vec<T>> for ScratchVec<T> {
    fn from(buf: Vec<T>) -> Self {
        Self { buf }
    }
}

impl<T> From<ScratchVec<T>> for Vec<T> {
    fn from(scratch: ScratchVec<T>) -> Self {
        scratch.into_vec()
    }
}
