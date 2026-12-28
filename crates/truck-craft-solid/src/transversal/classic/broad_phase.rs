//! Conservative face broad-phase and flat iterative BVH.
//!
//! Boolean stages used to scan every face pair of the two operands. This module
//! stores deterministic tight 3D AABBs in a flat BVH and returns candidate
//! `(i, j)` pairs sorted by index. Missing bounds are treated as unbounded so
//! the broad-phase can never drop a pair whose bounds are unknown.

use smallvec::SmallVec;
use truck_craft_geometry::prelude::*;
use truck_craft_geometry::spine::{BudgetError, ComputeBudget, ScratchVec, try_reserve_budgeted};

const LEAF_SIZE: usize = 4;

/// Axis-aligned bounding box of one face, including a conservative tolerance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct FaceAabb {
    min: [f64; 3],
    max: [f64; 3],
}

impl FaceAabb {
    fn empty() -> Self {
        Self {
            min: [f64::INFINITY; 3],
            max: [f64::NEG_INFINITY; 3],
        }
    }

    fn from_bounding_box(bounds: &BoundingBox<Point3>) -> Option<Self> {
        if bounds.is_empty() {
            return None;
        }
        let (min, max) = (bounds.min(), bounds.max());
        let min = [min.x, min.y, min.z];
        let max = [max.x, max.y, max.z];
        if min.iter().chain(max.iter()).all(|value| value.is_finite()) {
            Some(Self { min, max })
        } else {
            None
        }
    }

    fn union(self, other: &Self) -> Self {
        Self {
            min: [
                self.min[0].min(other.min[0]),
                self.min[1].min(other.min[1]),
                self.min[2].min(other.min[2]),
            ],
            max: [
                self.max[0].max(other.max[0]),
                self.max[1].max(other.max[1]),
                self.max[2].max(other.max[2]),
            ],
        }
    }

    #[optimize(speed)]
    fn intersects(&self, other: &Self, margin: f64) -> bool {
        self.min[0] <= other.max[0] + margin
            && other.min[0] <= self.max[0] + margin
            && self.min[1] <= other.max[1] + margin
            && other.min[1] <= self.max[1] + margin
            && self.min[2] <= other.max[2] + margin
            && other.min[2] <= self.max[2] + margin
    }

    fn centroid(&self) -> [f64; 3] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        ]
    }

    fn extent2(&self) -> [f64; 3] {
        [
            self.max[0] - self.min[0],
            self.max[1] - self.min[1],
            self.max[2] - self.min[2],
        ]
    }
}

#[derive(Clone, Copy, Debug)]
struct BvhNode {
    bounds: FaceAabb,
    left: u32,
    right: u32,
    start: u32,
    end: u32,
}

impl BvhNode {
    fn placeholder() -> Self {
        Self {
            bounds: FaceAabb::empty(),
            left: 0,
            right: 0,
            start: u32::MAX,
            end: u32::MAX,
        }
    }

    fn is_leaf(&self) -> bool {
        self.start != u32::MAX
    }
}

/// Flat bounding-volume hierarchy over one operand's face AABBs.
pub(super) struct BroadPhase {
    bounds: Box<[Option<FaceAabb>]>,
    order: Box<[u32]>,
    nodes: Box<[BvhNode]>,
    unbounded: Box<[u32]>,
}

impl BroadPhase {
    /// Builds a conservative broad-phase from optional face bounding boxes.
    pub(super) fn from_bounds(bounds: &[Option<BoundingBox<Point3>>]) -> Self {
        let bounds: Box<[Option<FaceAabb>]> = bounds
            .iter()
            .map(|bounds| bounds.as_ref().and_then(FaceAabb::from_bounding_box))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let unbounded: Vec<u32> = bounds
            .iter()
            .enumerate()
            .filter_map(|(index, bounds)| bounds.is_none().then_some(index as u32))
            .collect();
        let bounded: Vec<u32> = bounds
            .iter()
            .enumerate()
            .filter_map(|(index, bounds)| bounds.is_some().then_some(index as u32))
            .collect();
        let mut order = bounded;
        let mut nodes: Vec<BvhNode> = Vec::new();
        if !order.is_empty() {
            let lookup = |index: u32| -> FaceAabb {
                bounds
                    .get(index as usize)
                    .copied()
                    .flatten()
                    .unwrap_or_else(FaceAabb::empty)
            };
            nodes.push(BvhNode::placeholder());
            let mut stack: SmallVec<[(usize, usize, usize); 64]> = SmallVec::new();
            stack.push((0, 0, order.len()));
            while let Some((node_index, start, end)) = stack.pop() {
                let node_bounds = order[start..end]
                    .iter()
                    .fold(FaceAabb::empty(), |acc, &index| acc.union(&lookup(index)));
                let count = end - start;
                if count <= LEAF_SIZE {
                    nodes[node_index] = BvhNode {
                        bounds: node_bounds,
                        left: 0,
                        right: 0,
                        start: start as u32,
                        end: end as u32,
                    };
                    continue;
                }
                let mut centroid_min = [f64::INFINITY; 3];
                let mut centroid_max = [f64::NEG_INFINITY; 3];
                for &index in &order[start..end] {
                    let centroid = lookup(index).centroid();
                    (0..3).for_each(|axis| {
                        centroid_min[axis] = centroid_min[axis].min(centroid[axis]);
                        centroid_max[axis] = centroid_max[axis].max(centroid[axis]);
                    });
                }
                let extent = node_bounds.extent2();
                let centroid_extent = [
                    centroid_max[0] - centroid_min[0],
                    centroid_max[1] - centroid_min[1],
                    centroid_max[2] - centroid_min[2],
                ];
                let axis = (0..3)
                    .max_by(|&a, &b| {
                        centroid_extent[a]
                            .total_cmp(&centroid_extent[b])
                            .then_with(|| extent[a].total_cmp(&extent[b]))
                            .then_with(|| b.cmp(&a))
                    })
                    .unwrap_or(0);
                let mid = start + count / 2;
                order[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
                    let ca = lookup(a).centroid()[axis];
                    let cb = lookup(b).centroid()[axis];
                    ca.total_cmp(&cb).then_with(|| a.cmp(&b))
                });
                let left = nodes.len() as u32;
                nodes.push(BvhNode::placeholder());
                let right = nodes.len() as u32;
                nodes.push(BvhNode::placeholder());
                nodes[node_index] = BvhNode {
                    bounds: node_bounds,
                    left,
                    right,
                    start: u32::MAX,
                    end: u32::MAX,
                };
                stack.push((right as usize, mid, end));
                stack.push((left as usize, start, mid));
            }
        }
        // INVARIANT (WHY): On Rust 1.101+, `Vec::into_boxed_slice` shrinks
        // excess capacity in place without an extra reallocation pass, keeping
        // broad-phase `Box<[BvhNode]>` and `Box<[Option<FaceAabb>]>` compact.
        // Guarded by `stage2g_2a_ram_and_transversal::cross_holes_4_then_boolean_bounded_and_closed`.
        Self {
            bounds,
            order: order.into_boxed_slice(),
            nodes: nodes.into_boxed_slice(),
            unbounded: unbounded.into_boxed_slice(),
        }
    }

    /// Number of faces represented by this broad-phase.
    pub(super) fn len(&self) -> usize {
        self.bounds.len()
    }

    /// Writes deterministically sorted candidate `(i, j)` pairs whose
    /// conservative boxes are within `margin` of each other into `out`,
    /// bounded by `budget`.
    #[optimize(speed)]
    pub(super) fn overlapping_pairs_into(
        &self,
        other: &Self,
        margin: f64,
        out: &mut ScratchVec<(usize, usize)>,
        budget: &mut ComputeBudget,
    ) -> std::result::Result<(), BudgetError> {
        out.clear();
        for &i in &self.unbounded {
            try_reserve_budgeted(out.as_vec_mut(), other.len(), budget)?;
            for j in 0..other.len() {
                out.push((i as usize, j));
            }
        }
        for &j in &other.unbounded {
            try_reserve_budgeted(out.as_vec_mut(), self.len(), budget)?;
            for i in 0..self.len() {
                out.push((i, j as usize));
            }
        }
        if !self.nodes.is_empty() && !other.nodes.is_empty() {
            let mut stack: SmallVec<[(u32, u32); 64]> = SmallVec::new();
            stack.push((0, 0));
            while let Some((ia, ib)) = stack.pop() {
                budget.charge_step()?;
                let node_a = &self.nodes[ia as usize];
                let node_b = &other.nodes[ib as usize];
                if !node_a.bounds.intersects(&node_b.bounds, margin) {
                    continue;
                }
                match (node_a.is_leaf(), node_b.is_leaf()) {
                    (true, true) => {
                        for &i in &self.order[node_a.start as usize..node_a.end as usize] {
                            let Some(box_a) = self.bounds.get(i as usize).copied().flatten() else {
                                continue;
                            };
                            for &j in &other.order[node_b.start as usize..node_b.end as usize] {
                                let Some(box_b) = other.bounds.get(j as usize).copied().flatten()
                                else {
                                    continue;
                                };
                                if box_a.intersects(&box_b, margin) {
                                    out.try_push((i as usize, j as usize), budget)?;
                                }
                            }
                        }
                    }
                    (true, false) => {
                        stack.push((ia, node_b.left));
                        stack.push((ia, node_b.right));
                    }
                    (false, true) => {
                        stack.push((node_a.left, ib));
                        stack.push((node_a.right, ib));
                    }
                    (false, false) => {
                        for child_a in [node_a.left, node_a.right] {
                            for child_b in [node_b.left, node_b.right] {
                                stack.push((child_a, child_b));
                            }
                        }
                    }
                }
            }
        }
        let pairs = out.as_vec_mut();
        pairs.sort_unstable();
        pairs.dedup();
        Ok(())
    }

    /// Returns deterministically sorted candidate `(i, j)` pairs whose
    /// conservative boxes are within `margin` of each other.
    #[optimize(speed)]
    pub(super) fn overlapping_pairs(&self, other: &Self, margin: f64) -> Vec<(usize, usize)> {
        let mut out = ScratchVec::new();
        let mut budget = ComputeBudget::meshing_default();
        let _ = self.overlapping_pairs_into(other, margin, &mut out, &mut budget);
        out.into_vec()
    }
}
