//! Classic (0.3.2) per-face and/or/unknown classification.
//!
//! Ported verbatim from the published 0.3.2 crate's
//! `transversal::faces_classification`. Kept private to the classic subtree so
//! it binds to the classic [`ShapesOpStatus`] (the crate-level
//! `faces_classification` binds to the loops-store status of the same
//! name, a distinct type).

use super::loops_store::ShapesOpStatus;
use rustc_hash::FxHashMap as HashMap;
use truck_craft_topology::*;

#[derive(Clone, Debug)]
pub(super) struct FacesClassification<P, C, S> {
    shell: Shell<P, C, S>,
    status: HashMap<FaceId<S>, ShapesOpStatus>,
    rebuilt_from: HashMap<FaceId<S>, FaceId<S>>,
}

impl<P, C, S> Default for FacesClassification<P, C, S> {
    fn default() -> Self {
        Self {
            shell: Default::default(),
            status: HashMap::default(),
            rebuilt_from: HashMap::default(),
        }
    }
}

impl<P, C, S> FacesClassification<P, C, S> {
    pub(super) fn push(&mut self, face: Face<P, C, S>, status: ShapesOpStatus) {
        self.status.insert(face.id(), status);
        self.shell.push(face);
    }

    pub(super) fn push_rebuilt(
        &mut self,
        face: Face<P, C, S>,
        original_id: FaceId<S>,
        status: ShapesOpStatus,
    ) {
        if face.id() != original_id {
            self.rebuilt_from.insert(face.id(), original_id);
        }
        self.push(face, status);
    }

    pub(super) fn take<T>(&mut self, chosen: &HashMap<FaceId<S>, T>) -> Vec<(Face<P, C, S>, T)>
    where
        T: Copy,
    {
        let mut taken = Vec::new();
        let mut kept = Shell::new();
        for face in self.shell.iter() {
            let mark = chosen.get(&face.id()).or_else(|| {
                self.rebuilt_from
                    .get(&face.id())
                    .and_then(|original| chosen.get(original))
            });
            match mark {
                Some(mark) => {
                    self.status.remove(&face.id());
                    taken.push((face.clone(), *mark));
                }
                None => kept.push(face.clone()),
            }
        }
        self.shell = kept;
        taken
    }

    pub(super) fn and_or_unknown(&self) -> [Shell<P, C, S>; 3] {
        let [mut and, mut or, mut unknown] = <[Shell<P, C, S>; 3]>::default();
        for face in &self.shell {
            // SAFETY: `push()` inserts every face id into `status`.
            match self.status.get(&face.id()).unwrap() {
                ShapesOpStatus::And => and.push(face.clone()),
                ShapesOpStatus::Or => or.push(face.clone()),
                ShapesOpStatus::Unknown => unknown.push(face.clone()),
            }
        }
        [and, or, unknown]
    }

    pub(super) fn integrate_by_component(&mut self) {
        let [and, or, unknown] = self.and_or_unknown();
        let and_boundary = and.extract_boundaries();
        let or_boundary = or.extract_boundaries();
        let components = unknown.connected_components();
        for comp in components {
            let boundary = comp.extract_boundaries();
            let Some(first) = boundary.first().and_then(|wire| wire.front()) else {
                continue;
            };
            if and_boundary
                .iter()
                .flatten()
                .any(|edge| edge.id() == first.id())
            {
                comp.iter().for_each(|face| {
                    // SAFETY: face originated from `self.shell` via `and_or_unknown()`.
                    *self.status.get_mut(&face.id()).unwrap() = ShapesOpStatus::And;
                })
            } else if or_boundary
                .iter()
                .flatten()
                .any(|edge| edge.id() == first.id())
            {
                comp.iter().for_each(|face| {
                    // SAFETY: face originated from `self.shell` via `and_or_unknown()`.
                    *self.status.get_mut(&face.id()).unwrap() = ShapesOpStatus::Or;
                })
            }
        }
    }
}
