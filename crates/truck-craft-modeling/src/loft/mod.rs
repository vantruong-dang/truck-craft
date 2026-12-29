//! General multi-section loft supporting wire-to-wire and corner-to-side transitions.

#![forbid(unsafe_code)]

use crate::fill::fill_boundary_wire;
use crate::sweep_path::ModelingError;
use crate::{
    BoundedCurve, BsplineCurve, BsplineSurface, Curve, Edge, EuclideanSpace, Face, InnerSpace,
    Invertible, KnotVector, MetricSpace, ParametricCurve, Plane, Point3, Shell, Solid, Surface,
    Vector3, Vertex, Wire, builder,
};

/// A cross-section input for [`loft_sections`].
#[derive(Debug, Clone)]
pub enum LoftSection {
    /// A closed boundary wire section.
    Wire(Wire),
    /// A degenerate point section (apex / corner-to-side lofting).
    Point(Point3),
}

/// Seam vertex alignment strategy between consecutive wire sections in [`loft_sections`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LoftSeamAlignment {
    /// Preserves vertex index order (`i -> i`) when consecutive wires have the same
    /// edge count, avoiding sudden vertex jumps at twist angles past `pi / N`.
    #[default]
    PreserveOrder,
    /// Rotates each wire cyclically to minimize the sum of squared vertex distances
    /// to the previous wire.
    MinTwist,
}

/// Configuration for [`loft_sections`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoftOptions {
    /// When `true`, connect consecutive sections with ruled faces.
    pub ruled: bool,
    /// When `true`, attach end cap faces on open end wires.
    pub cap_ends: bool,
    /// When `true`, close the loft loop back to the first section.
    pub closed: bool,
    /// Tolerance for breakpoint merging and degeneracy checks.
    pub tolerance: f64,
    /// Seam vertex alignment strategy between consecutive wire sections.
    pub seam_alignment: LoftSeamAlignment,
}

impl Default for LoftOptions {
    fn default() -> Self {
        Self {
            ruled: true,
            cap_ends: true,
            closed: false,
            tolerance: 1.0e-6,
            seam_alignment: LoftSeamAlignment::PreserveOrder,
        }
    }
}

/// Normalized arc-length representation of a closed wire.
struct ArcLengthWire {
    /// Ordered edge curves in loop order.
    curves: Vec<Curve>,
    /// Cumulative arc length at each vertex (length = `curves.len() + 1`, starts at `0.0`).
    cum_len: Vec<f64>,
    /// Total perimeter length.
    total_len: f64,
    /// Whether every edge is a straight line segment.
    all_lines: bool,
}

impl ArcLengthWire {
    /// Builds an arc-length parameterized view of a closed `wire`.
    fn from_wire(wire: &Wire, tol: f64) -> Result<Self, ModelingError> {
        if wire.is_empty() {
            return Err(ModelingError::InvalidSection("empty wire section"));
        }
        if !wire.is_closed() {
            return Err(ModelingError::OpenWire);
        }
        let mut curves = Vec::with_capacity(wire.len());
        let mut cum_len = Vec::with_capacity(wire.len() + 1);
        cum_len.push(0.0);
        let mut all_lines = true;
        for edge in wire.edge_iter() {
            let c = edge.oriented_curve();
            if !matches!(c, Curve::Line(_)) {
                all_lines = false;
            }
            let len = curve_arc_length(&c, 16);
            if len <= tol {
                continue;
            }
            let next = cum_len[cum_len.len() - 1] + len;
            curves.push(c);
            cum_len.push(next);
        }
        let total_len = *cum_len.last().unwrap_or(&0.0);
        if curves.len() < 3 || total_len <= tol {
            return Err(ModelingError::InvalidSection("degenerate wire section"));
        }
        Ok(Self {
            curves,
            cum_len,
            total_len,
            all_lines,
        })
    }

    /// Returns normalized vertex breakpoints in `[0, 1)`.
    fn normalized_breakpoints(&self) -> Vec<f64> {
        self.cum_len[..self.curves.len()]
            .iter()
            .map(|&l| l / self.total_len)
            .collect()
    }

    /// Returns the ordered start vertex of each edge curve in the loop.
    fn vertices(&self) -> Vec<Point3> {
        self.curves
            .iter()
            .map(|c| {
                let (t0, _) = c.range_tuple();
                c.evaluate(t0)
            })
            .collect()
    }

    /// Evaluates the closed loop at normalized arc length `s in [0, 1]`.
    fn eval_at(&self, s_raw: f64) -> Point3 {
        let s = s_raw.rem_euclid(1.0);
        let target = s * self.total_len;
        let mut idx = 0usize;
        for i in 0..self.curves.len() {
            if target >= self.cum_len[i] && target <= self.cum_len[i + 1] {
                idx = i;
                break;
            }
        }
        let seg_start = self.cum_len[idx];
        let seg_len = (self.cum_len[idx + 1] - seg_start).max(1.0e-15);
        let local_u = ((target - seg_start) / seg_len).clamp(0.0, 1.0);
        let c = &self.curves[idx];
        let (t0, t1) = c.range_tuple();
        c.evaluate(t0 + (t1 - t0) * local_u)
    }

    /// Computes approximate centroid and outward unit normal via Newell's method.
    fn centroid_and_normal(&self) -> Result<(Point3, Vector3), ModelingError> {
        let n_sample = (self.curves.len() * 4).max(12);
        let pts: Vec<Point3> = (0..n_sample)
            .map(|i| self.eval_at(i as f64 / n_sample as f64))
            .collect();
        let centroid = pts
            .iter()
            .fold(Vector3::new(0.0, 0.0, 0.0), |acc, p| acc + p.to_vec())
            / (pts.len() as f64);
        let normal_sum = (0..pts.len()).fold(Vector3::new(0.0, 0.0, 0.0), |acc, i| {
            let a = pts[i];
            let b = pts[(i + 1) % pts.len()];
            acc + Vector3::new(
                (a.y - b.y) * (a.z + b.z),
                (a.z - b.z) * (a.x + b.x),
                (a.x - b.x) * (a.y + b.y),
            )
        });
        let len = normal_sum.magnitude();
        if !len.is_finite() || len <= 1.0e-12 {
            return Err(ModelingError::InvalidSection("wire section has zero area"));
        }
        Ok((Point3::from_vec(centroid), normal_sum / len))
    }

    /// Reverses the loop orientation in place.
    fn reverse(&mut self) {
        self.curves.reverse();
        for c in &mut self.curves {
            c.invert();
        }
        let mut cum = Vec::with_capacity(self.curves.len() + 1);
        cum.push(0.0);
        for c in &self.curves {
            cum.push(cum[cum.len() - 1] + curve_arc_length(c, 16));
        }
        self.total_len = *cum.last().unwrap_or(&self.total_len);
        self.cum_len = cum;
    }

    /// Returns a version of this wire cyclically shifted to start near `target_pt`.
    fn align_start_to(&self, target_pt: Point3) -> f64 {
        let mut best_s = 0.0_f64;
        let mut best_d2 = f64::INFINITY;
        let samples = 64usize;
        for i in 0..samples {
            let s = i as f64 / samples as f64;
            let d2 = self.eval_at(s).distance2(target_pt);
            if d2 < best_d2 {
                best_d2 = d2;
                best_s = s;
            }
        }
        best_s
    }
}

/// Approximates curve arc length via uniform polyline sampling.
fn curve_arc_length(curve: &Curve, steps: usize) -> f64 {
    if matches!(curve, Curve::Line(_)) {
        let (t0, t1) = curve.range_tuple();
        return curve.evaluate(t0).distance(curve.evaluate(t1));
    }
    let (t0, t1) = curve.range_tuple();
    let mut prev = curve.evaluate(t0);
    let mut len = 0.0;
    for i in 1..=steps {
        let t = t0 + (t1 - t0) * (i as f64 / steps as f64);
        let p = curve.evaluate(t);
        len += prev.distance(p);
        prev = p;
    }
    len
}

/// Returns the cyclic rotation `rot` in `0..curr.len()` minimizing the sum of
/// squared vertex distances between `prev` and `curr` rotated by `rot`.
/// Preserves the smallest `rot` on exact ties (within relative tolerance) so
/// symmetric twists such as 45 degrees stay deterministic.
fn best_cyclic_rotation(prev: &[Point3], curr: &[Point3]) -> usize {
    let n = prev.len();
    let (mut best_rot, mut best_cost) = (0usize, f64::INFINITY);
    for rot in 0..n {
        let cost: f64 = (0..n).map(|k| prev[k].distance2(curr[(k + rot) % n])).sum();
        if cost < best_cost * (1.0 - 1.0e-12) - 1.0e-12 {
            best_cost = cost;
            best_rot = rot;
        }
    }
    best_rot
}

/// Merges two normalized breakpoint lists in `[0, 1)`, dropping near-duplicates.
fn merge_breakpoints(a: &[f64], b: &[f64], shift_b: f64, eps: f64) -> Vec<f64> {
    let mut all = Vec::with_capacity(a.len() + b.len());
    for &s in a {
        all.push(s.rem_euclid(1.0));
    }
    for &s in b {
        all.push((s - shift_b).rem_euclid(1.0));
    }
    all.sort_by(f64::total_cmp);
    let mut merged: Vec<f64> = Vec::with_capacity(all.len());
    for s in all {
        if merged.is_empty() {
            merged.push(s);
            continue;
        }
        let prev = merged[merged.len() - 1];
        if (s - prev).abs() > eps {
            merged.push(s);
        }
    }
    // Check wrap-around duplicate near 1.0 and 0.0.
    if merged.len() >= 2 && (1.0 - merged[merged.len() - 1] + merged[0]) <= eps {
        merged.pop();
    }
    merged
}

/// Builds a planar face for a triangle `(v0, v1, v2)` sharing existing edges.
fn planar_tri_face(e0: &Edge, e1: &Edge, e2: &Edge) -> Result<Face, ModelingError> {
    let p0 = e0.front().point();
    let p1 = e0.back().point();
    let p2 = e1.back().point();
    let v1 = p1 - p0;
    let v2 = p2 - p0;
    let n = v1.cross(v2);
    if n.magnitude2() <= 1.0e-24 {
        return Err(ModelingError::InvalidSection("zero-area loft triangle"));
    }
    let u = v1.normalize();
    let w = n.normalize().cross(u).normalize();
    let plane = Plane::new(p0, p0 + u, p0 + w);
    let wire = Wire::from(vec![e0.clone(), e1.clone(), e2.clone()]);
    Face::try_new(vec![wire], Surface::Plane(plane)).map_err(ModelingError::from)
}

/// Builds a ruled side face between edge `e0` (`v=0`) and edge `e1` (`v=1`).
/// Uses exact `Plane` when the four corners are coplanar and straight, otherwise a
/// ruled bilinear `BsplineSurface<Point3>`.
fn ruled_quad_face(
    e0: &Edge,
    e_right: &Edge,
    e1: &Edge,
    e_left: &Edge,
) -> Result<Face, ModelingError> {
    let p00 = e0.front().point();
    let p10 = e0.back().point();
    let p11 = e1.back().point();
    let p01 = e1.front().point();

    let v1 = p10 - p00;
    let v2 = p11 - p00;
    let v3 = p01 - p00;
    let area_vec = v1.cross(v2) + v2.cross(v3);
    if area_vec.magnitude() <= 1.0e-12 {
        return Err(ModelingError::InvalidSection("zero-area loft face"));
    }

    let wire = Wire::from(vec![
        e0.clone(),
        e_right.clone(),
        e1.inverse(),
        e_left.inverse(),
    ]);

    // Check coplanarity for exact `Plane` surface.
    if matches!(e0.curve(), Curve::Line(_)) && matches!(e1.curve(), Curve::Line(_)) {
        let n = area_vec.normalize();
        let coplanar = v3.dot(n).abs() <= 1.0e-7 * (1.0 + v1.magnitude() + v2.magnitude());
        if coplanar {
            let u = v1.normalize();
            let w = n.cross(u).normalize();
            let plane = Plane::new(p00, p00 + u, p00 + w);
            if let Ok(face) = Face::try_new(vec![wire.clone()], Surface::Plane(plane)) {
                return Ok(face);
            }
        }
        // Non-coplanar ruled quad -> exact bilinear hyperbolic paraboloid `BsplineSurface`.
        let uk = KnotVector::from(vec![0.0, 0.0, 1.0, 1.0]);
        let vk = KnotVector::from(vec![0.0, 0.0, 1.0, 1.0]);
        let grid = vec![vec![p00, p01], vec![p10, p11]];
        let surf = BsplineSurface::try_new((uk, vk), grid)
            .map_err(|e| ModelingError::InvalidTopology(e.to_string()))?;
        return Face::try_new(vec![wire], Surface::BsplineSurface(surf))
            .map_err(ModelingError::from);
    }

    // Curved edges: build compatible ruled B-spline surface between sampled curves.
    let samples = 12usize;
    let c0 = e0.oriented_curve();
    let c1 = e1.oriented_curve();
    let (a0, a1) = c0.range_tuple();
    let (b0, b1) = c1.range_tuple();
    let pts0: Vec<Point3> = (0..=samples)
        .map(|i| c0.evaluate(a0 + (a1 - a0) * (i as f64 / samples as f64)))
        .collect();
    let pts1: Vec<Point3> = (0..=samples)
        .map(|i| c1.evaluate(b0 + (b1 - b0) * (i as f64 / samples as f64)))
        .collect();
    let grid: Vec<Vec<Point3>> = pts0
        .iter()
        .zip(pts1.iter())
        .map(|(&p0, &p1)| vec![p0, p1])
        .collect();
    let deg_u = 3.min(samples);
    let mut uk_vec = Vec::new();
    uk_vec.extend(std::iter::repeat_n(0.0, deg_u + 1));
    let interior = (samples + 1).saturating_sub(deg_u + 1);
    for i in 1..=interior {
        uk_vec.push(i as f64 / (interior + 1) as f64);
    }
    uk_vec.extend(std::iter::repeat_n(1.0, deg_u + 1));
    let uk = KnotVector::from(uk_vec);
    let vk = KnotVector::from(vec![0.0, 0.0, 1.0, 1.0]);
    let surf = BsplineSurface::try_new((uk.clone(), vk), grid)
        .map_err(|e| ModelingError::InvalidTopology(e.to_string()))?;

    let b0_curve = Curve::BsplineCurve(
        BsplineCurve::try_new(uk.clone(), pts0)
            .map_err(|e| ModelingError::InvalidTopology(e.to_string()))?,
    );
    let b1_curve = Curve::BsplineCurve(
        BsplineCurve::try_new(uk, pts1)
            .map_err(|e| ModelingError::InvalidTopology(e.to_string()))?,
    );
    let ne0 = Edge::new_unchecked(e0.front(), e0.back(), b0_curve);
    let ne1 = Edge::new_unchecked(e1.front(), e1.back(), b1_curve);
    let new_wire = Wire::from(vec![ne0, e_right.clone(), ne1.inverse(), e_left.inverse()]);
    Face::try_new(vec![new_wire], Surface::BsplineSurface(surf)).map_err(ModelingError::from)
}

/// Builds a cap face from a slice of ring edges (planar fast path, Coons fill fallback).
fn cap_face_from_edges(edges: &[Edge], flip: bool) -> Result<Face, ModelingError> {
    let wire: Wire = if flip {
        edges.iter().rev().map(Edge::inverse).collect()
    } else {
        edges.iter().cloned().collect()
    };
    builder::try_attach_plane::<Curve, Surface>(vec![wire.clone()])
        .or_else(|_| fill_boundary_wire(&wire))
        .map_err(|e| ModelingError::InvalidTopology(e.to_string()))
}

/// Lofts a watertight [`Solid`] through an ordered slice of [`LoftSection`]s.
///
/// Supports:
/// - Wire-to-wire lofting with automatic arc-length breakpoint matching when adjacent
///   sections have different edge counts (for example square to triangle).
/// - Corner-to-side lofting between [`LoftSection::Wire`] and [`LoftSection::Point`].
/// - Multi-section chains with planar or Coons-filled end caps.
///
/// # Errors
///
/// Returns [`ModelingError`] if fewer than two sections are provided, any wire section
/// is open or degenerate, or the resulting shell is not closed.
pub fn loft_sections(
    sections: &[LoftSection],
    options: LoftOptions,
) -> Result<Solid, ModelingError> {
    if sections.len() < 2 {
        return Err(ModelingError::InsufficientSections);
    }
    if matches!(sections.first(), Some(LoftSection::Point(_)))
        && matches!(sections.last(), Some(LoftSection::Point(_)))
        && sections.len() == 2
    {
        return Err(ModelingError::InvalidSection(
            "cannot loft directly between two points",
        ));
    }

    // Build normalized breakpoints across all wire sections so adjacent loops share
    // matching vertex counts without zero-area faces.
    let mut parsed_wires: Vec<Option<ArcLengthWire>> = Vec::with_capacity(sections.len());
    let mut ref_normal: Option<Vector3> = None;
    let mut ref_centroid: Option<Point3> = None;

    for sec in sections {
        match sec {
            LoftSection::Point(_) => parsed_wires.push(None),
            LoftSection::Wire(w) => {
                let mut aw = ArcLengthWire::from_wire(w, options.tolerance)?;
                let (c, n) = aw.centroid_and_normal()?;
                if let (Some(rn), Some(rc)) = (ref_normal, ref_centroid) {
                    let dir = c - rc;
                    let align = if dir.magnitude() > options.tolerance {
                        rn.dot(dir)
                    } else {
                        rn.dot(n)
                    };
                    let _ = align;
                    if n.dot(rn) < 0.0 {
                        aw.reverse();
                    }
                } else {
                    ref_normal = Some(n);
                    ref_centroid = Some(c);
                }
                parsed_wires.push(Some(aw));
            }
        }
    }

    // Build shared vertices and ring edges for each section.
    enum Ring {
        Apex(Vertex),
        Loop {
            verts: Vec<Vertex>,
            edges: Vec<Edge>,
        },
    }

    // When every wire section has the same edge count, pair vertices directly via
    // sequential minimum-twist cyclic rotation so no spurious mid-edge breakpoints
    // are inserted on twisted sections.
    let first_wire_idx = parsed_wires
        .iter()
        .position(Option::is_some)
        .ok_or(ModelingError::InvalidSection("no wire section provided"))?;
    let first_wire = parsed_wires[first_wire_idx]
        .as_ref()
        .ok_or(ModelingError::InvalidSection("missing first wire"))?;
    let common_count = first_wire.curves.len();
    let equal_edge_counts = parsed_wires
        .iter()
        .filter_map(Option::as_ref)
        .all(|aw| aw.curves.len() == common_count);

    let (n_seg, rings) = if equal_edge_counts {
        let mut prev_pts: Option<Vec<Point3>> = None;
        let mut rings: Vec<Ring> = Vec::with_capacity(sections.len());
        for (idx, sec) in sections.iter().enumerate() {
            match sec {
                LoftSection::Point(p) => {
                    rings.push(Ring::Apex(Vertex::new(*p)));
                }
                LoftSection::Wire(_) => {
                    let aw = parsed_wires[idx]
                        .as_ref()
                        .ok_or(ModelingError::InvalidSection("missing parsed wire"))?;
                    let raw_pts = aw.vertices();
                    // INVARIANT (WHY): Preserve explicit vertex order (`i -> i`) by default
                    // for same-edge-count wires so twists past `pi / N` do not jump to an
                    // adjacent vertex. Guarded by twisted_loft_large_angles_past_half_symmetry_3axis.
                    let rot = match options.seam_alignment {
                        LoftSeamAlignment::PreserveOrder => 0,
                        LoftSeamAlignment::MinTwist => prev_pts
                            .as_deref()
                            .map_or(0, |prev| best_cyclic_rotation(prev, &raw_pts)),
                    };
                    let aligned_pts: Vec<Point3> = (0..common_count)
                        .map(|k| raw_pts[(k + rot) % common_count])
                        .collect();
                    let verts: Vec<Vertex> = aligned_pts.iter().copied().map(Vertex::new).collect();
                    let edges: Vec<Edge> = (0..common_count)
                        .map(|k| {
                            let kn = (k + 1) % common_count;
                            let curve_idx = (k + rot) % common_count;
                            if aw.all_lines {
                                builder::line(&verts[k], &verts[kn])
                            } else {
                                Edge::new_unchecked(
                                    &verts[k],
                                    &verts[kn],
                                    aw.curves[curve_idx].clone(),
                                )
                            }
                        })
                        .collect();
                    prev_pts = Some(aligned_pts);
                    rings.push(Ring::Loop { verts, edges });
                }
            }
        }
        (common_count, rings)
    } else {
        // Compute unified breakpoint set from all wire sections aligned to the first wire.
        let first_start_pt = first_wire.eval_at(0.0);
        let mut shifts = vec![0.0_f64; sections.len()];
        let mut breakpoints = first_wire.normalized_breakpoints();
        for (idx, maybe_aw) in parsed_wires.iter().enumerate() {
            if idx == first_wire_idx {
                continue;
            }
            if let Some(aw) = maybe_aw {
                let shift = aw.align_start_to(first_start_pt);
                shifts[idx] = shift;
                breakpoints =
                    merge_breakpoints(&breakpoints, &aw.normalized_breakpoints(), shift, 0.01);
            }
        }
        if breakpoints.len() < 3 {
            return Err(ModelingError::InvalidSection(
                "merged loft loop has fewer than 3 vertices",
            ));
        }

        let n_seg = breakpoints.len();
        let mut rings: Vec<Ring> = Vec::with_capacity(sections.len());
        for (idx, sec) in sections.iter().enumerate() {
            match sec {
                LoftSection::Point(p) => {
                    rings.push(Ring::Apex(Vertex::new(*p)));
                }
                LoftSection::Wire(_) => {
                    let aw = parsed_wires[idx]
                        .as_ref()
                        .ok_or(ModelingError::InvalidSection("missing parsed wire"))?;
                    let shift = shifts[idx];
                    let verts: Vec<Vertex> = breakpoints
                        .iter()
                        .map(|&s| Vertex::new(aw.eval_at(s + shift)))
                        .collect();
                    let edges: Vec<Edge> = (0..n_seg)
                        .map(|k| {
                            let kn = (k + 1) % n_seg;
                            builder::line(&verts[k], &verts[kn])
                        })
                        .collect();
                    rings.push(Ring::Loop { verts, edges });
                }
            }
        }
        (n_seg, rings)
    };

    // Assemble shell faces.
    let mut shell = Shell::new();

    // Start cap if first section is a wire and not closed.
    if options.cap_ends
        && !options.closed
        && let Some(Ring::Loop { edges, .. }) = rings.first()
    {
        shell.push(cap_face_from_edges(edges, true)?);
    }

    let pair_count = if options.closed {
        rings.len()
    } else {
        rings.len() - 1
    };

    for i in 0..pair_count {
        let j = (i + 1) % rings.len();
        match (&rings[i], &rings[j]) {
            (
                Ring::Loop {
                    verts: v0,
                    edges: e0,
                },
                Ring::Loop {
                    verts: v1,
                    edges: e1,
                },
            ) => {
                let lon: Vec<Edge> = (0..n_seg).map(|k| builder::line(&v0[k], &v1[k])).collect();
                for k in 0..n_seg {
                    let kn = (k + 1) % n_seg;
                    shell.push(ruled_quad_face(&e0[k], &lon[kn], &e1[k], &lon[k])?);
                }
            }
            (
                Ring::Loop {
                    verts: v0,
                    edges: e0,
                },
                Ring::Apex(apex),
            ) => {
                let spokes: Vec<Edge> = (0..n_seg).map(|k| builder::line(&v0[k], apex)).collect();
                for k in 0..n_seg {
                    let kn = (k + 1) % n_seg;
                    shell.push(planar_tri_face(&e0[k], &spokes[kn], &spokes[k].inverse())?);
                }
            }
            (
                Ring::Apex(apex),
                Ring::Loop {
                    verts: v1,
                    edges: e1,
                },
            ) => {
                let spokes: Vec<Edge> = (0..n_seg).map(|k| builder::line(apex, &v1[k])).collect();
                for k in 0..n_seg {
                    let kn = (k + 1) % n_seg;
                    shell.push(planar_tri_face(&spokes[k], &e1[k], &spokes[kn].inverse())?);
                }
            }
            (Ring::Apex(_), Ring::Apex(_)) => {
                return Err(ModelingError::InvalidSection(
                    "adjacent point sections are degenerate",
                ));
            }
        }
    }

    // End cap if last section is a wire and not closed.
    if options.cap_ends
        && !options.closed
        && let Some(Ring::Loop { edges, .. }) = rings.last()
    {
        shell.push(cap_face_from_edges(edges, false)?);
    }

    let solid = Solid::try_new(vec![shell]).map_err(ModelingError::from)?;
    let oriented = crate::sweep_path::ensure_positive_orientation_public(solid)?;

    if let Some(sh) = oriented.boundaries().first()
        && sh.shell_condition() != truck_craft_topology::shell::ShellCondition::Closed
    {
        return Err(ModelingError::InconsistentShell(
            "lofted shell is not closed",
        ));
    }
    Ok(oriented)
}
