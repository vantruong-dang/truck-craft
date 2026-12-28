use std::num::NonZeroUsize;
use truck_craft_geometry::prelude::*;

/// Profile shape for fillet operations.
#[derive(Debug, Clone, Default)]
pub enum FilletProfile {
    /// Circular arc cross-section (traditional fillet).
    #[default]
    Round,
    /// Flat ruled surface (chamfer/bevel).
    Chamfer,
    /// V-shaped ridge: two straight segments meeting at the transit point.
    Ridge,
    /// User-provided 2D profile curve. Domain `[0, 1]`, maps `(0, 0)` -> `contact0`,
    /// `(1, 0)` -> `contact1`, y-axis = displacement toward transit.
    Custom(Box<BsplineCurve<Point2>>),
}

/// Radius specification for fillet operations.
pub enum RadiusSpec {
    /// Constant radius along the entire edge/wire.
    Constant(f64),
    /// Variable radius as a function of normalized parameter `t` in `[0, 1]`.
    ///
    /// Supported for single-edge and wire fillets.
    /// For closed wires, endpoint continuity is required:
    /// `f(0.0)` must be near `f(1.0)`.
    Variable(Box<dyn Fn(f64) -> f64>),
    /// Per-edge radius. Length must match the edge count passed to [`fillet_edges`](super::fillet_edges).
    PerEdge(Vec<f64>),
}

impl std::fmt::Debug for RadiusSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Constant(r) => f.debug_tuple("Constant").field(r).finish(),
            Self::Variable(_) => f.debug_tuple("Variable").field(&"<fn>").finish(),
            Self::PerEdge(v) => f.debug_tuple("PerEdge").field(v).finish(),
        }
    }
}

/// Options for fillet operations.
#[derive(Debug)]
pub struct FilletOptions {
    /// Radius specification.
    pub radius: RadiusSpec,
    /// Number of divisions for the rolling ball algorithm. Default: 5.
    pub divisions: NonZeroUsize,
    /// Profile shape. Default: [`FilletProfile::Round`].
    pub profile: FilletProfile,
    /// Enables extended vertex-blend routing (mixed convex-concave corners and
    /// valence >= 4 junctions).
    ///
    /// Defaults to `false` so callers expecting unsupported junctions to fail
    /// closed retain existing behavior.
    pub allow_vertex_blends: bool,
    /// Allows accurate (`<= 1e-9`) NURBS curve approximation for non-exact
    /// curves (such as `ParameterCurve` or `IntersectionCurve` with non-exact
    /// leaders) during conversion.
    ///
    /// Closed shells enable this automatically during chained fillet calls;
    /// open shells keep this `false` by default so non-exact curves fail closed
    /// with [`FilletError::UnsupportedGeometry`](super::FilletError::UnsupportedGeometry).
    pub allow_curve_approximation: bool,
    /// Enables adjacent-edge consumption when a requested fillet radius equals
    /// an adjacent face width or rim height.
    ///
    /// Defaults to `false` so exact-overflow callers on default `fillet_edges`
    /// remain fail-closed.
    pub allow_edge_consumption: bool,
}

impl Default for FilletOptions {
    fn default() -> Self {
        Self {
            radius: RadiusSpec::Constant(0.1),
            // SAFETY: 5 is a non-zero constant.
            divisions: NonZeroUsize::new(5).unwrap(),
            profile: FilletProfile::default(),
            allow_vertex_blends: false,
            allow_curve_approximation: false,
            allow_edge_consumption: false,
        }
    }
}

impl FilletOptions {
    /// Creates options with a constant radius.
    pub fn constant(radius: f64) -> Self {
        Self {
            radius: RadiusSpec::Constant(radius),
            ..Default::default()
        }
    }

    /// Creates options with a variable radius function.
    pub fn variable(radius: impl Fn(f64) -> f64 + 'static) -> Self {
        Self {
            radius: RadiusSpec::Variable(Box::new(radius)),
            ..Default::default()
        }
    }

    /// Sets the fillet radius specification.
    pub fn with_radius(mut self, radius: RadiusSpec) -> Self {
        self.radius = radius;
        self
    }

    /// Sets the division count used by the fillet algorithm.
    pub fn with_division(mut self, division: NonZeroUsize) -> Self {
        self.divisions = division;
        self
    }

    /// Sets the fillet profile.
    pub fn with_profile(mut self, profile: FilletProfile) -> Self {
        self.profile = profile;
        self
    }

    /// Enables or disables extended vertex-blend routing.
    pub fn with_allow_vertex_blends(mut self, allow: bool) -> Self {
        self.allow_vertex_blends = allow;
        self
    }

    /// Enables or disables accurate NURBS curve approximation for non-exact curves.
    pub fn with_allow_curve_approximation(mut self, allow: bool) -> Self {
        self.allow_curve_approximation = allow;
        self
    }

    /// Enables or disables adjacent-edge consumption for short edges near the fillet radius.
    pub fn with_allow_edge_consumption(mut self, allow: bool) -> Self {
        self.allow_edge_consumption = allow;
        self
    }
}
