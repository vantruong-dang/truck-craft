//! Consolidated integration test binary for `truck-craft-io`.

#![forbid(unsafe_code)]

#[cfg(feature = "cadmpeg")]
mod cadmpeg_reads_the_step_corpus;
#[cfg(feature = "cadmpeg")]
mod cadmpeg_versus_ours_on_nist;
mod corpus_conversion_census;
mod corpus_load;
#[cfg(feature = "load")]
mod every_fixture_loads;
#[cfg(feature = "iges")]
mod iges_fixtures;
mod iso8859_step;
#[cfg(feature = "iges")]
mod refuses_rather_than_returns_nothing;
#[cfg(feature = "load")]
#[allow(deprecated)]
mod ruststep_alias_still_resolves;
mod stage2d_ellipsoid_step;
mod stage2g_b2b1_step_curved_orientation;
mod stage2g_c1c_step_periodic_seam;
mod stage3a_step_revolution_seam;
mod swept_surface_extent_oracle;
mod tokenize_bisect;
mod wave1a_step_orientation;
