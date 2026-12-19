//! Reproducible kernel benchmarks for the three hot benchmark families.
//!
//! Run with:
//! `cargo bench -p truck-craft-bench --bench kernel`

use criterion::{Criterion, criterion_group, criterion_main};
use monstertruck_meshing::prelude::*;
use monstertruck_solid::{and, difference, or};
use std::f64::consts::PI;
use std::hint::black_box;
use truck_craft_bench::check::{cuboid, cylinder_z};
use truck_craft_meshing::prelude::*;
use truck_craft_solid::{and, difference, or};

const TOL: f64 = 0.05;

fn coplanar_stack(c: &mut Criterion) {
    let bottom = cuboid([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    let top = cuboid([2.5, 2.5, 10.0], [7.5, 7.5, 15.0]);
    c.bench_function("suite_a/coplanar_stack", |b| {
        b.iter(|| black_box(or(&bottom, &top, TOL).expect("coplanar stack union")))
    });
}

fn coplanar_boss(c: &mut Criterion) {
    let plate = cuboid([-10.0, -10.0, 0.0], [10.0, 10.0, 2.0]);
    let outer = cylinder_z(0.0, 0.0, 2.0, 5.0, 3.0, 8).expect("outer cylinder");
    let inner = cylinder_z(0.0, 0.0, 1.9, 2.0, 3.2, 8).expect("inner cylinder");
    let ring = difference(&outer, &inner, TOL).expect("annular ring");
    c.bench_function("suite_a/annular_boss_union", |b| {
        b.iter(|| black_box(or(&plate, &ring, TOL).expect("annular boss union")))
    });
}

fn multi_hole_plate(c: &mut Criterion) {
    let hole_volume = PI * 0.4 * 0.4 * 2.0;
    let expected = 80.0 * 50.0 * 2.0 - 16.0 * hole_volume;
    c.bench_function("suite_c/plate_grid_holes_16", |b| {
        b.iter(|| {
            let mut solid = cuboid([0.0, 0.0, 0.0], [80.0, 50.0, 2.0]);
            for x in [16.0, 32.0, 48.0, 64.0] {
                for y in [10.0, 20.0, 30.0, 40.0] {
                    let drill = cylinder_z(x, y, -0.1, 0.4, 2.2, 8).expect("drill");
                    solid = difference(&solid, &drill, TOL).expect("hole difference");
                }
            }
            let volume = solid.triangulation(0.01).to_polygon().volume();
            assert!((volume - expected).abs() < 1.0, "volume {volume}");
            black_box(solid)
        })
    });
}

fn curved_boolean(c: &mut Criterion) {
    let cylinder = cylinder_z(0.0, 0.0, 2.0, 3.0, 8.0, 8).expect("cylinder");
    let plate = cuboid([-4.0, -4.0, 0.0], [4.0, 4.0, 10.0]);
    c.bench_function("suite_b/cylinder_plate_intersection", |b| {
        b.iter(|| black_box(and(&cylinder, &plate, TOL).expect("curved intersection")))
    });
}

fn curved_tessellation(c: &mut Criterion) {
    let cylinder = cylinder_z(0.0, 0.0, 2.0, 3.0, 8.0, 8).expect("cylinder");
    let plate = cuboid([-4.0, -4.0, 0.0], [4.0, 4.0, 10.0]);
    let solid = and(&cylinder, &plate, TOL).expect("curved intersection");
    c.bench_function("suite_b/curved_tessellation", |b| {
        b.iter(|| black_box(solid.triangulation(0.01).to_polygon()))
    });
}

criterion_group! {
    name = kernel_benches;
    config = Criterion::default().sample_size(10);
    targets = coplanar_stack, coplanar_boss, multi_hole_plate, curved_boolean, curved_tessellation
}
criterion_main!(kernel_benches);
