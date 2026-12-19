//! Writes a unit-cube STEP model for external oracle checks.

use monstertruck_io::step::save::{CompleteStepDisplay, StepHeaderDescriptor, StepModel};
use monstertruck_modeling::{BoundingBox, Point3, primitive};
use std::error::Error;
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn Error>> {
    let output = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .ok_or("usage: export-cube-step <output.step>")?;
    let cube: monstertruck_modeling::Solid = primitive::cuboid(BoundingBox::from_iter([
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.0, 1.0, 1.0),
    ]));
    let step = CompleteStepDisplay::new(
        StepModel::from(&cube.compress()),
        StepHeaderDescriptor {
            organization_system: "truck-craft-bench".to_owned(),
            ..Default::default()
        },
    )
    .to_string();
    std::fs::write(&output, step)?;
    println!("wrote Builder unit cube STEP: {}", output.display());
    Ok(())
}
