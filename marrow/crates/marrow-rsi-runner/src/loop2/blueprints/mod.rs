//! The 36 `haec_std` module blueprints grown by Loop 2, six per generation.

mod gen1;
mod gen2;
mod gen3;
mod gen4;
mod gen5;
mod gen6;

use super::HaecStdModuleBlueprint;

pub(crate) fn haec_std_blueprints() -> Vec<HaecStdModuleBlueprint> {
    [
        gen1::generation_1(),
        gen2::generation_2(),
        gen3::generation_3(),
        gen4::generation_4(),
        gen5::generation_5(),
        gen6::generation_6(),
    ]
    .into_iter()
    .flatten()
    .collect()
}
