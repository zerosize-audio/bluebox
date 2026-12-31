//! RANDOM: the shared randomizer with Bluebox's parameter list and model.

use crate::igfx_map::{
    IGFX_RACKS, IGFX_SCHEMA_HASH, IGFX_SLOTS, NEUTRAL_PARAMS, OCTAVE_PARAMS, apply, extract,
    for_whole_sound,
};
use crate::igfx_volume::VOLUME;
use zerosize_randomize::ui::IgfxUiState;
use zerosize_randomize::{IgfxModel, IgfxSynth, no_limits};

/// The trained model, as the training's `install` wrote it.
pub const MODEL_BYTES: &[u8] = include_bytes!("../assets/igfx.igfx");

const SYNTH: IgfxSynth = IgfxSynth {
    schema_hash: IGFX_SCHEMA_HASH,
    slots: IGFX_SLOTS,
    racks: IGFX_RACKS,
    octaves: OCTAVE_PARAMS,
    neutral: NEUTRAL_PARAMS,
    limits: no_limits,
};

/// The trained model.
///
/// # Panics
/// If the model isn't of this parameter list, which the tests rule out.
#[must_use]
pub fn load_model() -> IgfxModel {
    IgfxModel::from_bytes(MODEL_BYTES, SYNTH).expect("the model is of this parameter list")
}

/// `program` moved towards the next sound of the chosen type, as AMOUNT and SCOPE say. A whole new
/// sound also gets the settings that it was checked with, see [`for_whole_sound`], and the VOLUME that
/// makes it as loud as the others of its type.
#[must_use]
pub fn randomized(program: &[u8; 192], state: &mut IgfxUiState) -> [u8; 192] {
    let scope = u8::try_from(state.scope).unwrap_or(0);
    let mut new = *program;
    if state.amount <= 0.0 {
        return new;
    }
    // The model draws the sound's place in its deck first, so a copy of the deck says which it'll be.
    let slot = (state.deck.clone()).next_slot(state.category, &mut state.rng.clone());
    let values = state.model.generate_blended_stratified(
        state.category,
        state.amount,
        scope,
        &extract(program),
        &mut state.deck,
        &mut state.rng,
    );
    apply(&mut new, &values, scope);
    if scope == 0 && state.amount >= 1.0 {
        for_whole_sound(&mut new);
        new[31] = VOLUME[state.category.index()][slot];
    }
    new
}
