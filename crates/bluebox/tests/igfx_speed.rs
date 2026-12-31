//! In a file of its own, so that no other test slows it down.

#[test]
fn a_sound_takes_less_than_two_milliseconds() {
    zerosize_randomize::checks::is_fast(&bluebox::igfx::load_model());
}
