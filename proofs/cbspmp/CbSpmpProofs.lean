module

/-
  The CB-SPMP v3 engine identities that Bluebox's analog oscillators rely on
  (crates/bluebox-analog/src/osc.rs). `CbSpmpProofs/Engine.lean` is CB-SPMP's
  `anneal/EngineProofs.lean` at the commit Cargo.toml pins
  (github.com/zerosize-audio/cb-spmp, 5b5bfe32e15f5b8c85408b2357b349dce110f402;
  MIT OR Apache-2.0), unchanged apart from the module header
  (`module`, `public import`, `@[expose] public section`) that Mathlib's module system asks for.
-/
public import CbSpmpProofs.Engine
