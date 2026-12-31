# Bluebox

An emulator of the Dave Smith Instruments Evolver desktop synthesizer, written in Rust,
and **Bluebox**, an instrument plugin (VST3, CLAP, AU) built on it.

It emulates the hardware, not the sound. The instrument's own firmware runs unmodified:

- the PIC18F452 that scans the panel and handles MIDI;
- the ADSP-2191 that computes the digital oscillators, effects and control voltages;
- the AD1836 codec between them and the analog board.

The analog voices (oscillator cores, filter, VCA, output stage) are modelled at component
level. Oscillators 1 and 2 run on [CB-SPMP](https://github.com/zerosize-audio/cb-spmp):
it solves each oscillator's phase in continuous time (and the two oscillators together
when they modulate each other or themselves), places every edge and corner at its exact
sub-sample time, and band-limits the waveform by integrating it exactly, with no BLEP
tables or wavetables. [docs/oscillators.md](docs/oscillators.md) describes them in detail. The filter's OTA cells are solved with Newton iteration around
the whole resonance loop on a stiffness-adaptive trapezoidal/backward-Euler integrator.

### Beyond the hardware

Thru-zero FM and the oscillator 3/4 model are switched on the SETUP page, and the filter
model is chosen on the FILTER page, where the stock filter is the default.

- **Emulated oscillators, with thru-zero FM.** Oscillators 1 and 2 are the analog cores
  modelled at component level (timing capacitor, reset transistor, wave shaper, pulse
  comparator). Oscillators 3 and 4 play 128
  [waveshapes](#waveshapes-of-oscillators-3-and-4), by default without the aliasing of
  the original playback (OSC 3/4: HQ), as the DSP's own firmware plays them (STOCK), or
  closed-form waveforms that morph continuously instead (MATH). The firmware stays in
  charge of pitch, glide, FM and mixing. Thru-zero FM, which the
  hardware does not have, is added on top. Oscillators 1 and 2 are band-limited by
  [CB-SPMP](docs/oscillators.md), and their thru-zero FM runs on a linear phase core, with
  one modulation path for every source.
- **Additional filters.** Besides the stock 2/4-pole low-pass, the FILTER page offers
  pole-mixed high-pass, band-pass, notch and phaser responses of the same chip, plus a
  transistor ladder, a 12 dB state-variable filter (low/high-pass and band-pass/notch), a
  Sallen-Key filter with diode-clipped resonance, a diode ladder, a pitch-tracked comb
  resonator and a vocal formant filter: twelve models in all.
- **VCF and VCA saturation.** The filter's OTA cells slew and limit as the real ones do
  when driven hard. The output VCA defaults to an "extended headroom" staging that
  saturates softly in the analog chain, oversampled with anti-derivative anti-aliasing,
  instead of clipping hard in the converter. The analog model keeps the stock staging bit
  for bit as an alternative (`Headroom::Stock` in `bluebox-analog`).

![Bluebox, home screen](docs/screenshots/home.png)

> Bluebox ships without the original operating system. The first time it starts it asks
> for the OS files, which Sequential publishes for free. See
> [Getting the OS files](#getting-the-os-files).

## Listen

[![Bluebox demo video](https://img.youtube.com/vi/JG_7KaxJWmo/hqdefault.jpg)](https://www.youtube.com/watch?v=JG_7KaxJWmo)

**[Watch the demo video](https://www.youtube.com/watch?v=JG_7KaxJWmo)**: Bluebox playing a few patches.

Three renders exported directly from the Bluebox plugin:

| Demo | File |
|------|------|
| Demo 1 | [demo-1.mp3](docs/audio/demo-1.mp3) |
| Demo 2 | [demo-2.mp3](docs/audio/demo-2.mp3) |
| Demo 3 | [demo-3.mp3](docs/audio/demo-3.mp3) |

The files are peak-normalised to −1 dBFS and otherwise unprocessed.

## Screens

| | |
|---|---|
| ![Programs](docs/screenshots/programs.png) **PROGRAMS**: banks from your programs file and imported `.syx` files, named or described; manage banks; load, rename, revert, export `.syx` to the edit buffer or a slot | ![Oscillators](docs/screenshots/osc.png) **OSC**: four oscillators, what oscillators 3 and 4 play (STOCK, HQ or MATH), mix and pitch |
| ![Filter](docs/screenshots/filter.png) **FILTER**: 2/4-pole low-pass, highpass, envelope | ![Amp](docs/screenshots/amp.png) **AMP**: VCA envelope, envelope 3, VCA gate |
| ![Modulation](docs/screenshots/mod.png) **MOD**: four LFOs, four mod slots, controllers | ![Sequencer](docs/screenshots/seq.png) **SEQ**: four 16-step tracks, destinations picked from a list, with their own randomiser |
| ![Effects](docs/screenshots/fx.png) **FX**: three-tap delay, feedback, distortion, output | ![Analyzer](docs/screenshots/analyzer.png) **ANALYZER**: spectrum (FFT or third-octave), L/R meters, triggered scope, correlation of the output |
| ![Setup](docs/screenshots/setup.png) **SETUP**: OS files, extensions, engine statistics | |

Drag or scroll any value to change it (Shift for fine steps). Double-click a value to type
it: a number, or a name from its list. Alt/Option-click returns it to its default.

[`examples/screenshots.rs`](crates/bluebox/examples/screenshots.rs) renders these from the
real editor code while the engine runs. On Linux it draws them with egui's OpenGL painter on
an offscreen EGL surface, so the 3D background is included.

## Install

Bluebox runs on macOS 11 (Big Sur) or newer, on Apple Silicon and Intel; Windows x64; and
Linux x86-64.

The easiest way is the [Zerosize Audio manager](https://github.com/zerosize-audio/manager),
which installs and updates Bluebox (VST3 and CLAP, plus the Audio Unit on macOS) on macOS,
Windows and Linux. Download it from its
[latest release](https://github.com/zerosize-audio/manager/releases/latest), open it and
press **INSTALL** on Bluebox. It puts the plugins in your per-user plugin folders, so it
needs no administrator rights, and it shows when an update is out. Its
[README](https://github.com/zerosize-audio/manager#install) explains the one-time
unsigned-app warning on first launch.

To install by hand, copy `Bluebox.vst3` and `Bluebox.clap` (and `Bluebox.component` on
macOS) from a [release](https://github.com/zerosize-audio/bluebox/releases/latest) or a build
(see [Building](#building)) into your plugin folders. On macOS, a downloaded copy also needs
its quarantine flag cleared, because the plugins are not notarized; until then a host may not
list them, or say that it finds no compatible plugin:

```bash
xattr -dr com.apple.quarantine ~/Library/Audio/Plug-Ins/VST3/Bluebox.vst3 ~/Library/Audio/Plug-Ins/CLAP/Bluebox.clap ~/Library/Audio/Plug-Ins/Components/Bluebox.component
```

Then rescan the plugins in the host. In Ableton Live, that is Settings → Plug-Ins → Rescan,
with "Use Audio Units v2" and "Use VST3 Plug-In System Folders" switched on. Bluebox's Audio
Unit is a v2 one: with that switch off, Live does not list it, and "Use Audio Units v3" has no
effect on it.

Either way, Bluebox needs the OS files before it makes a sound: see below.

## Getting the OS files

Bluebox runs the instrument's 3.x operating system. Sequential (formerly Dave Smith
Instruments) publishes it in two downloads:

| File | What it is | Where |
|------|------------|-------|
| `Evolver_Main_3.0.hex` | Main (PIC) firmware, **required** | *Evolver Desktop Service Documentation.zip*, attached to [Evolver Desktop Service Documentation](https://support.sequential.com/hc/en-gb/articles/25146994469394-Evolver-Desktop-Service-Documentation) on Sequential's support site |
| `Evolver_DSP_3.5.syx` | DSP operating system, **required** | *Latest Evolver OS — v3.0* ([Evolver_OS+ReadMes.zip](https://sequential.com/wp-content/uploads/2014/09/Evolver_OS+ReadMes.zip)) on [Updating Evolver OS](https://sequential.com/updating-evolver-os/) |
| `Evolver_Programs_All_3-0.syx` | Factory programs, optional (fills the PROGRAMS screen) | Same zip as the DSP OS |

The other files in those zips are not needed: the schematic PDF, `Evolver_to1607_DSP_3.4.syx`
(the DSP OS for early hardware, which plays loud noise in Bluebox) and the readmes.
`Key_Programs_1.01.syx`, the keyboard model's program set, also works as the programs file,
and it carries program names. Bluebox is developed and tested with DSP 3.5.

### Loading them into Bluebox

1. Download both zips and unzip them.
2. Insert Bluebox on an instrument track. Without OS files it shows **OS FILES NEEDED**.
3. Press **CHOOSE OS FILES…** and select `Evolver_Main_3.0.hex`, `Evolver_DSP_3.5.syx` and,
   if you want the program list, `Evolver_Programs_All_3-0.syx`. You can also select the
   unzipped folders. Bluebox recognises the files by their contents, so renamed files work,
   and it ignores anything that isn't one of them. It refuses DSP OS 3.4 and asks for 3.5;
   with any other version it plays, but warns that the version is untested.
4. The emulator boots, which takes about a second, and the status bar shows **RUNNING**.

Bluebox copies the files into its data folder, so every instance and project finds them
and you are asked only once:

| OS      | Data folder                                    |
|---------|------------------------------------------------|
| macOS   | `~/Library/Application Support/Bluebox`        |
| Windows | `%APPDATA%\Bluebox`                            |
| Linux   | `$XDG_DATA_HOME/bluebox` (`~/.local/share/bluebox`) |

Bluebox stores them as `main.hex`, `dsp.syx` and `programs.syx`; copying the files into
that folder by hand under those names works too. To replace them later, use SETUP →
**CHOOSE FILES…**, or enter another folder (holding files with those names) on SETUP and
press APPLY.

## The plugin

- **Formats:** VST3 and CLAP on macOS, Windows and Linux; Audio Unit (v2) on macOS.
- **Systems:** macOS 11 (Big Sur) or newer, universal (Apple Silicon and Intel); Windows
  x64; Linux x86-64.
- **Parameters:** all 128 program parameters and 64 sequencer steps are host-automatable.
- **Window:** resizable from its corner grip (640×480 to 2048×1536), and the size is
  saved with the project.
- **Settings:** the OS folder, extensions (the OSC 3/4 choice too) and host clock are
  global to the machine.
  They live in `settings.json` in the data folder, shared by every instance and project.
  Projects (and DAW presets) keep the program, the sequence, the window size, the
  polyphony and voice spread, and the sequencer's run mode (NOTE / OFF / ON).
- **Program names:** the desktop program dumps carry no names, so each row describes its
  program (`ANALOG + DIGITAL · SEQ`). A programs file with name messages shows its names.
  RENAME gives any program your own name: it is kept in the machine's settings and follows
  the sound, whatever bank or file it is in.
- **RANDOM:** a small neural network, trained on sounds that Bluebox itself played, makes a new
  sound of the TYPE you choose: SYNTH, BASS, PAD, KICK and twelve more. AMOUNT says how far the
  program moves towards it, SCOPE keeps the change to one section, and UNDO brings the program
  back. It runs in the plugin, without a connection. It leaves the tempo, the
  controllers and the sequencer's steps alone. A whole new sound (ALL at 100%) also sets the
  program's VOLUME, so that the sounds of a type are about equally loud, and turns the
  sequencer's destinations off, so that an old sequence doesn't change it. SEQ has a
  randomiser of its own for values, rhythm or both. The network is the shared
  [`zerosize-randomize`](https://github.com/zerosize-audio/randomize) crate.
- **Host clock:** the host transport can drive the emulator as MIDI clock. With HOST CLOCK off
  on SETUP, each program plays at its own tempo.
- **Latency:** 32 ms, reported to the host. MIDI stays sample-accurate.
- **CPU:** one instance runs at about 1.7× real time on one Apple M-series core.

### Extensions

These are not on the hardware. Each one can be switched off on SETUP. On screen, every
setting, modulation destination or source that the hardware does not have ends in `*`
(for example `TZFM*`, `MODEL*`, `CEM HIGH-PASS*`, `FM 3→1*`, `OSC 1*`); the `*` is
optional when you type a value.

**IMPORT .SYX** on PROGRAMS adds Evolver program dumps from one or more `.syx` files to your
banks. An import never replaces anything: each bank in a file becomes a new bank named after
the file, programs saved one to a file collect in a bank called SINGLES, and what you already
have is skipped. Imported banks are kept in the data folder and are there in every project
until you delete them. Importing banks leaves the sound you are playing as it is. A file with
a single sound (one program, or a dump of the edit buffer) is also loaded, and UNDO on HOME
brings the previous sound back. Wave dumps of the instrument go in the same way: see
[Waveshapes of oscillators 3 and 4](#waveshapes-of-oscillators-3-and-4).

**MANAGE** lists the banks. The arrows on a row change the order, which is also the order of
HOME's previous and next. The bank selected can be opened, renamed, exported as one `.syx`
for a bank of the instrument, or removed. Removing an imported bank asks first and then
deletes it for good; a factory bank is only hidden, and **RESTORE FACTORY BANKS** puts it
back. The sound playing and the sounds saved in your projects do not change.

**EXPORT .SYX** on PROGRAMS saves the edit buffer as a program the original instrument can
load. A save dialog opens in the `exports` folder of the data folder, with the program's
name as the file name. EXPORT TO chooses what the file does on the instrument:

- **EDIT BUFFER** replaces the sound it is playing, and stores nothing.
- **BANK SLOT** stores the program in the bank (1–4) and program (1–128) chosen; these
  start at the program selected in the list. The program's name follows it, cut to the
  instrument's 16 ASCII characters (accents dropped, curly quotes and dashes made plain,
  anything else a space).

Routings to a Bluebox destination or from a Bluebox source become OFF, and the instrument
plays its stock low-pass whatever the filter model; the status line counts what was lowered.

- **Thru-zero FM:** mod destinations 69–72 give linear, thru-zero FM on each oscillator
  (±4·f₀ at full depth). On the analog oscillators it runs on a linear phase core,
  band-limited by the same exact integration (CB-SPMP) as the rest of the waveform.
- **Oscillators 3 and 4 in HQ:** the waveshapes at the level and with the tone of the
  original playback, but without its aliasing, and with thru-zero FM. STOCK leaves them to
  the firmware (no thru-zero FM into them).
- **Math oscillators (MATH):** osc 3/4 play band-limited, morphing waveform families computed
  from phase instead of waveshapes.
- **VCA gate:** a zero-cross VCA gate. In x-gate mode it also restarts all four
  oscillators at note onset.

### Waveshapes of oscillators 3 and 4

The 128 waveshapes of oscillators 3 and 4 are in the instrument's memory and not in any of the
OS or program files. Bluebox comes with its own set under the same numbers. Each wave is
computed from a short recipe in the source code (a slope, a few resonances, overdrive), tuned until
its timbre and loudness measured close to the Prophet VS wave that the instrument plays under
that number. No samples of the originals are included and the waveforms are not the same, so **a
program that uses oscillators 3 or 4 is close to the instrument, not identical.**
The original waves, if you import them, take their place.

If you have an Evolver, it can send its waves as SysEx. The request for a wave is
`F0 01 20 01 0B nn F7`, with `nn` from `00` (wave 1) to `7F` (wave 128). Send one at a time,
at least 150 ms apart, record the answers in a SysEx utility and save them as `.syx`. Then
use **IMPORT .SYX** on PROGRAMS:

- The waves are kept in the data folder (`waves.syx`; delete the file to be rid of them).
  Importing a wave again replaces it. Other open instances use them after a reload.
- HQ and STOCK both play them; if OSC 3/4 was on MATH, it changes to HQ. STOCK plays them as
  the instrument does, aliasing at high notes included.
- A number you did not import plays Bluebox's wave. Without an import of their own, the
  user waves 97–128 play waves 1–32, which is what the instrument ships with.

## Building

You need Rust 1.97 or newer.

```sh
cargo xtask bundle bluebox --release            # target/bundled/Bluebox.{clap,vst3}
cargo xtask bundle-universal bluebox --release  # macOS, arm64 + x86_64
```

The Audio Unit (macOS) needs CMake 3.21 or newer:

```sh
cmake -S packaging/auv2 -B target/auv2 -DCMAKE_BUILD_TYPE=Release
cmake --build target/auv2                       # target/auv2/Bluebox.component
```

On Linux, install the X11/GL headers listed in [crates/bluebox/README.md](crates/bluebox/README.md).
[`.github/workflows/ci.yml`](.github/workflows/ci.yml) lints and tests the workspace on
macOS, Windows and Linux with warnings as errors, checks the formal proofs
([proofs/README.md](proofs/README.md)), and only then builds the plugins for all three
platforms (CLAP and VST3, plus an Audio Unit on macOS) as downloadable artifacts. Its tests
run with the OS files, which it downloads from Sequential for each run
([`.github/scripts/fetch-os-files.sh`](.github/scripts/fetch-os-files.sh)) and never stores.

Tests that need the OS files look in `$BLUEBOX_OS_DIR` for `main.hex`, `dsp.syx`,
`programs.syx` and (for the older DSP OS) `dsp-3.4.syx`, and skip when they are not there:

```sh
BLUEBOX_OS_DIR=/path/to/os/files cargo test --release
```

The demos and screenshots are generated the same way. The screenshot run imports the OS
files into the data folder, so give it a throwaway `HOME`. On Linux it needs EGL and Mesa
(`libegl-dev`, `libgl1-mesa-dri`); without a GPU, Mesa's software renderer is used:

```sh
BLUEBOX_OS_DIR=/path/to/os/files cargo run --release -p bluebox --example demos -- out/
HOME=$(mktemp -d) BLUEBOX_OS_DIR=/path/to/os/files \
  cargo run --release -p bluebox --example screenshots -- docs/screenshots
```

## Repository layout

| Crate | What it does |
|-------|--------------|
| [`pic18`](crates/pic18) | Cycle-accurate PIC18F452: core, timers, USART, MSSP/SPI, ports, EEPROM and flash |
| [`adsp219x`](crates/adsp219x) | ADSP-219x instruction decoder, disassembler and core |
| [`adsp2191`](crates/adsp2191) | The ADSP-2191's peripherals: clock, interrupts, timers, SPI, SPORT, DMA, boot ROM |
| [`ad1836`](crates/ad1836) | AD1836A codec: SPI control port, serial ports, and the converters' filters, noise and full scale |
| [`bluebox-analog`](crates/bluebox-analog) | Component-level analog voice: oscillator cores (on [CB-SPMP](https://github.com/zerosize-audio/cb-spmp)), OTA-cascade filter, current-mode VCA, output stage, autotune comparator |
| [`bluebox-mathosc`](crates/bluebox-mathosc) | Math waveform generators for the digital oscillators |
| [`bluebox-os`](crates/bluebox-os) | Decoders for the instrument's SysEx OS and program dumps |
| [`bluebox-board`](crates/bluebox-board) | The whole board on one deterministic timebase: glue logic, boot flash, CV path, panel and MIDI |
| [`bluebox`](crates/bluebox) | The plugin |

The RANDOM model, `crates/bluebox/assets/igfx.igfx`, runs on the shared
[`zerosize-randomize`](https://github.com/zerosize-audio/randomize) crate (MIT or Apache-2.0).
It was trained on programs that were searched for and written for Bluebox. No factory programs were used.

`vendor/` holds patched copies of `nih_plug_egui` and `egui-baseview` used for the
editor's resizing, and of `baseview`, which keeps a file dialog from ending the host on
macOS. Each one's README lists its change.

## Legal

Bluebox is an independent project, not affiliated with or endorsed by Sequential or Dave
Smith Instruments. The name "Evolver" only says which instrument is emulated. No
firmware, programs, schematics or other Sequential/DSI material is part of this
repository or of the plugin binaries. You download the OS files from Sequential yourself.

The code is licensed under MIT ([LICENSE-MIT](LICENSE-MIT)) or Apache-2.0
([LICENSE-APACHE](LICENSE-APACHE)), at your option. The Geist fonts, which the
editor gets from the Zerosize Audio UI kit (`zerosize-ui`), are under the SIL Open Font
License (`crates/bluebox/assets/fonts/OFL.txt`). VST3 builds link the
VST3 SDK bindings (`vst3-sys`, GPL-3.0), so distributed VST3 binaries are covered by the
GPL-3.0.
