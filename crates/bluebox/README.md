# Bluebox

A hybrid analog/digital synthesizer emulator as an instrument plugin: CLAP and VST3 from
`nih-plug`, and an Audio Unit (v2) that wraps the CLAP with `clap-wrapper`.

Bluebox contains no vendor firmware. It runs the OS you supply and stays silent until
it finds the files.

## OS files

Bluebox needs `Evolver_Main_3.0.hex` and `Evolver_DSP_3.5.syx`, and optionally
`Evolver_Programs_All_3-0.syx` for the program list. Sequential publishes all three; the
[repository README](../../README.md#getting-the-os-files) has the links and the steps.

On first start the plugin shows **OS FILES NEEDED** with a **CHOOSE OS FILES…** button.
The files picked are recognised by content and copied into the data folder as `main.hex`,
`dsp.syx` and `programs.syx`, so every instance finds them and the question comes up once. If no folder is set
on SETUP, Bluebox looks in the data folder, then in `$BLUEBOX_OS_DIR`. The data
folder is:

| OS      | Data folder                                  |
|---------|----------------------------------------------|
| macOS   | `~/Library/Application Support/Bluebox`      |
| Windows | `%APPDATA%\Bluebox`                          |
| Linux   | `$XDG_DATA_HOME/bluebox` (`~/.local/share/bluebox`) |

## Settings

The OS folder, the extensions, the host clock and the names you give programs are global to
the machine: they are kept in `settings.json` in the data folder and shared by every
instance and project. A change on SETUP, or a rename on PROGRAMS, is saved at once;
instances that are already running pick it up when reloaded.
Projects store only the program, the sequence and the window size.

## Building

```sh
cargo xtask bundle bluebox --release      # target/bundled/Bluebox.{clap,vst3}
```

On macOS, `cargo xtask bundle-universal bluebox --release` builds arm64 + x86_64.

Audio Unit (macOS, needs CMake 3.21+; the AU SDK is fetched at configure time):

```sh
cmake -S packaging/auv2 -B target/auv2 -DCMAKE_BUILD_TYPE=Release
cmake --build target/auv2                 # target/auv2/Bluebox.component
```

Linux needs the X11/GL headers, for example on Debian/Ubuntu:

```sh
sudo apt-get install libasound2-dev libgl-dev libjack-dev libx11-xcb-dev libxcb1-dev \
  libxcb-dri2-0-dev libxcb-icccm4-dev libxcursor-dev libxkbcommon-dev libxcb-shape0-dev \
  libxcb-xfixes0-dev
```

`.github/workflows/ci.yml` builds all three platforms once the tests and proofs pass.

## Installing

| Format | macOS                                  | Windows                          | Linux           |
|--------|----------------------------------------|----------------------------------|-----------------|
| VST3   | `~/Library/Audio/Plug-Ins/VST3`        | `C:\Program Files\Common Files\VST3` | `~/.vst3`   |
| CLAP   | `~/Library/Audio/Plug-Ins/CLAP`        | `C:\Program Files\Common Files\CLAP` | `~/.clap`   |
| AU     | `~/Library/Audio/Plug-Ins/Components`  | n/a                              | n/a             |

## How it runs

- The emulator runs on its own thread, 32 ms ahead of the host. The plugin reports that
  latency, and incoming MIDI is stamped so that notes stay sample-accurate.
- Output comes from the codec at 48 kHz and is resampled to the host rate.
- One instance needs about 1.7× real time on an Apple M-series core. If the machine
  cannot keep up, the output drops out (counted on SETUP as underruns).
- All 128 program parameters and 64 sequencer steps are host parameters. A change of many
  parameters at once (a program load, a randomise) goes to the emulator as one edit-buffer
  dump.
- With HOST CLOCK set to SYNC, the host transport is sent to the emulator as MIDI clock.

The editor draws with the Zerosize Audio UI kit (`zerosize-ui`), which embeds the Geist
fonts; they are licensed under the SIL Open Font License (`assets/fonts/OFL.txt`).
