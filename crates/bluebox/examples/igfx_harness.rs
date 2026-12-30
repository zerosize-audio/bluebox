//! Plays programs on Bluebox's engine for the training of RANDOM. See
//! `zerosize_randomize::harness` for what it reads and writes.
//!
//! Each thread has a helper process with one booted engine. For every sound the helper forks: the
//! copy loads the program, and forks again for every note. So each note starts from the same
//! state, whatever was played before, and nothing boots twice. Unix only.

#[cfg(unix)]
mod unix {
    use std::fs::File;
    use std::io::{Read, Write};
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

    use bluebox::engine::{Offline, firmware_in};
    use bluebox::igfx_map::{PARAMS, apply, manifest_json};
    use bluebox::settings::Settings;
    use bluebox::table::init_program;
    use zerosize_randomize::harness::{Player, Preset, run};

    const HELPER: &str = "--helper";

    /// What the helper is told, one byte and its data.
    const LOAD: u8 = b'L';
    const NOTE: u8 = b'N';
    const MIDI: u8 = b'M';
    const RENDER: u8 = b'R';
    const END: u8 = b'E';

    struct Remote {
        child: Child,
        to: ChildStdin,
        from: ChildStdout,
        /// The program that is loaded, and whether a note's copy is running.
        program: Option<[u8; 192]>,
        playing: bool,
    }

    impl Remote {
        fn send(&mut self, command: u8, data: &[u8]) {
            let message = [&[command], data].concat();
            self.to.write_all(&message).expect("the helper runs");
        }
    }

    impl Player for Remote {
        fn new(sample_rate: u32) -> Self {
            assert_eq!(sample_rate, 48_000, "the engine's own rate");
            let me = std::env::current_exe().expect("this program's path");
            let mut child = Command::new(me)
                .arg(HELPER)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .expect("start the helper");
            Self {
                to: child.stdin.take().expect("piped"),
                from: child.stdout.take().expect("piped"),
                child,
                program: None,
                playing: false,
            }
        }

        fn load(&mut self, values: &[f32]) {
            let mut program = init_program();
            apply(&mut program, values, 0);
            if std::mem::take(&mut self.playing) {
                self.send(END, &[]);
            }
            if self.program != Some(program) {
                if self.program.is_some() {
                    self.send(END, &[]);
                }
                self.send(LOAD, &program);
                self.program = Some(program);
            }
            self.send(NOTE, &[]);
            self.playing = true;
        }

        fn note_on(&mut self, note: u8, velocity: u8) {
            self.send(MIDI, &[0x90, note, velocity]);
        }

        fn note_off(&mut self, note: u8) {
            self.send(MIDI, &[0x80, note, 0]);
        }

        fn render(&mut self, left: &mut [f32], right: &mut [f32]) {
            let n = u32::try_from(left.len()).expect("a short block");
            self.send(RENDER, &n.to_le_bytes());
            let mut raw = vec![0; left.len() * 8];
            self.from.read_exact(&mut raw).expect("the helper's audio");
            let mut values = raw.as_chunks().0.iter().map(|b| f32::from_le_bytes(*b));
            for (l, r) in left.iter_mut().zip(right) {
                *l = values.next().unwrap_or_default();
                *r = values.next().unwrap_or_default();
            }
        }
    }

    impl Drop for Remote {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    /// Goes on in a copy of this process and waits for its end. `true` in the copy.
    fn copy() -> bool {
        // SAFETY: the helper has a single thread, so the copy has all of the program's state,
        // and no lock is held by a thread that it doesn't have.
        match unsafe { libc::fork() } {
            0 => true,
            -1 => panic!("fork: {}", std::io::Error::last_os_error()),
            pid => {
                let mut status = 0;
                // SAFETY: `pid` is this process's child, and `status` is valid for the call.
                unsafe { libc::waitpid(pid, &raw mut status, 0) };
                assert_eq!(status, 0, "a sound's process failed");
                false
            }
        }
    }

    /// The helper: the levels are the booted engine, a loaded program, and a note.
    fn help() {
        // SAFETY: both descriptors are open, and nothing else in the helper reads or writes them.
        // Not buffered, because a copy must not have read what is for its parent.
        let (mut input, mut output) = unsafe {
            (
                File::from_raw_fd(std::io::stdin().as_raw_fd()),
                File::from_raw_fd(std::io::stdout().as_raw_fd()),
            )
        };
        let mut engine = Offline::boot(&settings()).expect("the OS files");
        let mut level = 0;
        let mut command = [0];
        while input.read_exact(&mut command).is_ok() {
            match command[0] {
                LOAD if level == 0 => {
                    let mut program = [0; 192];
                    input.read_exact(&mut program).expect("a program");
                    if copy() {
                        engine.load(&program);
                        level = 1;
                    }
                }
                NOTE if level == 1 => {
                    if copy() {
                        level = 2;
                    }
                }
                MIDI if level == 2 => {
                    let mut message = [0; 3];
                    input.read_exact(&mut message).expect("a message");
                    engine.midi(&message);
                }
                RENDER if level == 2 => {
                    let mut n = [0; 4];
                    input.read_exact(&mut n).expect("a length");
                    let mut audio = vec![[0.0; 2]; u32::from_le_bytes(n) as usize];
                    engine.render(&mut audio);
                    let raw: Vec<u8> = audio
                        .iter()
                        .flatten()
                        .flat_map(|v| v.to_le_bytes())
                        .collect();
                    output.write_all(&raw).expect("the harness reads");
                }
                END if level > 0 => break,
                other => panic!("command {other} at level {level}"),
            }
        }
        // Without the engine's destructors: the copies share nothing that needs them.
        // SAFETY: ends the process; all output is written.
        unsafe { libc::_exit(0) };
    }

    fn settings() -> Settings {
        let dir = bluebox_os::locate::private_dir();
        assert!(firmware_in(&dir), "set BLUEBOX_OS_DIR to the OS files");
        Settings {
            firmware_dir: Some(dir),
            ..Settings::default()
        }
    }

    /// First sounds for the search, programmed for it.
    fn presets() -> Vec<Preset> {
        let sound = |line: &str| {
            let mut fields = line.split('|');
            let mut next = || fields.next().expect("type|name|values").to_owned();
            let (category, name, edits) = (next(), next(), next());
            let mut values: Vec<f32> = PARAMS.iter().map(|p| f32::from(p.default)).collect();
            for edit in edits.split_whitespace() {
                let (id, v) = edit.split_once('=').expect("id=value");
                let i = PARAMS.iter().position(|p| p.id == id).expect(id);
                values[i] = v.parse().expect("a number");
            }
            Preset {
                name,
                category,
                values,
            }
        };
        let lines = include_str!("igfx_seeds.txt").lines();
        lines.filter(|l| !l.starts_with('#')).map(sound).collect()
    }

    pub fn main() -> Result<(), Box<dyn std::error::Error>> {
        if std::env::args().nth(1).as_deref() == Some(HELPER) {
            help();
        }
        run::<Remote>(&manifest_json(), presets)
    }
}

#[cfg(unix)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    unix::main()
}

#[cfg(not(unix))]
fn main() {
    eprintln!("the harness needs a Unix system");
}
