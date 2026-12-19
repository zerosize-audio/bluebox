//! Runs the oscillator aliasing benchmark and prints Markdown tables; writes
//! `report.md`, `results.csv` and `cpu.csv` to the given directory.
//!
//! ```text
//! cargo +1.100 run --release -p bluebox-oscbench --example report -- [--quick] [csv-dir]
//! ```
//!
//! `--quick` analyses 2¹⁵ samples instead of 2¹⁸ and skips the 64× references (the
//! low-frequency FM lattices are then too fine to resolve, so read it as a smoke test).
#![allow(clippy::cast_precision_loss)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use bluebox_oscbench::bench::{Row, Settings, cpu, run};
use bluebox_oscbench::decimate::STOPBAND_DB;
use bluebox_oscbench::methods::{Algo, Method, REFERENCE_OS, lineup};
use bluebox_oscbench::scenario::{Group, Scenario, suite};

/// Extracts one metric of a row.
type Getter = fn(&Row) -> Option<f64>;

fn cell(v: Option<f64>) -> String {
    v.map_or_else(|| "—".into(), |v| format!("{v:.1}"))
}

fn table(
    out: &mut String,
    title: &str,
    scenarios: &[Scenario],
    methods: &[Method],
    rows: &[Row],
    get: impl Fn(&Row) -> Option<f64>,
    filter: impl Fn(&Scenario) -> bool,
) {
    let _ = writeln!(out, "\n### {title}\n");
    let _ = write!(out, "| scenario | f₀ (Hz) |");
    for m in methods {
        let _ = write!(out, " {} |", m.name());
    }
    let _ = write!(out, "\n|---|---:|");
    for _ in methods {
        let _ = write!(out, "---:|");
    }
    out.push('\n');
    for s in scenarios.iter().filter(|s| filter(s)) {
        let _ = write!(out, "| {} | {:.1} |", s.id, s.f0);
        for m in methods {
            let r = rows.iter().find(|r| r.scenario == s.id && r.method == *m);
            let _ = write!(out, " {} |", cell(r.and_then(&get)));
        }
        out.push('\n');
    }
}

fn summary(out: &mut String, methods: &[Method], rows: &[Row]) {
    let _ = writeln!(
        out,
        "\n### Summary: worst case over each family (total alias dBc / NMR dB; lower is better)\n"
    );
    let _ = write!(out, "| method |");
    let groups = [
        Group::Static,
        Group::Tzfm,
        Group::Sync,
        Group::Pwm,
        Group::Combined,
    ];
    for g in groups {
        let _ = write!(out, " {} |", g.name());
    }
    let _ = write!(out, "\n|---|");
    for _ in groups {
        let _ = write!(out, "---:|");
    }
    out.push('\n');
    for m in methods {
        let _ = write!(out, "| {} |", m.name());
        for g in groups {
            let sel: Vec<_> = rows
                .iter()
                .filter(|r| r.group == g && r.method == *m)
                .filter_map(|r| r.metrics.as_ref())
                .collect();
            if sel.is_empty() {
                let _ = write!(out, " — |");
                continue;
            }
            let a = sel.iter().map(|x| x.alias_dbc).fold(f64::MIN, f64::max);
            let n = sel.iter().map(|x| x.nmr_db).fold(f64::MIN, f64::max);
            let _ = write!(out, " {a:.1} / {n:.1} |");
        }
        out.push('\n');
    }
}

/// CPU table (Markdown) and CSV, one thread.
fn cpu_section(out: &mut String, scenarios: &[Scenario], methods: &[Method]) -> String {
    let cases: Vec<&Scenario> = [
        "static-saw-5000",
        "tzfm-saw-fc2000-fm1.41",
        "combined-F1000",
    ]
    .iter()
    .filter_map(|id| scenarios.iter().find(|s| s.id == *id))
    .collect();
    let mut rows: BTreeMap<String, Vec<Option<f64>>> = BTreeMap::new();
    for m in methods {
        let secs = if m.algo == Algo::Bluebox { 0.5 } else { 1.0 };
        rows.insert(
            m.name(),
            cases.iter().map(|s| cpu(*m, s, secs, 3)).collect(),
        );
    }
    let _ = writeln!(
        out,
        "\n### CPU, ns per 48 kHz output sample (one thread, decimation included; Bluebox: \
         whole voice incl. filter, VCA, output stage)\n"
    );
    let _ = write!(out, "| method |");
    for s in &cases {
        let _ = write!(out, " {} |", s.id);
    }
    let _ = write!(out, "\n|---|");
    for _ in &cases {
        let _ = write!(out, "---:|");
    }
    out.push('\n');
    let mut csv = String::from("method,scenario,ns_per_output_sample\n");
    for m in methods {
        let _ = write!(out, "| {} |", m.name());
        for (s, v) in cases.iter().zip(&rows[&m.name()]) {
            let _ = write!(
                out,
                " {} |",
                v.map_or_else(|| "—".into(), |v| format!("{v:.0}"))
            );
            if let Some(v) = v {
                let _ = writeln!(csv, "{},{},{v:.1}", m.name(), s.id);
            }
        }
        out.push('\n');
    }
    csv
}

/// Every result row as CSV.
fn results_csv(rows: &[Row], scenarios: &[Scenario]) -> String {
    let mut csv = String::from(
        "scenario,group,f0_hz,spacing_hz,method,algo,os,rate_hold,alias_dbc,worst_dbc,nmr_db,nmr_max_db,line_err_db\n",
    );
    for r in rows {
        let s = scenarios
            .iter()
            .find(|s| s.id == r.scenario)
            .expect("scenario of a row");
        let m = r.metrics.as_ref();
        let f = |v: Option<f64>| v.map_or_else(String::new, |v| format!("{v:.3}"));
        let _ = writeln!(
            csv,
            "{},{},{:.6},{:.6},{},{:?},{},{:?},{},{},{},{},{}",
            r.scenario,
            r.group.name(),
            s.f0,
            s.spacing,
            r.method.name(),
            r.method.algo,
            r.method.os,
            r.method.hold,
            f(m.map(|m| m.alias_dbc)),
            f(m.map(|m| m.worst_dbc)),
            f(m.map(|m| m.nmr_db)),
            f(m.map(|m| m.nmr_max_db)),
            f(r.line_err_db),
        );
    }
    csv
}

fn main() {
    let mut quick = false;
    let mut dir = PathBuf::from("oscbench-out");
    for a in std::env::args().skip(1) {
        if a == "--quick" {
            quick = true;
        } else {
            dir = PathBuf::from(a);
        }
    }
    let st = if quick {
        Settings::quick()
    } else {
        Settings::full()
    };
    let scenarios = suite();
    let methods = lineup();
    let t = Instant::now();
    let rows = run(&scenarios, &methods, st);
    let elapsed = t.elapsed().as_secs_f64();

    let mut out = String::new();
    let _ = writeln!(out, "## Oscillator aliasing benchmark (bluebox-oscbench)\n");
    let _ = writeln!(
        out,
        "Analysis: {} samples at 48 kHz (bin {:.3} Hz), Kaiser β 24, lattice split, band \
         20 Hz–20 kHz; decimation by half-band cascade ({STOPBAND_DB:.0} dB). References: \
         {}. Run time {elapsed:.0} s. `—`: not supported, or lattice not resolvable.",
        st.n48,
        48_000.0 / st.n48 as f64,
        if st.references {
            format!(
                "B-spline4+lin at {REFERENCE_OS}x for competitors, Bluebox at {REFERENCE_OS}x for Bluebox"
            )
        } else {
            "none (quick)".into()
        }
    );
    summary(&mut out, &methods, &rows);
    let metric_tables: [(&str, Getter); 3] = [
        ("Total alias power, dBc", |r| {
            r.metrics.as_ref().map(|m| m.alias_dbc)
        }),
        ("Worst single alias line, dBc", |r| {
            r.metrics.as_ref().map(|m| m.worst_dbc)
        }),
        (
            "Simplified A-weighted NMR (mean over critical bands), dB",
            |r| r.metrics.as_ref().map(|m| m.nmr_db),
        ),
    ];
    for (title, get) in metric_tables {
        table(&mut out, title, &scenarios, &methods, &rows, get, |_| true);
    }
    if st.references {
        table(
            &mut out,
            "Wanted-line magnitude error vs 64x reference, dB (modulated scenarios)",
            &scenarios,
            &methods,
            &rows,
            |r| r.line_err_db,
            Scenario::modulated,
        );
    }
    // Results first (the CPU section takes a while), then again with CPU appended.
    if let Err(e) = std::fs::create_dir_all(&dir) {
        eprintln!("cannot create {}: {e}", dir.display());
    }
    let write = |name: &str, body: &str| {
        let p = dir.join(name);
        if let Err(e) = std::fs::write(&p, body) {
            eprintln!("cannot write {}: {e}", p.display());
        }
    };
    write("results.csv", &results_csv(&rows, &scenarios));
    write("report.md", &out);
    let cpu_csv = cpu_section(&mut out, &scenarios, &methods);
    write("cpu.csv", &cpu_csv);
    write("report.md", &out);
    println!("{out}");
    eprintln!("report.md and CSV written to {}", dir.display());
}
