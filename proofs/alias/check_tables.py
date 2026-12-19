#!/usr/bin/env python3
"""Checks that the kernel tables the Lean proofs use are the ones the Rust code computes.

The Lean layer (proofs/alias/BlueboxAlias/Responses.lean) defines each anti-aliasing kernel by
an integer table `rows[d][i]` over a denominator. This script reads the shipped Rust
(crates/bluebox-analog/src/voice.rs), evaluates every tap expression of each kernel path on
symbolic moments `q0..q3` in exact rational arithmetic, and recovers the table the code
actually computes. It checks, for every path:

* `CubicSf3`, scalar path of `step_cubic_sf3_pair`, its aarch64 NEON path, and
  `step_osc_a_sf3`;
* `QuadraticBSpline` and `CubicBSpline` in `step_kernel_legacy`;

that the recovered table and output scale equal the Lean definition, and that the shift
register has the shape the Lean model (`Bridge.lean`) transcribes. Exit status 1 on any
mismatch.
"""

import ast
import re
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VOICE = ROOT / "crates/bluebox-analog/src/voice.rs"
LEAN = ROOT / "proofs/alias/BlueboxAlias/Responses.lean"

BASIS = ("q0", "q1", "q2", "q3")


class Lin:
    """A linear form in q0..q3 plus a constant, with exact rational coefficients."""

    def __init__(self, coef=None, const=Fraction(0)):
        self.coef = {k: Fraction(v) for k, v in (coef or {}).items()}
        self.const = Fraction(const)

    @staticmethod
    def of(x):
        return x if isinstance(x, Lin) else Lin(const=Fraction(x))

    def is_const(self):
        return all(v == 0 for v in self.coef.values())

    def __add__(self, o):
        o = Lin.of(o)
        keys = set(self.coef) | set(o.coef)
        return Lin({k: self.coef.get(k, 0) + o.coef.get(k, 0) for k in keys}, self.const + o.const)

    __radd__ = __add__

    def __neg__(self):
        return Lin({k: -v for k, v in self.coef.items()}, -self.const)

    def __sub__(self, o):
        return self + (-Lin.of(o))

    def __rsub__(self, o):
        return Lin.of(o) - self

    def __mul__(self, o):
        o = Lin.of(o)
        if o.is_const():
            return Lin({k: v * o.const for k, v in self.coef.items()}, self.const * o.const)
        if self.is_const():
            return o * self
        raise ValueError("non-linear tap expression")

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = Lin.of(o)
        if not o.is_const():
            raise ValueError("division by a moment")
        return self * Lin(const=1 / o.const)

    def mul_add(self, a, b):
        return self * a + b

    def row(self):
        if self.const != 0:
            raise ValueError("tap has a constant term")
        return [self.coef.get(k, Fraction(0)) for k in BASIS]


NEON = {
    "vmulq_n_f64": lambda v, s: Lin.of(v) * s,
    "vaddq_f64": lambda a, b: Lin.of(a) + b,
    "vsubq_f64": lambda a, b: Lin.of(a) - b,
    "vnegq_f64": lambda a: -Lin.of(a),
    "vfmaq_f64": lambda a, b, c: Lin.of(a) + Lin.of(b) * c,
    "vdupq_n_f64": lambda x: Lin.of(x),
}


def body(src, name):
    """The text of `fn name` (to the closing brace at its indentation)."""
    m = re.search(r"^(\s*)fn " + re.escape(name) + r"\b.*?\{\n", src, re.S | re.M)
    if not m:
        sys.exit(f"error: fn {name} not found in {VOICE}")
    indent = m.group(1)
    end = src.index("\n" + indent + "}\n", m.end())
    return src[m.end():end]


def to_py(expr):
    expr = re.sub(r"(\d+\.\d*)f64", r"\1", expr)
    expr = re.sub(r"(?<![\w.])(\d+\.\d*)", r"L('\1')", expr)
    return expr


def evaluate(stmts, env):
    """Evaluates `let NAME = EXPR;` statements (in order) into `env`."""
    for name, expr in stmts:
        env[name] = eval(to_py(expr), {"__builtins__": {}}, env)  # noqa: S307 (repo source)
    return env


def lets(text):
    return [(n, e.strip()) for n, e in re.findall(r"let (\w+) = (.*?);", text, re.S)]


def base_env():
    env = {"L": lambda s: Lin(const=Fraction(s))}
    env.update({k: Lin({k: 1}) for k in BASIS})
    env.update(NEON)
    return env


def scalar_sf3(text, which):
    stmts = [(n, e) for n, e in lets(text) if n in ("a0", "a1", "p1", "p2", "r1", "r2")
             or re.fullmatch(r"c[0-5]", n)]
    env = evaluate(stmts, base_env())
    if "* (1.0 / 512.0)" not in text:
        sys.exit(f"error: {which}: output scale 1/512 not found")
    return [env[f"c{d}"].row() for d in range(6)], 512


def neon_sf3(text):
    stmts = [(n, e) for n, e in lets(text)
             if n in ("a0", "a1", "p1", "p2", "r1", "r2") or re.fullmatch(r"c[0-5]", n)]
    env = base_env()
    env.update({"vq0": env["q0"], "vq1": env["q1"], "vq2": env["q2"], "vq3": env["q3"]})
    evaluate(stmts, env)
    if "vmulq_n_f64(vaddq_f64(b0, c0), 1.0 / 512.0)" not in text:
        sys.exit("error: NEON CubicSf3: output scale 1/512 not found")
    return [env[f"c{d}"].row() for d in range(6)], 512


def legacy(text):
    arms = re.split(r"AntiAliasKernel::\w+ =>", text)
    quad, cubic = arms[1], arms[2]
    # QuadraticBSpline: evaluated at h = 1, where b_i = q_i.
    env = base_env()
    env.update({"h": Lin(const=1), "b0": env["q0"], "b1": env["q1"], "b2": env["q2"]})
    evaluate([(n, e) for n, e in lets(quad) if n in ("hb1", "hhb0", "here", "next")], env)
    if "self.kernel_buf[1][0] = b2;" not in quad or "0.5 / (h * h * h)" not in quad:
        sys.exit("error: QuadraticBSpline: register shape or scale changed")
    b2 = [env["here"].row(), env["next"].row(), env["q2"].row()], 2
    env = base_env()
    env.update({"self": None})
    stmts = [(n, e) for n, e in lets(cubic) if n in ("t1", "t2", "t3", "c0", "c1", "c2")]
    evaluate(stmts, env)
    if "self.kernel_buf[2][0] = q3;" not in cubic or "* (1.0 / 6.0)" not in cubic:
        sys.exit("error: CubicBSpline: register shape or scale changed")
    b3 = [env["c0"].row(), env["c1"].row(), env["c2"].row(), env["q3"].row()], 6
    return b2, b3


def check_registers(text, lane, which, taps):
    """`out = (buf[0] + c0)·scale`, `buf[i] = buf[i+1] + c(i+1)`, `buf[last] = c(last)`."""
    for i in range(taps - 2):
        pat = f"self.kernel_buf[{i}][{lane}] = self.kernel_buf[{i + 1}][{lane}] + c{i + 1};"
        if pat not in text:
            sys.exit(f"error: {which}: register update `{pat}` not found")
    last = f"self.kernel_buf[{taps - 2}][{lane}] = c{taps - 1};"
    if last not in text:
        sys.exit(f"error: {which}: register update `{last}` not found")


def lean_tables():
    src = LEAN.read_text()
    out = {}
    for name in ("quadraticBSpline", "cubicBSpline", "cubicSf3"):
        m = re.search(r"def " + name + r" : PwKernel :=\s*⟨(\[.*?\]\]), (\d+)⟩", src, re.S)
        if not m:
            sys.exit(f"error: Lean definition of {name} not found in {LEAN}")
        out[name] = ast.literal_eval(m.group(1)), int(m.group(2))
    return out


def main():
    src = VOICE.read_text()
    pair = body(src, "step_cubic_sf3_pair")
    neon_part, scalar_part = pair.split('#[cfg(not(target_arch = "aarch64"))]')
    osc_a = body(src, "step_osc_a_sf3")
    check_registers(osc_a, 1, "step_osc_a_sf3", 6)
    check_registers(scalar_part, "lane", "step_cubic_sf3_pair (scalar)", 6)
    for i in range(5):
        load = f"let b{i} = vld1q_f64(self.kernel_buf[{i}].as_ptr());"
        store = (f"vst1q_f64(self.kernel_buf[{i}].as_mut_ptr(), vaddq_f64(b{i + 1}, c{i + 1}));"
                 if i < 4 else "vst1q_f64(self.kernel_buf[4].as_mut_ptr(), c5);")
        for pat in (load, store):
            if pat not in neon_part:
                sys.exit(f"error: step_cubic_sf3_pair (NEON): `{pat}` not found")
    b2, b3 = legacy(body(src, "step_kernel_legacy"))
    code = {
        "cubicSf3 (step_osc_a_sf3)": scalar_sf3(osc_a, "step_osc_a_sf3"),
        "cubicSf3 (step_cubic_sf3_pair, scalar)": scalar_sf3(scalar_part, "pair scalar"),
        "cubicSf3 (step_cubic_sf3_pair, NEON)": neon_sf3(neon_part),
        "quadraticBSpline (step_kernel_legacy)": b2,
        "cubicBSpline (step_kernel_legacy)": b3,
    }
    lean = lean_tables()
    ok = True
    for label, (rows, den) in code.items():
        name = label.split()[0]
        want_rows, want_den = lean[name]
        got = [[int(x) if x.denominator == 1 else x for x in r] for r in rows]
        if got != want_rows or den != want_den:
            ok = False
            print(f"MISMATCH {label}: code {got} / {den}, Lean {want_rows} / {want_den}")
        else:
            print(f"ok  {label}: {got} / {den}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
