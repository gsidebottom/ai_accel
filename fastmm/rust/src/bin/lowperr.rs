//! Rounding error of fast-scheme plans in 16-bit floating point (BF16 or FP16), emulated on the CPU.
//!
//! The model is a GPU running a scheme over a vendor GEMM, as DropSW (arXiv:2612.03052) does with
//! Strassen-Winograd over MLX: every stored matrix holds 16-bit values (inputs, the left and right
//! factors, the leaf products, C); a leaf GEMM multiplies 16-bit operands with FP32 accumulation and
//! rounds its output to 16 bits (Accelerate's sgemm stands in for MLX's steel kernels).  A level's
//! programs (PLinOpt .slp files: L, R, P) run in one of two modes:
//!   fused    the program runs in f32 registers and each stored output is rounded once to 16 bits
//!            (a fused pass, as fastmm's, or DropSW's sums folded into dequantisation and epilogues)
//!   unfused  every operation's result is rounded to 16 bits (one block operation at a time)
//! Errors are taken against two references in f64: the exact product of the 16-bit inputs (the
//! algorithm's own error, which is what an LLM layer sees: its weights and activations are already
//! 16-bit numbers) and the product of the f32 inputs before rounding (DropSW's convention, which
//! adds the inputs' rounding to every plan).
//!
//!   lowperr --root FASTMM_DIR [--shapes MxKxN,..] [--dists gauss,bos] [--seeds 1,2]
//!           [--precs bf16,fp16,f32] [--modes fused,unfused] [--plans C,W,W/W,D48,..]
//!
//! Inputs: A (M x K) N(0,1); B (K x N) N(0, 1/K), so C's entries are about N(0,1); dist bos also
//! scales A's row 0 by 2000 (the <bos> row of an LLM's prefill activations, DropSW Section 5).
//! One output line per (shape, dist, seed, prec, mode, plan).

use fmm::plan::Shape;
use fmm::sys;
use rayon::prelude::*;
use std::collections::HashMap;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Prec {
    Bf16,
    Fp16,
    F32,
}

#[inline(always)]
fn rnd(p: Prec, x: f32) -> f32 {
    match p {
        Prec::F32 => x,
        Prec::Bf16 => {
            if !x.is_finite() {
                return x;
            }
            let b = x.to_bits();
            f32::from_bits(b.wrapping_add(0x7FFF + ((b >> 16) & 1)) & 0xFFFF_0000)
        }
        Prec::Fp16 => {
            let a = x.abs();
            if !(a < 65520.0) {
                return if x.is_nan() { x } else { f32::INFINITY.copysign(x) };
            }
            if a < 6.103_515_6e-5 {
                // subnormal range: multiples of 2^-24
                let q = 5.960_464_5e-8_f32;
                return (x / q).round_ties_even() * q;
            }
            let b = x.to_bits();
            f32::from_bits(b.wrapping_add(0x0FFF + ((b >> 13) & 1)) & !0x1FFF)
        }
    }
}

// ---------------------------------------------------------------- straight-line programs

#[derive(Clone, Copy, Debug)]
enum Op {
    Add(usize, usize, usize),
    Sub(usize, usize, usize),
    Neg(usize, usize),
    Mul(usize, usize, f32),
    Div(usize, usize, f32),
}

struct Prog {
    nin: usize,
    nslot: usize,
    ops: Vec<Op>,
    outs: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Id(String),
    Num(f64),
    Ch(char),
}

fn lex(s: &str) -> Vec<Tok> {
    let c: Vec<char> = s.chars().filter(|c| !c.is_whitespace()).collect();
    let (mut i, mut t) = (0, vec![]);
    while i < c.len() {
        if c[i].is_ascii_alphabetic() || c[i] == '_' {
            let j = (i..c.len()).find(|&j| !(c[j].is_ascii_alphanumeric() || c[j] == '_')).unwrap_or(c.len());
            t.push(Tok::Id(c[i..j].iter().collect()));
            i = j;
        } else if c[i].is_ascii_digit() || c[i] == '.' {
            let j = (i..c.len()).find(|&j| !(c[j].is_ascii_digit() || c[j] == '.' || c[j] == 'e')).unwrap_or(c.len());
            t.push(Tok::Num(c[i..j].iter().collect::<String>().parse().expect("number")));
            i = j;
        } else {
            t.push(Tok::Ch(c[i]));
            i += 1;
        }
    }
    t
}

enum Val {
    Slot(usize),
    Const(f64),
}

struct Comp<'a> {
    t: Vec<Tok>,
    p: usize,
    names: &'a HashMap<String, usize>,
    ops: &'a mut Vec<Op>,
    nslot: &'a mut usize,
}

impl Comp<'_> {
    fn new_slot(&mut self) -> usize {
        *self.nslot += 1;
        *self.nslot - 1
    }
    fn peek(&self) -> Option<&Tok> {
        self.t.get(self.p)
    }
    fn expr(&mut self) -> Val {
        let mut a = self.term();
        while let Some(Tok::Ch(c)) = self.peek().cloned() {
            if c != '+' && c != '-' {
                break;
            }
            self.p += 1;
            let b = self.term();
            let (Val::Slot(x), Val::Slot(y)) = (a, b) else { panic!("constant in a sum") };
            let d = self.new_slot();
            self.ops.push(if c == '+' { Op::Add(d, x, y) } else { Op::Sub(d, x, y) });
            a = Val::Slot(d);
        }
        a
    }
    fn term(&mut self) -> Val {
        let mut a = self.factor();
        while let Some(Tok::Ch(c)) = self.peek().cloned() {
            if c != '*' && c != '/' {
                break;
            }
            self.p += 1;
            let b = self.factor();
            let d = self.new_slot();
            a = match (a, b, c) {
                (Val::Slot(x), Val::Const(k), '*') | (Val::Const(k), Val::Slot(x), '*') => {
                    self.ops.push(Op::Mul(d, x, k as f32));
                    Val::Slot(d)
                }
                (Val::Slot(x), Val::Const(k), '/') => {
                    self.ops.push(Op::Div(d, x, k as f32));
                    Val::Slot(d)
                }
                _ => panic!("unsupported product"),
            };
        }
        a
    }
    fn factor(&mut self) -> Val {
        let t = self.peek().cloned().expect("unexpected end");
        self.p += 1;
        match t {
            Tok::Ch('-') => match self.factor() {
                Val::Slot(x) => {
                    let d = self.new_slot();
                    self.ops.push(Op::Neg(d, x));
                    Val::Slot(d)
                }
                Val::Const(k) => Val::Const(-k),
            },
            Tok::Ch('(') => {
                let v = self.expr();
                assert_eq!(self.peek(), Some(&Tok::Ch(')')));
                self.p += 1;
                v
            }
            Tok::Num(k) => Val::Const(k),
            Tok::Id(s) => Val::Slot(*self.names.get(&s).unwrap_or_else(|| panic!("undefined {s}"))),
            Tok::Ch(c) => panic!("unexpected {c}"),
        }
    }
}

fn parse_prog(text: &str, nin: usize, nout: usize) -> Prog {
    let mut names: HashMap<String, usize> = (0..nin).map(|i| (format!("i{i}"), i)).collect();
    let (mut ops, mut nslot) = (vec![], nin);
    for ln in text.lines() {
        let ln = ln.trim();
        if ln.is_empty() || ln.starts_with('#') {
            continue;
        }
        let ln = ln.trim_end_matches(';');
        let (lhs, rhs) = ln.split_once(":=").unwrap_or_else(|| panic!("unparsed line {ln}"));
        let slot = {
            let mut c = Comp { t: lex(rhs), p: 0, names: &names, ops: &mut ops, nslot: &mut nslot };
            let v = c.expr();
            assert_eq!(c.p, c.t.len(), "trailing tokens in {ln}");
            match v {
                Val::Slot(s) => s,
                Val::Const(_) => panic!("constant assignment {ln}"),
            }
        };
        names.insert(lhs.trim().to_string(), slot);
    }
    let outs = (0..nout).map(|j| *names.get(&format!("o{j}")).unwrap_or_else(|| panic!("no output o{j}"))).collect();
    Prog { nin, nslot, ops, outs }
}

/// a level: a <g x g x g : r> scheme's three programs
struct Level {
    name: String,
    g: usize,
    r: usize,
    l: Prog,
    rr: Prog,
    p: Prog,
}

fn load_level(name: &str, root: &str) -> Level {
    let (prefix, g, r) = match name {
        "W" => ("lowp/winograd", 2, 7),
        "S" => ("lowp/strassen", 2, 7),
        "SWd" => ("schemes/opt/dps7", 2, 7),
        "SW" => ("schemes/sw/q3", 2, 7),
        "D48" => ("../dps48/plinopt/data/4x4x4_48_accurate_262", 4, 48),
        "D48r" => ("../dps48/plinopt/data/4x4x4_48_rational", 4, 48),
        _ => panic!("unknown level {name}"),
    };
    let rd = |s: &str| std::fs::read_to_string(format!("{root}/{prefix}_{s}.slp")).unwrap_or_else(|e| panic!("{prefix}_{s}: {e}"));
    Level {
        name: name.to_string(),
        g,
        r,
        l: parse_prog(&rd("L"), g * g, r),
        rr: parse_prog(&rd("R"), g * g, r),
        p: parse_prog(&rd("P"), r, g * g),
    }
}

const CH: usize = 1024;

struct SyncPtr(*mut f32);
unsafe impl Sync for SyncPtr {}
unsafe impl Send for SyncPtr {}

/// runs a program element-wise over equal-length inputs; fused: f32 registers, outputs rounded
/// once; else every operation rounded
fn run_prog(pg: &Prog, ins: &[&[f32]], prec: Prec, fused: bool) -> Vec<Vec<f32>> {
    assert_eq!(ins.len(), pg.nin);
    let len = ins[0].len();
    let mut outs: Vec<Vec<f32>> = (0..pg.outs.len()).map(|_| vec![0f32; len]).collect();
    let ptrs: Vec<SyncPtr> = outs.iter_mut().map(|o| SyncPtr(o.as_mut_ptr())).collect();
    let nch = len.div_ceil(CH);
    (0..nch).into_par_iter().for_each_init(
        || vec![0f32; pg.nslot * CH],
        |reg, ci| {
            let (lo, hi) = (ci * CH, ((ci + 1) * CH).min(len));
            let w = hi - lo;
            for (s, x) in ins.iter().enumerate() {
                reg[s * CH..s * CH + w].copy_from_slice(&x[lo..hi]);
            }
            for op in &pg.ops {
                let r = |v: f32| if fused { v } else { rnd(prec, v) };
                match *op {
                    Op::Add(d, a, b) => {
                        for e in 0..w {
                            reg[d * CH + e] = r(reg[a * CH + e] + reg[b * CH + e]);
                        }
                    }
                    Op::Sub(d, a, b) => {
                        for e in 0..w {
                            reg[d * CH + e] = r(reg[a * CH + e] - reg[b * CH + e]);
                        }
                    }
                    Op::Neg(d, a) => {
                        for e in 0..w {
                            reg[d * CH + e] = -reg[a * CH + e];
                        }
                    }
                    Op::Mul(d, a, k) => {
                        for e in 0..w {
                            reg[d * CH + e] = r(reg[a * CH + e] * k);
                        }
                    }
                    Op::Div(d, a, k) => {
                        for e in 0..w {
                            reg[d * CH + e] = r(reg[a * CH + e] / k);
                        }
                    }
                }
            }
            for (j, &s) in pg.outs.iter().enumerate() {
                // SAFETY: chunk ci writes only [lo, hi) of output j, and chunks are disjoint; the
                // vectors outlive the parallel loop and are not otherwise touched during it
                let o = unsafe { std::slice::from_raw_parts_mut(ptrs[j].0.add(lo), w) };
                for e in 0..w {
                    o[e] = rnd(prec, reg[s * CH + e]);
                }
            }
        },
    );
    outs
}

// ---------------------------------------------------------------- matrices and the recursion

struct Mat {
    r: usize,
    c: usize,
    d: Vec<f32>,
}

fn split(a: &Mat, g: usize) -> Vec<Vec<f32>> {
    let (br, bc) = (a.r / g, a.c / g);
    assert!(br * g == a.r && bc * g == a.c, "{}x{} not divisible by {g}", a.r, a.c);
    (0..g * g)
        .map(|bi| {
            let (i, j) = (bi / g, bi % g);
            let mut v = vec![0f32; br * bc];
            v.par_chunks_mut(bc).enumerate().for_each(|(row, dst)| {
                let s = (i * br + row) * a.c + j * bc;
                dst.copy_from_slice(&a.d[s..s + bc]);
            });
            v
        })
        .collect()
}

fn join(blocks: &[Vec<f32>], g: usize, br: usize, bc: usize) -> Mat {
    let (r, c) = (br * g, bc * g);
    let mut d = vec![0f32; r * c];
    d.par_chunks_mut(c).enumerate().for_each(|(row, dst)| {
        let (i, rr) = (row / br, row % br);
        for j in 0..g {
            dst[j * bc..(j + 1) * bc].copy_from_slice(&blocks[i * g + j][rr * bc..(rr + 1) * bc]);
        }
    });
    Mat { r, c, d }
}

fn mm(a: &Mat, b: &Mat, levels: &[&Level], prec: Prec, fused: bool) -> Mat {
    assert_eq!(a.c, b.r);
    if levels.is_empty() {
        let mut c = vec![0f32; a.r * b.c];
        sys::sgemm(Shape { m: a.r, k: a.c, n: b.c }, &a.d, a.c, &b.d, b.c, 0.0, &mut c, b.c);
        c.par_iter_mut().for_each(|x| *x = rnd(prec, *x));
        return Mat { r: a.r, c: b.c, d: c };
    }
    let lv = levels[0];
    let g = lv.g;
    let (ab, bb) = (split(a, g), split(b, g));
    let lf = run_prog(&lv.l, &ab.iter().map(|v| v.as_slice()).collect::<Vec<_>>(), prec, fused);
    drop(ab);
    let rf = run_prog(&lv.rr, &bb.iter().map(|v| v.as_slice()).collect::<Vec<_>>(), prec, fused);
    drop(bb);
    let (mb, kb, nb) = (a.r / g, a.c / g, b.c / g);
    let prods: Vec<Vec<f32>> = lf
        .into_iter()
        .zip(rf)
        .map(|(l, r)| mm(&Mat { r: mb, c: kb, d: l }, &Mat { r: kb, c: nb, d: r }, &levels[1..], prec, fused).d)
        .collect();
    assert_eq!(prods.len(), lv.r);
    let cb = run_prog(&lv.p, &prods.iter().map(|v| v.as_slice()).collect::<Vec<_>>(), prec, fused);
    join(&cb, g, mb, nb)
}

/// the four outlier channels of dist chan
fn outlier_cols(k: usize) -> [usize; 4] {
    [k / 8 + 3, 3 * k / 8 + 11, 5 * k / 8 + 17, 7 * k / 8 + 29]
}

/// 2^-floor(log2 max|x|) (1 for an all-zero vector): scales the largest entry into [1, 2)
fn pow2_scale(maxabs: f32) -> f32 {
    if maxabs > 0.0 { (2f32).powi(-(maxabs.log2().floor() as i32)) } else { 1.0 }
}

/// the plan with exact power-of-two prescaling: "col" scales A's columns to max in [1, 2) and B's
/// rows by the inverse (A D D^-1 B, the weights' side done once offline in a model), "row" scales
/// A's rows to max in [1, 2) and C's rows back afterwards, "rowcol" both (columns first).  Scaled
/// values are rounded to the format again, which changes them only on underflow into FP16's
/// subnormals or overflow.
fn prescaled_mm(a: &Mat, b: &Mat, levels: &[&Level], prec: Prec, fused: bool, ps: &str) -> Mat {
    let (mut a2, mut b2) = (a.d.clone(), b.d.clone());
    let (m, k, n) = (a.r, a.c, b.c);
    if ps == "col" || ps == "rowcol" {
        let mut cmax = vec![0f32; k];
        for row in a2.chunks(k) {
            for (c, &x) in cmax.iter_mut().zip(row) {
                *c = c.max(x.abs());
            }
        }
        let sc: Vec<f32> = cmax.iter().map(|&x| pow2_scale(x)).collect();
        a2.par_chunks_mut(k).for_each(|row| row.iter_mut().zip(&sc).for_each(|(x, s)| *x = rnd(prec, *x * s)));
        b2.par_chunks_mut(n).enumerate().for_each(|(j, row)| row.iter_mut().for_each(|x| *x = rnd(prec, *x / sc[j])));
    }
    let mut rs = vec![1f32; m];
    if ps == "row" || ps == "rowcol" {
        rs = a2.par_chunks(k).map(|row| pow2_scale(row.iter().fold(0f32, |acc, x| acc.max(x.abs())))).collect();
        a2.par_chunks_mut(k).zip(&rs).for_each(|(row, s)| row.iter_mut().for_each(|x| *x = rnd(prec, *x * s)));
    }
    if ps == "rowo" {
        // outlier rows only: a row whose max is at least 8x the median row max is scaled by the
        // power of two that brings it to the median's binade; other rows are left alone
        let rmax: Vec<f32> = a2.par_chunks(k).map(|row| row.iter().fold(0f32, |acc, x| acc.max(x.abs()))).collect();
        let mut sorted = rmax.clone();
        sorted.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let med = sorted[m / 2];
        rs = rmax.iter().map(|&x| if x >= 8.0 * med { pow2_scale(x / med) } else { 1.0 }).collect();
        a2.par_chunks_mut(k).zip(&rs).for_each(|(row, s)| row.iter_mut().for_each(|x| *x = rnd(prec, *x * s)));
    }
    let mut c = mm(&Mat { r: m, c: k, d: a2 }, &Mat { r: k, c: n, d: b2 }, levels, prec, fused);
    c.d.par_chunks_mut(n).zip(&rs).for_each(|(row, s)| row.iter_mut().for_each(|x| *x = rnd(prec, *x / s)));
    c
}

// ---------------------------------------------------------------- inputs, references, errors

fn splitmix(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// rows x cols N(0, sd^2) as f32, row-seeded (reproducible whatever the thread count)
fn gauss(rows: usize, cols: usize, sd: f64, seed: u64) -> Vec<f32> {
    let mut v = vec![0f32; rows * cols];
    v.par_chunks_mut(cols).enumerate().for_each(|(i, row)| {
        let mut s = seed ^ (i as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
        for _ in 0..4 {
            splitmix(&mut s);
        }
        let mut j = 0;
        while j < cols {
            let u1 = ((splitmix(&mut s) >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
            let u2 = (splitmix(&mut s) >> 11) as f64 / (1u64 << 53) as f64;
            let rad = (-2.0 * u1.ln()).sqrt() * sd;
            let th = std::f64::consts::TAU * u2;
            row[j] = (rad * th.cos()) as f32;
            if j + 1 < cols {
                row[j + 1] = (rad * th.sin()) as f32;
            }
            j += 2;
        }
    });
    v
}

fn dref(a: &[f32], b: &[f32], s: Shape) -> Vec<f64> {
    let a64: Vec<f64> = a.par_iter().map(|&x| x as f64).collect();
    let b64: Vec<f64> = b.par_iter().map(|&x| x as f64).collect();
    let mut c = vec![0f64; s.m * s.n];
    sys::dgemm(s, &a64, s.k, &b64, s.n, 0.0, &mut c, s.n);
    c
}

struct Err {
    frob: f64,
    frob_rest: f64,
    maxrel: f64,
    nonfinite: usize,
}

fn errs(c: &[f32], r: &[f64], n: usize) -> Err {
    // per row: (sum err^2, sum ref^2, max |err|, max |ref|, nonfinite)
    let rows: Vec<(f64, f64, f64, f64, usize)> = c
        .par_chunks(n)
        .zip(r.par_chunks(n))
        .map(|(cr, rr)| {
            let (mut e2, mut r2, mut em, mut rm, mut nf) = (0.0, 0.0, 0.0f64, 0.0f64, 0);
            for (&x, &y) in cr.iter().zip(rr) {
                if !x.is_finite() {
                    nf += 1;
                    continue;
                }
                let e = x as f64 - y;
                e2 += e * e;
                r2 += y * y;
                em = em.max(e.abs());
                rm = rm.max(y.abs());
            }
            (e2, r2, em, rm, nf)
        })
        .collect();
    let sum = |rs: &[(f64, f64, f64, f64, usize)]| {
        rs.iter().fold((0.0, 0.0, 0.0f64, 0.0f64, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2.max(b.2), a.3.max(b.3), a.4 + b.4))
    };
    let all = sum(&rows);
    let rest = sum(&rows[1..]);
    Err { frob: (all.0 / all.1).sqrt(), frob_rest: (rest.0 / rest.1).sqrt(), maxrel: all.2 / all.3, nonfinite: all.4 }
}

fn arg<'a>(args: &'a [String], key: &str, default: &'a str) -> &'a str {
    args.iter().position(|a| a == key).map(|i| args[i + 1].as_str()).unwrap_or(default)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let root = arg(&args, "--root", "..");
    let shapes: Vec<Shape> = arg(&args, "--shapes", "4096x4096x4096")
        .split(',')
        .map(|s| {
            let v: Vec<usize> = s.split('x').map(|x| x.parse().unwrap()).collect();
            Shape { m: v[0], k: v[1], n: v[2] }
        })
        .collect();
    let dists: Vec<&str> = arg(&args, "--dists", "gauss").split(',').collect();
    let seeds: Vec<u64> = arg(&args, "--seeds", "1").split(',').map(|x| x.parse().unwrap()).collect();
    let precs: Vec<Prec> = arg(&args, "--precs", "bf16,fp16")
        .split(',')
        .map(|p| match p {
            "bf16" => Prec::Bf16,
            "fp16" => Prec::Fp16,
            "f32" => Prec::F32,
            _ => panic!("prec {p}"),
        })
        .collect();
    let modes: Vec<bool> = arg(&args, "--modes", "fused,unfused").split(',').map(|m| m == "fused").collect();
    let plans: Vec<&str> = arg(&args, "--plans", "C,W,W/W,S,S/S,SWd,SWd/SWd,SW,SW/SW,D48,D48r").split(',').collect();
    let prescales: Vec<&str> = arg(&args, "--prescales", "none").split(',').collect();

    let mut lv: HashMap<String, Level> = HashMap::new();
    for p in &plans {
        for n in p.split('/').filter(|n| *n != "C") {
            lv.entry(n.to_string()).or_insert_with(|| load_level(n, root));
        }
    }
    for l in lv.values() {
        println!("# level {}: <{g}x{g}x{g}:{}>, ops L {} R {} P {}", l.name, l.r, l.l.ops.len(), l.rr.ops.len(), l.p.ops.len(), g = l.g);
    }
    println!("# shape dist seed prec mode plan  frob_exact16 frob_rest_exact16 maxrel_exact16 frob_f32ref nonfinite secs");
    for s in &shapes {
        for dist in &dists {
            for &seed in &seeds {
                let t0 = Instant::now();
                let mut a32 = gauss(s.m, s.k, 1.0, seed.wrapping_mul(2).wrapping_add(1));
                assert!(["gauss", "bos", "chan", "boschan"].contains(dist), "dist {dist}");
                if dist.contains("bos") {
                    a32[..s.k].iter_mut().for_each(|x| *x *= 2000.0);
                }
                if dist.contains("chan") {
                    // four outlier channels (columns of A, all tokens) at x100, LLM "massive activations"
                    for j in outlier_cols(s.k) {
                        a32.par_chunks_mut(s.k).for_each(|row| row[j] *= 100.0);
                    }
                }
                let b32 = gauss(s.k, s.n, 1.0 / (s.k as f64).sqrt(), seed.wrapping_mul(2).wrapping_add(2));
                let ref32 = dref(&a32, &b32, *s);
                for &prec in &precs {
                    let a16: Vec<f32> = a32.par_iter().map(|&x| rnd(prec, x)).collect();
                    let b16: Vec<f32> = b32.par_iter().map(|&x| rnd(prec, x)).collect();
                    let ref16 = dref(&a16, &b16, *s);
                    eprintln!("# inputs {}x{}x{} {dist} seed {seed} {prec:?}: {:.1} s", s.m, s.k, s.n, t0.elapsed().as_secs_f64());
                    let (am, bm) = (Mat { r: s.m, c: s.k, d: a16 }, Mat { r: s.k, c: s.n, d: b16 });
                    for &fused in &modes {
                        for plan in &plans {
                          for ps in &prescales {
                            let levels: Vec<&Level> = plan.split('/').filter(|n| *n != "C").map(|n| &lv[n]).collect();
                            if levels.is_empty() && (!fused || *ps != "none") {
                                continue; // the classical product has no program, and exact scalings leave it unchanged
                            }
                            let t = Instant::now();
                            let c = if *ps == "none" {
                                mm(&am, &bm, &levels, prec, fused)
                            } else {
                                prescaled_mm(&am, &bm, &levels, prec, fused, ps)
                            };
                            let plan = if *ps == "none" { plan.to_string() } else { format!("{plan}+{}", match *ps { "row" => "r", "rowo" => "ro", "col" => "c", "rowcol" => "rc", _ => panic!("prescale {ps}") }) };
                            let e16 = errs(&c.d, &ref16, s.n);
                            let e32 = errs(&c.d, &ref32, s.n);
                            println!(
                                "{}x{}x{} {dist} {seed} {} {} {plan}  {:.4e} {:.4e} {:.4e} {:.4e} {} {:.2}",
                                s.m,
                                s.k,
                                s.n,
                                format!("{prec:?}").to_lowercase(),
                                if levels.is_empty() { "-" } else if fused { "fused" } else { "unfused" },
                                e16.frob,
                                e16.frob_rest,
                                e16.maxrel,
                                e32.frob,
                                e16.nonfinite,
                                t.elapsed().as_secs_f64()
                            );
                          }
                        }
                    }
                }
            }
        }
    }
}
