//! ternadd — how many additions does y = W x need when W is a fixed ternary matrix (entries -1, 0, +1)?
//!
//! W is N x K (N outputs, K inputs), as in a BitNet b1.58 Linear layer; x is an integer vector (one token's
//! activations).  A subtraction counts as an addition; negating a value is free.  Counted methods:
//!
//!   direct   every output adds its nonzero terms:                      nnz - (rows with a nonzero)
//!   table g  the columns are cut into groups of g.  In a group, every distinct row pattern (up to sign) is
//!            formed once: a pattern is the sum of its left-half and right-half patterns, formed the same way
//!            (so only patterns that occur are built).  Each output then adds its group values.
//!   cse G    greedy shared pairs (Paar) inside groups of G columns: the pair of signals (a, +-b) that occurs in
//!            the most rows becomes a new signal, until no pair occurs twice.  Each output adds what is left.
//!            Every group's program is run on random integers against the direct sum (the gate).
//!
//! Usage:
//!   ternadd --random N K ZERO_FRACTION SEED   [options]
//!   ternadd --file W.i8 N K                   [options]     (N*K bytes, row-major, values -1/0/1 as i8)
//! Options: --tables 2,3,..  --cse 8,16,..  --shuffle all|col (permute the entries, a no-structure control)
//!          --perm SEED (random column order)  --maxgroups M (cse: only the first M groups, scaled)
//!          --label TEXT  --threads T
use rayon::prelude::*;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

#[derive(Default)]
struct Fx(u64);
impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, b: &[u8]) {
        for &x in b {
            self.0 = (self.0.rotate_left(5) ^ x as u64).wrapping_mul(0x517cc1b727220a95);
        }
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x517cc1b727220a95);
    }
}
type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;
type FxSet<K> = HashSet<K, BuildHasherDefault<Fx>>;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        ((self.next() >> 11) as u128 * n as u128 >> 53) as u64
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

struct Mat {
    n: usize,
    k: usize,
    w: Vec<i8>,
}
impl Mat {
    fn at(&self, r: usize, c: usize) -> i8 {
        self.w[r * self.k + c]
    }
}

/// additions to form every distinct pattern (up to sign) of the rows on columns [c0, c1): a pattern is its
/// left half plus or minus its right half; halves recursively.  `codes` is the scratch for the rows' patterns.
fn table_cost(m: &Mat, c0: usize, c1: usize) -> u64 {
    let g = c1 - c0;
    if g <= 1 {
        return 0;
    }
    let mid = c0 + (g + 1) / 2;
    let mut seen: FxSet<(u64, u64)> = FxSet::default();
    for r in 0..m.n {
        // base-3 codes of the two halves (digit = entry + 1); the pattern's sign is fixed by its first nonzero
        let (mut a, mut b, mut sign) = (0u64, 0u64, 0i8);
        let (mut za, mut zb) = (true, true);
        for c in c0..mid {
            let v = m.at(r, c);
            if sign == 0 && v != 0 {
                sign = v;
            }
            let v = v * if sign == 0 { 1 } else { sign };
            za &= v == 0;
            a = a * 3 + (v + 1) as u64;
        }
        for c in mid..c1 {
            let v = m.at(r, c);
            if sign == 0 && v != 0 {
                sign = v;
            }
            let v = v * if sign == 0 { 1 } else { sign };
            zb &= v == 0;
            b = b * 3 + (v + 1) as u64;
        }
        if !za && !zb {
            seen.insert((a, b));
        }
    }
    assert!(g <= 80, "group too wide for the base-3 code");
    seen.len() as u64 + table_cost(m, c0, mid) + table_cost(m, mid, c1)
}

/// (additions for the tables, additions to join the group values of every output)
fn tables(m: &Mat, g: usize) -> (u64, u64) {
    let groups: Vec<(usize, usize)> = (0..m.k).step_by(g).map(|c| (c, (c + g).min(m.k))).collect();
    let t: u64 = groups.par_iter().map(|&(a, b)| table_cost(m, a, b)).sum();
    let join: u64 = (0..m.n)
        .into_par_iter()
        .map(|r| {
            let nz = groups.iter().filter(|&&(a, b)| (a..b).any(|c| m.at(r, c) != 0)).count() as u64;
            nz.saturating_sub(1)
        })
        .sum();
    (t, join)
}

fn key(a: u32, b: u32, same: bool) -> u64 {
    let (a, b) = if a < b { (a, b) } else { (b, a) };
    ((a as u64) << 33) | ((b as u64) << 1) | same as u64
}

/// greedy pair CSE on columns [c0, c1): returns (new signals, terms left per row), after the random-integer gate
fn cse_group(m: &Mat, c0: usize, c1: usize, seed: u64) -> (u64, Vec<u32>) {
    let g = c1 - c0;
    let mut rows: Vec<Vec<(u32, i8)>> = (0..m.n)
        .map(|r| (c0..c1).filter(|&c| m.at(r, c) != 0).map(|c| ((c - c0) as u32, m.at(r, c))).collect())
        .collect();
    let mut occ: Vec<Vec<u32>> = vec![Vec::new(); g];
    let mut counts: FxMap<u64, u32> = FxMap::default();
    for (r, row) in rows.iter().enumerate() {
        for (i, &(a, sa)) in row.iter().enumerate() {
            occ[a as usize].push(r as u32);
            for &(b, sb) in &row[i + 1..] {
                *counts.entry(key(a, b, sa == sb)).or_insert(0) += 1;
            }
        }
    }
    let mut heap: BinaryHeap<(u32, u64)> = counts.iter().filter(|&(_, &c)| c >= 2).map(|(&k, &c)| (c, k)).collect();
    let mut defs: Vec<(u32, u32, bool)> = Vec::new(); // signal g + i = a + (same ? b : -b)
    while let Some((c, k)) = heap.pop() {
        let cur = counts.get(&k).copied().unwrap_or(0);
        if cur != c {
            if cur >= 2 {
                heap.push((cur, k));
            }
            continue;
        }
        let (a, b, same) = ((k >> 33) as u32, ((k >> 1) & 0xffff_ffff) as u32, k & 1 == 1);
        let t = (g + defs.len()) as u32;
        defs.push((a, b, same));
        occ.push(Vec::new());
        let mut fresh: FxMap<u64, u32> = FxMap::default();
        let list = std::mem::take(&mut occ[a as usize]);
        let mut keep = Vec::with_capacity(list.len());
        for r in list {
            let row = &mut rows[r as usize];
            let Some(ia) = row.iter().position(|&(v, _)| v == a) else { continue };
            let sa = row[ia].1;
            let hit = row.iter().position(|&(v, s)| v == b && (s == sa) == same);
            let Some(ib) = hit else {
                keep.push(r);
                continue;
            };
            for (i, &(x, sx)) in row.iter().enumerate() {
                if i == ia || i == ib {
                    continue;
                }
                for &(y, sy) in &[row[ia], row[ib]] {
                    let kk = key(x, y, sx == sy);
                    let e = counts.get_mut(&kk).unwrap();
                    *e -= 1;
                    if *e == 0 {
                        counts.remove(&kk);
                    }
                }
                *fresh.entry(key(x, t, sx == sa)).or_insert(0) += 1;
            }
            let (hi, lo) = if ia > ib { (ia, ib) } else { (ib, ia) };
            row.swap_remove(hi);
            row.swap_remove(lo);
            row.push((t, sa));
            occ[t as usize].push(r);
        }
        occ[a as usize] = keep;
        counts.remove(&k);
        for (kk, c) in fresh {
            counts.insert(kk, c);
            if c >= 2 {
                heap.push((c, kk));
            }
        }
    }
    // gate: run the program on random integers against the direct sums
    let mut rng = Rng(seed | 1);
    let mut val: Vec<i64> = (0..g).map(|_| rng.below(2001) as i64 - 1000).collect();
    for &(a, b, same) in &defs {
        let v = val[a as usize] + if same { val[b as usize] } else { -val[b as usize] };
        val.push(v);
    }
    for (r, row) in rows.iter().enumerate() {
        let got: i64 = row.iter().map(|&(v, s)| s as i64 * val[v as usize]).sum();
        let want: i64 = (c0..c1).map(|c| m.at(r, c) as i64 * val[c - c0]).sum();
        assert_eq!(got, want, "cse gate failed in group {c0}..{c1} row {r}");
    }
    (defs.len() as u64, rows.iter().map(|r| r.len() as u32).collect())
}

/// (new signals, additions to join what is left in every output, groups run, groups in all)
fn cse(m: &Mat, g: usize, maxgroups: usize) -> (f64, f64, usize, usize) {
    let all: Vec<(usize, usize)> = (0..m.k).step_by(g).map(|c| (c, (c + g).min(m.k))).collect();
    let run = &all[..all.len().min(maxgroups)];
    let res: Vec<(u64, Vec<u32>)> = run.par_iter().map(|&(a, b)| cse_group(m, a, b, (a as u64 + 1) * 7919)).collect();
    let defs: u64 = res.iter().map(|x| x.0).sum();
    if run.len() == all.len() {
        let join: u64 = (0..m.n).map(|r| (res.iter().map(|x| x.1[r] as u64).sum::<u64>()).saturating_sub(1)).sum();
        (defs as f64, join as f64, run.len(), all.len())
    } else {
        // scaled from the groups run: signals and left-over terms per column
        let cols: usize = run.iter().map(|&(a, b)| b - a).sum();
        let f = m.k as f64 / cols as f64;
        let terms: u64 = res.iter().map(|x| x.1.iter().map(|&v| v as u64).sum::<u64>()).sum();
        (defs as f64 * f, terms as f64 * f - m.n as f64, run.len(), all.len())
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let opt = |name: &str| a.iter().position(|x| x == name).map(|i| a[i + 1].clone());
    let list = |name: &str, d: &str| -> Vec<usize> {
        opt(name).unwrap_or(d.to_string()).split(',').filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect()
    };
    if let Some(t) = opt("--threads") {
        rayon::ThreadPoolBuilder::new().num_threads(t.parse().unwrap()).build_global().unwrap();
    }
    let mut m = if let Some(i) = a.iter().position(|x| x == "--random") {
        let (n, k): (usize, usize) = (a[i + 1].parse().unwrap(), a[i + 2].parse().unwrap());
        let z: f64 = a[i + 3].parse().unwrap();
        let mut rng = Rng(a[i + 4].parse::<u64>().unwrap().wrapping_mul(0x9e3779b97f4a7c15) | 1);
        let w = (0..n * k)
            .map(|_| if rng.unit() < z { 0 } else if rng.next() >> 63 == 0 { 1 } else { -1 })
            .collect();
        Mat { n, k, w }
    } else {
        let i = a.iter().position(|x| x == "--file").expect("--random or --file");
        let (n, k): (usize, usize) = (a[i + 2].parse().unwrap(), a[i + 3].parse().unwrap());
        let b = std::fs::read(&a[i + 1]).expect("read");
        assert_eq!(b.len(), n * k, "file size is not N*K");
        let w: Vec<i8> = b.iter().map(|&x| x as i8).collect();
        assert!(w.iter().all(|&v| (-1..=1).contains(&v)), "entry outside -1..1");
        Mat { n, k, w }
    };
    let (n, k) = (m.n, m.k);
    if let Some(s) = opt("--shuffle") {
        let mut rng = Rng(0x243f6a8885a308d3);
        if s == "all" {
            for i in (1..n * k).rev() {
                let j = rng.below(i as u64 + 1) as usize;
                m.w.swap(i, j);
            }
        } else {
            for c in 0..k {
                for i in (1..n).rev() {
                    let j = rng.below(i as u64 + 1) as usize;
                    m.w.swap(i * k + c, j * k + c);
                }
            }
        }
    }
    if let Some(s) = opt("--perm") {
        let mut rng = Rng(s.parse::<u64>().unwrap().wrapping_mul(0x9e3779b97f4a7c15) | 1);
        let mut p: Vec<usize> = (0..k).collect();
        for i in (1..k).rev() {
            p.swap(i, rng.below(i as u64 + 1) as usize);
        }
        let old = m.w.clone();
        for r in 0..n {
            for c in 0..k {
                m.w[r * k + c] = old[r * k + p[c]];
            }
        }
    }
    let label = opt("--label").unwrap_or("-".into());
    let nnz = m.w.iter().filter(|&&v| v != 0).count() as u64;
    let rows_nz = (0..n).filter(|&r| (0..k).any(|c| m.at(r, c) != 0)).count() as u64;
    let direct = (nnz - rows_nz) as f64;
    println!("# ternadd label N K method param additions direct/additions detail");
    println!("ternadd {label} {n} {k} direct 0 {direct:.0} 1.000 nnz {nnz} zero_fraction {:.4}", 1.0 - nnz as f64 / (n * k) as f64);
    for g in list("--tables", "2,3,4,5,6,7,8,9,10,12") {
        let (t, j) = tables(&m, g);
        let tot = (t + j) as f64;
        println!("ternadd {label} {n} {k} table {g} {tot:.0} {:.3} tables {t} joins {j}", direct / tot);
    }
    let maxg: usize = opt("--maxgroups").map(|s| s.parse().unwrap()).unwrap_or(usize::MAX);
    for g in list("--cse", "8,16,32") {
        let t0 = std::time::Instant::now();
        let (d, j, run, all) = cse(&m, g, maxg);
        println!(
            "ternadd {label} {n} {k} cse {g} {:.0} {:.3} signals {d:.0} joins {j:.0} groups {run}/{all} seconds {:.1}",
            d + j,
            direct / (d + j),
            t0.elapsed().as_secs_f64()
        );
    }
}
