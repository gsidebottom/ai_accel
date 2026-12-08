# dps48: programs of the rank-48 4x4 scheme

Straight-line programs (`_L`, `_R`, `_P`: left factors, right factors, products to result) of the
<4x4x4:48> scheme of Dumas, Pernet and Sedoglavic (arXiv:2506.13242), read by `fastmm/gen_kernels.py`,
the Rust crate and the MLX tools in `fastmm/lowp`.

- `plinopt/data/4x4x4_48_accurate_262_*`, `4x4x4_48_accurate_*`, `4x4x4_48_rational_*`: copied unchanged from
  the public repository of PLinOpt (github.com/jgdumas/plinopt, `data/`), licence CeCILL-B
  (`plinopt/Licence_CeCILL-B_V1-en.txt`, authors in `plinopt/AUTHORS.md`).
  - `accurate` (284 operations, Table 1 of arXiv:2506.13242): PLinOpt commit fb753b5 of 2026-06-23, on its main
    branch today.
  - `accurate_262` (262 operations), the default D48 level here: PLinOpt commit b441528 of 2026-10-13.  PLinOpt
    removed these files from its main branch on 2026-12-02 (commit 0855dd3, "261 & 262 are the same matrices, so
    keep only 261") and keeps `4x4x4_48_accurate_261_*`; the 262 files are in its history at b441528.
  - `rational`: PLinOpt commits of 2025-06-25 and 2025-07-08, on its main branch today.
- `cand48/p005_201n_*`: our 201-operation program of the same scheme (also in PLinOpt's data as
  `4x4x4_48_201_*`).
- `gamma/slp/`: variants of the scheme at other points of its symmetry orbit, for the accuracy studies
  (`fastmm/campaign_var.sh`, `fastmm/paper_acc262.py`); `gamma/slp_errmodel.py` computes their error constants.
