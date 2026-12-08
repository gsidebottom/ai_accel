# dps48: programs of the rank-48 4x4 scheme

Straight-line programs (`_L`, `_R`, `_P`: left factors, right factors, products to result) of the
<4x4x4:48> scheme of Dumas, Pernet and Sedoglavic (arXiv:2506.13242), read by `fastmm/gen_kernels.py`,
the Rust crate and the MLX tools in `fastmm/lowp`.

- `plinopt/data/4x4x4_48_accurate_262_*`, `4x4x4_48_accurate_*`, `4x4x4_48_rational_*`: copied unchanged from
  PLinOpt (github.com/jgdumas/plinopt, `data/`), licence CeCILL-B (`plinopt/Licence_CeCILL-B_V1-en.txt`,
  authors in `plinopt/AUTHORS.md`).  The 262-operation accurate program is the default D48 level.
- `cand48/p005_201n_*`: our 201-operation program of the same scheme (also in PLinOpt's data as
  `4x4x4_48_201_*`).
- `gamma/slp/`: variants of the scheme at other points of its symmetry orbit, for the accuracy studies
  (`fastmm/campaign_var.sh`, `fastmm/paper_acc262.py`); `gamma/slp_errmodel.py` computes their error constants.
