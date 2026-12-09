# energy: an energy meter for Apple silicon, without root

`ioenergy.c` reads two independent sources; `make` builds the program `build/ioenergy` and the library
`build/libioenergy.dylib`, which `ioenergy.py` (class `Meter`) loads for the Python tools.

| source | what it is | resolution | use |
|---|---|---|---|
| components: IOReport, group "Energy Model" | Apple's estimates from the chip's power model, per component: `CPU Energy`, `GPU Energy`, and `DRAM`, `AMCC`, `DCS` (the memory, its controller and its interface) | every read (a read costs about 3 ms) | split a run between CPU, GPU and memory traffic; runs of seconds |
| system: IORegistry, `AppleSmartBattery`, `PowerTelemetryData` | the DC power into the whole machine, measured by the power-management controller once a second and accumulated | published about once a minute, 59 or 60 samples at a time | runs of minutes; the check of the estimates |

    build/ioenergy list             # the component channels and one second of their power
    build/ioenergy watch 1          # the five channels every second, a "# system" line per published minute
    build/ioenergy run CMD ARGS...  # joules of the five channels over a command

`powermetrics` prints the same component estimates and needs root; this tool does not.  libIOReport is a
private library of macOS: its interface is not documented by Apple and can change with a system update.

## Check of the estimates against the measured system power (2026-12-08, Mac mini M4 Pro, macOS 26)

`check_meter.sh` (11 minutes: idle, MLX's BF16 GEMM on the GPU at 7.55 TFLOP/s, idle, 10 busy loops on the
CPU, idle) and `check_meter.py`; log `results/meter_check_2026-12-08.txt`.  Minutes that lie wholly inside
one phase:

| phase | system, measured | components, estimated |
|---|---|---|
| idle | 4.56, 4.58 W | 0.99, 1.00 W |
| GPU product | 64.47, 65.19 W | 37.01, 36.62 W |
| CPU busy loops | 21.37, 21.34 W | 10.63, 10.61 W |

- Known value: Apple lists 5 W idle and 140 W maximum, measured at the wall, for the Mac mini (2024) with the
  M4 Pro chip and 64 GB (support.apple.com/en-us/103253, read 2026-12-08).  The telemetry's idle reading,
  4.6 W of DC power plus its own estimate of the power supply's loss (0.5 W), gives 5.1 W.
- The component estimates are 57% (GPU load) and 50% (CPU load) of the measured power.  Over the six minutes,
  system = 3.17 W + 1.677 x components, residuals within [-0.78, +0.59] W.  That is a line through three load
  levels, not a calibration: a load that is bound by memory traffic was not in the check.
- Consequence for reports: give component joules as read (they order two runs on this machine and split a run
  between GPU and memory), and for runs of minutes give the measured system joules.  On the three loads of
  this check the watts the wall sees are about 1.7 times the component estimates plus 3 W; on other loads
  they are not (see the last two points).
- The estimates can misjudge a kernel (2026-12-08, `fastmm/results/mlx_ternrow_estimate_gap_2026-12-08.txt`):
  for two Metal kernels that compute the same ternary products, the GPU channel read 13.8 W and 5.2 W while
  the measured system power was 38.8 W and 38.0 W.  The line above gives 45.1 W for a load that measures
  38.1 W (BitNet generation steps, a load bound by memory traffic).  An energy gain between two programs is
  therefore a claim only when the measured system power over whole minutes shows it (`minutes()` in
  `ioenergy.py`; `fastmm/lowp/run_power.sh` and `mlx_ternrow.py power` use it).
- The ratio of measured power to the estimates depends on the load (2026-12-08,
  `fastmm/results/mlx_power_*_2026-12-08.txt`: three published minutes for each of 19 runs of prefill and
  decode arms of Qwen3-8B): 1.40 for one-row 16-bit decode (42.2 W measured, 30.2 W estimated), 1.52 for BitNet
  decode, 1.73 to 1.80 for prefill on the GPU, 1.90 to 2.00 for prefill with a part of the rows on the CPU.
  The line above is off by -11.7 to +6.9 W on these loads.  `fit_power.py` (output in
  `results/fit_power_2026-12-08.txt`) fits those 19 readings, the 6 minutes of the BitNet arms and the idle
  minute: system = 3.1 x CPU + 2.0 x GPU + 1.2 x (DRAM + AMCC + DCS) - 1.7 W with residuals from -3.7 to
  +8.1 W.  That is a description of these loads, not a calibration.  The estimates therefore overstate the energy gain of a
  method that trades memory traffic for GPU or CPU work (speculative decoding: 2.0x estimated, 1.7x measured).
- A slip in this run: a test of the Python binding (2000 reads, about 15 s at background priority) ran inside
  the second idle minute.  That minute reads 0.02 W above the first in the system power and 0.006 W above it in
  the components.
