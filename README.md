# JITServe Baseline Reproduction & Cross-Workload Feature Study

Setup scripts, runtime patches, and diagnostic analysis for reproducing [UIUC-MLSys/JITServe](https://github.com/UIUC-MLSys/JITServe) (NSDI '26), diagnosing Tree-of-Thought (ToT) long-stream underperformance, and evaluating no-`max_tokens` feature sensitivity across Uniform, Poisson, and Bursty arrival patterns.

## Repository Layout

Upstream code and local experiment code are kept strictly separate:

- **`JITServe/`** — unmodified upstream git submodule (`UIUC-MLSys/JITServe` pinned at `ef3ab0c`). No files inside `JITServe/` are edited in this repo.
- **`reproduce_jitserve.sh`** — end-to-end GPU setup, environment fixes, runtime patches (`policy_trace.csv`, `cap256`, `tot_max`, `penalty1`, arrival-mode override `bursty|poisson|uniform`), and benchmark runner (`setup`, `quick`, `diag`, `workloads`).
- **`REPRODUCTION_NOTES.md`** — initial baseline reproduction notes, ablations, and upstream repo issues encountered.
- **`diag_deck/index.html`** — plain black-and-white 6-slide walkthrough for the Dec 4 follow-up.
- **`results/workloads_analyze.py`**, **`results/make_workload_figures.py`**, & **`results/workloads/`** — analysis scripts, QRF calibration (`qrf_profile.json`), 24-run summary (`summary.json`), hardware snapshot (`environment.txt`), and vector figures.
- **`results/diag/`** & **`results/figures/`** — long-stream diagnostic scripts (`compare.py`, `analyze_trace.py`, `environment.txt`) and baseline figures.

*(Raw GPU logs, tarballs, traces, and 10–70 MB `policy_trace.csv` files are gitignored.)*

## Usage

```bash
git clone --recurse-submodules https://github.com/Code-Tomato/jitserve-baselines.git
cd jitserve-baselines

# On a 1x A100-SXM4-40GB GPU box:
bash reproduce_jitserve.sh setup
bash reproduce_jitserve.sh quick       # baseline Fig 11/12 & Fig 15
bash reproduce_jitserve.sh diag        # 7,200-req heavy bursty diagnostic suite
bash reproduce_jitserve.sh workloads   # 3-workload (bursty/poisson/uniform) x 8 no-max_tokens suite
```

## Key Findings

### 1. Heavy Bursty Overload Diagnosis (7,200 reqs, ~38% SLO attainment)
- **98%** of ToT calls were written off on arrival (`ratio^100 ≈ 0`).
- Softening the algorithm (`penalty: 100 → 1`) failed (**343k** vs. **298k–466k** stock) by letting hopeless jobs clog the queue.
- Two length-input bugs caused the write-offs: summing concurrent parallel stage peers (`sum()` vs. `max()`) and ignoring ToT's declared `max_tokens=256` cap (QRF `q=0.95` predicted mean 834 vs. 158 actual). Fixing `tot_max` alone (zero `max_tokens`) reached **573k**; combining `cap256 + tot_max` reached **802k** (~2× stock, beating repo `oracle` at **621k**).

### 2. Controlled No-`max_tokens` Sweep Across Arrival Patterns (3,000 reqs, 6 req/s)

| Variant (Zero `max_tokens`) | Uniform (CV=0.0) | Poisson (CV=1.0) | Bursty (CV=1.5) | ToT Write-Off (U/P/B) |
|---|---:|---:|---:|---:|
| `jitserve` (stock, `q=0.95`) | 750k / 5.23M | 749k / 5.14M | 625k / 4.91M | 79.6 / 77.9 / 89.6% |
| **`tot_max` (`sum → max`)** | **785k (+4.6%) / 5.25M** | **771k (+3.0%) / 5.21M** | **673k (+7.6%) / 4.95M** | **50.9 / 49.1 / 61.6%** |
| `qrf_q50` (median QRF) | 714k (−4.8%) / 5.10M | 702k (−6.2%) / 5.13M | 608k (−2.7%) / 4.68M | 44.8 / 40.5 / 60.9% |
| `qrf_q50_tot_max` (both) | 746k (−0.6%) / 5.11M | **816k (+8.9%) / 5.23M** | 642k (+2.7%) / 4.82M | 23.9 / 20.0 / 30.8% |
| `no_length_prediction` (1024) | **799k (+6.5%) / 5.29M** | 700k (−6.5%) / 5.09M | 649k (+3.8%) / 4.96M | 85.4 / 87.7 / 89.7% |
| `no_stage_deadlines` (total) | 763k (+1.6%) / 5.19M | **820k (+9.5%) / 5.22M** | 646k (+3.3%) / 4.86M | 59.0 / 58.6 / 63.2% |
| `no_matching` (default split) | 733k (−2.4%) / 5.15M | 758k (+1.2%) / 5.18M | 660k (+5.6%) / 4.96M | 76.1 / 76.8 / 79.9% |
| `ltr` (baseline) | 775k (+3.3%) / 5.23M | 685k (−8.5%) / 5.06M | 700k (+12.0%) / 4.83M | — |

- **Feature importance flips across workloads and load regimes:** Per-stage deadlines are #1 under heavy bursty overload (−70% ToT, −11% Total when removed) yet over-constrain ToT under moderate Poisson load (+9.5% when removed), where length prediction becomes the main positive feature (−6.5% when removed).
- **Only `tot_max` helps universally without `max_tokens`** (+3.0% to +7.6% at moderate load; +34% to +92% under heavy overload).
- **Standalone `qrf_q50` hurts across all three workloads** despite halving MAE (`317 → 148`), because under-predicting Deadline calls drops their write-offs (`76–80% → 28–35%`) and admits unfinishable jobs into the GPU.
