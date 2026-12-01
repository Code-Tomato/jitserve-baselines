# JITServe Baseline Reproduction & Long-Stream Diagnosis

Setup scripts, runtime patches, and diagnostic analysis for reproducing [UIUC-MLSys/JITServe](https://github.com/UIUC-MLSys/JITServe) (NSDI '26) and diagnosing Tree-of-Thought (ToT) underperformance on the 7,200-request long-stream workload.

## Repository Layout

Upstream code and local experiment code are kept strictly separate:

- **`JITServe/`** — unmodified upstream git submodule (`UIUC-MLSys/JITServe` pinned at `ef3ab0c`). No files inside `JITServe/` are edited in this repo.
- **`reproduce_jitserve.sh`** — end-to-end GPU setup, environment fixes, runtime patches (`policy_trace.csv` instrumentation, `cap256`, `tot_max`, `penalty1`), and benchmark runner.
- **`REPRODUCTION_NOTES.md`** — initial baseline reproduction notes, ablations, and upstream repo issues encountered.
- **`results/plot_results.py`** & **`results/figures/`** — plotting script and figures for the baseline reproduction.
- **`results/diag/`** — analysis scripts (`compare.py`, `analyze_trace.py`) and GPU environment snapshot (`environment.txt`) for the long-stream diagnostic runs.
- **`diag_deck/index.html`** — concise 5-slide walkthrough of the ToT long-stream diagnosis and Algorithm 1 input feature map.

*(Raw GPU run logs, tarballs, traces, and 20–70 MB `policy_trace.csv` files are gitignored.)*

## Usage

```bash
git clone --recurse-submodules https://github.com/Code-Tomato/jitserve-baselines.git
cd jitserve-baselines

# On a 1x A100 40GB GPU box:
bash reproduce_jitserve.sh setup
bash reproduce_jitserve.sh quick      # baseline Fig 11/12 & Fig 15
bash reproduce_jitserve.sh diag       # 7,200-req long-stream diagnostic suite
```

## Long-Stream ToT Diagnosis Summary

On the 7,200-request long stream (`6 req/s`, `1x A100 40GB 400W`, `Llama-3.1-8B-Instruct`, 48.3% Chat / 48.3% Deadline / 3.4% ToT jobs ≈ 22% of LLM calls):

- **Finding:** 98% of ToT calls were written off on arrival (`ratio^100 ≈ 0`).
- **Root cause:** Two bugs in the length input fed to Algorithm 1 — ignoring ToT's `max_tokens=256` cap (predicting mean 834 vs. 158 actual) and summing parallel calls in `allocation_control()` instead of taking `max()`.
- **Algorithm tweak vs. input fix (SLO-met weighted tokens, Algorithm 1 unchanged):**

| Run | Change | ToT (k tok) | Total (M tok) |
|---|---|---:|---:|
| LTR baseline (2 runs) | Baseline | 362 / 436 | 6.20–6.40 |
| JITServe stock (3 runs) | 2 cold, 1 warm predictor | 466 / 390 / 298 | 7.32–7.53 |
| `penalty = 1` | Algorithm tweak (`penalty_factor: 100 → 1`) | 343 | 7.33 |
| `tot_max` | Input fix: parallel `max()` instead of `sum()` | 573 | 7.53 |
| `cap256` (2 runs) | Input fix: cap predicted length at `max_tokens=256` | 585 / 672 | 7.58–7.64 |
| `oracle` (repo) | True length (still uncapped & summed across peers) | 621 | 7.80 |
| **`cap256 + tot_max`** | **Both input fixes, Algorithm 1 untouched** | **802** | **7.68** |
