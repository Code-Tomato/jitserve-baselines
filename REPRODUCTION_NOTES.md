# JITServe baseline reproduction

Reproduction of the JITServe (NSDI '26) end-to-end comparison against LTR, Sarathi-Serve, Autellix and vLLM. Run Nov 19–20, 2026, following the setup the authors (Wei Zhang, UIUC) described in their email to Yeonju.

## Setup

- **Code:** [UIUC-MLSys/JITServe](https://github.com/UIUC-MLSys/JITServe) `main` at `ef3ab0c`, which merges in the paper's `ae/vllm_install` branch.
- **Hardware:** 1× A100 SXM4 40 GB (vast.ai, 8 vCPU, $0.44/hr), the same GPU as the paper's single-GPU results.
- **Model:** Llama-3.1-8B-Instruct, downloaded from the RedHatAI copy. Its files are byte-identical to Meta's, which I checked by SHA-256.
- **Authors' recommended config:**
  - SLOs: 0.8 s to the first token, 0.08 s between tokens, 8 s end to end.
  - Workload: LMSYS : Tree-of-Thoughts : DeepResearch = 1:1:1, at 6 requests/s, penalty factor 100.
  - `--max-num-seqs 128` for every system, `--gmax-window 32` for JITServe.
  - Chunked prefill on for every system except vLLM.
- **Metric:** token goodput = prompt tokens + 8 × output tokens, counting only requests that meet their SLOs, divided by the run's duration.
  - The duration runs until the last request finishes, and it varies by up to 28% between systems on the same trace. A system with a long tail of late requests is penalized even if it served more tokens on time.
  - So I also report **SLO-met tokens**: the total, not divided by duration. On a fixed trace this is the fairer comparison.
- **Experiments:**
  - Fig 11/12: 20-minute timeline, 6,960 requests.
  - Fig 15: the 6 requests/s point, 3,000 requests.
  - Feature ablation: JITServe with one feature off at a time, on the Fig 15 trace.
  - JITServe vs LTR checks: the same 3,000 requests in a reshuffled order, and the original trace at 4.5 requests/s.
  - Repeats on the same traces: the 20-minute timeline for JITServe and LTR, full JITServe and LTR at 6 requests/s, and the no-graph-matching and no-stage-deadline ablations each ran twice. Everything else ran once.
- **Not run:**
  - Fig 18 (multiple model copies): needs 4 A100s.
  - Llama-70B: needs 8× A100 80 GB, and the repo has no script for it.

## Results

### Fig 11/12: 20-minute timeline

| System | Requests meeting SLOs | Goodput, LMSYS/ToT (tok/s) | DeepResearch goodput (tok/s) |
|---|---|---|---|
| JITServe | 36% | 2,415 | 7.3 |
| JITServe, repeat | 38% | 2,455 | 24.5 |
| LTR | 38% | 2,452 | 3.0 |
| LTR, repeat | 37% | 2,291 | 14.3 |
| Sarathi-Serve | 3% | 225 | 2.3 |
| Autellix | 3% | 225 | 2.2 |
| vLLM | 3% | 182 | 0.0 |

- **Matches the paper:** Sarathi-Serve, Autellix and vLLM collapse to almost zero goodput within about 10 minutes, with vLLM last.
- **Goodput per second understates JITServe here.** JITServe's runs took about 15% longer to finish (2,830 vs 2,490 s), so its per-second goodput is only about 3% ahead. In SLO-met tokens it leads by 17% (6.9M vs 5.9M), close to the low end of the paper's 15–40%.
- **LTR beats JITServe on ToT agent requests in this experiment,** in both pairs (100 vs 61 and 93 vs 75 tok/s). JITServe's whole lead comes from latency-sensitive chat requests.
- **DeepResearch:** JITServe is ahead in both pairs (7.3 vs 3.0, 24.5 vs 14.3), but the numbers swing 3–5× between identical runs.

![timeline](results/figures/timeline_token_goodput.png)

### Fig 15: 6 requests/s point

| System | Requests meeting SLOs | Goodput, LMSYS/ToT (tok/s) | DeepResearch goodput (tok/s) |
|---|---|---|---|
| JITServe | 43% | 2,526 | 67.5 |
| LTR | 36% | 1,862 | 0.0 |
| Sarathi-Serve | 8% | 650 | 5.3 |
| Autellix | 9% | 634 | 5.5 |
| vLLM | 7% | 477 | 0.0 |

**Matches the paper:** JITServe beats LTR by about 36% on LMSYS/ToT goodput (39% counting DeepResearch), and the ranking is the paper's: JITServe > LTR ≫ Sarathi-Serve ≈ Autellix > vLLM.

![bars](results/figures/goodput_bars.png)

### JITServe vs LTR across settings

| Setting | Goodput, LMSYS/ToT (tok/s) | SLO-met tokens | ToT agent goodput (tok/s) |
|---|---|---|---|
| Fig 15 trace, 6 req/s (2 runs each) | 2,541 vs 1,867 (+36%) | 3.00M vs 2.35M (+28%) | 129 vs 53 |
| Same requests reshuffled, 6 req/s | 2,335 vs 2,301 (+1%) | 3.08M vs 2.64M (+17%) | 116 vs 120 |
| Fig 15 trace, 4.5 req/s | 2,230 vs 1,986 (+12%) | 2.98M vs 2.58M (+16%) | 118 vs 84 |
| 20-minute timeline (2 runs each) | 2,435 vs 2,372 (+3%) | 6.92M vs 5.90M (+17%) | 68 vs 97 |

- **JITServe's robust advantage is on latency-sensitive chat requests.** It serves 16–28% more SLO-met tokens than LTR in every setting, and those requests account for 76% to over 100% of the gap.
- **Its advantage on ToT agent requests is not robust.** It wins big on the Fig 15 trace, ties when the same requests arrive in a different order, and loses on the timeline trace.
- **The Fig 15 trace happens to be a bad one for LTR.** On the reshuffled order, LTR's goodput rises from about 1,870 to 2,300 tok/s, while JITServe's barely changes.
- **4.5 requests/s is still heavily overloaded:** only about 40% of requests meet their SLOs, the same as at 6.
- The repo's trace generator reshuffles a fixed request pool, so "reshuffled" changes arrival order, not the requests.

### Feature ablation: which part of JITServe matters

**Setup:**
- JITServe with one feature off at a time, at 6 requests/s, on the exact same 3,000-request trace as Fig 15.
- Full JITServe, LTR, no graph matching and no per-stage deadlines ran twice; the table shows the mean.
- **Noise:** the overall columns are stable (identical runs within 1–3%). The ToT-only column is not: identical full JITServe runs gave 148 and 109, and LTR gave 49 and 56. Treat ToT differences under about 30% as noise.
- **The ToT column rests on few tasks.** A ToT task is 8 requests; full JITServe completes about 30 of roughly 97 tasks within SLO, and the variants 20–26.

| JITServe with... | Goodput, all LMSYS/ToT (tok/s) | SLO-met tokens, all | ToT agent goodput (tok/s) |
|---|---|---|---|
| everything on (2 runs) | 2,541 | 3.00M | 129 |
| no online re-prediction (`--disable-online-refinement`) | 2,385 (−6%) | 2.98M (−1%) | 113 (−12%) |
| no length prediction (`--use-default-length --disable-online-refinement`) | 2,171 (−15%) | 2.96M (−1%) | 70 (−46%) |
| no graph matching (default stage split, see below; 2 runs) | 2,231 (−12%) | 2.86M (−5%) | 55 (−57%) |
| no per-stage deadlines (`--use-total-deadline`, 2 runs) | 2,041 (−20%) | 2.83M (−6%) | 66 (−49%) |
| `--graph-matching-mode none` | 1,582 (−38%) | 2.34M (−22%) | 35 (−72%) |
| LTR (2 runs) | 1,867 (−27%) | 2.35M (−22%) | 53 (−59%) |

- **Most of the overall drops are drain time, not lost tokens.** Every clean variant serves within 1–6% as many SLO-met tokens as full JITServe; they just take longer to finish the trace.

**Answer to "what makes the difference for agent workloads":**
- **Within JITServe, on this trace, three features each matter for ToT:** the per-stage deadline split, graph matching (which sets the split from similar past agent runs instead of a fixed default pattern), and length prediction.
  - Removing any one cuts ToT goodput roughly in half (−46% to −57%), to about LTR's level. The split and matching results held in two runs each.
  - With about 30 ToT tasks per run, these three can't be ranked against each other.
- **Re-predicting length every 50 tokens adds nothing measurable.**
- **But JITServe doesn't reliably beat LTR on agent requests.** It ties on the reshuffled trace and loses on the timeline trace (see the table above). Its consistent win over LTR is on latency-sensitive chat requests.
- **So the honest answer:** the agent-specific features (stage split plus graph matching) are what make JITServe's agent goodput good when it is good, but in these runs they don't give a consistent agent advantage over LTR's simpler length-based scheduling.
- **DeepResearch is too noisy to conclude anything.** Each run has only 100 DeepResearch requests, and identical full JITServe runs gave 67.5 and 25 tok/s.

**Two code problems found while doing this:**
- **`--disable-graph-matching` alone doesn't disable it.** The deadline split still runs graph matching while `--graph-matching-mode` is `online`, the default.
- **`--graph-matching-mode none` isn't a clean "no matching" setting.**
  - Its fallback gives each stage only its own slice of the deadline instead of a running total, and it treats every ToT request as stage 0.
  - Combined with subtracting the time already used, later-stage requests look already late, which also hurts non-agent requests.
  - The authors fixed this same off-by-one in the `online` path (there's a code comment), but not in this fallback.
  - The −38% for `none` therefore overstates matching. The clean test is the "no graph matching" row: online mode with every lookup forced to "no match", set by `JITSERVE_NO_MATCH=1` in `reproduce_jitserve.sh`.

**Caveats:**
- **The "no graph matching" runs had more server disconnects than the full run** (14 and 8 ToT steps vs 1). The repeat had fewer disconnects and completed more ToT requests, yet its ToT goodput was lower (48 vs 62), so the disconnects don't explain the drop.
- **CPU is not the explanation for JITServe's small timeline lead.** During the follow-up runs the 8-core machine was 84% idle, and the busiest server process averaged about 115% CPU for both JITServe and LTR.
- **All settings tested are heavily overloaded** (about 40% of requests meet SLOs even at 4.5 requests/s). Results at lighter load could differ.

![ablation](results/figures/ablation.png)

## Problems with the public repo

These will affect anyone reproducing from `main` and are worth sending to the authors.

1. **JITServe silently runs without its DeepResearch training data.**
   - `jitserve/server.py:417` looks for `benchmarks/dataset/trace/deepresearch_training.json`, but the repo ships the file at `traces/deepresearch_training.json`.
   - The server loads 0 graphs and keeps running, which handicaps JITServe on agent requests.
2. **The main benchmark client crashes at startup.**
   - vLLM 0.6.3 needs NumPy below 2, but pyarrow and pandas are unpinned, so a fresh install gets versions that need NumPy 2.
   - Only the DeepResearch client keeps running, at 0.2 requests/s instead of 6. The run looks alive but is meaningless.
   - Fix: pin `pyarrow==19.0.1` and `pandas==2.3.3`.
3. **The default limit of 1,024 open files breaks overloaded baselines.**
   - LTR's waiting queue reached 815 requests, each holding a network connection.
   - The server then rejected requests with `Too many open files`, which would have made LTR look far worse than it is.
   - Fix: raise the limit (`ulimit -n`) before each run.
4. **Smaller problems:**
   - matplotlib and seaborn aren't listed as dependencies.
   - The timeline plot script is tuned for the paper-length run and drops the three weaker baselines on shorter runs.
   - There's no plot script for Fig 15.

All of these are worked around in `reproduce_jitserve.sh`, without editing the repo.

## Talking points

- **The headline result reproduces, with a smaller margin.**
  - JITServe and LTR are far ahead of the other three in both experiments.
  - JITServe serves 16–28% more SLO-met tokens than LTR in every setting tried, near the low end of the paper's 15–40%.
  - The per-second goodput metric is noisier: JITServe's lead ranges from 1% to 36% depending on the trace's arrival order, because systems take different times to drain.
- **Where JITServe's advantage comes from:** mostly latency-sensitive chat requests (76% to over 100% of its lead over LTR), not agent requests.
- **"What feature actually makes the difference for agent workloads?"**
  - Within JITServe: the per-stage deadline split, graph matching and length prediction are each needed. Removing any one halves its ToT goodput on the Fig 15 trace. Online re-prediction adds nothing measurable.
  - But JITServe's agent advantage over LTR isn't consistent: it wins on one trace, ties when the same requests are reshuffled, and loses on the timeline trace.
  - Worth asking the authors which traces or settings the paper's agent gains are most sensitive to.
- **The ablation flags are misleading** (see the ablation section):
  - `--disable-graph-matching` alone does nothing to the deadline split.
  - `--graph-matching-mode none` uses a fallback with the off-by-one the authors fixed in the online path.
  - Anyone running these ablations from the flags alone will get wrong answers.
- **Cost:** about 23.5 hours rented at $0.44/hr, roughly $10.50. About 9 hours of that was idle (overnight, and an hour lost to a script bug, since fixed).

## Files

- `reproduce_jitserve.sh`: setup and run script with all the fixes. Usage: `bash reproduce_jitserve.sh setup`, then `quick`, then `ablate`, `repeat` and `followup`.
- `results/extracted/batch_result/ablation-features/`: one folder of logs per ablation run.
- `results/extracted/batch_result/repeat/`: the second timeline runs (JITServe, LTR) and the second no-graph-matching run.
- `results/extracted/batch_result/followup/`: reshuffled-trace and 4.5 requests/s runs, the second no-stage-deadline run, CPU log (`cpu_top.log`), and `environment.txt` (package versions, repo diff, hardware, predictor checksum).
- `results/extracted/batch_result/`: raw benchmark logs for every run.
- `results/extracted/logs/`: setup and run logs.
- `results/plot_results.py` and `results/figures/`: the plots above.
- `results/*.tar.gz`: the original archives copied from the instance.
- `results/traces/`: the exact request traces used (7,200-request timeline, 3,000-request Fig 15/ablation, and its reshuffled version). The repo's generator shuffles without a seed, so copy these into `JITServe/traces/` to rerun on identical requests.
