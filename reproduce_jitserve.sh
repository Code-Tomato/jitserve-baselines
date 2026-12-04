#!/usr/bin/env bash
# Reproduce the JITServe (NSDI'26) baseline comparison on a rented GPU box.
#
# Run inside tmux on the GPU machine; runs take hours:
#   bash reproduce_jitserve.sh setup   # no HF token needed with the default LLAMA_REPO
#   bash reproduce_jitserve.sh quick   # Fig 11/12 (20-min) + Fig 15 @ RPS 6, ~4 h
#
# Stages:
#   setup   install uv, clone JITServe, build venv, fetch QRF predictor + model weights
#   quick   20-min timeline (5 systems) + single RPS-6 point of the load sweep, then plot
#   full    paper-length timeline, full RPS sweep, oracle, throughput, SLOs-Serve ablation (~20 h)
#   multi   Fig 18 multi-replica run (needs 4 GPUs: 2 replicas x TP=2, Qwen2.5-14B)
#   plots   regenerate figures from existing results
#   ablate  JITServe with one feature off at a time, on the RPS-6 trace (~2.5 h); run after quick
#   repeat  second runs of the timeline (JITServe, LTR) and no_matching ablation (~1.5 h)
#   followup JITServe vs LTR on a fresh trace and at 4.5 req/s, no_stage_deadlines rerun (~2.5 h)
#   diag    long-stream diagnosis: per-request policy trace, JITServe/LTR, penalty and
#           ToT-aggregation tests, feature-off runs (~6 h; see stage_diag)
#   workloads  no-max_tokens feature ablations across Bursty, Poisson, and Uniform
#              arrivals on the 3,000-request trace (~4-5 h; see stage_workloads)
#   pack    tar results + figures into ~/jitserve_results_<timestamp>.tar.gz
#
# Env:
#   WORK            checkout location (default ~/JITServe)
#   JITSERVE_COMMIT commit to pin (default ef3ab0c, main after the AE merge, Nov 2026)
#   MATCH_40GB      1 = cap KV cache to what a 40 GB A100 would have when running on an
#                   80 GB card (default: auto, on when the GPU has > 45 GB)
set -euo pipefail

REPO_URL="https://github.com/UIUC-MLSys/JITServe.git"
COMMIT="${JITSERVE_COMMIT:-ef3ab0c}"
WORK="${WORK:-$HOME/JITServe}"
# RedHatAI/Llama-3.1-8B-Instruct is an ungated copy whose safetensors, config and
# tokenizer files are byte-identical (same SHA-256) to meta-llama's as of 2026-11-19.
# Set LLAMA_REPO=meta-llama/Llama-3.1-8B-Instruct to pull from Meta instead.
LLAMA_REPO="${LLAMA_REPO:-RedHatAI/Llama-3.1-8B-Instruct}"
QWEN14="Qwen/Qwen2.5-14B-Instruct"
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
# Local dir keeps the basename the scripts and plotters key on ("Llama-3.1-8B-Instruct").
export MODEL="$MODELS_DIR/Llama-3.1-8B-Instruct"

# Every in-flight request is an open socket in the server and the client. Overloaded
# baselines (LTR queued 800+ requests) blow through the common 1024 default and the
# server starts refusing connections with EMFILE, which silently wrecks that run.
ulimit -n "$(ulimit -Hn)" 2>/dev/null || true
(( $(ulimit -n) >= 65536 )) || echo "WARNING: open-file limit is $(ulimit -n); overloaded runs may hit EMFILE"

log() { printf '\n[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

preflight() {
  command -v nvidia-smi >/dev/null || die "nvidia-smi not found; this needs an NVIDIA GPU box"
  log "GPUs:"
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
  local name mem
  name=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
  mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  [[ "$name" == *A100* ]] || echo "WARNING: paper numbers are from A100s; '$name' will shift absolute goodput and where baselines saturate."
  if [[ -z "${MATCH_40GB:-}" ]]; then
    if (( mem > 45000 )); then MATCH_40GB=1; else MATCH_40GB=0; fi
  fi
  local free_gb
  free_gb=$(df -BG --output=avail "$HOME" | tail -1 | tr -dc 0-9)
  (( free_gb >= 60 )) || echo "WARNING: only ${free_gb} GB free in \$HOME; venv + Llama-8B need ~40 GB, +30 GB for Qwen-14B."
}

activate() {
  [[ -d "$WORK/.venv" ]] || die "run '$0 setup' first"
  cd "$WORK"
  # shellcheck disable=SC1091
  source .venv/bin/activate
}

hf_check() {
  # Only needed for gated repos (meta-llama). Vast images set HF_HOME elsewhere.
  local tok="${HF_HOME:-$HOME/.cache/huggingface}/token"
  [[ -n "${HF_TOKEN:-}" || -s "$tok" ]] || die "no Hugging Face token (set HF_TOKEN or write $tok)"
  python - <<'EOF' || die "Hugging Face auth failed; check the token and that the account was approved for the Llama 3.1 license"
from huggingface_hub import whoami
print("HF user:", whoami()["name"])
EOF
}

# fetch_model <repo> <local_dir>
fetch_model() {
  log "Downloading $1 -> $2"
  python - "$1" "$2" <<'EOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2],
                  allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
EOF
}

# The e2e scripts reset extra_args="" per policy and hard-code the model id; make both
# overridable so we can pass vLLM engine flags and a local model dir through.
patch_scripts() {
  local s=(scripts/e2e/benchmark_{timeline,rps,oracle,throughput}.sh
           scripts/ablation/benchmark_{slosserve,e2e_burst}.sh)
  sed -i 's/^\([[:space:]]*\)extra_args=""$/\1extra_args="${EXTRA_SERVER_ARGS:-}"/' "${s[@]}"
  sed -i 's#^model="meta-llama/Llama-3.1-8B-Instruct"$#model="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"#' "${s[@]}"
  # POLICIES="ltr fcfs" reruns a subset without touching the others' results.
  sed -i 's/^policies=(\("[^$]*"\))\(.*\)$/policies=(${POLICIES:-\1})\2/' "${s[@]}"
  # OUTPUT_DIR lets the ablation write next to, not over, the RPS results.
  sed -i 's#^output_dir="\(batch_result/[^"$]*\)"$#output_dir="${OUTPUT_DIR:-\1}"#' "${s[@]}"
  # Timeline-style scripts append the model name: output_dir="batch_result/x/${model_short_name}/".
  sed -i 's#^output_dir="\(batch_result/[^"$]*\)/\${model_short_name}/"$#output_dir="${OUTPUT_DIR:-\1}/${model_short_name}/"#' "${s[@]}"
  grep -L 'model="${MODEL:-' "${s[@]}" | sed 's/^/WARNING: model line not patched in /' || true
  # jitserve/server.py hard-codes benchmarks/dataset/trace/deepresearch_training.json, but
  # the repo ships it as traces/deepresearch_training.json. Without it JITServe loads
  # 0 DeepResearch graphs and silently loses graph matching for agentic requests.
  # Ablation hook: JITSERVE_NO_MATCH=1 makes graph matching return no match, so the online
  # mode falls back to its built-in cumulative default stage pattern. Unset = unchanged code.
  python3 - <<'PYEOF'
import re
p = "jitserve/request_analyzer/graph_context.py"
s = open(p).read()
if "JITSERVE_NO_MATCH" not in s:
    s = re.sub(r"self\.dynamic_clustering\.find_best_match\(\s*unfinished_graph\)",
               "(None if os.environ.get('JITSERVE_NO_MATCH') else "
               "self.dynamic_clustering.find_best_match(unfinished_graph))", s)
    s = s.replace("from __future__ import annotations\n",
                  "from __future__ import annotations\n\nimport os\n", 1)
    open(p, "w").write(s)
PYEOF
  # Diagnosis hooks in the scheduling policy (all off unless the env var is set):
  #   JITSERVE_TRACE=<file>      CSV rows: A (request added), P (priority inputs each time
  #                              GMAX scores a request), F (request removed, with decoded length)
  #   JITSERVE_PENALTY=<x>       exponent on deadline/predicted_finish in the reward (run uses 100)
  #   JITSERVE_STARVATION_DELTA  the paper's δ aging bonus (code default 0, i.e. off)
  #   JITSERVE_TOT_MAX=1         ToT stage time = max over its parallel calls instead of the sum
  #   JITSERVE_CAP_MAXTOK=1      cap the predicted length at the request's max_tokens (ToT
  #                              calls are sent with max_tokens=256; the predictor ignores it)
  # An older copy of these hooks (without the cap) is reverted first.
  if grep -q JITSERVE_TRACE jitserve/scheduler/policy.py && ! grep -q JITSERVE_CAP_MAXTOK jitserve/scheduler/policy.py; then
    git checkout -- jitserve/scheduler/policy.py
  fi
  python3 - <<'PYEOF'
p = "jitserve/scheduler/policy.py"
s = open(p).read()
if "JITSERVE_TRACE" not in s:
    def sub(old, new):
        global s
        assert s.count(old) == 1, f"patch anchor not unique/found: {old[:60]!r}"
        s = s.replace(old, new)
    sub("DEFAULT_SCHEDULE_INTERVAL = 0.02 # 20 ms\n",
        "DEFAULT_SCHEDULE_INTERVAL = 0.02 # 20 ms\n"
        "import os as _os\n"
        "_TRACE_PATH = _os.environ.get('JITSERVE_TRACE')\n"
        "_TRACE_FH = open(_TRACE_PATH, 'a', buffering=1 << 20) if _TRACE_PATH else None\n"
        "_TRACE_LAST_FLUSH = [0.0]\n"
        "def _trace(*fields):\n"
        "    if _TRACE_FH is None:\n"
        "        return\n"
        "    _TRACE_FH.write(','.join(str(f) for f in fields) + '\\n')\n"
        "    now = time.time()\n"
        "    if now - _TRACE_LAST_FLUSH[0] > 2.0:\n"
        "        _TRACE_FH.flush()\n"
        "        _TRACE_LAST_FLUSH[0] = now\n"
        "def _sg_fields(sg):\n"
        "    ri = sg.request_info\n"
        "    return (sg.request_id, sg.collection_id, sg.request_type.name,\n"
        "            getattr(ri, 'stage_id', ''), sg.seqs[0].get_prompt_len(),\n"
        "            ri.output_len, sg.seqs[0].get_decode_len(),\n"
        "            round(sg.deadline, 3), round(sg.arrival_time, 3),\n"
        "            getattr(sg.sampling_params, 'max_tokens', ''))\n")
    sub("        return seq_group.request_info.output_len\n",
        "        n = seq_group.request_info.output_len\n"
        "        if _os.environ.get('JITSERVE_CAP_MAXTOK'):\n"
        "            mt = getattr(seq_group.sampling_params, 'max_tokens', None)\n"
        "            if mt:\n"
        "                n = min(n, mt)\n"
        "        return n\n")
    sub("        self.seq_group_dict[seq_group.collection_id].append(seq_group)\n",
        "        self.seq_group_dict[seq_group.collection_id].append(seq_group)\n"
        "        _trace('A', round(time.time(), 3), *_sg_fields(seq_group))\n")
    sub("        if seq_group.collection_id in self.seq_group_dict:\n"
        "            if seq_group in self.seq_group_dict[seq_group.collection_id]:\n",
        "        _trace('F', round(time.time(), 3), *_sg_fields(seq_group))\n"
        "        if seq_group.collection_id in self.seq_group_dict:\n"
        "            if seq_group in self.seq_group_dict[seq_group.collection_id]:\n")
    sub("        self.starvation_delta = starvation_delta\n",
        "        self.starvation_delta = starvation_delta\n"
        "        if _os.environ.get('JITSERVE_STARVATION_DELTA'):\n"
        "            self.starvation_delta = float(_os.environ['JITSERVE_STARVATION_DELTA'])\n"
        "        if _os.environ.get('JITSERVE_PENALTY'):\n"
        "            self.penalty_factor = float(_os.environ['JITSERVE_PENALTY'])\n"
        "        logger.info('SLO policy penalty=%s starvation_delta=%s tot_max=%s cap_maxtok=%s',\n"
        "                    self.penalty_factor, self.starvation_delta,\n"
        "                    bool(_os.environ.get('JITSERVE_TOT_MAX')),\n"
        "                    bool(_os.environ.get('JITSERVE_CAP_MAXTOK')))\n")
    sub("        return sum(unit_time * self._remaining_len(peer)\n",
        "        agg = max if _os.environ.get('JITSERVE_TOT_MAX') else sum\n"
        "        return agg(unit_time * self._remaining_len(peer)\n")
    sub("        reward += self._starvation_bonus(seq_group, cur_time)\n"
        "        return reward, remain_time\n",
        "        reward += self._starvation_bonus(seq_group, cur_time)\n"
        "        _trace('P', round(cur_time, 3), *_sg_fields(seq_group),\n"
        "               round(remain_time, 3), round(serve_time, 3), f'{reward:.4g}',\n"
        "               int(seq_group.seqs[0].status), round(unit_time, 5))\n"
        "        return reward, remain_time\n")
    open(p, "w").write(s)
PYEOF
  # Arrival-pattern override for workload comparisons (default unset = unchanged behavior):
  #   JITSERVE_ARRIVAL_MODE=bursty   -> BurstGPT trace (same as --burst True)
  #   JITSERVE_ARRIVAL_MODE=poisson  -> true Poisson process (exponential inter-arrivals, seeded)
  #   JITSERVE_ARRIVAL_MODE=uniform  -> constant inter-arrival spacing (CV = 0)
  python3 - <<'PYEOF'
p = "benchmark/trace/client.py"
s = open(p).read()
if "JITSERVE_ARRIVAL_MODE" not in s:
    anchor = "    # if burst using the burst pattern\n    if burst:\n"
    assert s.count(anchor) == 1, "client.py arrival anchor not found"
    patch = (
        "    _arrival_mode = os.environ.get('JITSERVE_ARRIVAL_MODE', '').lower()\n"
        "    if _arrival_mode == 'bursty':\n"
        "        burst = True\n"
        "    elif _arrival_mode == 'uniform':\n"
        "        print(f'Using uniform arrival pattern (interval={poisson_lambda/1000.0:.4f}s).', flush=True)\n"
        "        for request in input_requests:\n"
        "            await asyncio.sleep(poisson_lambda / 1000.0)\n"
        "            yield request\n"
        "        return\n"
        "    elif _arrival_mode == 'poisson':\n"
        "        _seed = int(os.environ.get('JITSERVE_ARRIVAL_SEED', '42'))\n"
        "        _rng = np.random.default_rng(_seed)\n"
        "        print(f'Using Poisson (exponential) arrival pattern (mean={poisson_lambda/1000.0:.4f}s, seed={_seed}).', flush=True)\n"
        "        for request in input_requests:\n"
        "            await asyncio.sleep(float(_rng.exponential(poisson_lambda / 1000.0)))\n"
        "            yield request\n"
        "        return\n"
        "    # if burst using the burst pattern\n    if burst:\n"
    )
    s = s.replace(anchor, patch)
    open(p, "w").write(s)
PYEOF
  mkdir -p benchmarks/dataset/trace
  ln -sfn ../../../traces/deepresearch_training.json benchmarks/dataset/trace/deepresearch_training.json
  [[ -s benchmarks/dataset/trace/deepresearch_training.json ]] || die "deepresearch training trace link is broken"
}

server_args() {
  # 0.9 (vLLM default) x 40 GB / 80 GB = 0.45 of an 80 GB card.
  if [[ "${MATCH_40GB}" == 1 ]]; then
    export EXTRA_SERVER_ARGS="--gpu-memory-utilization 0.45"
    log "MATCH_40GB=1: limiting vLLM to 45% of GPU memory to mimic a 40 GB A100"
  else
    export EXTRA_SERVER_ARGS=""
  fi
}

stage_setup() {
  preflight
  if ! command -v uv >/dev/null; then
    log "Installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
  if [[ ! -d "$WORK/.git" ]]; then
    log "Cloning JITServe"
    git clone "$REPO_URL" "$WORK"
  fi
  cd "$WORK"
  git fetch -q origin
  git checkout -q "$COMMIT"
  log "JITServe at $(git log --oneline -1)"
  patch_scripts
  if [[ -x .venv/bin/python ]] && .venv/bin/python -c "import vllm, jitserve" 2>/dev/null; then
    log "venv already built, skipping setup_vllm.sh"
  else
    log "Building venv (vendored vLLM + JITServe)"
    bash scripts/setup_vllm.sh
  fi
  activate
  # vLLM 0.6.3 needs numpy<2, but unpinned deps now resolve to pyarrow>=20 / pandas>=3,
  # which need numpy 2, so benchmark_scheduler.py dies on `import datasets` and only the
  # DeepResearch client sends load. matplotlib/seaborn are needed by figure/ but unlisted.
  log "Pinning numpy-1.x-compatible pyarrow/pandas; adding plotting deps"
  uv pip install -q "numpy<2" "pyarrow<20" "pandas<3" matplotlib seaborn
  python benchmark/benchmark_scheduler.py --help >/dev/null || die "LMSYS/ToT client does not import"
  python benchmark/benchmark_scheduler_deepresearch.py --help >/dev/null || die "DeepResearch client does not import"
  python -c "import jitserve.server, figure.e2e.plot_tokengpt_timeline, figure.ablation.plot_slosserve" \
    || die "server or plotting modules do not import"
  if [[ -f assets/qrf/qrf_model/0_qrf_lmsys_chat_llama3_8b.pkl ]]; then
    log "QRF predictor already present"
  else
    log "Downloading QRF length predictor"
    python assets/download_qrf.py
    [[ -f assets/qrf/qrf_model/0_qrf_lmsys_chat_llama3_8b.pkl ]] || die "QRF download incomplete"
  fi
  [[ "$LLAMA_REPO" == meta-llama/* ]] && hf_check
  fetch_model "$LLAMA_REPO" "$MODEL"
  [[ -f "$MODEL/model-00004-of-00004.safetensors" ]] || die "model download incomplete in $MODEL"
  log "Setup done. Next: bash $0 quick"
}

plots() {
  activate
  [[ -d batch_result/e2e-timeline ]] && { python -m figure.e2e.plot_tokengpt_timeline; python -m figure.e2e.plot_requestgpt_timeline; }
  [[ -d batch_result/e2e-oracle ]] && python -m figure.e2e.plot_oracle || true
  [[ -d batch_result/e2e-throughput ]] && python -m figure.e2e.plot_throughput || true
  [[ -d batch_result/ablation-slo ]] && python -m figure.ablation.plot_slosserve || true
  log "Figures written under $WORK/figure/"
}

stage_quick() {
  preflight; activate; server_args
  log "open-file limit: $(ulimit -n)"
  # TIMELINE_POLICIES / RPS_POLICIES restrict which systems run (default: all five).
  log "Fig 11/12: 20-min timeline (${TIMELINE_POLICIES:-all 5 systems}, ~30 min each)"
  POLICIES="${TIMELINE_POLICIES:-}" NUM_PROMPTS=7200 bash scripts/e2e/benchmark_timeline.sh
  log "Fig 15 at RPS 6 (${RPS_POLICIES:-all 5 systems}, ~15 min each)"
  POLICIES="${RPS_POLICIES:-}" RATES=6.0 bash scripts/e2e/benchmark_rps.sh
  plots
}

stage_full() {
  preflight; activate; server_args
  log "Fig 11/12: paper-length timeline (13000 prompts)"
  bash scripts/e2e/benchmark_timeline.sh
  log "Fig 15: full RPS sweep 4.0-6.5"
  bash scripts/e2e/benchmark_rps.sh
  log "Fig 13: oracle"
  bash scripts/e2e/benchmark_oracle.sh
  log "Fig 14: throughput"
  bash scripts/e2e/benchmark_throughput.sh
  log "Fig 21: SLOs-Serve ablation"
  bash scripts/ablation/benchmark_slosserve.sh
  plots
}

stage_ablate() {
  preflight; activate; server_args
  [[ -f traces/lmsys_num_prompts_3000_request_ratio_1.0_1.0_1.0.json ]] \
    || die "run quick first: the ablation reuses its RPS-6 trace so results are comparable"
  # name|policy|server flags|env. Notes on the flags (jitserve/server.py, request_analyzer/graph_context.py):
  #  - --disable-graph-matching alone is a no-op for deadlines: stage ratios are still computed
  #    while --graph-matching-mode is "online", so "none" is the real off switch. "none" still
  #    splits an agent's deadline across stages, using a fixed default pattern.
  #  - --use-total-deadline gives every stage the whole agent deadline (no per-stage split).
  #  - --disable-prediction is what the repo's oracle run uses, so "no prediction" here is
  #    --use-default-length (every request predicted at 1024 tokens, no QRF calls).
  #  - "none" uses a per-stage default share that is not cumulative and ignores the ToT stage,
  #    so later-stage agent requests can look already late; it is harsher than "no matching".
  #    no_matching keeps online mode but forces "no match found" (JITSERVE_NO_MATCH, see
  #    patch_scripts), i.e. the cumulative default pattern: the clean graph-matching ablation.
  local variants=(
    "full|jitserve|"
    "no_graph_matching|jitserve|--graph-matching-mode none"
    "no_stage_deadlines|jitserve|--use-total-deadline"
    "no_length_prediction|jitserve|--use-default-length --disable-online-refinement"
    "no_online_refinement|jitserve|--disable-online-refinement"
    "ltr_repeat|ltr|"
    "no_matching|jitserve||JITSERVE_NO_MATCH=1"
  )
  grep -q JITSERVE_NO_MATCH jitserve/request_analyzer/graph_context.py \
    || die "graph_context.py lacks the JITSERVE_NO_MATCH hook; rerun setup"
  local only="${ABLATIONS:-}" v name policy flags envs
  for v in "${variants[@]}"; do
    IFS='|' read -r name policy flags envs <<<"$v"
    [[ -z "$only" || " $only " == *" $name "* ]] || continue
    log "Ablation $name: policy=$policy flags='${flags}' env='${envs}'"
    env $envs OUTPUT_DIR="batch_result/ablation-features/$name" POLICIES="$policy" \
      EXTRA_SERVER_ARGS="${EXTRA_SERVER_ARGS} ${flags}" RATES=6.0 bash scripts/e2e/benchmark_rps.sh
  done
  log "Ablations done"
}

stage_repeat() {
  # Second runs of the results that rested on a single run: the 20-min timeline
  # (JITServe vs LTR, where the tie disagrees with the paper) and the no_matching
  # ablation (hit by server disconnects). Same traces; writes under batch_result/repeat/.
  preflight; activate; patch_scripts; server_args
  grep -q 'OUTPUT_DIR:-batch_result/e2e-timeline' scripts/e2e/benchmark_timeline.sh \
    || die "timeline script lacks the OUTPUT_DIR override"
  [[ -f traces/lmsys_num_prompts_7200_request_ratio_1.0_1.0_1.0.json && \
     -f traces/lmsys_num_prompts_3000_request_ratio_1.0_1.0_1.0.json ]] || die "run quick first"
  log "Repeat: 20-min timeline, JITServe + LTR"
  OUTPUT_DIR=batch_result/repeat/e2e-timeline POLICIES="jitserve ltr" NUM_PROMPTS=7200 \
    bash scripts/e2e/benchmark_timeline.sh
  log "Repeat: no_matching ablation"
  JITSERVE_NO_MATCH=1 OUTPUT_DIR=batch_result/repeat/no_matching POLICIES=jitserve RATES=6.0 \
    bash scripts/e2e/benchmark_rps.sh
  log "Repeats done"
}

stage_followup() {
  # Checks raised after the ablation:
  #  1. JITServe vs LTR at 6 req/s on a reshuffled 3,000-request trace: is JITServe's ToT
  #     advantage specific to the first trace's arrival order? (LTR wins ToT on the timeline
  #     trace.) create_trace.py reshuffles the same request pool, so only the order changes.
  #  2. A second no_stage_deadlines run (the ToT-only metric is noisy).
  #  3. JITServe vs LTR at 4.5 req/s on the original trace (everything else is deep overload).
  # Logs CPU use throughout, and saves the environment for the record.
  preflight; activate; patch_scripts; server_args
  local t=traces/lmsys_num_prompts_3000_request_ratio_1.0_1.0_1.0.json
  [[ -f "$t" ]] || die "run quick first"
  mkdir -p batch_result/followup
  { echo "## pip freeze"; uv pip freeze 2>/dev/null || pip freeze
    echo "## git"; git rev-parse HEAD; git status --short; git diff
    echo "## lscpu"; lscpu; echo "## nvidia-smi"; nvidia-smi
    echo "## qrf"; sha256sum assets/qrf/qrf_model/*.pkl; } > batch_result/followup/environment.txt 2>&1
  # Global, not local: the EXIT trap runs after this function returns. Kill top itself (not
  # the pipeline's last process), or it keeps the tee pipe and the tmux session open.
  top -b -d 15 -w 250 > >(grep --line-buffered -E '^top|^%Cpu|python' > batch_result/followup/cpu_top.log) &
  FOLLOWUP_TOP_PID=$!
  FOLLOWUP_TRACE=$t
  trap 'kill "${FOLLOWUP_TOP_PID:-}" 2>/dev/null; [[ -f "${FOLLOWUP_TRACE:-}.orig" ]] && mv -f "$FOLLOWUP_TRACE.orig" "$FOLLOWUP_TRACE"' EXIT

  log "Follow-up 1: JITServe + LTR at 6 req/s on a fresh 3,000-request trace"
  mv "$t" "$t.orig"
  OUTPUT_DIR=batch_result/followup/fresh_trace POLICIES="jitserve ltr" RATES=6.0 \
    bash scripts/e2e/benchmark_rps.sh
  cp "$t" batch_result/followup/fresh_trace/trace_3000.json
  mv -f "$t.orig" "$t"
  cmp -s "$t" batch_result/followup/fresh_trace/trace_3000.json && die "fresh trace is identical to the original"

  log "Follow-up 2: no_stage_deadlines, second run"
  OUTPUT_DIR=batch_result/followup/no_stage_deadlines POLICIES=jitserve RATES=6.0 \
    EXTRA_SERVER_ARGS="${EXTRA_SERVER_ARGS} --use-total-deadline" bash scripts/e2e/benchmark_rps.sh

  log "Follow-up 3: JITServe + LTR at 4.5 req/s"
  OUTPUT_DIR=batch_result/followup/rps_4.5 POLICIES="jitserve ltr" RATES=4.5 \
    bash scripts/e2e/benchmark_rps.sh
  kill "$FOLLOWUP_TOP_PID" 2>/dev/null || true
  log "Follow-ups done"
}

stage_diag() {
  # Why does JITServe lose Tree-of-Thought on the long stream (20-min timeline)?
  # Every run here is the long stream on the same 7,200-request trace as before, with the
  # policy trace on (see patch_scripts), so each request's predicted length, deadline, wait
  # and expected reward can be read back. DIAG="name ..." runs a subset, in this order:
  #   jitserve, ltr          baseline pair on this box
  #   cap256                 predicted length capped at max_tokens (256 for ToT calls)
  #   penalty1               reward exponent 1 instead of 100: does JITServe stop writing off
  #                          requests it predicts will be late?
  #   tot_max                ToT stage time = max of its parallel calls, not their sum
  #   no_matching, no_stage_deadlines, no_length_prediction   feature-off runs (as in ablate)
  #   jitserve_r2, ltr_r2, cap256_r2   second runs of the key three (ToT is noisy)
  #   jitserve_warm          plain JITServe with the QRF server (and its prompt cache) left warm by
  #                          earlier runs: the first jitserve run started it cold (39% of requests
  #                          scored with the 1024 fallback vs ~18% in later runs)
  #   cap256_tot_max         both remaining-work fixes together
  #   oracle                 the repo's oracle (--disable-prediction: true output lengths)
  preflight; activate; patch_scripts; server_args
  grep -q JITSERVE_CAP_MAXTOK jitserve/scheduler/policy.py || die "policy.py lacks the trace hooks"
  [[ -f traces/lmsys_num_prompts_7200_request_ratio_1.0_1.0_1.0.json ]] \
    || die "copy the saved 7,200-request trace into traces/ first (same trace as the earlier runs)"
  mkdir -p batch_result/diag
  { echo "## pip freeze"; uv pip freeze 2>/dev/null || pip freeze
    echo "## git"; git rev-parse HEAD; git status --short; git diff
    echo "## nvidia-smi"; nvidia-smi
    echo "## trace sha"; sha256sum traces/lmsys_num_prompts_7200_request_ratio_1.0_1.0_1.0.json
  } > batch_result/diag/environment.txt 2>&1
  local variants=(
    "jitserve|jitserve||"
    "ltr|ltr||"
    "cap256|jitserve||JITSERVE_CAP_MAXTOK=1"
    "penalty1|jitserve||JITSERVE_PENALTY=1"
    "tot_max|jitserve||JITSERVE_TOT_MAX=1"
    "no_matching|jitserve||JITSERVE_NO_MATCH=1"
    "no_stage_deadlines|jitserve|--use-total-deadline|"
    "no_length_prediction|jitserve|--use-default-length --disable-online-refinement|"
    "jitserve_r2|jitserve||"
    "ltr_r2|ltr||"
    "cap256_r2|jitserve||JITSERVE_CAP_MAXTOK=1"
    "jitserve_warm|jitserve||"
    "cap256_tot_max|jitserve||JITSERVE_CAP_MAXTOK=1 JITSERVE_TOT_MAX=1"
    "oracle|oracle||"
  )
  local only="${DIAG:-}" v name policy flags envs out
  for v in "${variants[@]}"; do
    IFS='|' read -r name policy flags envs <<<"$v"
    [[ -z "$only" || " $only " == *" $name "* ]] || continue
    out="batch_result/diag/$name"
    mkdir -p "$out"; rm -f "$out/policy_trace.csv"
    log "Diag $name: policy=$policy flags='${flags}' env='${envs}'"
    env $envs JITSERVE_TRACE="$WORK/$out/policy_trace.csv" OUTPUT_DIR="$out" POLICIES="$policy" \
      NUM_PROMPTS=7200 EXTRA_SERVER_ARGS="${EXTRA_SERVER_ARGS} ${flags}" \
      bash scripts/e2e/benchmark_timeline.sh
    log "Diag $name done: $(wc -l < "$out/policy_trace.csv" 2>/dev/null || echo 0) trace rows"
  done
  log "Diag runs done"
}

stage_workloads() {
  # No-max_tokens feature ablations across 3 arrival patterns on the same 3,000-request trace:
  #   bursty  (BurstGPT real trace, CV ~ 1.53)
  #   poisson (true exponential inter-arrivals, CV ~ 1.00, fixed seed=42)
  #   uniform (constant spacing, CV = 0.00)
  # Variants (ZERO use of max_tokens):
  #   jitserve              stock JITServe (QRF q=0.95, graph matching, stage deadlines, sum peers)
  #   tot_max               parallel peer aggregation sum -> max
  #   qrf_q50               QRF confidence quantile 0.95 -> 0.50 (median)
  #   qrf_q50_tot_max       both realistic no-max_tokens improvements combined
  #   no_length_prediction  constant 1024 length (--use-default-length --disable-online-refinement)
  #   no_stage_deadlines    total agent deadline instead of per-stage split (--use-total-deadline)
  #   no_matching           graph matching forced to no-match (JITSERVE_NO_MATCH=1)
  #   ltr                   length-aware baseline (QRF q=0.95)
  preflight; activate; patch_scripts; server_args
  grep -q JITSERVE_ARRIVAL_MODE benchmark/trace/client.py || die "client.py lacks arrival-mode hook"
  local t=traces/lmsys_num_prompts_3000_request_ratio_1.0_1.0_1.0.json
  [[ -f "$t" ]] || die "copy the saved 3,000-request trace into $t first"
  mkdir -p batch_result/workloads
  { echo "## pip freeze"; uv pip freeze 2>/dev/null || pip freeze
    echo "## git"; git rev-parse HEAD; git status --short; git diff
    echo "## nvidia-smi"; nvidia-smi
    echo "## trace sha"; sha256sum "$t"
  } > batch_result/workloads/environment.txt 2>&1

  # Profile QRF quantile calibration on the 3,000-request trace (no GPU needed, ~10s)
  if [[ ! -s batch_result/workloads/qrf_profile.json ]]; then
    log "Profiling QRF quantile predictions across q={0.25, 0.50, 0.75, 0.90, 0.95}"
    python3 - "$t" batch_result/workloads/qrf_profile.json <<'PYEOF'
import json, sys, numpy as np
from jitserve.request_analyzer.prediction import (
    load_model, LengthDistribution, DEFAULT_MODEL_PATH, DEFAULT_TOKENIZER_PATH
)
trace = json.load(open(sys.argv[1]))
model, vec = load_model(DEFAULT_MODEL_PATH, DEFAULT_TOKENIZER_PATH)
prompts = [r["prompt"] for r in trace]
dist = LengthDistribution(vec, model, quantile=0.95, cache_size=len(prompts) + 100)
# Warm all prompts in batches of 256
for i in range(0, len(prompts), 256):
    dist._samples(prompts[i:i+256])
samples = [dist._cache[p] for p in prompts]
type_names = {0: "Latency", 1: "Throughput", 2: "ToT"}
out = {"n_prompts": len(trace), "by_type": {}}
for tid, tname in type_names.items():
    idxs = [i for i, r in enumerate(trace) if r.get("request_type") == tid]
    actuals = np.array([trace[i]["output_len"] for i in idxs], dtype=float)
    entry = {
        "n": len(idxs),
        "trace_output_len_mean": round(float(actuals.mean()), 2),
        "trace_output_len_median": round(float(np.median(actuals)), 2),
        "trace_output_len_p95": round(float(np.quantile(actuals, 0.95)), 2),
        "quantiles": {}
    }
    for q in (0.25, 0.50, 0.75, 0.90, 0.95):
        preds = np.array([int(np.quantile(samples[i], q)) for i in idxs], dtype=float)
        entry["quantiles"][f"{q:.2f}"] = {
            "pred_mean": round(float(preds.mean()), 2),
            "pred_median": round(float(np.median(preds)), 2),
            "pred_p90": round(float(np.quantile(preds, 0.90)), 2),
            "pct_over_256": round(float((preds > 256).mean() * 100), 1),
            "pct_ge_1024": round(float((preds >= 1024).mean() * 100), 1),
            "mae_vs_trace": round(float(np.abs(preds - actuals).mean()), 2),
        }
    out["by_type"][tname] = entry
with open(sys.argv[2], "w") as f:
    json.dump(out, f, indent=2)
print("Saved QRF profile:", json.dumps(out["by_type"]["ToT"], indent=2))
PYEOF
  fi

  # Pre-start two clean QRF prediction servers (q=0.95 on 65433, q=0.50 on 65434)
  pkill -f "jitserve.request_analyzer.prediction" 2>/dev/null || true
  sleep 2
  log "Starting QRF prediction servers: q=0.95 (port 65433) and q=0.50 (port 65434)"
  python3 -m jitserve.request_analyzer.prediction --port 65433 --quantile 0.95 > batch_result/workloads/qrf_95.log 2>&1 &
  WORKLOADS_QRF95_PID=$!
  python3 -m jitserve.request_analyzer.prediction --port 65434 --quantile 0.50 > batch_result/workloads/qrf_50.log 2>&1 &
  WORKLOADS_QRF50_PID=$!
  trap 'kill "${WORKLOADS_QRF95_PID:-}" "${WORKLOADS_QRF50_PID:-}" 2>/dev/null || true' EXIT

  python3 - "$t" <<'PYEOF'
import json, sys, time
from jitserve.request_analyzer.prediction import PredictionClient
clients = [PredictionClient(port=65433), PredictionClient(port=65434)]
deadline = time.time() + 180
while not all(c.is_alive() for c in clients):
    if time.time() > deadline:
        raise RuntimeError("QRF prediction servers did not start in time")
    time.sleep(2)
# Warm both servers on all chat-formatted trace prompts so no run hits cold-start timeouts
import os as _os, sys as _sys
_sys.path.insert(0, "benchmark")
from trace.client import get_prompt_format_func
fmt = get_prompt_format_func(_os.environ.get("MODEL", "Llama-3.1-8B-Instruct"))
raw = [r["prompt"] for r in json.load(open(sys.argv[1]))]
formatted = [fmt(x) for x in raw]
for port, c in zip((65433, 65434), clients):
    tot_n, tot_s = 0, 0
    for i in range(0, len(formatted), 128):
        res = c.predict(formatted[i:i+128])
        assert res and len(res) == len(formatted[i:i+128]), f"QRF warmup failed on port {port}"
        tot_n += len(res); tot_s += sum(res)
    print(f"QRF port {port} ready & warmed on {tot_n} chat prompts (mean={tot_s/tot_n:.1f})", flush=True)
PYEOF

  local modes=(${WORKLOAD_MODES:-bursty poisson uniform})
  local variants=(
    "jitserve|jitserve|--prediction-port 65433|"
    "tot_max|jitserve|--prediction-port 65433|JITSERVE_TOT_MAX=1"
    "qrf_q50|jitserve|--prediction-port 65434|"
    "qrf_q50_tot_max|jitserve|--prediction-port 65434|JITSERVE_TOT_MAX=1"
    "no_length_prediction|jitserve|--use-default-length --disable-online-refinement|"
    "no_stage_deadlines|jitserve|--prediction-port 65433 --use-total-deadline|"
    "no_matching|jitserve|--prediction-port 65433|JITSERVE_NO_MATCH=1"
    "ltr|ltr|--prediction-port 65433|"
  )
  local only="${WORKLOAD_VARIANTS:-}" mode v name policy flags envs out logf
  for mode in "${modes[@]}"; do
    for v in "${variants[@]}"; do
      IFS='|' read -r name policy flags envs <<<"$v"
      [[ -z "$only" || " $only " == *" $name "* ]] || continue
      out="batch_result/workloads/$mode/$name"
      logf="$out/scheduler_${policy}_6.0_32_100.log"
      if [[ -f "$logf" ]] && grep -q "Weighted Gpt" "$logf"; then
        log "Workloads $mode/$name already complete, skipping"
        continue
      fi
      mkdir -p "$out"; rm -f "$out/policy_trace.csv"
      log "Workloads $mode/$name: policy=$policy flags='${flags}' env='${envs}'"
      env $envs JITSERVE_ARRIVAL_MODE="$mode" JITSERVE_TRACE="$WORK/$out/policy_trace.csv" \
        OUTPUT_DIR="$out" POLICIES="$policy" RATES=6.0 \
        EXTRA_SERVER_ARGS="${EXTRA_SERVER_ARGS} ${flags}" \
        bash scripts/e2e/benchmark_rps.sh
      log "Workloads $mode/$name done: $(wc -l < "$out/policy_trace.csv" 2>/dev/null || echo 0) trace rows"
    done
  done
  log "All workload runs done"
}

stage_multi() {
  preflight; activate
  local n
  n=$(nvidia-smi -L | wc -l)
  (( n >= 4 )) || die "Fig 18 needs 4 GPUs (2 replicas x TP=2); found $n"
  nvidia-smi topo -m | grep -q NV || echo "WARNING: no NVLink detected; TP=2 traffic will go over PCIe, unlike the paper."
  log "Downloading $QWEN14 into the HF cache (the multi-replica script uses the hub id)"
  python -c "from huggingface_hub import snapshot_download as d; d('$QWEN14', allow_patterns=['*.json','*.safetensors','tokenizer*'])"
  bash scripts/e2e/benchmark_multi_replica.sh
}

stage_pack() {
  cd "$WORK"
  local out="$HOME/jitserve_results_$(date +%Y%m%d_%H%M).tar.gz"
  tar czf "$out" --exclude='*.py' --exclude='__pycache__' batch_result figure
  log "Packed $out  (copy back with: scp <host>:$out .)"
}

case "${1:-}" in
  setup) stage_setup ;;
  quick) stage_quick ;;
  full)  stage_full ;;
  multi) stage_multi ;;
  ablate) stage_ablate ;;
  repeat) stage_repeat ;;
  followup) stage_followup ;;
  diag)  stage_diag ;;
  workloads) stage_workloads ;;
  plots) plots ;;
  pack)  stage_pack ;;
  *) sed -n '2,29p' "$0"; exit 1 ;;
esac
