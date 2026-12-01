# /// script
# dependencies = ["matplotlib"]
# ///
"""Plot the JITServe reproduction results from the raw benchmark logs.

Fig A: token goodput per 60 s window (LMSYS/ToT client + DeepResearch client),
       20-minute timeline run, smoothed over 3 windows, all 5 systems.
Fig B: whole-run weighted token goodput at 6 req/s (Fig 15 point), both runs.
Fig C: feature ablation (JITServe with one feature off) on the RPS-6 trace, if present.

Usage: uv run plot_results.py <batch_result dir> <out dir>
"""
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt

SYSTEMS = [("jitserve", "JITServe"), ("ltr", "LTR"), ("fcfs", "Sarathi-Serve"),
           ("autellix", "Autellix"), ("vllm", "vLLM")]
COLORS = {"jitserve": "#2a6fdb", "ltr": "#e8871e", "fcfs": "#c23b3b",
          "autellix": "#7b4fb8", "vllm": "#3a9a5b"}


def read(path):
    return Path(path).read_text(errors="replace").replace("\r", "\n")


def window_table(text, column):
    """Return {window_start_s: value} from the 'Time Window Token Goodput' table."""
    m = re.search(r"=+ Time Window Token Goodput =+\n(.*?)(?:\n=+|\Z)", text, re.S)
    if not m:
        return {}
    lines = [l.split() for l in m.group(1).splitlines() if l.strip()]
    header = next(l for l in lines if l[0] == "Window(s)")
    idx = header.index(column)
    out = {}
    for l in lines:
        if re.match(r"^\d", l[0]) and len(l) > idx:
            out[float(l[0])] = float(l[idx])
    return out


def weighted_total(text):
    m = re.search(r"^Total\s+[\d.]+\s+[\d.]+\s+([\d.]+)\s*$", text, re.M)
    return float(m.group(1)) if m else 0.0


def dr_goodput(text):
    m = re.search(r"SLO Token Goodput\s+([\d.]+)", text)
    return float(m.group(1)) if m else 0.0


def type_row(text, kind):
    """Weighted goodput for one request type from the 'Weighted Gpt' table."""
    rows = re.findall(rf"^{kind}\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", text, re.M)
    return float(rows[0][2]) if rows else 0.0


def on_time_tokens(text, kind):
    """SLO-met weighted tokens for one request type: per-second goodput x run duration."""
    m = re.search(r"^Duration \(seconds\)\s+([\d.]+)", text, re.M)
    return type_row(text, kind) * float(m.group(1)) if m else 0.0


ABLATIONS = [("full", "JITServe, everything on"),
             ("no_online_refinement", "− re-guessing length every 50 tokens"),
             ("no_length_prediction", "− length guessing"),
             ("no_matching", "− graph matching"),
             ("no_stage_deadlines", "− per-step deadlines"),
             ("ltr_repeat", "LTR, for reference")]
# Configurations with a second run on the same trace (the Fig 15 run, repeat or followup stage).
EXTRA_RUNS = {"full": "e2e-rps/scheduler_jitserve_6.0_32_100.log",
              "ltr_repeat": "e2e-rps/scheduler_ltr_6.0_32_100.log",
              "no_matching": "repeat/no_matching/scheduler_jitserve_6.0_32_100.log",
              "no_stage_deadlines": "followup/no_stage_deadlines/scheduler_jitserve_6.0_32_100.log"}


def plot_ablation(root, out):
    """On-time work with one JITServe feature off at a time, overall and for ToT jobs."""
    ab = root / "ablation-features"
    rows = []
    for key, label in ABLATIONS:
        logs = sorted((ab / key).glob("scheduler_*.log")) if (ab / key).is_dir() else []
        if key in EXTRA_RUNS and (root / EXTRA_RUNS[key]).exists():
            logs.append(root / EXTRA_RUNS[key])
        if logs:
            texts = [read(l) for l in logs]
            rows.append((label, {k: [on_time_tokens(t, k) for t in texts] for k in ("Total", "Collective")}))
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    ys = list(range(len(rows)))
    for ax, kind, title, unit, div in [(axes[0], "Total", "All requests", "M", 1e6),
                                       (axes[1], "Collective", "Tree-of-Thoughts agent jobs only", "k", 1e3)]:
        runs = [[v / div for v in r[1][kind]] for r in rows]
        vals = [sum(v) / len(v) for v in runs]
        base = vals[0]
        colors = ["#2a6fdb" if i == 0 else ("#e8871e" if r[0].startswith("LTR") else "#8aa9d6")
                  for i, r in enumerate(rows)]
        ax.barh(ys, vals, color=colors, height=0.62, edgecolor="white", linewidth=2)
        for y, v, rr in zip(ys, vals, runs):
            if len(rr) > 1:
                ax.errorbar(v, y, xerr=[[v - min(rr)], [max(rr) - v]], fmt="none", ecolor="0.1",
                            elinewidth=1.3, capsize=5, capthick=1.3)
            pct = "" if y == 0 else f"  ({(v / base - 1) * 100:+.0f}%)"
            num = f"{v:.2f}{unit}" if unit == "M" else f"{v:.0f}{unit}"
            ax.text(max(rr + [v]) + max(max(r) for r in runs) * 0.02, y, f"{num}{pct}", va="center", fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(f"On-time work (tokens, {'millions' if unit == 'M' else 'thousands'})")
        ax.set_xlim(0, max(max(r) for r in runs) * 1.4)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.25)
    axes[0].set_yticks(ys, [r[0] for r in rows])
    axes[0].invert_yaxis()
    fig.suptitle("Turning off one JITServe feature at a time (short burst, 6/s, same requests every run)",
                 fontsize=11.5)
    fig.text(0.5, 0.005, "Error bars: lowest to highest of 2 runs, where run twice. Others ran once.",
             ha="center", fontsize=8, color="0.35")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "ablation.png", dpi=150)


# JITServe vs LTR in every setting where both ran: (label, [(jitserve log, ltr log), ...]).
SETTINGS = [
    ("Short burst\n(6/s)", [("e2e-rps/scheduler_jitserve_6.0_32_100.log", "e2e-rps/scheduler_ltr_6.0_32_100.log"),
                            ("ablation-features/full/scheduler_jitserve_6.0_32_100.log",
                             "ablation-features/ltr_repeat/scheduler_ltr_6.0_32_100.log")]),
    ("Same requests,\nreshuffled (6/s)", [("followup/fresh_trace/scheduler_jitserve_6.0_32_100.log",
                                           "followup/fresh_trace/scheduler_ltr_6.0_32_100.log")]),
    ("Lighter load\n(4.5/s)", [("followup/rps_4.5/scheduler_jitserve_4.5_32_100.log",
                                "followup/rps_4.5/scheduler_ltr_4.5_32_100.log")]),
    ("Long stream\n(20 min)", [(f"e2e-timeline/Llama-3.1-8B-Instruct/scheduler_{p}_6.0_32_100.log"
                                for p in ("jitserve", "ltr")),
                               (f"repeat/e2e-timeline/Llama-3.1-8B-Instruct/scheduler_{p}_6.0_32_100.log"
                                for p in ("jitserve", "ltr"))]),
]


def plot_jit_vs_ltr(root, out):
    """JITServe's on-time work divided by LTR's, overall vs Tree-of-Thoughts only."""
    settings = []
    for label, pairs in SETTINGS:
        pairs = [tuple(p) for p in pairs]
        if not all((root / j).exists() and (root / l).exists() for j, l in pairs):
            return
        ratios, runs = {}, {}
        for kind in ("Total", "Collective"):
            js = [on_time_tokens(read(root / a), kind) for a, _ in pairs]
            ls = [on_time_tokens(read(root / b), kind) for _, b in pairs]
            ratios[kind] = sum(js) / sum(ls)
            runs[kind] = [j / l for j, l in zip(js, ls)]
        settings.append((label + ("" if len(pairs) > 1 else "\n1 run"), ratios, runs))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    xs = list(range(len(settings)))
    top = max(v for _, _, r in settings for k in r for v in r[k]) * 1.18
    for ax, kind, title in [(axes[0], "Total", "All requests"),
                            (axes[1], "Collective", "Tree-of-Thoughts agent jobs only")]:
        vals = [r[kind] for _, r, _ in settings]
        colors = ["#2a6fdb" if v >= 1 else "#e8871e" for v in vals]
        ax.bar(xs, vals, width=0.55, color=colors, edgecolor="white", linewidth=2, zorder=2)
        ax.axhline(1, color="0.25", lw=1.2, ls="--", zorder=3)
        for x, v, (_, _, runs) in zip(xs, vals, settings):
            if len(runs[kind]) > 1:
                lo, hi = min(runs[kind]), max(runs[kind])
                ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor="0.1",
                            elinewidth=1.4, capsize=7, capthick=1.4, zorder=4)
        for x, v, (_, _, runs) in zip(xs, vals, settings):
            y = max([v] + runs[kind]) + 0.05
            if 0.85 < y < 1.12:  # would sit on the tie line: put it inside the bar instead
                ax.text(x, min([v] + runs[kind]) - 0.06, f"{v:.2f}×", ha="center", va="top", fontsize=10, color="white")
            else:
                ax.text(x, y, f"{v:.2f}×", ha="center", va="bottom", fontsize=10, color="0.1")
        ax.set_xticks(xs, [s for s, _, _ in settings], fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, top)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("JITServe's on-time work ÷ LTR's\n(dashed line = tie)")
    fig.suptitle("JITServe beats LTR overall every time, but on agent jobs its lead swings widely and once reverses",
                 fontsize=12)
    fig.text(0.5, 0.005, "On-time work = SLO-met tokens over the whole run. Bars: average of 2 runs where run twice; "
             "error bars: lowest to highest run. \"1 run\" settings have no error bar.",
             ha="center", fontsize=8, color="0.35")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "jitserve_vs_ltr.png", dpi=150)


def main(root, out):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tl = root / "e2e-timeline" / "Llama-3.1-8B-Instruct"

    # Fig A: timeline
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for key, name in SYSTEMS:
        norm = window_table(read(tl / f"scheduler_{key}_6.0_32_100.log"), "Total")
        deep = window_table(read(tl / f"deepresearch_{key}_6.0_32_100.log"), "DeepResearch")
        ts = sorted(set(norm) | set(deep))
        ys = [norm.get(t, 0) + deep.get(t, 0) for t in ts]
        sm = [sum(ys[max(0, i - 2):i + 1]) / len(ys[max(0, i - 2):i + 1]) for i in range(len(ys))]
        ax.plot([t / 60 for t in ts], sm, label=name, color=COLORS[key], lw=1.8)
    ax.axvline(20, color="0.4", ls=":", lw=1)
    ax.text(20.3, ax.get_ylim()[1] * 0.95, "arrivals stop", fontsize=9, color="0.3", va="top")
    ax.set_xlabel("Time (minutes)")
    ax.set_ylabel("Token goodput (tokens/s)")
    ax.set_title("Llama-3.1-8B-Instruct, 1× A100 40GB, 6 req/s, 20-min arrivals (3-min moving avg)",
                 fontsize=10)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout()
    fig.savefig(out / "timeline_token_goodput.png", dpi=150)

    # Fig B: bars, whole-run weighted goodput (LMSYS/ToT + DeepResearch)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    width = 0.38
    for j, (sub, label, hatch) in enumerate([(tl, "20-min timeline (6,960 req)", ""),
                                             (root / "e2e-rps", "RPS sweep point (3,000 req)", "//")]):
        vals = []
        for key, _ in SYSTEMS:
            vals.append(weighted_total(read(sub / f"scheduler_{key}_6.0_32_100.log"))
                        + dr_goodput(read(sub / f"deepresearch_{key}_6.0_32_100.log")))
        xs = [i + (j - 0.5) * width for i in range(len(SYSTEMS))]
        bars = ax.bar(xs, vals, width, label=label, hatch=hatch,
                      color=[COLORS[k] for k, _ in SYSTEMS], edgecolor="white")
        for x, v in zip(xs, vals):
            ax.text(x, v + 30, f"{v:,.0f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(SYSTEMS)), [n for _, n in SYSTEMS])
    ax.set_ylabel("Token goodput (tokens/s)")
    ax.set_title("Whole-run token goodput at 6 req/s (left: timeline, right: RPS point)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "goodput_bars.png", dpi=150)

    plot_ablation(root, out)
    plot_jit_vs_ltr(root, out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
