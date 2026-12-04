#!/usr/bin/env python3
"""Analyze the 3-workload (bursty / poisson / uniform) x no-max_tokens ablation matrix.

Reads results/workloads/<mode>/<variant>/scheduler_*_6.0_32_100.log and policy_trace.csv,
prints per-workload tables, feature-importance rankings, and QRF calibration stats.
"""
import csv
import json
import os
import re
import statistics
import sys
from collections import defaultdict

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workloads")
MODES = ["bursty", "poisson", "uniform"]
VARIANTS = [
    ("jitserve", "jitserve", "Stock JITServe (q=0.95)"),
    ("tot_max", "jitserve", "+ parallel max()"),
    ("qrf_q50", "jitserve", "+ QRF q=0.50 (median)"),
    ("qrf_q50_tot_max", "jitserve", "+ QRF q=0.50 + max()"),
    ("no_length_prediction", "jitserve", "- length prediction"),
    ("no_stage_deadlines", "jitserve", "- stage deadlines"),
    ("no_matching", "jitserve", "- graph matching"),
    ("ltr", "ltr", "LTR baseline"),
]


def parse_scheduler_log(path):
    text = open(path).read()
    m_dur = re.search(r"^Duration \(seconds\)\s+([\d.]+)", text, re.M)
    dur = float(m_dur.group(1)) if m_dur else 0.0
    out = {"duration": dur}
    for kind in ("Latency", "Throughput", "Collective", "Total"):
        rows = re.findall(rf"^{kind}\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", text, re.M)
        gpt = float(rows[0][2]) if rows else 0.0
        out[f"{kind}_gpt"] = gpt
        out[f"{kind}_tok"] = gpt * dur
    m_slo = re.search(r"^SLO Attainment Rate\s+([\d.]+)", text, re.M)
    if m_slo:
        out["slo_rate"] = float(m_slo.group(1))
    return out


def parse_trace_summary(path):
    if not os.path.exists(path):
        return {}
    # Row formats from reproduce_jitserve.sh:
    # A, ts, req_id, cid, rtype, stage, prompt, pred, dec, ddl, arr, max_tok
    # P, ts, req_id, cid, rtype, stage, prompt, pred, dec, ddl, arr, max_tok, rem_t, serve_t, rew, status, unit_t
    # F, ts, req_id, cid, rtype, stage, prompt, pred, dec, ddl, arr, max_tok
    first_p = {}
    first_run = {}
    fin = {}
    with open(path) as f:
        for row in csv.reader(f):
            if not row:
                continue
            tag = row[0]
            if tag == "P" and len(row) >= 17:
                rid = row[2]
                ts = float(row[1])
                status = int(row[15])
                if rid not in first_p:
                    first_p[rid] = (row[4], int(row[7]), float(row[9]), float(row[10]),
                                    float(row[12]), float(row[13]), float(row[14]))
                if status == 1 and rid not in first_run:
                    first_run[rid] = ts
            elif tag == "F" and len(row) >= 12:
                rid = row[2]
                fin[rid] = (row[4], int(row[8]), float(row[1]) - float(row[10]), float(row[9]))

    by_type = defaultdict(list)
    for rid, (rtype, dec, total_t, ddl) in fin.items():
        if rid not in first_p:
            continue
        _, pred, p_ddl, arr, rem_t, serve_t, rew = first_p[rid]
        wait = (first_run[rid] - arr) if rid in first_run else total_t
        pred_fin = serve_t + rem_t
        ratio = max(1e-6, min(1.0, p_ddl / pred_fin)) if pred_fin > 0 else 1e-6
        written_off = (ratio ** 100) < 1e-3 if p_ddl > 0 else True
        by_type[rtype].append({
            "pred": pred, "actual": dec, "wait": wait,
            "ddl_le_0": p_ddl <= 0, "written_off": written_off,
            "on_time": total_t <= ddl if ddl > 0 else False,
        })

    summary = {}
    for rtype, items in by_type.items():
        if not items:
            continue
        waits = sorted(x["wait"] for x in items)
        summary[rtype] = {
            "n": len(items),
            "pred_mean": round(statistics.mean(x["pred"] for x in items), 1),
            "actual_mean": round(statistics.mean(x["actual"] for x in items), 1),
            "written_off_pct": round(100.0 * sum(x["written_off"] for x in items) / len(items), 1),
            "ddl_le_0_pct": round(100.0 * sum(x["ddl_le_0"] for x in items) / len(items), 1),
            "wait_med": round(statistics.median(waits), 2),
            "wait_p90": round(waits[int(0.9 * (len(waits) - 1))], 2),
        }
    return summary


def main():
    qrf_path = os.path.join(BASE, "qrf_profile.json")
    if os.path.exists(qrf_path):
        qrf = json.load(open(qrf_path))
        print("=== QRF QUANTILE CALIBRATION (3,000-req trace) ===")
        for tname, info in qrf["by_type"].items():
            print(f"\n{tname} (n={info['n']}, trace actual mean={info['trace_output_len_mean']}, med={info['trace_output_len_median']}, p95={info['trace_output_len_p95']}):")
            print(f"  {'q':>6s} {'pred_mean':>10s} {'pred_med':>10s} {'pred_p90':>10s} {'>256%':>8s} {'=1024%':>8s} {'MAE':>8s}")
            for q, st in info["quantiles"].items():
                print(f"  {q:>6s} {st['pred_mean']:10.1f} {st['pred_median']:10.1f} {st['pred_p90']:10.1f} {st['pct_over_256']:7.1f}% {st['pct_ge_1024']:7.1f}% {st['mae_vs_trace']:8.1f}")
        print()

    results = {}
    for mode in MODES:
        mdir = os.path.join(BASE, mode)
        if not os.path.isdir(mdir):
            continue
        results[mode] = {}
        print(f"=== WORKLOAD: {mode.upper()} ===")
        print(f"{'variant':24s}{'Chat(k)':>9s}{'Deadl(k)':>10s}{'ToT(k)':>9s}{'Total(M)':>10s}{'Dur(s)':>8s}{'ToT_Δ':>9s}{'Tot_Δ':>9s}{'ToT_WO%':>9s}")
        base_tot = None
        base_all = None
        for vname, pol, label in VARIANTS:
            logf = os.path.join(mdir, vname, f"scheduler_{pol}_6.0_32_100.log")
            if not os.path.exists(logf):
                print(f"{vname:24s}  (missing)")
                continue
            m = parse_scheduler_log(logf)
            tr = parse_trace_summary(os.path.join(mdir, vname, "policy_trace.csv"))
            m["trace"] = tr
            results[mode][vname] = m
            if vname == "jitserve":
                base_tot = m["Collective_tok"]
                base_all = m["Total_tok"]
            dtot = f"{(m['Collective_tok']/base_tot - 1)*100:+6.1f}%" if base_tot else "    —"
            dall = f"{(m['Total_tok']/base_all - 1)*100:+6.1f}%" if base_all else "    —"
            wo = tr.get("COLLECTIVE", {}).get("written_off_pct")
            wo_s = f"{wo:6.1f}%" if wo is not None else "    —"
            print(f"{vname:24s}{m['Latency_tok']/1e3:9.1f}{m['Throughput_tok']/1e3:10.1f}{m['Collective_tok']/1e3:9.1f}{m['Total_tok']/1e6:10.2f}{m['duration']:8.0f}{dtot:>9s}{dall:>9s}{wo_s:>9s}")
        print()

    # Cross-workload summary JSON for report/slides
    out_json = os.path.join(BASE, "summary.json")
    if results:
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
