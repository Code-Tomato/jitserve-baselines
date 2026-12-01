"""Summarise a JITServe policy trace (written by the JITSERVE_TRACE hook in reproduce_jitserve.sh).

Rows: A = request added, P = scored by GMAX, F = removed.
Common fields: kind,t,request_id,collection_id,type,stage,prompt_len,pred_len,decoded,deadline,arrival,max_tokens
P rows add: remain_time,serve_time,reward,status(0 waiting,1 running),unit_time

For each request, from its first P row: the deadline ratio min(1, deadline/(serve+remain)) that
the reward is raised to the penalty power, clamped to [1e-6, 1] as in policy._safe_ratio.
"Written off" = ratio^penalty < 1e-3 (for penalty 100: ratio < ~0.933). Note pred_len is the
raw prediction; JITSERVE_CAP_MAXTOK applies the cap inside the policy, after logging.
Usage: python3 analyze_trace.py policy_trace.csv [penalty]
"""
import csv
import statistics as st
import sys
from collections import defaultdict

path = sys.argv[1]
penalty = float(sys.argv[2]) if len(sys.argv) > 2 else 100.0

first_p, first_run, added, fin = {}, {}, {}, {}
for row in csv.reader(open(path)):
    if len(row) < 12:
        continue
    kind, t, rid, typ = row[0], float(row[1]), row[2], row[4]
    if typ == "COLLECTIVE":  # ToT calls are sent with max_tokens=256, DeepResearch calls with 1024
        typ = "TOT" if row[11] == "256" else "DEEPRESEARCH"
    pred, dec, ddl, arr = int(float(row[7])), int(float(row[8])), float(row[9]), float(row[10])
    mt = row[11]
    if kind == "A":
        added[rid] = (t, typ, pred, ddl, arr, mt)
    elif kind == "F":
        fin[rid] = (t, dec)
    elif kind == "P" and len(row) >= 17:
        remain, serve, status = float(row[12]), float(row[13]), int(row[15])
        if rid not in first_p:
            # Same clamp as policy._safe_ratio: a stage whose deadline is already negative
            # (earlier stages used up the budget; server.py subtracts served_time) gets 1e-6.
            ratio = max(1e-6, min(1.0, ddl / max(serve + remain, 1e-9)))
            first_p[rid] = (typ, pred, ddl, remain, serve, ratio)
        if status == 1 and rid not in first_run:
            first_run[rid] = t


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")


by = defaultdict(list)
for rid, (typ, pred, ddl, remain, serve, ratio) in first_p.items():
    if rid not in fin or rid not in added:
        continue
    arr = added[rid][4]
    actual = fin[rid][1]
    start = first_run.get(rid)
    wait = (start - arr) if start else None
    done = fin[rid][0] - arr
    by[typ].append(dict(pred=pred, actual=actual, ratio=ratio, wait=wait, done=done, ddl=ddl, neg=ddl <= 0,
                        off=ratio ** penalty < 1e-3, mt=added[rid][5]))

print(f"trace: {path}  (penalty {penalty:g})")
for typ, rs in sorted(by.items()):
    n = len(rs)
    off = [r for r in rs if r["off"]]
    on = [r for r in rs if not r["off"]]
    over = sum(r["pred"] > r["actual"] * 1.5 for r in rs)
    dflt = sum(r["pred"] >= 1024 for r in rs)
    print(f"\n{typ}: {n} finished requests")
    print(f"  length at arrival: predicted mean {st.mean(r['pred'] for r in rs):.0f}, "
          f"actual mean {st.mean(r['actual'] for r in rs):.0f}, "
          f"predicted >1.5x actual for {over} ({100*over/n:.0f}%), predicted at the 1024 max for {dflt} ({100*dflt/n:.0f}%)")
    neg = sum(r["neg"] for r in rs)
    print(f"  deadline already used up at arrival (stage deadline <= 0): {neg} ({100*neg/n:.0f}%)")
    print(f"  written off at arrival (deadline ratio^penalty < 1e-3): {len(off)} ({100*len(off)/n:.0f}%)")
    for name, grp in (("written off", off), ("not written off", on)):
        w = [r["wait"] for r in grp if r["wait"] is not None]
        d = [r["done"] for r in grp]
        met = sum(r["done"] <= r["ddl"] for r in grp)
        if grp:
            print(f"    {name:16s} n={len(grp):5d}  wait to start median {q(w,.5):7.1f}s p90 {q(w,.9):7.1f}s"
                  f"  finished within own deadline {met} ({100*met/len(grp):.0f}%)")
