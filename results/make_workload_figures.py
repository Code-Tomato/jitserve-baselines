#!/usr/bin/env python3
"""Generate clean monochrome academic SVG figures from verified workload & QRF data."""
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
WDIR = os.path.join(ROOT, "workloads")


def make_qrf_calibration_svg():
    qrf = json.load(open(os.path.join(WDIR, "qrf_profile.json")))
    qs = ["0.25", "0.50", "0.75", "0.90", "0.95"]
    lat = qrf["by_type"]["Latency"]
    tot = qrf["by_type"]["ToT"]

    w, h = 760, 290
    # Left panel: Predicted Mean vs Actual (Latency & ToT); Right panel: MAE vs Quantile
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" style="font-family: -apple-system, Helvetica, Arial, sans-serif; background:#fff;">',
        '  <rect width="100%" height="100%" fill="#ffffff"/>',
    ]

    # --- Panel A: Predicted Mean vs Quantile ---
    px, py, pw, ph = 58, 38, 300, 195
    max_y = 650.0
    lines.append(f'  <text x="{px}" y="20" font-size="13" font-weight="700" fill="#111">A. QRF Predicted Mean vs. Actual Length</text>')
    # Y gridlines
    for yv in (0, 150, 300, 450, 600):
        yy = py + ph - (yv / max_y) * ph
        lines.append(f'  <line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" stroke="#e5e5e5" stroke-width="1"/>')
        lines.append(f'  <text x="{px-7}" y="{yy+4:.1f}" text-anchor="end" font-size="10.5" fill="#555">{yv}</text>')
    lines.append(f'  <line x1="{px}" y1="{py}" x2="{px}" y2="{py+ph}" stroke="#111" stroke-width="1.2"/>')
    lines.append(f'  <line x1="{px}" y1="{py+ph}" x2="{px+pw}" y2="{py+ph}" stroke="#111" stroke-width="1.2"/>')

    # Reference lines: actual Chat mean (281) and actual ToT live mean (156)
    y_chat_act = py + ph - (lat["trace_output_len_mean"] / max_y) * ph
    y_tot_act = py + ph - (156.0 / max_y) * ph
    lines.append(f'  <line x1="{px}" y1="{y_chat_act:.1f}" x2="{px+pw}" y2="{y_chat_act:.1f}" stroke="#666" stroke-width="1.2" stroke-dasharray="4,3"/>')
    lines.append(f'  <text x="{px+pw-4}" y="{y_chat_act-4:.1f}" text-anchor="end" font-size="9.5" fill="#444">Actual Chat mean (281)</text>')
    lines.append(f'  <line x1="{px}" y1="{y_tot_act:.1f}" x2="{px+pw}" y2="{y_tot_act:.1f}" stroke="#111" stroke-width="1.2" stroke-dasharray="2,2"/>')
    lines.append(f'  <text x="{px+pw-4}" y="{y_tot_act+11:.1f}" text-anchor="end" font-size="9.5" fill="#111">Actual ToT live mean (156)</text>')

    xs = [px + 25 + i * ((pw - 50) / (len(qs) - 1)) for i in range(len(qs))]
    pts_tot = []
    pts_lat = []
    for x, q in zip(xs, qs):
        yt = py + ph - (tot["quantiles"][q]["pred_mean"] / max_y) * ph
        yl = py + ph - (lat["quantiles"][q]["pred_mean"] / max_y) * ph
        pts_tot.append((x, yt, tot["quantiles"][q]["pred_mean"]))
        pts_lat.append((x, yl, lat["quantiles"][q]["pred_mean"]))
        lines.append(f'  <text x="{x:.1f}" y="{py+ph+16}" text-anchor="middle" font-size="10.5" fill="#222">q={q}</text>')

    lines.append('  <polyline fill="none" stroke="#111" stroke-width="2" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts_tot) + '"/>')
    lines.append('  <polyline fill="none" stroke="#777" stroke-width="1.8" stroke-dasharray="5,3" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts_lat) + '"/>')
    for x, y, v in pts_tot:
        lines.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="#111"/>')
        lines.append(f'  <text x="{x:.1f}" y="{y-8:.1f}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#111">{v:.0f}</text>')
    for x, y, v in pts_lat:
        lines.append(f'  <rect x="{x-3:.1f}" y="{y-3:.1f}" width="6" height="6" fill="#fff" stroke="#666" stroke-width="1.5"/>')

    # Legend A
    lines.append(f'  <line x1="{px+10}" y1="{py+ph+34}" x2="{px+30}" y2="{py+ph+34}" stroke="#111" stroke-width="2"/>')
    lines.append(f'  <circle cx="{px+20}" cy="{py+ph+34}" r="3" fill="#111"/>')
    lines.append(f'  <text x="{px+35}" y="{py+ph+38}" font-size="10" fill="#111">ToT prompts</text>')
    lines.append(f'  <line x1="{px+125}" y1="{py+ph+34}" x2="{px+145}" y2="{py+ph+34}" stroke="#777" stroke-width="1.8" stroke-dasharray="5,3"/>')
    lines.append(f'  <text x="{px+150}" y="{py+ph+38}" font-size="10" fill="#555">Chat prompts</text>')
    lines.append(f'  <text x="16" y="{py+ph/2:.0f}" transform="rotate(-90 16 {py+ph/2:.0f})" text-anchor="middle" font-size="10.5" fill="#444">Tokens</text>')

    # --- Panel B: MAE vs Quantile ---
    px2 = 430
    max_mae = 350.0
    lines.append(f'  <text x="{px2}" y="20" font-size="13" font-weight="700" fill="#111">B. QRF Mean Absolute Error (Tokens)</text>')
    for yv in (0, 100, 200, 300):
        yy = py + ph - (yv / max_mae) * ph
        lines.append(f'  <line x1="{px2}" y1="{yy:.1f}" x2="{px2+pw}" y2="{yy:.1f}" stroke="#e5e5e5" stroke-width="1"/>')
        lines.append(f'  <text x="{px2-7}" y="{yy+4:.1f}" text-anchor="end" font-size="10.5" fill="#555">{yv}</text>')
    lines.append(f'  <line x1="{px2}" y1="{py}" x2="{px2}" y2="{py+ph}" stroke="#111" stroke-width="1.2"/>')
    lines.append(f'  <line x1="{px2}" y1="{py+ph}" x2="{px2+pw}" y2="{py+ph}" stroke="#111" stroke-width="1.2"/>')

    bar_w = 28
    xs2 = [px2 + 30 + i * ((pw - 60) / (len(qs) - 1)) for i in range(len(qs))]
    for x, q in zip(xs2, qs):
        mae = tot["quantiles"][q]["mae_vs_trace"]
        bh = (mae / max_mae) * ph
        yy = py + ph - bh
        fill = "#111111" if q == "0.50" else ("#b0b0b0" if q != "0.95" else "#555555")
        lines.append(f'  <rect x="{x - bar_w/2:.1f}" y="{yy:.1f}" width="{bar_w}" height="{bh:.1f}" fill="{fill}" stroke="#111" stroke-width="1"/>')
        lines.append(f'  <text x="{x:.1f}" y="{yy-6:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="#111">{mae:.0f}</text>')
        lines.append(f'  <text x="{x:.1f}" y="{py+ph+16}" text-anchor="middle" font-size="10.5" fill="#222">q={q}</text>')
    lines.append(f'  <text x="{px2+pw/2:.0f}" y="{py+ph+38}" text-anchor="middle" font-size="10" fill="#555">q=0.50 cuts MAE in half vs. default q=0.95 (148 vs. 317)</text>')

    lines.append('</svg>')
    out = os.path.join(WDIR, "fig_qrf_calibration.svg")
    open(out, "w").write("\n".join(lines))
    print("Wrote", out)


def make_feature_shift_svg():
    # ToT delta (%) vs stock JITServe across 4 regimes (all ZERO max_tokens!)
    # Verified from results/workloads/summary.json and results/diag/
    # Heavy Bursty 7.2k stock baseline mean of 2 cold runs = (465953+390451)/2 = 428202
    # tot_max = 572552 (+33.7%), no_stage_deadlines = 127292 (-70.3%),
    # no_length_prediction = 510390 (+19.2%), no_matching = 333741 (-22.1%)
    s = json.load(open(os.path.join(WDIR, "summary.json")))
    def pct(mode, var):
        b = s[mode]["jitserve"]["Collective_tok"]
        v = s[mode][var]["Collective_tok"]
        return (v / b - 1.0) * 100.0

    groups = [
        ("Parallel max()\n(tot_max)", [
            pct("uniform", "tot_max"),
            pct("poisson", "tot_max"),
            pct("bursty", "tot_max"),
            (572552 / 428202 - 1) * 100.0,
        ]),
        ("No Stage Deadlines\n(--use-total-deadline)", [
            pct("uniform", "no_stage_deadlines"),
            pct("poisson", "no_stage_deadlines"),
            pct("bursty", "no_stage_deadlines"),
            (127292 / 428202 - 1) * 100.0,
        ]),
        ("No Length Pred.\n(const 1024)", [
            pct("uniform", "no_length_prediction"),
            pct("poisson", "no_length_prediction"),
            pct("bursty", "no_length_prediction"),
            (510390 / 428202 - 1) * 100.0,
        ]),
        ("No Graph Matching\n(default split)", [
            pct("uniform", "no_matching"),
            pct("poisson", "no_matching"),
            pct("bursty", "no_matching"),
            (333741 / 428202 - 1) * 100.0,
        ]),
    ]

    regimes = [
        ("Uniform 3k (CV=0.0)", "#ffffff", "#111111"),
        ("Poisson 3k (CV=1.0)", "#cccccc", "#111111"),
        ("Bursty 3k (CV=1.5)", "#777777", "#111111"),
        ("Heavy Bursty 7.2k", "#111111", "#111111"),
    ]

    w, h = 760, 320
    px, py, pw, ph = 62, 42, 675, 200
    ymin, ymax = -80.0, 45.0
    def y_of(val):
        return py + ph - ((val - ymin) / (ymax - ymin)) * ph
    y0 = y_of(0.0)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" style="font-family: -apple-system, Helvetica, Arial, sans-serif; background:#fff;">',
        '  <rect width="100%" height="100%" fill="#ffffff"/>',
        f'  <text x="{px}" y="22" font-size="13.5" font-weight="700" fill="#111">ToT On-Time Work Change (%) vs. Stock JITServe Across Workloads (No max_tokens)</text>',
    ]
    for yv in (-75, -50, -25, 0, 25, 40):
        yy = y_of(yv)
        stroke = "#111" if yv == 0 else "#e5e5e5"
        sw = "1.3" if yv == 0 else "1"
        lines.append(f'  <line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="{sw}"/>')
        lines.append(f'  <text x="{px-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10.5" fill="#444">{yv:+.0f}%</text>')
    lines.append(f'  <line x1="{px}" y1="{py}" x2="{px}" y2="{py+ph}" stroke="#111" stroke-width="1.2"/>')

    gw = pw / len(groups)
    bw = 25
    gap = 6
    for gi, (glabel, vals) in enumerate(groups):
        gx = px + gi * gw + gw / 2.0
        total_w = len(vals) * bw + (len(vals) - 1) * gap
        x_start = gx - total_w / 2.0
        for bi, val in enumerate(vals):
            bx = x_start + bi * (bw + gap)
            fill, stroke = regimes[bi][1], regimes[bi][2]
            yv = y_of(val)
            top = min(y0, yv)
            bh = max(1.0, abs(yv - y0))
            lines.append(f'  <rect x="{bx:.1f}" y="{top:.1f}" width="{bw}" height="{bh:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="1.1"/>')
            ty = (top - 5) if val >= 0 else (top + bh + 11)
            lines.append(f'  <text x="{bx+bw/2:.1f}" y="{ty:.1f}" text-anchor="middle" font-size="9" font-weight="600" fill="#111">{val:+.0f}%</text>')
        for li, part in enumerate(glabel.split("\n")):
            lines.append(f'  <text x="{gx:.1f}" y="{py+ph+22+li*14}" text-anchor="middle" font-size="11" font-weight="{700 if li==0 else 400}" fill="{ "#111" if li==0 else "#555" }">{part}</text>')

    # Legend
    lx = px
    ly = h - 18
    for label, fill, stroke in regimes:
        lines.append(f'  <rect x="{lx}" y="{ly-10}" width="12" height="10" fill="{fill}" stroke="{stroke}" stroke-width="1.1"/>')
        lines.append(f'  <text x="{lx+17}" y="{ly-1}" font-size="10.5" fill="#222">{label}</text>')
        lx += 168

    lines.append('</svg>')
    out = os.path.join(WDIR, "fig_feature_shift.svg")
    open(out, "w").write("\n".join(lines))
    print("Wrote", out)


if __name__ == "__main__":
    make_qrf_calibration_svg()
    make_feature_shift_svg()
