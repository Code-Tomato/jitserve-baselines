"""On-time work (SLO-met weighted tokens) per request type for each diag run present."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import plot_results as pr
base = os.path.dirname(os.path.abspath(__file__))
runs = [r for r in ["jitserve", "jitserve_r2", "ltr", "ltr_r2", "cap256", "cap256_r2", "penalty1", "tot_max",
                    "no_matching", "no_stage_deadlines", "no_length_prediction",
                    "jitserve_warm", "cap256_tot_max", "oracle"]
        if os.path.isdir(os.path.join(base, r))]
R = {}
for r in runs:
    pol = "ltr" if r.startswith("ltr") else "oracle" if r == "oracle" else "jitserve"
    R[r] = open(os.path.join(base, r, "Llama-3.1-8B-Instruct", f"scheduler_{pol}_6.0_32_100.log")).read()
print("On-time work (SLO-met weighted tokens). Total = chat + deadline + ToT; Deep Research is logged separately.")
print(f"{'run':22s}{'Quick chat':>12s}{'Deadline':>12s}{'ToT':>12s}{'Total':>12s}{'ToT/jit':>9s}")
ref = pr.on_time_tokens(R["jitserve"], "Collective")
for r, t in R.items():
    v = [pr.on_time_tokens(t, k) for k in ["Latency", "Throughput", "Collective", "Total"]]
    print(f"{r:22s}" + "".join(f"{x:12.0f}" for x in v) + f"{v[2]/ref:9.2f}")
