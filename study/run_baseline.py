"""Run one non-LLM baseline over every manuscript in the study frame.

    python study/run_baseline.py cosine
    python study/run_baseline.py nli
    python study/run_baseline.py cosine --threshold oracle:gold.csv    # extra baselines.py options

Input:  the manuscripts in study/frame.py, their study/<short>_claims.json files and the vector
        store study/chroma_scout. Run study/scout.py first to create these.
Output: study/baseline_<name>/<short>_<name>.csv, one per manuscript, in the CSV layout of
        verify_citations.py. Existing files are skipped, so an interrupted run can be repeated.

The cosine scores are also an input to the sample draw in study/draw_sample.py.
"""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frame import FRAME  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

CHROMA = "study/chroma_scout"


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    baseline = sys.argv[1]
    extra = sys.argv[2:]
    out_dir = f"study/baseline_{baseline}"
    os.makedirs(out_dir, exist_ok=True)

    done, skipped, failed = [], [], []
    for man in FRAME:
        short = man.lower().split("-")[0]
        claims = f"study/{short}_claims.json"
        out = os.path.join(out_dir, f"{short}_{baseline}.csv")
        if not os.path.exists(claims):
            print(f"[{man}] no {claims}; run study/scout.py first", flush=True)
            failed.append(man)
            continue
        if os.path.exists(out):
            print(f"[{man}] {out} exists -> skip", flush=True)
            skipped.append(man)
            continue

        cmd = [sys.executable, "baselines.py", claims, "--baseline", baseline,
               "--collection", f"{short}_scout", "--chroma-dir", CHROMA,
               "--manuscript", man, "--output", out] + extra
        print(f"\n>>> {' '.join(cmd)}", flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=14400)
        print((r.stdout or "")[-1200:], flush=True)
        if r.returncode != 0:
            print(f"  [rc={r.returncode}]", (r.stderr or "")[-800:], flush=True)
            failed.append(man)
        else:
            done.append(man)

    print(f"\n{baseline}: scored {len(done)}, skipped {len(skipped)}, failed {len(failed)}")
    if failed:
        print("  failed:", ", ".join(failed))
    print(f"  -> {out_dir}/")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
