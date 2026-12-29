"""Test whether Ollama 0.32.12 gives the same verdicts on every run on the ROCm GPU.

    python study/gpu_determinism.py --run       # run three replicates of one panel cell on the GPU
    python study/gpu_determinism.py --compare   # compare the replicates with each other and the CPU

The panel ran on the CPU. This reruns one cell of it (qwen3.6:35b, zero-shot, no thinking) with the
same version, prompt, retrieval, temperature 0 and seed, and only the backend changed. --compare
prints the percentage of pairs whose verdict differs between replicates, and between each replicate
and the first CPU run found. It measures run-to-run stability, not differences between Ollama
versions.

--run needs the 0.32.12 build with its ROCm libraries unpacked in %TEMP%/ollama_0_32_12, serving on
port 11435. Output goes to study/gpu_determinism/run<N>/.
"""
import argparse
import csv
import glob
import itertools
import os
import statistics as st
import subprocess
import sys
import time

SCRATCH = os.environ.get("TEMP", "/tmp")
EXTRACT = os.path.join(SCRATCH, "ollama_0_32_12")
HOST = "127.0.0.1:11435"
CELL = "qwen3.6-35b__nothink__zeroshot"          # the cell in study/panel_v12_N.json
MODEL = "qwen3.6:35b"
NUM_CTX = "32768"                                 # same as the panel
OUT = "study/gpu_determinism"
CHROMA = "study/chroma_scout"
MANIFEST = "study/sample_manifest.csv"
REPLICATES = 3
CPU_REFS = ["study/panel_v12/run1", "study/panel_v12/run2", "study/panel_v12/run3"]


def child_env():
    """Return an environment in which both the server address and the `ollama` on PATH are 0.32.12.

    verify_citations.py records the version from the `ollama` on PATH, so setting only OLLAMA_HOST
    would record the wrong version.
    """
    env = dict(os.environ)
    env["OLLAMA_HOST"] = HOST
    env["PATH"] = EXTRACT + os.pathsep + env.get("PATH", "")
    return env


def manuscripts():
    """Return the manuscripts in the sample, in manifest order."""
    seen = []
    for r in csv.DictReader(open(MANIFEST, encoding="utf-8")):
        if r["manuscript"] not in seen:
            seen.append(r["manuscript"])
    return seen


def assert_rocm():
    """Exit unless the server log shows that ROCm was loaded."""
    log = os.path.join(SCRATCH, "ollama_0_32_12_serve.log")
    txt = open(log, encoding="utf-8", errors="replace").read() if os.path.exists(log) else ""
    if "library=ROCm" not in txt:
        sys.exit("the 0.32.12 server is not on ROCm (no `library=ROCm` in its serve log), "
                 "so this run would not test the GPU.")
    print("0.32.12 server confirmed on ROCm.")


def run():
    assert_rocm()
    for rep in range(1, REPLICATES + 1):
        d = os.path.join(OUT, f"run{rep}", CELL)
        os.makedirs(d, exist_ok=True)
        print(f"[{rep}/{REPLICATES}] {CELL}")
        for man in manuscripts():
            short = man.lower().split("-")[0]
            out = os.path.join(d, f"{short}.md")
            if os.path.exists(out.replace(".md", ".csv")):
                continue
            t0 = time.time()
            print(f"    {man} ...", end="", flush=True)
            r = subprocess.run(
                [sys.executable, "verify_citations.py", f"study/{short}_claims.json",
                 "--collection", f"{short}_scout", "--chroma-dir", CHROMA,
                 "--scheme", "lancet3", "--condition", "zeroshot", "--model", MODEL,
                 "--only", MANIFEST, "--only-manuscript", man, "--num-ctx", NUM_CTX,
                 "--replicate", str(rep), "--output", out, "--resume"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                env=child_env(), timeout=28800)
            print(f" {time.time() - t0:.0f}s" if r.returncode == 0
                  else f" FAILED rc={r.returncode}\n      {(r.stderr or '')[-300:]}")
    return 0


def load(d):
    """Return ({(manuscript, pair_id): verdict}, median prefill seconds) for one run directory."""
    v, pre = {}, []
    for f in sorted(glob.glob(os.path.join(d, CELL, "*.csv"))):
        short = os.path.basename(f)[:-4]
        for r in csv.DictReader(open(f, encoding="utf-8")):
            v[(short, r.get("pair_id", ""))] = r["verdict"]
            if r.get("prefill_s"):
                pre.append(float(r["prefill_s"]))
    return v, (st.median(pre) if pre else float("nan"))


def disagree(a, b):
    """Return the percentage of shared pairs whose verdicts differ."""
    k = set(a) & set(b)
    return (100.0 * sum(1 for x in k if a[x] != b[x]) / len(k)) if k else float("nan")


def compare():
    gpu = {}
    for d in sorted(glob.glob(os.path.join(OUT, "run*"))):
        v, p = load(d)
        if v:
            gpu[os.path.basename(d)] = (v, p)
    if len(gpu) < 2:
        sys.exit(f"need at least 2 completed replicates in {OUT}; found {len(gpu)}")
    print(f"0.32.12 + ROCm, cell {CELL}\n")
    for n, (v, p) in gpu.items():
        print(f"  {n}: {len(v)} pairs, median prefill {p:.1f}s")
    print("\nBetween GPU replicates:")
    ds = []
    for a, b in itertools.combinations(gpu, 2):
        d = disagree(gpu[a][0], gpu[b][0])
        ds.append(d)
        print(f"  {a} vs {b}: {d:.1f}%")
    worst = max(ds)
    print("\nGPU against CPU (same version and cell):")
    for ref in CPU_REFS:
        if os.path.isdir(os.path.join(ref, CELL)):
            cv, cp = load(ref)
            for n in gpu:
                print(f"  {n} vs {ref}: {disagree(gpu[n][0], cv):.1f}%  "
                      f"(cpu prefill {cp:.1f}s)")
            break
    if worst == 0.0:
        print("\nVerdict: 0.32.12 on ROCm is deterministic (0.0% across all replicate pairs).")
    else:
        print(f"\nVerdict: 0.32.12 on ROCm is not deterministic (worst {worst:.1f}%).")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="store_true", help="run the replicates")
    ap.add_argument("--compare", action="store_true", help="compare completed replicates")
    a = ap.parse_args()
    if a.run:
        return run()
    if a.compare:
        return compare()
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
