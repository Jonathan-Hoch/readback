"""Rerun one configuration of each open-weight model on the GPU and compare it with the CPU panel.

    python study/gpu_rerun.py --check      # list what would run
    python study/gpu_rerun.py --go         # run
    python study/gpu_rerun.py --compare    # verdict agreement and timing against the CPU cells

The panel ran on the CPU under Ollama 0.32.12, because the ROCm GPU path on this chip (gfx1151,
ROCm/ROCm#5499) corrupted output for prompts above about 1,500 tokens. This checks whether a later
Ollama gives the same verdicts on the GPU, and how long each pair takes.

  - One zero-shot cell is run for each of the 12 open-weight models: the first entry for the model
    in run_panel.REASONING. Each has a CPU counterpart in study/panel_v12/run1.
  - Prompt, retrieval, temperature, seed and context length are the same as in the panel.
  - The installed system Ollama serves the GPU cells on port 11436. Its version and the share of the
    model held in GPU memory are recorded for each cell.
  - Before each cell a needle test at 8,000 tokens checks the backend. A model that fails is
    recorded and skipped.
  - Finally one cell is run on the CPU with the same Ollama (port 11437), to separate the effect of
    the version from that of the backend.

Cells run in order of expected time, shortest first. Output, logs and compare.json go to
study/gpu_rerun/. Windows only.
"""
import argparse
import csv
import datetime
import glob
import json
import os
import statistics as st
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
import backend_provenance  # noqa: E402
import preflight  # noqa: E402

# Hide this script's arguments from run_panel while it is imported.
sys.argv_saved = list(sys.argv)
sys.argv = [sys.argv[0]]
import run_panel as rp  # noqa: E402

sys.argv = sys.argv_saved

OUT = "study/gpu_rerun"
GPU_HOST, CPU_HOST = "127.0.0.1:11436", "127.0.0.1:11437"
OLLAMA_DIR = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "Programs", "Ollama")
EXE = os.path.join(OLLAMA_DIR, "ollama.exe")
NUM_CTX = rp.NUM_CTX
NEEDLE_TOKENS = 8000
CONTROL_MODEL = "qwen3.6:35b"


def plan():
    """Return one zero-shot cell per open-weight model, shortest expected time first."""
    seen, out = set(), []
    for model, flags, lever, hours in rp.REASONING:
        if model in seen:
            continue
        seen.add(model)
        out.append(dict(model=model, flags=[f for f in flags if f != "COT"], lever=lever,
                        hours=hours,
                        condition="cot" if "COT" in flags else "zeroshot",
                        name=f"{rp.slug(model)}__{lever}__zeroshot"))
    return sorted(out, key=lambda c: c["hours"])


def log(msg):
    line = f"{datetime.datetime.now().isoformat(timespec='seconds')}  {msg}"
    print(line, flush=True)
    with open(os.path.join(OUT, "HISTORY.log"), "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def status(**kw):
    """Merge the given fields into STATUS.json."""
    p = os.path.join(OUT, "STATUS.json")
    s = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
    s.update(kw)
    s["updated"] = datetime.datetime.now().isoformat(timespec="seconds")
    json.dump(s, open(p, "w", encoding="utf-8"), indent=1)


def env_for(host, hide_gpu=False):
    """Return an environment for the system Ollama on `host`, optionally with the GPU hidden."""
    e = dict(os.environ)
    e["OLLAMA_HOST"] = host
    e["PATH"] = OLLAMA_DIR + os.pathsep + e.get("PATH", "")
    if hide_gpu:
        e["HIP_VISIBLE_DEVICES"] = "-1"
        e["ROCR_VISIBLE_DEVICES"] = "-1"
        e["OLLAMA_VULKAN"] = "0"
    return e


def start_server(host, hide_gpu=False):
    logf = open(os.path.join(OUT, f"server_{host.split(':')[1]}.log"), "a", encoding="utf-8")
    p = subprocess.Popen([EXE, "serve"], env=env_for(host, hide_gpu), stdout=logf,
                         stderr=subprocess.STDOUT)
    for _ in range(120):
        try:
            backend_provenance._get(host, "/api/version", timeout=3)
            return p
        except Exception:
            time.sleep(1)
    p.kill()
    raise SystemExit(f"server on {host} did not come up")


def unload(host):
    """Stop every model loaded on `host`, so that each cell starts from a fresh load."""
    try:
        for m in (backend_provenance._get(host, "/api/ps") or {}).get("models", []):
            subprocess.run([EXE, "stop", m["name"]], env=env_for(host), capture_output=True,
                           timeout=120)
    except Exception as exc:
        log(f"unload failed: {exc}")


def run_cell(cell, host, tag, mans):
    """Run one cell and return "done", "needle_fail" or "failed"."""
    d = os.path.join(OUT, tag, cell["name"])
    os.makedirs(d, exist_ok=True)
    unload(host)
    ok, info = preflight.check(host, cell["model"], num_ctx=int(NUM_CTX), tokens=NEEDLE_TOKENS)
    json.dump(info, open(os.path.join(d, "_needle.json"), "w", encoding="utf-8"), indent=1)
    prov = backend_provenance.capture(host, cell["model"])
    prov["cell"] = cell["name"]
    json.dump(prov, open(os.path.join(d, "_backend.json"), "w", encoding="utf-8"), indent=1)
    log(f"{tag} {cell['name']}: needle {'PASS' if ok else 'FAIL'}; backend={prov.get('backend')} "
        f"offload={prov.get('gpu_offload_fraction')} ollama={prov.get('ollama_version')}")
    if not ok:
        return "needle_fail"
    for man in mans:
        short = man.lower().split("-")[0]
        out = os.path.join(d, f"{short}.md")
        if os.path.exists(out.replace(".md", ".csv")):
            continue
        cmd = [sys.executable, "verify_citations.py", f"study/{short}_claims.json",
               "--collection", f"{short}_scout", "--chroma-dir", rp.CHROMA, "--scheme", "lancet3",
               "--condition", cell["condition"], "--model", cell["model"], "--only", rp.MANIFEST,
               "--only-manuscript", man, "--num-ctx", NUM_CTX, "--replicate", "1",
               "--output", out, "--resume"] + cell["flags"]
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           env=env_for(host), timeout=36 * 3600)
        log(f"  {man}: rc={r.returncode} {time.time() - t0:.0f}s")
        if r.returncode != 0:
            log("    " + (r.stderr or "")[-600:].replace("\n", "\n    "))
            return "failed"
        status(current=f"{tag}/{cell['name']}", last_manuscript=man)
    return "done"


def go():
    os.makedirs(OUT, exist_ok=True)
    # Keep Windows awake while this process runs: ES_CONTINUOUS | ES_SYSTEM_REQUIRED.
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    mans = list(rp.manuscripts_in_sample())
    cells = plan()
    status(started=datetime.datetime.now().isoformat(timespec="seconds"),
           cells=[c["name"] for c in cells], results={})
    srv = start_server(GPU_HOST)
    res = {}
    try:
        for c in cells:
            res[c["name"]] = run_cell(c, GPU_HOST, "gpu", mans)
            status(results=res)
    finally:
        unload(GPU_HOST)
        srv.terminate()
    ctl = next(c for c in cells if c["model"] == CONTROL_MODEL)
    srv = start_server(CPU_HOST, hide_gpu=True)
    try:
        unload(CPU_HOST)
        prov = backend_provenance.capture(CPU_HOST, None)
        res["cpu_control:" + ctl["name"]] = run_cell(ctl, CPU_HOST, "cpu_current", mans)
        b = json.load(open(os.path.join(OUT, "cpu_current", ctl["name"], "_backend.json"),
                           encoding="utf-8"))
        if (b.get("size_vram_bytes") or 0) > 0:
            log("WARNING: the CPU control used the GPU (size_vram > 0); do not use it")
            res["cpu_control:" + ctl["name"]] += " (NOT CPU)"
        status(results=res)
    finally:
        unload(CPU_HOST)
        srv.terminate()
    status(finished=datetime.datetime.now().isoformat(timespec="seconds"))
    log("all done")


def read_cell(d):
    """Return {(manuscript, pair_id): row} for the rows of a cell that have a verdict."""
    rows = {}
    for f in glob.glob(os.path.join(d, "*.csv")):
        for r in csv.DictReader(open(f, encoding="utf-8")):
            if r.get("verdict"):
                rows[(r["manuscript"], r["pair_id"])] = r
    return rows


def compare():
    """Compare each rerun cell with its CPU counterpart; print and write compare.json."""
    out = {}
    for c in plan():
        cpu = read_cell(os.path.join(rp.OUT_DIR, "run1", c["name"]))
        for tag in ("gpu", "cpu_current"):
            g = read_cell(os.path.join(OUT, tag, c["name"]))
            if not g:
                continue
            ks = [k for k in g if k in cpu]
            same = sum(g[k]["verdict"] == cpu[k]["verdict"] for k in ks)
            # Counts use only the pairs that both runs answered, so unfinished cells compare fairly.
            mid = lambda rows: sum(rows[k]["verdict"].startswith("Partially") for k in ks)
            lat = lambda rows: st.median(float(rows[k]["latency_s"]) for k in ks
                                         if rows[k].get("latency_s"))
            out[f"{tag}:{c['name']}"] = dict(pairs=len(ks), same_verdict=same,
                                              middle_cpu=mid(cpu), middle_new=mid(g),
                                              median_s_cpu=round(lat(cpu), 1),
                                              median_s_new=round(lat(g), 1))
    json.dump(out, open(os.path.join(OUT, "compare.json"), "w", encoding="utf-8"), indent=1)
    for k, v in out.items():
        print(f"{k:55s} same {v['same_verdict']}/{v['pairs']}  "
              f"middle {v['middle_cpu']}->{v['middle_new']}  "
              f"median s/pair {v['median_s_cpu']}->{v['median_s_new']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="list what would run")
    g.add_argument("--go", action="store_true", help="run the cells")
    g.add_argument("--compare", action="store_true", help="compare with the CPU cells")
    a = ap.parse_args()
    if a.check:
        for c in plan():
            print(c["name"], c["condition"], c["flags"], f"~{c['hours']} (panel hours estimate)")
        print("manuscripts:", list(rp.manuscripts_in_sample()))
    elif a.go:
        go()
    else:
        compare()
