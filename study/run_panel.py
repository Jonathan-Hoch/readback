"""Run the open-weight model panel over the drawn sample.

    python study/run_panel.py                      # dry run: list the cells and their state
    python study/run_panel.py --go                 # run every cell not yet done
    python study/run_panel.py --go --cells 4       # run only the next 4 outstanding cells
    python study/run_panel.py --go --model qwen3.6:35b
    python study/run_panel.py --go --only gpt-oss-20b__low__zeroshot

A cell is one model at one reasoning setting with a zero-shot or few-shot prompt: 58 cells over
12 models, each run once per replicate. Reasoning settings differ by model because each model is
varied through whatever control it exposes: an Ollama think toggle, graded effort levels, or a
chain-of-thought prompt. deepseek-r1 always reasons, so it has one setting.

Input:  the 117 drawn pairs in study/sample_manifest.csv, the claim files study/<short>_claims.json
        and the vector store study/chroma_scout.
Output: study/panel_v12/run<replicate>/<cell>/<short>.md and .csv, one pair of files per
        manuscript, plus _backend.json describing the compute backend.

Each manuscript is one resumable verify_citations.py run, so an interrupted panel continues where
it stopped. The pinned Ollama server must already be running; --go exits if the version is wrong
or the backend fails the long-prompt check in preflight.py.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runlock import acquire  # noqa: E402
import backend_provenance  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

MANIFEST = "study/sample_manifest.csv"
OUT_DIR = "study/panel_v12"
CHROMA = "study/chroma_scout"

# The runtime is pinned to a standalone CPU-only build of Ollama 0.32.12 on a private port.
# 0.32.12 is the first version that loads qwen3.8:27b. The standalone build has no ROCm libraries,
# which matters because the ROCm path on gfx1151 hardware silently corrupts generation on long
# prompts (ROCm/ROCm#5499). The version alone does not prove the backend is sound, so
# check_runtime() also runs preflight.py.
#
# OLLAMA_HOST and OLLAMA_DIR must refer to the same install: the recorded version comes from the
# server that the `ollama` on PATH reaches. %TEMP% is a fallback location for the install.
_PINNED = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")),
                       "readback_runtime", "ollama_0_32_12")
_LEGACY = os.path.join(os.environ.get("TEMP", "/tmp"), "ollama_0_32_12")
OLLAMA_DIR = _PINNED if os.path.exists(_PINNED) else _LEGACY
OLLAMA_HOST = "127.0.0.1:11435"
REQUIRED_VERSION = "0.32.12"

# Passed to every cell. Ollama otherwise picks its own context size and silently truncates longer
# prompts. The longest panel prompt is 8,427 tokens, which leaves room for a full generation.
NUM_CTX = "32768"

# Temperature 0 with a fixed seed does not guarantee identical verdicts from every model, so the
# panel supports replicates. The count comes from READBACK_REPLICATES if set, then from
# n_replicates in the decision file, then from the default of 5.
DECISION_FILE = os.path.join(OUT_DIR, "..", "panel_v12_N.json")


def _replicates(default=(1, 2, 3, 4, 5)):
    """Return the replicate numbers to run, starting at 1."""
    def parse(n, src):
        try:
            n = int(n)
        except (TypeError, ValueError):
            print(f"{src} is not an integer; ignoring it")
            return None
        if not 1 <= n <= 10:
            print(f"{src}={n} is out of range; ignoring it")
            return None
        print(f"N={n} replicates (from {src})")
        return list(range(1, n + 1))

    raw = os.environ.get("READBACK_REPLICATES", "").strip()
    if raw:
        got = parse(raw, "READBACK_REPLICATES")
        if got:
            return got
    path = os.path.normpath(DECISION_FILE)
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                got = parse(json.load(f).get("n_replicates"), os.path.basename(path))
            if got:
                return got
        except (OSError, ValueError) as e:
            print(f"could not read {path}: {e}")
    print(f"No replicate count found; defaulting to N={len(default)}. Set READBACK_REPLICATES or "
          f"provide study/panel_v12_N.json to change it.")
    return list(default)


REPLICATES = _replicates()

# (model, flags, setting label, estimated hours per cell at 150 pairs). Flags are passed to
# verify_citations.py, except "COT", which selects the chain-of-thought prompt instead.
REASONING = [
    ("qwen3.6:35b",                        [],                      "nothink", 0.4),
    ("qwen3.6:35b",                        ["--think"],             "think",   0.9),
    ("qwen3-next:80b-a3b-instruct-q4_K_M", [],                      "direct",  0.7),
    # This is the instruct checkpoint, for which Ollama rejects --think. The thinking checkpoint is
    # a different model, so reasoning is varied through the prompt to keep the weights fixed.
    ("qwen3-next:80b-a3b-instruct-q4_K_M", ["COT"],                 "cot",     1.5),
    ("gpt-oss:120b",                       ["--reasoning", "low"],  "low",     1.0),
    ("gpt-oss:120b",                       ["--reasoning", "medium"], "medium", 1.2),
    ("gpt-oss:120b",                       ["--reasoning", "high"], "high",    2.0),
    # The 20b and 120b models share a family, release and effort control, so they give a
    # within-family size comparison. Neither documents a way to turn reasoning off.
    ("gpt-oss:20b",                        ["--reasoning", "low"],  "low",     0.8),
    ("gpt-oss:20b",                        ["--reasoning", "medium"], "medium", 1.0),
    ("gpt-oss:20b",                        ["--reasoning", "high"], "high",    1.5),
    ("deepseek-r1:32b",                    [],                      "native",  3.2),
    ("gemma4:31b",                         [],                      "direct",  1.5),
    ("gemma4:31b",                         ["COT"],                 "cot",     3.0),
    ("mistral-small:24b",                  [],                      "direct",  1.0),
    ("mistral-small:24b",                  ["COT"],                 "cot",     2.0),
    ("llama3.3:70b",                       [],                      "direct",  3.1),
    ("llama3.3:70b",                       ["COT"],                 "cot",     6.2),
    # Size comparison with llama3.3:70b. It is approximate because Llama 3.3 exists only at 70B,
    # so size and generation differ together.
    ("llama3.1:8b",                        [],                      "direct",  0.4),
    ("llama3.1:8b",                        ["COT"],                 "cot",     0.8),
    # qwen3.8 and muse-glimmer expose graded effort and an off state, so they run at all four
    # settings. The levels are named because a bare --think does not mean the same effort on both.
    ("qwen3.8:27b",      [],                            "nothink", 0.5),
    ("qwen3.8:27b",      ["--reasoning", "low"],        "low",     0.9),
    ("qwen3.8:27b",      ["--reasoning", "medium"],     "medium",  1.2),
    ("qwen3.8:27b",      ["--reasoning", "high"],       "high",    1.5),
    ("muse-glimmer:30b", [],                            "nothink", 0.5),
    ("muse-glimmer:30b", ["--reasoning", "low"],        "low",     0.8),
    ("muse-glimmer:30b", ["--reasoning", "medium"],     "medium",  1.1),
    ("muse-glimmer:30b", ["--reasoning", "high"],       "high",    1.5),
    # Same size as qwen3.8:27b, which isolates generation, and same generation as qwen3.6:35b.
    # The hours are estimates scaled from another dense model, not measurements.
    ("qwen3.6:27b",      [],                            "nothink", 1.3),
    ("qwen3.6:27b",      ["--think"],                   "think",   2.5),
]
SHOTS = ["zeroshot", "fewshot"]


def child_env():
    """Return an environment that points child processes at the pinned server."""
    env = dict(os.environ)
    env["OLLAMA_HOST"] = OLLAMA_HOST
    env["PATH"] = OLLAMA_DIR + os.pathsep + env.get("PATH", "")
    return env


def ollama_exe():
    """Return the pinned ollama executable, or the one on PATH if it is missing."""
    exe = os.path.join(OLLAMA_DIR, "ollama.exe")
    return exe if os.path.exists(exe) else "ollama"


def check_runtime():
    """Exit unless the server is the pinned version and passes the long-prompt check."""
    r = subprocess.run([ollama_exe(), "--version"], env=child_env(), capture_output=True,
                       text=True, encoding="utf-8", errors="replace", timeout=60)
    v = (r.stdout or r.stderr or "").strip().splitlines()[0] if (r.stdout or r.stderr) else ""
    if REQUIRED_VERSION not in v:
        sys.exit(
            "Refusing to start: server on {host} reports {got!r}, need {want}.\n"
            "\n"
            "All cells must be served by the same version to be comparable.\n"
            "\n"
            "Start the pinned server with:\n"
            "    $env:OLLAMA_HOST='{host}'; & {dir}\\ollama.exe serve\n".format(
                host=OLLAMA_HOST, got=v, want=REQUIRED_VERSION, dir=OLLAMA_DIR))
    print(f"runtime OK: {v} on {OLLAMA_HOST}")

    # A correct version can still run on a faulty GPU backend, which returns parseable output
    # with wrong verdicts. The backend must therefore show that it can read a long prompt.
    import preflight  # noqa: E402
    preflight.assert_backend_sane(OLLAMA_HOST, "llama3.1:8b", NUM_CTX)
    print("preflight OK: backend retrieves a needle at panel-length prompts")


def slug(text):
    return text.replace(":", "-").replace("/", "-").replace("_", "-")


def cells():
    """Return one entry per cell and replicate, in run order.

    The order is replicate, then model, then estimated hours. Finishing each replicate first means
    a panel stopped early still holds complete replicates, and grouping by model within a
    replicate avoids reloading weights, which takes minutes per load.
    """
    out = []
    for model, flags, lever, hours in REASONING:
        for shot in SHOTS:
            cot = "COT" in flags
            passthru = [f for f in flags if f != "COT"]
            condition = ("fewshot-cot" if (cot and shot == "fewshot")
                         else "cot" if cot
                         else "fewshot" if shot == "fewshot"
                         else "zeroshot")
            for rep in REPLICATES:
                out.append({
                    "model": model, "lever": lever, "shot": shot, "condition": condition,
                    "flags": passthru, "hours": hours, "replicate": rep,
                    "name": f"{slug(model)}__{lever}__{shot}",
                })
    order = {m: i for i, m in enumerate(dict.fromkeys(m for m, *_ in REASONING))}
    return sorted(out, key=lambda c: (c["replicate"], order[c["model"]], c["hours"], c["name"]))


def cell_dir(cell):
    """Return the cell's output directory, separate for each replicate so checkpoints never mix."""
    return os.path.join(OUT_DIR, f"run{cell['replicate']}", cell["name"])


def manuscripts_in_sample():
    """Return {manuscript: number of sampled pairs}."""
    seen = {}
    for r in csv.DictReader(open(MANIFEST, encoding="utf-8")):
        seen.setdefault(r["manuscript"], 0)
        seen[r["manuscript"]] += 1
    return seen


def cell_done(cell, manuscripts):
    """A cell is done when every manuscript in the sample has a report for it."""
    d = cell_dir(cell)
    return all(os.path.exists(os.path.join(d, f"{m.lower().split('-')[0]}.csv"))
               for m in manuscripts)


def unload_all(keep=None):
    """Evict every resident model except `keep` before a cell starts.

    Ollama keeps a model loaded for several minutes after its last request. When the next cell
    uses a different model, both would be resident at once and could exceed memory.
    """
    # The encoding is explicit because the Windows default codec cannot decode `ollama ps` output,
    # in which case subprocess returns empty text instead of raising.
    try:
        r = subprocess.run([ollama_exe(), "ps"], capture_output=True, text=True, timeout=60,
                           encoding="utf-8", errors="replace", env=child_env())
    except Exception as exc:
        print(f"    (could not list loaded models: {exc})", flush=True)
        return
    if not (r.stdout or "").strip():
        print("    (ollama ps returned nothing; not unloading)", flush=True)
        return
    for line in (r.stdout or "").splitlines()[1:]:
        name = line.split()[0] if line.split() else ""
        if not name or name == keep:
            continue
        print(f"    unloading {name}", flush=True)
        try:
            subprocess.run([ollama_exe(), "stop", name], capture_output=True, text=True,
                           timeout=120, encoding="utf-8", errors="replace", env=child_env())
        except Exception as exc:
            print(f"    (stop {name} failed: {exc})", flush=True)


def run_cell(cell, manuscripts, timeout):
    """Score every unfinished manuscript in one cell. Return True if none failed."""
    d = cell_dir(cell)
    os.makedirs(d, exist_ok=True)
    unload_all(keep=cell["model"])
    ok = True
    for man in manuscripts:
        short = man.lower().split("-")[0]
        out = os.path.join(d, f"{short}.md")
        if os.path.exists(out.replace(".md", ".csv")):
            continue
        cmd = [sys.executable, "verify_citations.py", f"study/{short}_claims.json",
               "--collection", f"{short}_scout", "--chroma-dir", CHROMA,
               "--scheme", "lancet3", "--condition", cell["condition"],
               "--model", cell["model"], "--only", MANIFEST, "--only-manuscript", man,
               "--num-ctx", NUM_CTX, "--replicate", str(cell["replicate"]),
               "--output", out, "--resume"] + cell["flags"]
        print(f"    {man} ...", end="", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout, env=child_env())
        # Record the backend once per cell. This follows a manuscript run because Ollama lists
        # only loaded models, and it is per cell because GPU offload is decided per model. A
        # failed capture is reported but never stops the scoring run.
        prov_path = os.path.join(d, "_backend.json")
        if not os.path.exists(prov_path):
            try:
                prov = backend_provenance.capture(OLLAMA_HOST, cell["model"])
                prov["provenance"] = "RECORDED at run time"
                prov["cell"] = cell["name"]
                prov["replicate"] = cell["replicate"]
                with open(prov_path, "w", encoding="utf-8") as fh:
                    json.dump(prov, fh, indent=1)
                if prov.get("backend") not in (None, "unknown"):
                    print(f" [backend={prov['backend']}]", end="", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f" [backend capture failed: {type(e).__name__}]", end="", flush=True)
        if r.returncode != 0:
            ok = False
            print(f" FAILED rc={r.returncode}")
            print("      " + (r.stderr or "")[-400:].replace("\n", "\n      "))
        else:
            print(f" {time.time() - t0:.0f}s")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--go", action="store_true", help="actually run (default is a dry listing)")
    ap.add_argument("--cells", type=int, default=None, help="run at most N outstanding cells")
    ap.add_argument("--model", default=None,
                    help="restrict to these models (comma-separated; one name still works)")
    ap.add_argument("--timeout", type=int, default=28800, help="per-manuscript timeout (s)")
    # Names must match exactly so that a partial name cannot select extra cells.
    ap.add_argument("--only", default=None,
                    help="restrict to these exact cell names (comma-separated), e.g. "
                         "gpt-oss-20b__low__zeroshot")
    args = ap.parse_args()

    manuscripts = manuscripts_in_sample()
    n_pairs = sum(manuscripts.values())
    want = {m.strip() for m in args.model.split(",")} if args.model else None
    if want:
        known = {c["model"] for c in cells()}
        unknown = want - known
        if unknown:
            sys.exit(f"--model: not in the panel plan: {', '.join(sorted(unknown))}\n"
                     f"known models: {', '.join(sorted(known))}")
    todo = [c for c in cells() if not want or c["model"] in want]

    if args.only:
        names = {n.strip() for n in args.only.split(",") if n.strip()}
        known = {c["name"] for c in cells()}
        unknown = names - known
        if unknown:
            sys.exit(f"--only: no such cell: {', '.join(sorted(unknown))}\n"
                     f"(names look like gpt-oss-20b__low__zeroshot; see the listing above)")
        todo = [c for c in todo if c["name"] in names]

    print(f"Sample: {n_pairs} pairs across {len(manuscripts)} manuscripts ({MANIFEST})")
    print(f"Panel:  {len(todo)} cells\n")
    print(f"{'cell':52s} {'rep':>3s} {'cond':12s} {'est':>6s}  state")
    pending, est = [], 0.0
    for c in todo:
        done = cell_done(c, manuscripts)
        if not done:
            pending.append(c)
            est += c["hours"]
        print(f"{c['name']:52s} {c['replicate']:3d} {c['condition']:12s} "
              f"{c['hours']:5.1f}h  {'done' if done else 'pending'}")

    # The hours in REASONING refer to a 150-pair set.
    scale = n_pairs / 150
    print(f"\n{len(pending)} cell(s) pending ≈ {est:.1f} h at 150 pairs "
          f"→ ≈ {est * scale:.1f} h at {n_pairs} pairs")

    if not args.go:
        print("\nDry run. Re-run with --go to execute.")
        return 0

    # The lock is taken only here, so a dry listing can run beside a live panel.
    check_runtime()
    acquire("panel")

    if args.cells:
        pending = pending[: args.cells]
        print(f"\nRunning the next {len(pending)} outstanding cell(s).")

    failed = []
    for i, c in enumerate(pending, 1):
        print(f"\n[{i}/{len(pending)}] {c['name']}  ({c['condition']}, ~{c['hours'] * scale:.1f}h)",
              flush=True)
        if not run_cell(c, manuscripts, args.timeout):
            failed.append(c["name"])
    print(f"\nPANEL: {len(pending) - len(failed)} cell(s) completed, {len(failed)} failed")
    for f in failed:
        print("  failed:", f)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
