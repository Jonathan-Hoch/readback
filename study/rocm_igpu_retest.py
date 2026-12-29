"""Test whether the ROCm GPU path on this machine still corrupts long prompts (ROCm/ROCm#5499).

    python study/rocm_igpu_retest.py --check     # report what would run, start nothing
    python study/rocm_igpu_retest.py             # run the test

On gfx1151 this issue corrupted output for prompts above about 1,500 tokens without raising an
error, and the panel prompts are longer than that, so the panel ran on the CPU. The script starts
the installed system Ollama with the GPU enabled on port 11436, asks a model to retrieve a planted
value from a 600-token control prompt and a 5,000-token prompt, and records the outcome:

  FIXED          both prompts pass
  STILL BROKEN   the control passes and the long prompt fails
  INVALID        the control fails, or the model loaded on the CPU
  ERROR          the test could not be completed

Ollama falls back to the CPU without an error, so the test counts only if /api/ps reports model
weights in GPU memory. The panel's pinned Ollama on port 11435 is not used. The script stops if
panel processes are running, unless --force is given.

Writes study/rocm_retest/rocm_retest_<time>.json, a server log, and a line in HISTORY.log. Windows
only.
"""
import argparse
import datetime
import json
import os
import socket
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backend_provenance  # noqa: E402
import preflight  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STUDY = os.path.join(ROOT, "study")
PORT = 11436
HOST = f"127.0.0.1:{PORT}"
OUT = os.path.join(STUDY, "rocm_retest")

# A model that passes the needle test on the CPU, so a failure here points to the backend.
MODEL = "llama3.1:8b"

LONG_TOKENS = 5000    # typical of the panel and well above the 1,500-token threshold
SHORT_TOKENS = 600    # positive control, below the threshold


def port_busy(port):
    with socket.socket() as s:
        s.settimeout(1.0)
        return s.connect_ex(("127.0.0.1", port)) == 0


def panel_is_live():
    """Return the process IDs of any running panel scripts, or ["unknown"] if the query fails."""
    ps = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
          "Where-Object { $_.CommandLine -match 'run_panel|supervise_panel|verify_citations' } | "
          "Select-Object -ExpandProperty ProcessId")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                             capture_output=True, text=True, timeout=60).stdout
    except Exception:
        return ["unknown"]
    return [int(x) for x in out.split() if x.strip().isdigit()]


def system_ollama():
    """Return the path of the installed Ollama, or None."""
    exe = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Ollama", "ollama.exe")
    return exe if os.path.exists(exe) else None


def start_server(exe, log_path):
    """Start the system Ollama on PORT with the GPU enabled and wait until it listens.

    Variables that would hide the GPU are removed. OLLAMA_MODELS is inherited, so models already
    downloaded are reused.
    """
    env = dict(os.environ)
    env["OLLAMA_HOST"] = HOST
    for k in ("OLLAMA_NUM_GPU", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
              "CUDA_VISIBLE_DEVICES", "OLLAMA_LLM_LIBRARY"):
        env.pop(k, None)
    fh = open(log_path, "w", encoding="utf-8")
    p = subprocess.Popen([exe, "serve"], env=env, stdout=fh, stderr=subprocess.STDOUT)
    for _ in range(40):
        time.sleep(1)
        if port_busy(PORT):
            return p
    p.terminate()
    raise RuntimeError(f"system ollama did not listen on {PORT}; see {log_path}")


def warm(model):
    """Load the model, so that /api/ps can report where its weights are."""
    preflight.ask(f"http://{HOST}", "ollama", model, "Reply with the single word ready.",
                  num_ctx=32768, timeout=900, budget=16)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="report what would run and start nothing")
    ap.add_argument("--model", default=MODEL, help="Ollama model to test")
    ap.add_argument("--force", action="store_true",
                    help="run even while the panel is running, which slows both")
    ap.add_argument("--keep-server", action="store_true",
                    help="leave the server on port 11436 running")
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    exe = system_ollama()

    live = panel_is_live()
    print(f"system ollama : {exe or 'NOT FOUND'}")
    print(f"panel live    : {live or 'no'}")
    print(f"port {PORT}   : {'BUSY' if port_busy(PORT) else 'free'}")
    print(f"model         : {a.model}   long={LONG_TOKENS} tok  control={SHORT_TOKENS} tok")

    if not exe:
        print("ABORT: no system Ollama install found.")
        return 2
    if port_busy(PORT):
        print(f"ABORT: something already listens on {PORT}.")
        return 2
    if live and not a.force:
        print(f"ABORT: the panel is running (pids {live}). The two would compete for\n"
              f"       memory bandwidth. Rerun when the panel is idle, or pass --force.")
        return 3
    if a.check:
        print("--check: would start the server and run the needle test. Nothing started.")
        return 0

    log_path = os.path.join(OUT, f"server_{stamp}.log")
    res = {"timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
           "purpose": "retest of ROCm#5499 (gfx1151) with the needle test",
           "model": a.model, "host": HOST, "server_log": os.path.relpath(log_path, ROOT),
           "long_tokens": LONG_TOKENS, "control_tokens": SHORT_TOKENS}
    proc = None
    try:
        print(f"\nstarting system ollama on {HOST} (GPU enabled) ...")
        proc = start_server(exe, log_path)
        warm(a.model)

        snap = backend_provenance.capture(HOST, a.model)
        res["backend"] = snap
        vram = snap.get("size_vram_bytes") or 0
        print(f"  ollama      : {snap.get('ollama_version')}")
        print(f"  backend     : {snap.get('backend')}  offload={snap.get('gpu_offload_fraction')}")
        print(f"  size_vram   : {vram/1e9:.2f} GB of {(snap.get('size_bytes') or 0)/1e9:.2f} GB")

        if vram == 0:
            res["verdict"] = "INVALID"
            res["reason"] = ("the model loaded entirely on the CPU (size_vram_bytes=0), so the "
                             "needle test would not have tested the GPU. Check the server log for "
                             "the ROCm/HIP discovery lines.")
            print(f"\nINVALID: {res['reason']}")
        else:
            print(f"\ncontrol  @ {SHORT_TOKENS} tok (below the ~1,500 corruption threshold)")
            ok_s, det_s = preflight.check(HOST, a.model, tokens=SHORT_TOKENS)
            print(f"\nreal test @ {LONG_TOKENS} tok (panel length)")
            ok_l, det_l = preflight.check(HOST, a.model, tokens=LONG_TOKENS)
            res["control"] = {"pass": bool(ok_s), "detail": det_s}
            res["long"] = {"pass": bool(ok_l), "detail": det_l}

            if ok_s and ok_l:
                res["verdict"] = "FIXED"
                res["reason"] = ("the GPU retrieves the needle at panel prompt length, so "
                                 "ROCm#5499 does not reproduce with this Ollama and ROCm build.")
            elif ok_s and not ok_l:
                res["verdict"] = "STILL BROKEN"
                res["reason"] = ("short prompts are correct and panel-length prompts are not, "
                                 "which matches ROCm#5499. The GPU is not a sound backend with "
                                 "this Ollama and ROCm build.")
            else:
                res["verdict"] = "INVALID"
                res["reason"] = ("the short-prompt control failed, so this GPU setup has a fault "
                                 "unrelated to prompt length and the long-prompt result cannot be "
                                 "interpreted.")
            print(f"\n{res['verdict']}: {res['reason']}")
    except Exception as e:  # noqa: BLE001
        res["verdict"] = "ERROR"
        res["reason"] = f"{type(e).__name__}: {e}"
        print(f"\nERROR: {res['reason']}")
    finally:
        if proc and not a.keep_server:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except Exception:
                proc.kill()
            print(f"stopped the server on port {PORT}")

    path = os.path.join(OUT, f"rocm_retest_{stamp}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    with open(os.path.join(OUT, "HISTORY.log"), "a", encoding="utf-8") as fh:
        b = res.get("backend") or {}
        fh.write(f"{res['timestamp']}  {res.get('verdict'):13}  ollama={b.get('ollama_version')}  "
                 f"offload={b.get('gpu_offload_fraction')}  model={a.model}\n")
    print(f"wrote {os.path.relpath(path, ROOT)}")
    return 0 if res.get("verdict") in ("FIXED", "STILL BROKEN") else 1


if __name__ == "__main__":
    raise SystemExit(main())
