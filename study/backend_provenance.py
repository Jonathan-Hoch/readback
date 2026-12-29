"""Record which compute backend served a local model run.

    python study/backend_provenance.py                          # print the current backend
    python study/backend_provenance.py --attach <cell_dir>      # write <cell_dir>/_backend.json
    python study/backend_provenance.py --backfill               # add sidecars to existing cells

Input:  the Ollama endpoints /api/version and /api/ps on --host.
Output: a JSON snapshot with the backend (cpu, gpu or hybrid), offload fraction, Ollama version,
        model digest, quantization and context length. run_panel.py saves one per cell.

The backend is read from size_vram in /api/ps, the bytes of the loaded model held on the GPU: zero
means a CPU-only load. Ollama decides this per model and lists only loaded models, so capture()
must be called while the model is resident, for example right after its first request.

--backfill covers cells that have no snapshot. It stores only prompt-length and prefill-time
summaries and labels them as inferred, because the backend cannot be recovered afterwards.
"""
import argparse
import csv
import glob
import json
import os
import statistics as st
import sys
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")

ENV_KEYS = ["OLLAMA_HOST", "OLLAMA_FLASH_ATTENTION", "OLLAMA_VULKAN", "OLLAMA_IGPU_ENABLE",
            "OLLAMA_LLM_LIBRARY", "OLLAMA_NUM_GPU", "HSA_OVERRIDE_GFX_VERSION",
            "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"]


def _get(host, path, timeout=20):
    """Return the JSON body of a GET request to the Ollama server."""
    with urllib.request.urlopen(f"http://{host}/{path}", timeout=timeout) as r:
        return json.load(r)


def rocm_libs_present():
    """Return {directory: ROCm library names} for the system-wide Ollama install.

    This is context only. The API does not say which install is serving requests, so a ROCm library
    found here does not mean that the run used it; size_vram is the authoritative field.
    """
    out = {}
    for base in filter(None, [os.environ.get("LOCALAPPDATA"), os.environ.get("PROGRAMFILES")]):
        d = os.path.join(base, "Programs", "Ollama", "lib", "ollama")
        if os.path.isdir(d):
            out[d] = sorted(x for x in os.listdir(d) if "rocm" in x.lower() or "hip" in x.lower())
    return out


def capture(host, model=None):
    """Return a snapshot of the backend. Connection errors are stored in the snapshot."""
    snap = {"host": host,
            "env": {k: os.environ[k] for k in ENV_KEYS if k in os.environ},
            "rocm_libs_system_install": rocm_libs_present()}
    try:
        snap["ollama_version"] = _get(host, "api/version").get("version")
    except Exception as e:
        return {**snap, "backend_capture_error": f"{type(e).__name__}: {e}"}
    try:
        loaded = _get(host, "api/ps").get("models", [])
    except Exception as e:
        return {**snap, "backend_capture_error": f"{type(e).__name__}: {e}"}

    if model:
        loaded = [m for m in loaded if m.get("model") == model or m.get("name") == model] or loaded
    if not loaded:
        snap["backend"] = "unknown"
        snap["backend_note"] = ("no model resident in /api/ps at capture time -- capture while "
                                "the model is loaded, e.g. after the first item of a cell")
        return snap

    m = loaded[0]
    size, vram = m.get("size") or 0, m.get("size_vram") or 0
    frac = (vram / size) if size else 0.0
    snap.update({
        "backend": "cpu" if vram == 0 else ("gpu" if frac > 0.99 else "hybrid"),
        "gpu_offload_fraction": round(frac, 4),
        "size_bytes": size, "size_vram_bytes": vram,
        "model": m.get("model"), "model_digest": m.get("digest"),
        "quantization_level": (m.get("details") or {}).get("quantization_level"),
        "parameter_size": (m.get("details") or {}).get("parameter_size"),
        "context_length": m.get("context_length"),
    })
    return snap


def meta_fields(host, model=None):
    """Return the snapshot as a flat dict for merging into a run's metadata. Never raises."""
    try:
        s = capture(host, model)
    except Exception as e:  # noqa: BLE001
        return {"backend_capture_error": f"{type(e).__name__}: {e}"}
    return {f"backend_{k}" if not k.startswith("backend") else k: v
            for k, v in s.items() if k not in ("env", "rocm_libs_system_install")} | {
        "backend_env": s.get("env", {}),
        "backend_rocm_libs_in_system_install": bool(
            any(s.get("rocm_libs_system_install", {}).values())),
    }


def per_item_stats(cell):
    """Summarize prompt length and prefill time over the result CSVs in a cell directory."""
    pt, pf = [], []
    for f in glob.glob(os.path.join(cell, "*.csv")):
        try:
            rows = list(csv.DictReader(open(f, encoding="utf-8")))
        except Exception:
            continue
        for r in rows:
            for key, box in (("prompt_tokens", pt), ("prefill_s", pf)):
                try:
                    box.append(float(r[key]))
                except (KeyError, TypeError, ValueError):
                    pass

    def q(v):
        if not v:
            return None
        v = sorted(v)
        return {"n": len(v), "min": v[0], "median": st.median(v),
                "p90": v[int(0.9 * (len(v) - 1))], "max": v[-1]}
    return {"prompt_tokens": q(pt), "prefill_s": q(pf)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "127.0.0.1:11435"))
    ap.add_argument("--model")
    ap.add_argument("--attach", help="cell directory to write _backend.json into")
    ap.add_argument("--backfill", action="store_true",
                    help="write a sidecar for every existing cell without one, marked as inferred")
    a = ap.parse_args()

    if a.backfill:
        n = 0
        for f in glob.glob("study/**/*.csv", recursive=True):
            d = os.path.dirname(f)
            out = os.path.join(d, "_backend.json")
            if os.path.exists(out):
                continue
            stats = per_item_stats(d)
            if not stats["prompt_tokens"]:
                continue
            json.dump({
                "provenance": "INFERRED -- reconstructed from artifacts, not recorded at run time",
                "method": "study/provenance_audit.py (verdict signature + prefill corroboration)",
                "warning": ("prefill tokens/sec does not separate backends ACROSS models; treat "
                            "backend as unresolved unless provenance_audit gives a verdict"),
                "per_item": stats,
            }, open(out, "w", encoding="utf-8"), indent=1)
            n += 1
        print(f"wrote {n} inferred sidecars")
        return 0

    snap = capture(a.host, a.model)
    if a.attach:
        snap["per_item"] = per_item_stats(a.attach)
        snap["provenance"] = "RECORDED at capture time"
        json.dump(snap, open(os.path.join(a.attach, "_backend.json"), "w", encoding="utf-8"),
                  indent=1)
        print(f"wrote {os.path.join(a.attach, '_backend.json')}")
    print(json.dumps(snap, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
