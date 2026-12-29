"""Check that a model server can still read long prompts before trusting its output.

    python preflight.py                                        # Ollama on 127.0.0.1:11435
    python preflight.py --host 10.0.0.4:8000 --api openai --model Qwen/Qwen3-35B
    python preflight.py --host api.example.com --api openai --api-key $KEY --scheme https
    python preflight.py --tokens 12000                         # test at another prompt length
    python preflight.py --json                                 # machine-readable result

The script plants a known value in a long filler document, asks the model for it, and repeats this
with the value near the start, middle and end. It needs only the standard library.

Exit code: 0 if every answer contains the value, 1 if any does not, 2 if the server is unreachable.

Some GPU backends corrupt generation once a prompt passes one or two thousand tokens, while short
prompts still work and the output stays well formed (for example ROCm/ROCm#5499). Ordinary checks
miss this, so set --tokens to the length of the real prompts. Several positions are tested because
a faulty backend may keep the start and end of a prompt and lose the middle.
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request

NEEDLE_VALUE = "74915"
NEEDLE = f"The calibration constant for the Hoch-Ainslie protocol is {NEEDLE_VALUE}."
FILLER = ("Cerebral blood flow is regulated by arterial blood gases, perfusion pressure, neural "
          "activity and metabolic demand. ")
FILLER_TOKENS_EST = 22          # approximate tokens per FILLER sentence with llama and qwen
DEFAULT_TOKENS = 5000
POSITIONS = (0.1, 0.5, 0.9)
QUESTION = ("\n</document>\n\nQuestion: What is the calibration constant for the Hoch-Ainslie "
            "protocol? Reply with the number only.")


def build(position, target_tokens):
    """Return a prompt of about target_tokens with the needle at a relative position (0 to 1)."""
    reps = max(1, round(target_tokens / FILLER_TOKENS_EST))
    body = [FILLER] * reps
    body.insert(int(len(body) * position), NEEDLE + " ")
    return "Read the following document carefully.\n\n<document>\n" + "".join(body) + QUESTION


def _post(url, payload, timeout, api_key=None):
    """POST a JSON payload and return the decoded JSON response."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


# Maximum tokens for the answer. Reasoning models spend tokens before answering, so a small limit
# would give an empty answer on a healthy backend. Other models stop after a few tokens regardless.
ANSWER_BUDGET = 2048


def ask(base, api, model, prompt, num_ctx, timeout, api_key=None, budget=ANSWER_BUDGET):
    """Return (answer_text, prompt_tokens, finish_reason). Raises on transport failure."""
    if api == "ollama":
        d = _post(f"{base}/api/generate",
                  {"model": model, "prompt": prompt, "stream": False,
                   "options": {"temperature": 0, "seed": 0,
                               "num_ctx": int(num_ctx), "num_predict": int(budget)}},
                  timeout, api_key)
        return ((d.get("response") or "").strip(), d.get("prompt_eval_count"),
                d.get("done_reason"))
    # OpenAI-compatible servers: llama.cpp, vLLM, TGI and most hosted endpoints.
    d = _post(f"{base}/v1/chat/completions",
              {"model": model, "temperature": 0, "max_tokens": int(budget),
               "messages": [{"role": "user", "content": prompt}]},
              timeout, api_key)
    choice = (d.get("choices") or [{}])[0]
    txt = (choice.get("message") or {}).get("content") or ""
    return txt.strip(), (d.get("usage") or {}).get("prompt_tokens"), choice.get("finish_reason")


def check(host, model, api="ollama", num_ctx=32768, timeout=1800, tokens=DEFAULT_TOKENS,
          scheme="http", api_key=None, verbose=True, budget=ANSWER_BUDGET):
    """Test every needle position. Return (ok, details); request errors count as failures."""
    base = f"{scheme}://{host}"
    results, ok, reachable = [], True, False
    for pos in POSITIONS:
        rec = {"position": pos}
        try:
            ans, ptok, fin = ask(base, api, model, build(pos, tokens), num_ctx, timeout,
                                 api_key, budget)
            reachable = True
            rec.update({"prompt_tokens": ptok, "answer": ans[:120],
                        "finish_reason": fin, "found": NEEDLE_VALUE in ans,
                        # An empty answer at the token limit points to the budget, not the backend.
                        "budget_exhausted": (not ans) and fin in ("length", "max_tokens")})
        except Exception as e:  # noqa: BLE001
            rec.update({"error": f"{type(e).__name__}: {e}", "found": False})
        ok &= bool(rec["found"])
        results.append(rec)
    if verbose:
        print(f"preflight: {model} @ {base} api={api} target~{tokens} tokens")
        for r in results:
            if "error" in r:
                print(f"  needle@{r['position']}: ERROR {r['error']}")
            else:
                note = ("  <-- empty and out of budget: raise --answer-budget; this is not a "
                        "backend failure" if r.get("budget_exhausted") else "")
                print(f"  needle@{r['position']}: prompt_tokens={r['prompt_tokens']} "
                      f"{'PASS' if r['found'] else 'FAIL'}  answer={r['answer']!r}{note}")
        print(f"preflight: {'PASS' if ok else 'FAIL'}")
    return ok, {"ok": ok, "reachable": reachable, "host": host, "api": api, "model": model,
                "target_tokens": tokens, "needle": NEEDLE_VALUE, "results": results}


BANNER = """

Preflight failed; refusing to run.
{report}

The backend at {host} did not return a value planted in a ~{tokens}-token prompt.
It may still produce well-formed output, but that output cannot be trusted. Some
GPU backends handle short prompts correctly and corrupt long ones; see
ROCm/ROCm#5499 for one example on gfx1151.

Fix the backend and run again. The study used a CPU-only install of Ollama
0.32.12, for which the server log reports `library=cpu`."""


def assert_backend_sane(host, model, num_ctx=32768, api="ollama", tokens=DEFAULT_TOKENS,
                        scheme="http", api_key=None):
    """Exit the process unless the backend returns the needle at every position."""
    ok, info = check(host, model, api=api, num_ctx=num_ctx, tokens=tokens,
                     scheme=scheme, api_key=api_key)
    if not ok:
        lines = []
        for r in info["results"]:
            lines.append(f"  needle@{r['position']}: " +
                         (r["error"] if "error" in r else
                          f"prompt_tokens={r['prompt_tokens']} "
                          f"{'PASS' if r['found'] else 'FAIL'} answer={r['answer']!r}"))
        sys.exit(BANNER.format(report="\n".join(lines), host=host, tokens=tokens))
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "127.0.0.1:11435"))
    ap.add_argument("--api", choices=["ollama", "openai"], default="ollama",
                    help="'openai' covers llama.cpp server, vLLM, TGI and hosted endpoints")
    ap.add_argument("--model", default="llama3.1:8b",
                    help="model to query (default: llama3.1:8b; a small model is enough)")
    ap.add_argument("--scheme", default="http", choices=["http", "https"])
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
    ap.add_argument("--num-ctx", type=int, default=32768)
    ap.add_argument("--tokens", type=int, default=DEFAULT_TOKENS,
                    help="approximate prompt length to test; set this to your workload")
    ap.add_argument("--answer-budget", type=int, default=ANSWER_BUDGET,
                    help=f"maximum tokens for the answer (default: {ANSWER_BUDGET}); reasoning "
                         f"models need room to think before answering")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--json", action="store_true", help="print JSON instead of text")
    a = ap.parse_args()

    ok, info = check(a.host, a.model, api=a.api, num_ctx=a.num_ctx, timeout=a.timeout,
                     tokens=a.tokens, scheme=a.scheme, api_key=a.api_key, verbose=not a.json,
                     budget=a.answer_budget)
    if a.json:
        print(json.dumps(info, indent=1))
    return 0 if ok else (1 if info["reachable"] else 2)


if __name__ == "__main__":
    raise SystemExit(main())
