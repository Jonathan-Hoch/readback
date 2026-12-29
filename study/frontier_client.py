"""Call hosted Claude, Gemini and GPT models through the interface verify_citations.py expects.

    python study/frontier_client.py --check                      # list models, keys and SDKs; free
    python study/frontier_client.py --smoke claude-haiku-5-5     # one billable call
    python study/frontier_client.py --smoke claude-haiku-5-5 --think

chat() takes the same arguments as ollama.Client.chat, and returns an object with the attributes
that verify_citations.py reads from an Ollama response. Local and hosted models therefore share
one path for prompts, parsing, checkpoints and output. All three vendors are implemented: the
Anthropic Messages API, the Gemini API and the OpenAI Responses API.

Input:  an API key in ANTHROPIC_API_KEY, GOOGLE_API_KEY or OPENAI_API_KEY, and the vendor's SDK.
        Both are looked up only when a call is made, so the module imports without them.
Output: a Shim object per call. If the READBACK_GUARD_* variables are set, running spend is also
        written to a JSON file and calls stop at the cap.

No sampling parameters are sent. The Messages API offers none for these models, and the other two
vendors are left at their defaults so that the tier is treated alike. Temperature is therefore not
controlled in this tier, unlike in the local panel, and repeat runs are needed to measure variation.
"""
import argparse
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")

# provider -> (env var, pip package, import name)
PROVIDERS = {
    "anthropic": ("ANTHROPIC_API_KEY", "anthropic", "anthropic"),
    "openai":    ("OPENAI_API_KEY",    "openai",    "openai"),
    "gemini":    ("GOOGLE_API_KEY",    "google-genai", "google.genai"),
}

# Model settings.
#   accepts_temperature  whether this code may send a temperature; False for every model
#   levels               (no-think level, think level) for models with graded reasoning; None
#                        omits the setting so that the model uses its default
#   can_disable          a Claude model that accepts thinking "disabled". Claude reasons by default
#                        when the setting is omitted, so the no-think cell must send it
#   always_thinks        a Claude model whose reasoning cannot be turned off
#   created_at           release date from the API. The Claude 5.5 aliases resolve to themselves
#                        and have no dated snapshot id, so this is the closest available version.
#   superseded_by        the model that replaced this one in the study; it can still be called
MODELS = {
    "claude-haiku-5-5":  {"provider": "anthropic", "thinking": True, "accepts_temperature": False,
                          "created_at": "2026-10-07", "can_disable": True,
                          "note": "price rises above 100,000 prompt tokens"},
    "claude-sonnet-5-5": {"provider": "anthropic", "thinking": True, "accepts_temperature": False,
                          "created_at": "2026-09-28"},
    "claude-opus-5-5":   {"provider": "anthropic", "thinking": True, "accepts_temperature": False,
                          "created_at": "2026-09-21", "note": "flagship"},
    "claude-haiku-4-5": {"provider": "anthropic", "thinking": False, "accepts_temperature": False,
                         "superseded_by": "claude-haiku-5-5",
                         "note": "does not support thinking; has the dated snapshot "
                                 "claude-haiku-4-5-20251001"},
    "claude-sonnet-5":  {"provider": "anthropic", "thinking": True, "accepts_temperature": False,
                         "superseded_by": "claude-sonnet-5-5"},
    "claude-opus-5":    {"provider": "anthropic", "thinking": True, "can_disable": True,
                         "accepts_temperature": False,
                         "superseded_by": "claude-opus-5-5"},

    # Thinking is always on for this model, so its depth is set by effort: the lowest level for the
    # no-think cell and the default for the think cell.
    "claude-fable-5-2": {"provider": "anthropic", "thinking": True, "accepts_temperature": False,
                         "always_thinks": True, "levels": ("low", None),
                         "note": "thinking cannot be turned off"},

    # Gemini 4 cannot turn thinking off, so the no-think cell uses the lowest level accepted and
    # the think cell uses the model's documented default. The level is always sent because the
    # defaults differ between models.
    "gemini-4-carbon":   {"provider": "gemini", "thinking": True, "accepts_temperature": False,
                          "levels": ("low", "medium"), "note": "flagship"},
    "gemini-4-neon":     {"provider": "gemini", "thinking": True, "accepts_temperature": False,
                          "levels": ("low", "high"), "note": "mid tier"},
    "gemini-4-hydrogen": {"provider": "gemini", "thinking": True, "accepts_temperature": False,
                          "levels": ("low", "high"), "note": "fast tier"},

    # The no-think cell uses the lowest effort each GPT-6 model accepts, which is fully off only for
    # Luna. Astra and Sol run their think cells at high because pilot calls at their default effort
    # often used no reasoning tokens. Luna uses its default, and the reported effort is recorded.
    "gpt-6.3-astra":     {"provider": "openai", "thinking": True, "accepts_temperature": False,
                          "levels": ("low", "high"), "note": "flagship"},
    "gpt-6.2-sol":       {"provider": "openai", "thinking": True, "accepts_temperature": False,
                          "levels": ("low", "high"), "note": "mid tier"},
    "gpt-6-luna":        {"provider": "openai", "thinking": True, "accepts_temperature": False,
                          "levels": ("none", None), "note": "fast tier; reasoning can be off"},
}

# Models in the planned run. Must match frontier_cost.ACTIVE.
ACTIVE = ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5",
          "gemini-4-carbon", "gemini-4-neon", "gemini-4-hydrogen",
          "gpt-6.3-astra", "gpt-6.2-sol", "gpt-6-luna")

MAX_TOKENS = 8192          # output limit when the caller gives no num_predict

# Beta header for server-side fallback, in which the API retries a refused request on another model.
# https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback
# It is off by default because the answer then comes from a different model than the one under test.
# The answered_by field records which model replied.
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class _Msg:
    """The message part of a response: answer text and reasoning trace."""

    def __init__(self, content, thinking):
        self.content = content
        self.thinking = thinking


class Shim:
    """Response object with the attributes verify_citations.py reads from an Ollama response.

    Durations are in nanoseconds, as in Ollama. The hosted APIs do not separate prompt processing
    from generation, so prompt_eval_duration is None and eval_duration is the total wall time.
    """

    def __init__(self, text, thinking, in_tok, out_tok, wall_s, stop_reason,
                 resolved_model="", sent_params=None, refusal_category=None,
                 refusal_explanation=None, answered_by="", served_by_fallback=False,
                 think_tokens=None, thinking_level=""):
        self.message = _Msg(text, thinking)
        self.prompt_eval_count = in_tok
        self.eval_count = out_tok
        self.prompt_eval_duration = None
        self.eval_duration = int(wall_s * 1e9)
        self.done_reason = stop_reason
        # The model id the API reports having served, which may be a dated snapshot of an alias.
        self.resolved_model = resolved_model
        # The reasoning and token-limit settings that were sent.
        self.sent_params = sent_params or {}
        # The provider's reason for a refusal; done_reason only says that one occurred.
        self.refusal_category = refusal_category
        self.refusal_explanation = refusal_explanation
        # The model that answered, which differs from the one requested when a fallback ran.
        self.answered_by = answered_by
        self.served_by_fallback = served_by_fallback
        # Gemini and OpenAI only: reasoning tokens as counted by the API. thinking_level is the
        # level sent, or for OpenAI the effort reported back, and is empty for models without one.
        self.think_tokens = think_tokens
        self.thinking_level = thinking_level


def _require(provider):
    """Return the provider's SDK module, or exit if its key or package is missing."""
    env, pkg, mod = PROVIDERS[provider]
    if not os.environ.get(env):
        raise SystemExit(f"{env} is not set; no request was made to {provider}.")
    try:
        return __import__(mod, fromlist=["*"])
    except ImportError:
        raise SystemExit(f"{provider} SDK missing. Install it:  pip install {pkg}")


# Spend guard. run_frontier.py sets these variables for each cell. Totals are kept in a file because
# each manuscript is scored in its own process. The check runs before each call, so every billed
# response is still returned and a cell exceeds its cap by at most one call. Exit code 3 means that
# the guard stopped the run.
GUARD_FILE = "READBACK_GUARD_FILE"     # path of the running-totals JSON
GUARD_CAP = "READBACK_GUARD_USD"       # stop the cell once billed spend reaches this
GUARD_PRICE = "READBACK_GUARD_PRICE"   # "in,out" dollars per 1M tokens
GUARD_PAIRS = "READBACK_GUARD_PAIRS"   # pilot: stop after this many calls in the cell
GUARD_CAPRATE = 0.10                   # stop if more than this share of calls hit max_tokens ...
GUARD_CAPRATE_MIN = 10                 # ... once at least this many calls have run


def _guard_load():
    """Return (path, totals), or (None, None) when the guard is not configured."""
    import json
    path = os.environ.get(GUARD_FILE)
    if not path:
        return None, None
    try:
        with open(path, encoding="utf-8") as fh:
            return path, json.load(fh)
    except FileNotFoundError:
        return path, {"calls": 0, "usd": 0.0, "capped": 0, "in_tok": 0, "out_tok": 0}


def _guard_before():
    """Exit with code 3 if the spend cap, pilot size or output-cap rate has been reached."""
    path, g = _guard_load()
    if path is None:
        return
    cap = float(os.environ.get(GUARD_CAP) or "inf")
    pairs = int(os.environ.get(GUARD_PAIRS) or 0)
    why = None
    if g["usd"] >= cap:
        why = f"spend ${g['usd']:.2f} reached the cell cap ${cap:.2f}"
    elif pairs and g["calls"] >= pairs:
        why = (f"pilot complete: {g['calls']} pairs, ${g['usd']:.2f} "
               f"(${g['usd'] / g['calls']:.3f}/pair)")
    elif g["calls"] >= GUARD_CAPRATE_MIN and g["capped"] / g["calls"] > GUARD_CAPRATE:
        why = (f"{g['capped']} of {g['calls']} calls hit the output cap "
               f"(over {GUARD_CAPRATE:.0%}); the setting is truncating verdicts")
    if why:
        print(f"\nSpend guard stopped the run: {why}", file=sys.stderr)
        raise SystemExit(3)


def _guard_after(in_tok, out_tok, stop):
    """Add one call to the running totals. Reasoning tokens are included in out_tok."""
    import json
    path, g = _guard_load()
    if path is None:
        return
    pi, po = (float(x) for x in os.environ[GUARD_PRICE].split(","))
    g["calls"] += 1
    g["in_tok"] += in_tok or 0
    g["out_tok"] += out_tok or 0
    g["usd"] = g["in_tok"] / 1e6 * pi + g["out_tok"] / 1e6 * po
    g["capped"] += stop in ("max_tokens", "length")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(g, fh)


def chat(model, messages, think=False, options=None, fallbacks=False):
    """Send one request, with the spend guard applied. See _chat for the arguments."""
    _guard_before()
    r = _chat(model, messages, think, options, fallbacks)
    _guard_after(r.prompt_eval_count, r.eval_count, r.done_reason)
    return r


def _chat(model, messages, think=False, options=None, fallbacks=False):
    """Send one request to the model's vendor and return a Shim.

    The arguments match ollama.Client.chat for the subset verify_citations.py uses. Only
    num_predict is read from `options`; temperature, seed and num_ctx are not sent.
    `fallbacks=True` lets the API answer a refused Claude request with a different model.
    """
    spec = MODELS.get(model)
    if spec is None:
        raise SystemExit(
            f"{model} is not a wired frontier model.\n"
            f"wired: {', '.join(sorted(MODELS))}")
    if spec["provider"] == "gemini":
        return _chat_gemini(model, spec, messages, think, options)
    if spec["provider"] == "openai":
        return _chat_openai(model, spec, messages, think, options)
    if spec["provider"] != "anthropic":
        raise SystemExit(f"Unknown provider for {model}: {spec['provider']}")

    anthropic = _require("anthropic")
    opts = options or {}
    kwargs = {
        "model": model,
        "max_tokens": opts.get("num_predict") or MAX_TOKENS,
        "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
    }
    if think and spec.get("thinking"):
        # Without display="summarized" the response holds a thinking block with empty text, which
        # looks as if the model did not reason. These models reject an explicit token budget, so
        # thinking is either adaptive or off.
        kwargs["thinking"] = {"type": "adaptive", "display": "summarized"}
    elif spec.get("can_disable"):
        kwargs["thinking"] = {"type": "disabled"}
    if spec.get("always_thinks"):
        # Thinking cannot be turned off, so both cells send it and differ only in effort.
        kwargs["thinking"] = {"type": "adaptive", "display": "summarized"}
        lvl = spec["levels"][1 if think else 0]
        if lvl:
            kwargs["output_config"] = {"effort": lvl}

    # The Messages API accepts no temperature, top_p, top_k or seed for these models. The caller's
    # values are dropped, and verify_citations.py leaves those fields blank in its output.
    if spec.get("accepts_temperature"):
        raise SystemExit(
            f"{model} is flagged accepts_temperature=True, but this code does not send sampling "
            f"parameters. Check the SDK signature and add support before setting the flag.")

    client = anthropic.Anthropic()
    t0 = time.perf_counter()
    if fallbacks:
        # The beta endpoint is called without streaming.
        msg = client.beta.messages.create(fallbacks="default", betas=[FALLBACK_BETA], **kwargs)
        wall = time.perf_counter() - t0
    else:
        # Streaming avoids the request timeout that long non-streamed generations can reach.
        with client.messages.stream(**kwargs) as s:
            msg = s.get_final_message()
        wall = time.perf_counter() - t0

    text = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")
    thinking = "".join(getattr(b, "thinking", "") for b in msg.content
                       if getattr(b, "type", None) == "thinking")
    sent = {k: v for k, v in kwargs.items()
            if k in ("temperature", "thinking", "max_tokens", "output_config")}
    sd = getattr(msg, "stop_details", None)
    iters = list(getattr(msg.usage, "iterations", None) or [])
    fb_ran = any(getattr(i, "type", None) == "fallback_message" for i in iters)
    # A refusal can arrive after partial output. The API documentation says to discard that output,
    # so the row is recorded without a verdict.
    if msg.stop_reason == "refusal":
        text, thinking = "", ""
    return Shim(text.strip(), thinking, msg.usage.input_tokens, msg.usage.output_tokens,
                wall, msg.stop_reason, resolved_model=getattr(msg, "model", ""),
                sent_params=sent,
                refusal_category=getattr(sd, "category", None) if sd else None,
                refusal_explanation=getattr(sd, "explanation", None) if sd else None,
                answered_by=getattr(msg, "model", ""),
                think_tokens=getattr(getattr(msg.usage, "output_tokens_details", None),
                                     "thinking_tokens", None),
                served_by_fallback=fb_ran and msg.stop_reason != "refusal",
                thinking_level=(((kwargs.get("output_config") or {}).get("effort")
                                 or "high (default)")
                                if spec.get("always_thinks") else ""))


# Gemini finish reasons that mean the provider declined. They are recorded as "refusal", as for
# Claude, so that later steps treat all vendors alike.
_GEMINI_REFUSALS = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION",
                    "MODEL_ARMOR"}


def _chat_gemini(model, spec, messages, think, options):
    """Send one Gemini request and return a Shim.

    eval_count is the answer plus reasoning tokens, because both are billed as output.
    """
    genai = _require("gemini")
    from google.genai import errors, types

    opts = options or {}
    level = spec["levels"][1] if think else spec["levels"][0]
    cfg = types.GenerateContentConfig(
        max_output_tokens=opts.get("num_predict") or MAX_TOKENS,
        # Without include_thoughts no trace is returned, even when the model reasons.
        thinking_config=types.ThinkingConfig(thinking_level=level, include_thoughts=True),
    )
    contents = [types.Content(role="user" if m["role"] == "user" else "model",
                              parts=[types.Part(text=m["content"])]) for m in messages]
    client = genai.Client(api_key=os.environ[PROVIDERS["gemini"][0]])
    t0 = time.perf_counter()
    for attempt in range(6):
        try:
            resp = client.models.generate_content(model=model, contents=contents, config=cfg)
            break
        except errors.APIError as exc:
            # Retry rate limits and server errors; raise anything else.
            if getattr(exc, "code", None) not in (429, 500, 502, 503, 504) or attempt == 5:
                raise
            time.sleep(min(60, 5 * 2 ** attempt))
    wall = time.perf_counter() - t0

    text, thinking, stop, cat, expl = "", "", "", None, None
    cand = (resp.candidates or [None])[0]
    if cand is not None:
        for p in (cand.content.parts if cand.content and cand.content.parts else []):
            if p.text:
                if p.thought:
                    thinking += p.text
                else:
                    text += p.text
        stop = cand.finish_reason.name if cand.finish_reason else ""
    pf = getattr(resp, "prompt_feedback", None)
    if pf is not None and getattr(pf, "block_reason", None):
        stop, cat = "refusal", pf.block_reason.name.lower()
        expl = getattr(pf, "block_reason_message", None)
    elif stop in _GEMINI_REFUSALS:
        cat, expl, stop = stop.lower(), getattr(cand, "finish_message", None), "refusal"
    elif stop == "STOP":
        stop = "end_turn"
    elif stop == "MAX_TOKENS":
        stop = "max_tokens"
    if stop == "refusal":
        text, thinking = "", ""
    u = resp.usage_metadata
    in_tok = (u.prompt_token_count or 0) if u else 0
    out_tok = ((u.candidates_token_count or 0) + (u.thoughts_token_count or 0)) if u else 0
    resolved = getattr(resp, "model_version", "") or ""
    return Shim(text.strip(), thinking, in_tok, out_tok, wall, stop,
                resolved_model=resolved,
                sent_params={"thinking_level": level, "include_thoughts": True,
                             "max_output_tokens": cfg.max_output_tokens},
                refusal_category=cat, refusal_explanation=expl,
                answered_by=resolved, served_by_fallback=False,
                think_tokens=(u.thoughts_token_count or 0) if u else None,
                thinking_level=level)


def _chat_openai(model, spec, messages, think, options):
    """Send one OpenAI Responses API request and return a Shim.

    eval_count is output_tokens, which already includes reasoning tokens. The trace is a summary
    that OpenAI may withhold from unverified organizations; the reasoning token count is recorded
    either way.
    """
    openai = _require("openai")
    opts = options or {}
    level = spec["levels"][1] if think else spec["levels"][0]
    reasoning = {"summary": "auto"} if level != "none" else {}
    if level is not None:
        reasoning["effort"] = level
    kwargs = {"model": model, "input": [{"role": m["role"], "content": m["content"]}
                                        for m in messages],
              "max_output_tokens": opts.get("num_predict") or MAX_TOKENS,
              "reasoning": reasoning, "store": False}
    client = openai.OpenAI(max_retries=6)
    t0 = time.perf_counter()
    resp = client.responses.create(**kwargs)
    wall = time.perf_counter() - t0

    text, thinking, refusal = "", "", ""
    for item in resp.output or []:
        if item.type == "reasoning":
            thinking += "".join(getattr(s, "text", "") for s in (item.summary or []))
        elif item.type == "message":
            for c in item.content or []:
                if c.type == "output_text":
                    text += c.text
                elif c.type == "refusal":
                    refusal += c.refusal
    inc = getattr(getattr(resp, "incomplete_details", None), "reason", None)
    stop, cat, expl = "end_turn", None, None
    if refusal:
        stop, cat, expl = "refusal", "refusal", refusal[:400]
    elif inc == "content_filter":
        stop, cat = "refusal", "content_filter"
    elif inc == "max_output_tokens":
        stop = "max_tokens"
    elif inc:
        stop = inc
    if stop == "refusal":
        text, thinking = "", ""
    u = resp.usage
    rt = getattr(getattr(u, "output_tokens_details", None), "reasoning_tokens", None) if u else None
    sent_effort = getattr(getattr(resp, "reasoning", None), "effort", None) or level or ""
    return Shim(text.strip(), thinking, u.input_tokens if u else 0, u.output_tokens if u else 0,
                wall, stop, resolved_model=getattr(resp, "model", "") or "",
                sent_params={"reasoning": reasoning,
                             "max_output_tokens": kwargs["max_output_tokens"]},
                refusal_category=cat, refusal_explanation=expl,
                answered_by=getattr(resp, "model", "") or "", served_by_fallback=False,
                think_tokens=rt, thinking_level=str(sent_effort))


def check():
    """Print each model with the state of its API key and SDK. Makes no requests."""
    print("Frontier models\n")
    print(f"{'model':<20} {'provider':<11} {'key':<9} {'sdk':<9} {'runnable':<9} role")
    print("-" * 78)
    for m, spec in MODELS.items():
        env, pkg, mod = PROVIDERS[spec["provider"]]
        has_key = bool(os.environ.get(env))
        try:
            __import__(mod)
            has_sdk = True
        except ImportError:
            has_sdk = False
        role = ("planned" if m in ACTIVE else
                f"superseded by {spec['superseded_by']}" if spec.get("superseded_by") else "")
        print(f"{m:<20} {spec['provider']:<11} {'set' if has_key else 'MISSING':<9} "
              f"{'ok' if has_sdk else 'MISSING':<9} "
              f"{'YES' if (has_key and has_sdk) else 'no':<9} {role}")
    missing_sdk = [p for p, (_, pkg, mod) in PROVIDERS.items()
                   if p in ("anthropic", "gemini") and not _installed(mod)]
    if missing_sdk:
        print("\nto enable Claude:  pip install anthropic  &&  set ANTHROPIC_API_KEY")
    print("\nNo request is billed until both a key and an SDK are present.")
    print("Cost estimate for the full tier: python study/frontier_cost.py")


def _installed(mod):
    try:
        __import__(mod)
        return True
    except ImportError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="list models, keys and SDKs (the default action)")
    ap.add_argument("--smoke", metavar="MODEL", help="make one billable call to MODEL")
    ap.add_argument("--think", action="store_true",
                    help="turn reasoning on for the --smoke call and report the trace length")
    a = ap.parse_args()
    if a.smoke:
        # The --think prompt needs reasoning, because a model may skip it on a trivial prompt and
        # return an empty trace even when the setting works.
        probe = ("Reply with the single word: ready" if not a.think else
                 "Two runs of one model, same prompt, same seed, produce identical token counts "
                 "but different text in 1 of 117 cases. Explain how that is possible, then answer "
                 "in one word whether the cell is bit-reproducible.")
        r = chat(a.smoke, [{"role": "user", "content": probe}], think=a.think)
        print(f"{a.smoke}: {r.message.content!r}  in={r.prompt_eval_count} "
              f"out={r.eval_count} stop={r.done_reason}")
        print(f"  resolved snapshot : {r.resolved_model}")
        print(f"  params sent       : {r.sent_params or '(none)'}")
        print(f"  thinking trace    : {len(r.message.thinking)} chars"
              f"{' (empty: no reasoning returned)' if a.think and not r.message.thinking else ''}")
        return 0
    check()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
