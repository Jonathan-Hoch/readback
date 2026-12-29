"""Run the hosted-API (frontier) models over the drawn sample.

    python study/run_frontier.py                        # dry listing and cost estimate
    python study/run_frontier.py --probe                # short billable check of each model
    python study/run_frontier.py --go --cells 1         # run one cell
    python study/run_frontier.py --go --replicates 1 --max-spend <dollars>
    python study/run_frontier.py --ledger               # measured spend from the saved results

A cell is one model with reasoning off or on (or at its lowest and higher setting) and a zero-shot
or few-shot prompt. The sample, manuscript list and naming come from run_panel.py, so both tiers
score the same pairs in the same layout.

Input:  the 117 drawn pairs in study/sample_manifest.csv, the claim files, the vector store, and
        an API key for each vendor used (see frontier_client.py).
Output: study/frontier_v1/run<replicate>/<cell>/<short>.md and .csv per manuscript, _api.json with
        the model identity reported by the API, and _guard.json with the running spend.

Spending is limited twice: --max-spend refuses to start when the estimate is too high, and a
per-cell cap is checked before every call. No sampling parameters are sent in this tier, so
run-to-run variation can only be measured, by repeating cells with --replicates.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import frontier_client  # noqa: E402
import frontier_cost  # noqa: E402
import run_panel  # noqa: E402
from runlock import acquire  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

OUT_DIR = "study/frontier_v1"
MANIFEST = run_panel.MANIFEST
CHROMA = run_panel.CHROMA
SHOTS = run_panel.SHOTS

# Reasoning has two settings here because the vendors share no graded control. For models that
# cannot turn reasoning off, "nothink" means the lowest level accepted (see frontier_client.MODELS).
LEVERS = [([], "nothink"), (["--think"], "think")]

# Think cells are priced at the no-think output length times this factor. It is imported so that
# the --max-spend check and the cost table use the same value.
THINK_OUT_MULT = frontier_cost.THINK_OUT_MULT


def cells(models, replicates, think_mult=THINK_OUT_MULT):
    """Return one entry per model, reasoning setting, prompt and replicate, in run order.

    Replicates are the outermost key, so a run stopped early still holds complete replicates.
    """
    out = []
    for model in models:
        for flags, lever in LEVERS:
            for shot in SHOTS:
                for rep in range(1, replicates + 1):
                    out.append({
                        "model": model, "lever": lever, "shot": shot, "condition": shot,
                        "flags": flags, "replicate": rep, "think": bool(flags),
                        "dollars": cell_cost(model, shot, bool(flags), think_mult),
                        "name": f"{run_panel.slug(model)}__{lever}__{shot}",
                    })
    order = {m: i for i, m in enumerate(models)}
    return sorted(out, key=lambda c: (c["replicate"], order[c["model"]], c["dollars"], c["name"]))


def cell_cost(model, shot, think, think_mult=THINK_OUT_MULT, items=None):
    """Estimate the dollars for one cell from the token means in frontier_cost.MEASURED."""
    items = len(pairs_in_sample()) if items is None else items
    tin, tout = frontier_cost.MEASURED[shot]
    pi, po = frontier_cost.PRICES[model]
    if think:
        tout *= think_mult
    return items * (tin / 1e6 * pi + tout / 1e6 * po)


def pairs_in_sample():
    """Return the rows of the sample manifest."""
    with open(MANIFEST, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cell_dir(cell):
    """Return the cell's output directory."""
    return os.path.join(OUT_DIR, f"run{cell['replicate']}", cell["name"])


def cell_done(cell, manuscripts):
    """A cell is done when every manuscript has a results CSV."""
    d = cell_dir(cell)
    return all(os.path.exists(os.path.join(d, f"{m.lower().split('-')[0]}.csv"))
               for m in manuscripts)


_PROBE = ("Two runs of one model on one prompt return identical token counts but different text. "
          "Explain how, then answer in one word whether the cell is bit-reproducible.")


def probe(models, strict_summary=True):
    """Call each model with reasoning off and on, and check that a reasoning trace comes back.

    Return False if a call fails or a trace is missing without explanation. A missing trace is
    otherwise easy to misread as the model choosing not to reason. With strict_summary=False, a
    lack of OpenAI reasoning summaries is only a warning.
    """
    ok = True
    oa_think = oa_summary = 0
    for model in models:
        spec = frontier_client.MODELS[model]
        for think in (False, True):
            label = "think" if think else "plain"
            # Gemini and OpenAI models may decline to reason on a short question. They report
            # reasoning tokens separately, so zero tokens means the model declined, while tokens
            # with an empty trace means the trace was not returned. A decline is retried twice.
            tries = 3 if think and spec["provider"] in ("gemini", "openai") else 1
            for attempt in range(tries):
                try:
                    t0 = time.time()
                    r = frontier_client.chat(model=model, think=think,
                                             messages=[{"role": "user", "content": _PROBE}])
                except Exception as exc:  # noqa: BLE001
                    print(f"  {model:<20} {label:<6} FAILED {type(exc).__name__}: {str(exc)[:120]}")
                    r = None
                    break
                if r.message.thinking or not think:
                    break
            if r is None:
                ok = False
                continue
            trace = len(r.message.thinking or "")
            text = len(r.message.content or "")
            note = ""
            if think and spec["provider"] == "openai":
                oa_think += 1
                oa_summary += trace > 0
            if (think and spec["provider"] in ("gemini", "openai") and trace == 0
                    and not r.think_tokens):
                note = (f"  (declined to think on all {tries} probes, 0 thinking tokens; "
                        f"passing)")
            elif think and spec["provider"] == "openai" and trace == 0 and r.think_tokens:
                # A short reasoning run can come back without a summary, so summaries are treated
                # as withheld only if no OpenAI probe returned one (checked below).
                note = f"  ({r.think_tokens} reasoning tokens, no summary on this probe)"
            elif think and spec.get("thinking") and trace == 0:
                note = "  <-- empty trace: the reasoning setting is not reaching the model"
                ok = False
            print(f"  {model:<20} {label:<6} ok  text={text:>5}  trace={trace:>5}  "
                  f"in={r.prompt_eval_count} out={r.eval_count}  "
                  f"resolved={r.resolved_model!r}  {time.time() - t0:.1f}s{note}")
    if oa_think and not oa_summary:
        # Short probes may involve too little reasoning for a summary, so a pilot run only warns.
        print("  <-- no OpenAI think probe returned a reasoning summary. OpenAI may be withholding "
              "them (organization not verified?)" + ("" if strict_summary else
              "; pilot run, continuing. Check the traced count with --ledger"))
        ok = ok and not strict_summary
    return ok


def write_api_provenance(cell, d):
    """Write _api.json, which records the model identity the API reported for this cell.

    The resolved model and SDK version are read from the first results sidecar rather than from
    constants, so the file reflects what was served. Return the record, or None if it exists
    already or there are no results yet.
    """
    path = os.path.join(d, "_api.json")
    if os.path.exists(path):
        return
    metas = sorted(f for f in os.listdir(d) if f.endswith(".meta.json"))
    if not metas:
        return
    with open(os.path.join(d, metas[0]), encoding="utf-8") as fh:
        m = json.load(fh)
    spec = frontier_client.MODELS[cell["model"]]
    prov = {
        "provenance": "RECORDED at run time",
        "cell": cell["name"], "replicate": cell["replicate"],
        "api_provider": m.get("api_provider"),
        "model_requested": cell["model"],
        "model_resolved": m.get("api_model_resolved"),
        "model_created_at": spec.get("created_at"),
        "llm_library": m.get("llm_library"),
        "sampling": "none -- the Messages API exposes no temperature, top_p, top_k or seed "
                    "(verified 2026-10-26). Determinism in this tier is measured, not configured.",
        "snapshot_pin": ("alias only -- the 5.5 aliases resolve to themselves, so there is no "
                         "dated snapshot id to pin. created_at above is the best available."),
    }
    if spec["provider"] == "gemini":
        # Gemini accepts temperature but none is sent, and its no-think cells still reason at the
        # lowest level the model allows.
        lv = spec["levels"]
        prov["sampling"] = ("none sent -- the Gemini API accepts temperature, but the frontier "
                            "tier runs at vendor defaults. Determinism is measured, not "
                            "configured.")
        prov["thinking_level"] = lv[1] if cell["think"] else lv[0]
        prov["thinking_note"] = ("Gemini 4 cannot turn thinking off; the nothink cell runs at "
                                 f"'{lv[0]}', the lowest level accepted.")
        prov["snapshot_pin"] = "model_version as reported by the API (model_resolved above)."
    if spec["provider"] == "openai":
        lv = spec["levels"]
        level = lv[1] if cell["think"] else lv[0]
        prov["sampling"] = ("none sent -- the Responses API accepts temperature, but the frontier "
                            "tier runs at vendor defaults. Determinism is measured, not "
                            "configured.")
        prov["reasoning_effort_sent"] = level or "(omitted: model default)"
        prov["reasoning_effort_reported"] = m.get("thinking_level_reported",
                                                  "see thinking_level per row")
        prov["thinking_note"] = (f"no-think = lowest effort the model accepts ('{lv[0]}'); think = "
                                 "reasoning_effort_sent, or the model's default if omitted.")
        prov["snapshot_pin"] = "the model id the API reports per response (model_resolved above)."
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(prov, fh, indent=1)
    return prov


def arm_guard(cell, cap_usd, pilot):
    """Configure frontier_client's spend guard for this cell through environment variables.

    Totals persist in the cell directory, so a resumed run counts what was already billed.
    """
    d = cell_dir(cell)
    os.makedirs(d, exist_ok=True)
    pi, po = frontier_cost.PRICES[cell["model"]]
    os.environ[frontier_client.GUARD_FILE] = os.path.abspath(os.path.join(d, "_guard.json"))
    os.environ[frontier_client.GUARD_CAP] = f"{cap_usd:.2f}"
    os.environ[frontier_client.GUARD_PRICE] = f"{pi},{po}"
    os.environ[frontier_client.GUARD_PAIRS] = str(pilot or 0)


def guard_state(cell):
    """Return the cell's running spend totals, or None if nothing has been billed."""
    try:
        with open(os.path.join(cell_dir(cell), "_guard.json"), encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return None


def run_cell(cell, manuscripts, timeout):
    """Score every unfinished manuscript in one cell.

    Return True if all succeeded, False if any failed, or "guard" if the spend guard stopped it.
    --num-ctx is not passed because the hosted APIs have no such setting.
    """
    d = cell_dir(cell)
    os.makedirs(d, exist_ok=True)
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
               "--replicate", str(cell["replicate"]),
               "--output", out, "--resume"] + cell["flags"]
        print(f"    {man} ...", end="", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout)
        if r.returncode == 3:
            # Exit code 3 is the spend guard, not a crash, and it stops the whole run.
            print(" stopped by the spend guard")
            print("      " + (r.stderr or "").strip().splitlines()[-1])
            return "guard"
        if r.returncode != 0:
            ok = False
            print(f" FAILED rc={r.returncode}")
            print("      " + (r.stderr or "")[-400:].replace("\n", "\n      "))
            continue
        print(f" {time.time() - t0:.0f}s")
    prov = write_api_provenance(cell, d)
    if prov:
        print(f"    [resolved={prov['model_resolved']!r} sdk={prov['llm_library']!r}]")
    return ok


def ledger():
    """Print measured spend, refusals and reasoning traces for every saved cell.

    Spend uses the token counts recorded per row. A row counts as reasoned
    if it has a trace or reported reasoning tokens. A model using adaptive reasoning may decline on any item, so empty
    traces are reported as a rate rather than as an error. The rate alone does not show whether a
    trace was declined or withheld; the --probe check tests that before a run.
    """
    if not os.path.isdir(OUT_DIR):
        print(f"{OUT_DIR} does not exist yet; nothing has run.")
        return 0
    total = 0.0
    rows = []
    for run in sorted(os.listdir(OUT_DIR)):
        rd = os.path.join(OUT_DIR, run)
        if not os.path.isdir(rd):
            continue
        for name in sorted(os.listdir(rd)):
            d = os.path.join(rd, name)
            if not os.path.isdir(d):
                continue
            model = next((m for m in frontier_cost.PRICES if run_panel.slug(m) in name), None)
            tin = tout = n = n_think = blank_think = traced = with_trace = refused = 0
            think_tok, level = 0, ""
            for f in sorted(os.listdir(d)):
                if not f.endswith(".csv"):
                    continue
                with open(os.path.join(d, f), encoding="utf-8") as fh:
                    for row in csv.DictReader(fh):
                        if row.get("in_corpus") not in ("True", "true", "1"):
                            continue
                        n += 1
                        tin += int(row.get("prompt_tokens") or 0)
                        tout += int(row.get("gen_tokens") or 0)
                        # A refusal bills the input and leaves the row without a verdict, so it
                        # is counted separately from parse failures.
                        refused += row.get("done_reason") == "refusal"
                        think_tok += int(row.get("think_tokens") or 0)
                        level = level or row.get("thinking_level") or ""
                        if row.get("think") in ("True", "true"):
                            n_think += 1
                            chars = int(row.get("think_chars") or 0)
                            traced += chars
                            blank_think += not chars and not int(row.get("think_tokens") or 0)
                            with_trace += chars > 0
            if not n:
                continue
            pi, po = frontier_cost.PRICES.get(model, (0.0, 0.0))
            cost = tin / 1e6 * pi + tout / 1e6 * po
            total += cost
            rows.append((run, name, n, tin, tout, cost, n_think, blank_think, traced,
                         with_trace, refused, think_tok, level))
    print(f"{'run':>5} {'cell':<40} {'pairs':>6} {'out tok':>9} {'$':>7} {'refused':>9}  "
          f"reasoning trace")
    print("-" * 112)
    dead, declined = [], []
    for run, name, n, tin, tout, cost, n_think, blank, traced, with_trace, refused, think_tok, level in rows:
        if level and not n_think:
            # Some models cannot turn reasoning off, so show what the no-think cell still used.
            lever = (f"no-think cell at level={level}: {think_tok:,} thinking tokens "
                     f"({think_tok / max(tout, 1):.0%} of output)")
        elif not n_think:
            lever = "-- (no-think cell)"
        elif blank == n_think:
            lever = f"declined on all {n_think} rows (no trace or reasoning tokens)"
            dead.append(f"{run}/{name}")
        else:
            lever = (f"{n_think - blank}/{n_think} reasoned, {with_trace} with a trace"
                     + (f" (mean {traced / with_trace:.0f} chars)" if with_trace else "")
                     + (f", {blank} declined" if blank else ""))
        if refused:
            declined.append(f"{run}/{name}: {refused}/{n} ({refused / n:.1%})")
        print(f"{run:>5} {name:<40} {n:>6} {tout:>9,} {cost:>7.3f} "
              f"{(f'{refused} ({refused / n:.0%})' if refused else '-'):>9}  {lever}")
    print("-" * 112)
    print(f"{'Measured spend':<53} {total:>31.2f}")
    think_rows = [r for r in rows if "__think__" in r[1]]
    plain_rows = [r for r in rows if "__nothink__" in r[1]]
    if think_rows and plain_rows:
        tm = (sum(r[4] / r[2] for r in think_rows) / len(think_rows)) / \
             (sum(r[4] / r[2] for r in plain_rows) / len(plain_rows))
        print(f"\nMeasured thinking output multiplier: {tm:.2f}x "
              f"(frontier_cost.THINK_OUT_MULT = {THINK_OUT_MULT}). "
              f"{'Update it.' if abs(tm - THINK_OUT_MULT) > 0.3 else 'Agrees.'}")
    if declined:
        print("\nProvider refusals (done_reason='refusal'). The input is billed and the row has no "
              "verdict, so the cell is incomplete by this many pairs:")
        for d in declined:
            print("  " + d)
        print("  These are not parse failures and may not be missing at random. State how they "
              "were handled when comparing such a cell with a complete one.")
    if dead:
        print(f"\n{len(dead)} think cell(s) returned no reasoning trace on any row:\n  "
              + "\n  ".join(dead))
        print("  If --probe shows that these models can return a trace, they declined to reason on "
              "every item, and the think and no-think cells are effectively one condition.")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--go", action="store_true", help="actually run (default is a dry listing)")
    ap.add_argument("--probe", action="store_true",
                    help="check each model with short billable calls, then stop")
    ap.add_argument("--ledger", action="store_true", help="measured spend from the artifacts")
    ap.add_argument("--cells", type=int, default=None, help="run at most N outstanding cells")
    ap.add_argument("--model", default=None, help="restrict to these models (comma-separated)")
    ap.add_argument("--only", default=None, help="exact cell names, comma-separated")
    ap.add_argument("--replicates", type=int, default=3,
                    help="how many replicates to plan (default 3)")
    ap.add_argument("--think-mult", type=float, default=THINK_OUT_MULT,
                    help=f"output-token multiplier for think cells (default {THINK_OUT_MULT}); "
                         f"--ledger prints the measured value")
    ap.add_argument("--max-spend", type=float, default=15.0,
                    help="refuse to start if the estimate for the selected cells exceeds this "
                         "(default 15.00)")
    ap.add_argument("--timeout", type=int, default=7200, help="per-manuscript timeout (s)")
    ap.add_argument("--manuscripts", default=None,
                    help="run only these manuscripts (comma-separated, e.g. Greaney-2019); for a "
                         "targeted pilot. The cell stays incomplete until a run without it")
    ap.add_argument("--pilot", type=int, default=0,
                    help="stop each cell after this many pairs and report measured $/pair; the "
                         "pilot rows are kept and a later full run resumes from them")
    ap.add_argument("--cell-cap", type=float, default=None,
                    help="per-cell spend cap in dollars, checked before every call "
                         "(default 1.5x the cell's estimate, at least 1.00)")
    args = ap.parse_args()

    if args.ledger:
        return ledger()

    models = list(frontier_client.ACTIVE)
    if args.model:
        want = {m.strip() for m in args.model.split(",") if m.strip()}
        unknown = want - set(frontier_client.MODELS)
        if unknown:
            sys.exit(f"--model: not wired: {', '.join(sorted(unknown))}\n"
                     f"wired: {', '.join(sorted(frontier_client.MODELS))}")
        # Follow the order of MODELS so that the listing is the same on every run.
        models = [m for m in frontier_client.MODELS if m in want]

    if args.probe:
        print(f"Live check of {len(models)} model(s) with short billable calls.\n")
        return 0 if probe(models) else 1

    manuscripts = run_panel.manuscripts_in_sample()
    if args.manuscripts:
        want = {m.strip().lower() for m in args.manuscripts.split(",")}
        manuscripts = {m: n for m, n in manuscripts.items()
                       if m.lower() in want or m.lower().split("-")[0] in want}
        if not manuscripts:
            sys.exit(f"--manuscripts matched nothing in the sample: {args.manuscripts}")
    n_pairs = sum(manuscripts.values())
    todo = cells(models, args.replicates, args.think_mult)
    if args.only:
        names = {n.strip() for n in args.only.split(",") if n.strip()}
        unknown = names - {c["name"] for c in todo}
        if unknown:
            sys.exit(f"--only: no such cell: {', '.join(sorted(unknown))}")
        todo = [c for c in todo if c["name"] in names]

    print(f"Sample: {n_pairs} pairs across {len(manuscripts)} manuscripts ({MANIFEST})")
    print(f"Tier:   {len(todo)} cells, {len(models)} model(s), N={args.replicates}, "
          f"reasoning = {'/'.join(l for _, l in LEVERS)}\n")
    print(f"{'cell':<40} {'rep':>3} {'cond':<9} {'est $':>7}  state")
    pending, est = [], 0.0
    for c in todo:
        done = cell_done(c, manuscripts)
        if not done:
            pending.append(c)
            est += c["dollars"]
        print(f"{c['name']:<40} {c['replicate']:>3} {c['condition']:<9} "
              f"{c['dollars']:>7.2f}  {'done' if done else 'pending'}")

    print(f"\n{len(pending)} cell(s) pending ≈ ${est:.2f}")
    if args.think_mult == frontier_cost.THINK_OUT_MULT:
        print(f"  think cells priced at {args.think_mult}x output, measured on claude-haiku-5-5. "
              f"Other models may reason longer; check with --ledger.")
    else:
        print(f"  think cells priced at {args.think_mult}x output (your override; the default "
              f"is {frontier_cost.THINK_OUT_MULT}).")
    print("  Prices are in study/frontier_cost.py, with the date they were read."
          "")

    if not args.go:
        print("\nDry run. Re-run with --go to execute.")
        return 0

    if args.cells:
        pending = pending[: args.cells]
        est = sum(c["dollars"] for c in pending)
        print(f"\nRunning the next {len(pending)} outstanding cell(s) ≈ ${est:.2f}")
    if est > args.max_spend:
        sys.exit(f"\nRefusing to start: estimate ${est:.2f} exceeds --max-spend "
                 f"${args.max_spend:.2f}.\n"
                 f"Raise it (--max-spend {est:.2f}) or narrow the run with --cells / "
                 f"--only / --replicates 1.")

    # One lock per cell: different cells share no output, so they may run at the same time, but
    # two runs of the same cell exclude each other.
    for c in pending:
        acquire(f"frontier-{c['name']}-rep{c['replicate']}")
    print("\npreflight: checking that each model returns a reasoning trace")
    if not probe(sorted({c["model"] for c in pending if c["think"]}) or [],
                 strict_summary=not args.pilot):
        sys.exit("Preflight failed; no cells were run.")

    failed = []
    for i, c in enumerate(pending, 1):
        print(f"\n[{i}/{len(pending)}] {c['name']}  rep{c['replicate']}  (~${c['dollars']:.2f})",
              flush=True)
        cap = args.cell_cap if args.cell_cap is not None else max(1.0, 1.5 * c["dollars"])
        arm_guard(c, cap, args.pilot)
        print(f"    live cap ${cap:.2f}" + (f", pilot {args.pilot} pairs" if args.pilot else ""))
        res = run_cell(c, manuscripts, args.timeout)
        g = guard_state(c)
        if g and g["calls"]:
            print(f"    billed so far: ${g['usd']:.2f} over {g['calls']} calls "
                  f"(${g['usd'] / g['calls']:.3f}/pair, "
                  f"{g['out_tok'] / g['calls']:.0f} out tok/pair, "
                  f"{g['capped']} hit the output cap) -> full cell "
                  f"~${g['usd'] / g['calls'] * len(pairs_in_sample()):.2f}")
        if res == "guard":
            print("\nStopped by the guard. Nothing further runs; see the line above.")
            return 0 if args.pilot else 1
        if not res:
            failed.append(f"{c['name']} rep{c['replicate']}")
    print(f"\nFRONTIER: {len(pending) - len(failed)} cell(s) completed, {len(failed)} failed")
    for f in failed:
        print("  failed:", f)
    print("\nRun `python study/run_frontier.py --ledger` for measured spend and reasoning traces.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
