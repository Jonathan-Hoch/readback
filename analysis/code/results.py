"""Read the analysis outputs that the figures and tables share."""
import re
import sys

import pandas as pd

from common import BUILD, DEFAULT_REASONING, LOWEST_REASONING, ROOT
from figure_style import MODEL_NAMES, PROMPT_NAMES, REASONING_NAMES

sys.path.insert(0, str(ROOT / "study"))
from frontier_cost import PRICES  # noqa: E402

N_PAIRS = 117
BACKEND_CELL = "qwen3.6-35b__nothink__zeroshot"
# One configuration per open-weight model was run twice under identical settings. The first run of
# gpt-oss-120b has no recorded compute backend, so its second and third runs are compared.
REPEATED = {
    "deepseek-r1-32b__native__zeroshot": ("run1", "run2"),
    "gemma4-31b__direct__zeroshot": ("run1", "run2"),
    "gpt-oss-120b__low__zeroshot": ("run2", "run3"),
    "gpt-oss-20b__low__zeroshot": ("run1", "run2"),
    "llama3.1-8b__direct__zeroshot": ("run1", "run2"),
    "llama3.3-70b__direct__zeroshot": ("run1", "run2"),
    "mistral-small-24b__direct__zeroshot": ("run1", "run2"),
    "muse-glimmer-30b__nothink__zeroshot": ("run1", "run2"),
    "qwen3.6-27b__nothink__zeroshot": ("run1", "run2"),
    "qwen3.8-27b__nothink__zeroshot": ("run1", "run2"),
}


def load_results():
    """One row per first-run configuration: agreement statistics and display names."""
    cells = pd.read_csv(BUILD / "results_cells.csv")
    results = cells[(cells.report == "strict_drop") & (cells.run == "run1")].copy()
    results["f1_partial"] = results.cell.map(partial_f1())
    results["name"] = results.model.map(MODEL_NAMES)
    results["commercial"] = results.tier.eq("frontier")
    reasoning = results.lever.map(REASONING_NAMES)
    off = results.lever.eq("nothink")
    reasoning[off & results.model.isin(DEFAULT_REASONING)] = "default reasoning"
    reasoning[off & results.model.isin(LOWEST_REASONING)] = "lowest reasoning"
    results["config"] = (reasoning + ", "
                         + results["shot"].map(PROMPT_NAMES))
    return results


def partial_f1():
    """F1 for partially substantiated on the three-level scheme, by configuration."""
    text = (BUILD / "reports/three_drop.md").read_text(encoding="utf-8")
    scores = {}
    for block in re.split(r"\n## ", text):
        name = block.splitlines()[0].strip().removesuffix(".csv")
        row = re.search(r"\| Partially substantiated \| [\d.]+ \| [\d.]+ \| ([\d.]+) \|", block)
        if row:
            scores[name] = float(row.group(1))
    return scores


def read_run(directory):
    """Verdicts of one run directory, indexed by manuscript and pair."""
    frames = [pd.read_csv(path, usecols=["manuscript", "pair_id", "verdict"])
              for path in sorted(directory.glob("*.csv"))]
    return pd.concat(frames).set_index(["manuscript", "pair_id"]).verdict


def count_changed(a, b):
    """Number of pairs whose verdict differs between two runs, and the number compared."""
    joined = pd.concat([a, b], axis=1, join="inner")
    return int((joined.iloc[:, 0] != joined.iloc[:, 1]).sum()), len(joined)


def repeat_runs():
    """(model name, verdicts unchanged on a repeat run), least reproducible first."""
    unchanged = []
    for cell, (first, second) in REPEATED.items():
        runs = [read_run(ROOT / "study/panel_v12" / run / cell) for run in (first, second)]
        changed, compared = count_changed(*runs)
        unchanged.append((MODEL_NAMES[cell.split("__")[0]], compared - changed))
    return sorted(unchanged, key=lambda item: (item[1], item[0]))


def backend_runs():
    """Runs of one configuration on the CPU and on the GPU (ROCm) backend."""
    cpu = {f"CPU {i}": read_run(ROOT / f"study/panel_v12/run{i}" / BACKEND_CELL)
           for i in (1, 2, 3, 4)}
    gpu = {f"ROCm {i}": read_run(ROOT / f"study/gpu_determinism/run{i}" / BACKEND_CELL)
           for i in (1, 2, 3)}
    return cpu, gpu


def ledger():
    """Cost, refusals and pairs with reasoning for each commercial configuration."""
    rows = []
    for folder in sorted((ROOT / "study/frontier_v1/run1").glob("*__*__*")):
        model, lever, _ = folder.name.split("__")
        run = pd.concat([pd.read_csv(path) for path in sorted(folder.glob("*.csv"))])
        run = run[run.in_corpus.astype(str).isin(["True", "true", "1"])]
        price_in, price_out = PRICES[model]
        # OpenAI often reports reasoning tokens without returning a summary, so either one counts.
        # The first Claude runs have no think_tokens column.
        counts = run.reindex(columns=["think_chars", "think_tokens"]).fillna(0)
        reasoned = (counts > 0).any(axis=1)
        rows.append({
            "cell": f"frontier__run1__{folder.name}", "model": model, "lever": lever,
            "usd": (run.prompt_tokens.sum() * price_in + run.gen_tokens.sum() * price_out) / 1e6,
            "reasoned": int(reasoned.sum()) if lever == "think" else None,
            "n": len(run), "refused": int((run.done_reason == "refusal").sum())})
    return pd.DataFrame(rows)


def latencies():
    """Seconds per pair for every model answer, and for every expert rating."""
    frames = []
    for path in sorted((BUILD / "cells").glob("*__run1__*.csv")):
        frame = pd.read_csv(path, usecols=["latency_s", "verdict"])
        frame["tier"], _, frame["model"] = path.stem.split("__")[:3]
        frames.append(frame)
    ratings = pd.read_csv(ROOT / "study/gold_expert.csv")
    return pd.concat(frames), ratings.minutes.dropna() * 60
