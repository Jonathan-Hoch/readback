"""List prices of the commercial models, and the estimated cost of running them.

    python study/frontier_cost.py
    python study/frontier_cost.py --out-tokens 3000    # assume longer answers

run_frontier.py imports the prices and token counts from here. The estimate covers one run of a
model's four configurations (reasoning on or off, zero-shot or few-shot). The cost of runs that have
been made comes from their token counts: run_frontier.py --ledger.
"""
import argparse
import sys

# US dollars per million tokens (input, output), standard tier, read from the vendors' own pages on
# 2026-12-29: platform.claude.com/docs/en/about-claude/pricing, developers.openai.com/api/docs/pricing
# and aistudio.google.com/docs/pricing. Reasoning tokens are billed as output. Claude Haiku 5.5 costs
# more above 100,000 prompt tokens and the GPT-6 models above 272,000; no prompt in this study is
# near either limit.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-fable-5-2": (8.00, 40.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-sonnet-5": (3.00, 15.00),
    "claude-opus-5": (5.00, 25.00),
    "gpt-6.3-astra": (8.00, 40.00),
    "gpt-6.2-sol": (2.00, 10.00),
    "gpt-6-luna": (0.10, 0.50),
    "gemini-4-carbon": (4.00, 20.00),
    "gemini-4-neon": (3.00, 15.00),
    "gemini-4-hydrogen": (1.50, 7.50),
}

# Models included in the total. The others are priced for comparison only.
ACTIVE = ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5",
          "gemini-4-carbon", "gemini-4-neon", "gemini-4-hydrogen",
          "gpt-6.3-astra", "gpt-6.2-sol", "gpt-6-luna")

ITEMS = 117
# Mean (input, output) tokens per pair, measured on the first run of Claude Haiku 5.5.
MEASURED = {"zeroshot": (7359, 582), "fewshot": (9026, 570)}
LEVERS = ("nothink", "think")
# Output tokens with reasoning on, relative to off. In the Haiku 5.5 run the two were within 0.5%.
THINK_OUT_MULT = 1.0
BATCH_DISCOUNT = 0.50


def tokens_per_run(items, out_tokens=None, think_mult=THINK_OUT_MULT):
    """Return (input, output) tokens for one run of a model's four configurations."""
    tokens_in = items * sum(i for i, _ in MEASURED.values()) * len(LEVERS)
    per_shot = [out_tokens or o for _, o in MEASURED.values()]
    return tokens_in, items * sum(per_shot) * (1 + think_mult)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--items", type=int, default=ITEMS, help="pairs per configuration")
    ap.add_argument("--out-tokens", type=int, default=None,
                    help="output tokens per pair, instead of the measured mean")
    ap.add_argument("--think-mult", type=float, default=THINK_OUT_MULT,
                    help=f"output multiplier with reasoning on (default {THINK_OUT_MULT})")
    args = ap.parse_args()

    tokens_in, tokens_out = tokens_per_run(args.items, args.out_tokens, args.think_mult)
    print(f"one run of a model: {len(LEVERS) * len(MEASURED)} configurations, {args.items} pairs "
          f"each, {tokens_in:,.0f} input and {tokens_out:,.0f} output tokens\n")
    print(f"{'model':<22} {'US$ per run':>12} {'batch API':>12}")
    total = 0
    for model, (price_in, price_out) in PRICES.items():
        cost = tokens_in / 1e6 * price_in + tokens_out / 1e6 * price_out
        if model in ACTIVE:
            total += cost
        note = "" if model in ACTIVE else "   (not in total)"
        print(f"{model:<22} {cost:>12.2f} {cost * BATCH_DISCOUNT:>12.2f}{note}")
    print(f"{'total':<22} {total:>12.2f} {total * BATCH_DISCOUNT:>12.2f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
