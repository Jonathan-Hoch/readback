"""Turn the eval_harness markdown reports into one CSV, one row per report and configuration.

    python analysis/code/parse_reports.py

Writes analysis/build/results_cells.csv.
"""
import csv
import re

from common import BUILD

NUM = r"(-?[0-9.]+)"
UNWEIGHTED = re.compile(
    r"Pairs vs\. gold: \*\*(\d+)\*\*"
    r".*?Accuracy: \*\*" + NUM + r"%\*\*"
    r".*?κ: \*\*" + NUM + r"\*\*"
    r".*?Macro-F1: \*\*" + NUM)
WEIGHTED = re.compile(
    r"accuracy \*\*" + NUM + r"%\*\* \[" + NUM + "%, " + NUM + r"%\]"
    r".*?κ \*\*" + NUM + r"\*\* \[" + NUM + ", " + NUM + r"\]")


def parse(path):
    """Return one row per configuration in a report."""
    text = path.read_text(encoding="utf-8")
    rows = []
    for block in re.split(r"\n(?=## (?:frontier|local)__)", text)[1:]:
        name = block.split("\n", 1)[0][3:].strip().removesuffix(".csv")
        tier, run, model, lever, shot = name.split("__")
        row = {"report": path.stem, "cell": name, "tier": tier, "run": run, "model": model,
               "lever": lever, "shot": shot}
        if m := UNWEIGHTED.search(block):
            row.update(zip(("n", "acc", "kappa", "macro_f1"), m.groups()))
        if m := WEIGHTED.search(block):
            row.update(zip(("ipw_acc", "ipw_acc_lo", "ipw_acc_hi", "ipw_kappa", "ipw_kappa_lo",
                            "ipw_kappa_hi"), m.groups()))
        for label, prefix in (("single reference", "single"), ("multiple references", "multi")):
            pattern = rf"\| {label} \| (\d+) \| {NUM}% \| {NUM} \| {NUM}%"
            if m := re.search(pattern, block):
                row.update(zip((f"{prefix}_n", f"{prefix}_acc", f"{prefix}_kappa",
                                f"{prefix}_ipw_acc"), m.groups()))
        rows.append(row)
    return rows


def main():
    rows = [row for path in sorted((BUILD / "reports").glob("*.md")) for row in parse(path)]
    columns = list(dict.fromkeys(column for row in rows for column in row))
    out = BUILD / "results_cells.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows from {len({r['report'] for r in rows})} reports)")


if __name__ == "__main__":
    main()
