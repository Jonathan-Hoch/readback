"""Combine each configuration's seven per-manuscript CSVs into the one file eval_harness.py reads.

    python analysis/code/collect_cells.py            # list every configuration and its status
    python analysis/code/collect_cells.py --write    # also write analysis/build/cells/*.csv

A "cell" is one configuration in one run: a model, a reasoning setting and a prompt. A cell that is
missing a manuscript, or has fewer than 117 pairs, is reported and not written unless
--allow-partial is given. A repeated (manuscript, pair_id) is always refused. Commercial runs carry
four columns the open-weight runs lack; missing columns are left empty.

The printed counts are: usable, rows with one of the three verdicts (the denominator of every
agreement statistic for that cell); unparsed, rows with no readable verdict; and refused, rows the
model declined to answer.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

from common import BUILD, LEVELS, ROOT

OUT = BUILD / "cells"
TREES = [
    ("local", ROOT / "study" / "panel_v12"),
    ("frontier", ROOT / "study" / "frontier_v1"),
]
MANUSCRIPTS = ("ainslie", "babcock", "bommarito", "gando", "greaney", "miyai", "yousufuddin")
EXPECTED_PAIRS = 117
# Directories whose name contains one of these hold unfinished runs.
EXCLUDED = ("incomplete", "abandoned", "crash", "invalid")


def cells():
    """Yield (tier, run, cell name, directory) for every finished cell."""
    for tier, tree in TREES:
        if not tree.is_dir():
            continue
        for run in sorted(p for p in tree.glob("run*") if p.is_dir()):
            for d in sorted(p for p in run.iterdir() if p.is_dir()):
                if not d.name.startswith("_") and not any(w in d.name.lower() for w in EXCLUDED):
                    yield tier, run.name, d.name, d


def read_cell(directory: Path):
    """Return the union of columns, all rows, and the manuscripts present in one cell."""
    header, rows, present = [], [], []
    for manuscript in MANUSCRIPTS:
        path = directory / f"{manuscript}.csv"
        if not path.exists():
            continue
        present.append(manuscript)
        with path.open(encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            header += [c for c in reader.fieldnames or [] if c not in header]
            for row in reader:
                row["manuscript"] = (row.get("manuscript") or "").strip() or manuscript
                rows.append(row)
    return header, rows, present


def census(rows):
    """Return the number of usable, unparsed and refused rows."""
    verdicts = [(r.get("verdict") or "").strip() for r in rows]
    refused = sum((r.get("done_reason") or "").strip() == "refusal" for r in rows)
    return sum(v in LEVELS for v in verdicts), verdicts.count("Unparsed"), refused


def dup_keys(rows):
    """Return every (manuscript, pair_id) that appears more than once."""
    seen, duplicates = set(), []
    for r in rows:
        key = ((r.get("manuscript") or "").strip(), (r.get("pair_id") or "").strip())
        if key in seen:
            duplicates.append(key)
        seen.add(key)
    return duplicates


def cell_state(rows, present):
    """Return "ok" or a short description of what is wrong with a cell."""
    duplicates = dup_keys(rows)
    missing = [m for m in MANUSCRIPTS if m not in present]
    if duplicates:
        return f"DUPLICATE x{len(duplicates)}"
    if missing:
        return "MISSING " + ",".join(missing)
    if len(rows) != EXPECTED_PAIRS:
        return f"SHORT {len(rows)}/{EXPECTED_PAIRS}"
    return "ok"


def write_cell(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=header, extrasaction="ignore", restval="")
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true", help="write the combined CSVs")
    ap.add_argument("--allow-partial", action="store_true",
                    help=f"also write cells with fewer than {EXPECTED_PAIRS} pairs")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    inventory = []
    print(f"{'tier':<9} {'run':<5} {'cell':<46} {'rows':>5} {'usable':>6} {'unpars':>6} "
          f"{'refus':>5}  state")
    for tier, run, name, directory in cells():
        header, rows, present = read_cell(directory)
        if not rows:
            continue
        usable, unparsed, refused = census(rows)
        state = cell_state(rows, present)
        print(f"{tier:<9} {run:<5} {name:<46} {len(rows):>5} {usable:>6} {unparsed:>6} "
              f"{refused:>5}  {state}")
        filename = f"{tier}__{run}__{name}.csv"
        inventory.append({"tier": tier, "run": run, "cell": name, "rows": len(rows),
                          "usable": usable, "unparsed": unparsed, "refused": refused,
                          "state": state, "file": filename})
        partial_ok = args.allow_partial and not state.startswith("DUPLICATE")
        if args.write and (state == "ok" or partial_ok):
            write_cell(args.out / filename, header, rows)

    problems = [c for c in inventory if c["state"] != "ok"]
    print(f"\n{len(inventory)} cells; {len(problems)} not complete")
    for c in problems:
        print(f"  {c['tier']}/{c['run']}/{c['cell']}: {c['state']}")
    if args.write:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "_inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
        print(f"wrote {len(list(args.out.glob('*__*.csv')))} combined files to {args.out}")
    return 1 if problems and args.write and not args.allow_partial else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
