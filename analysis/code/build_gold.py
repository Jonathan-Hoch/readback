"""Build the reference-standard label files from the experts' ratings.

    python analysis/code/build_gold.py

Input: study/gold_expert.csv, one row per rating, and study/adjudication_proposals.csv.
Output, one row per pair:

    study/gold_labels.csv                  primary: the 103 settled pairs (77 rated by one expert,
                                           26 on which both experts gave the same verdict)
    analysis/build/gold_adjudicated.csv    all 117; the 14 disputed pairs take the verdict proposed
                                           by the first author and reviewed by both experts
    analysis/build/gold_bound_rater1.csv   all 117; disputed pairs take Rater 1's verdict
    analysis/build/gold_bound_rater2.csv   all 117; disputed pairs take Rater 2's verdict

An agreed pair takes the lower of the two confidence ratings.
"""
import collections
import csv

from common import BUILD, RATER_KEYS, ROOT, read_csv

COLUMNS = ["manuscript", "pair_id", "claim_id", "verdict", "confidence", "label_source", "n_raters"]


def build_labels(ratings, proposals):
    """Return {name: rows} for the primary, adjudicated, rater1 and rater2 label sets."""
    by_pair = collections.defaultdict(dict)
    for row in ratings:
        by_pair[(row["manuscript"], row["pair_id"])][row["rater_key"]] = row
    proposed = {(row["manuscript"], row["pair_id"]): row["verdict"] for row in proposals}

    labels = {"primary": [], "adjudicated": [], "rater1": [], "rater2": []}
    for (manuscript, pair_id), by_rater in sorted(by_pair.items()):
        rows = list(by_rater.values())
        base = {"manuscript": manuscript, "pair_id": pair_id, "claim_id": rows[0]["claim_id"],
                "n_raters": len(rows)}
        if len({row["verdict"] for row in rows}) == 1:
            settled = {**base, "verdict": rows[0]["verdict"],
                       "confidence": min(int(row["confidence"]) for row in rows),
                       "label_source": "agreed" if len(rows) == 2 else rows[0]["rater_key"]}
            for label_set in labels.values():
                label_set.append(settled)
            continue
        labels["adjudicated"].append({**base, "verdict": proposed[(manuscript, pair_id)],
                                      "confidence": "", "label_source": "adjudicated"})
        for name, key in zip(("rater1", "rater2"), RATER_KEYS):
            labels[name].append({**base, "verdict": by_rater[key]["verdict"],
                                 "confidence": by_rater[key]["confidence"],
                                 "label_source": f"disputed:{name}"})
    return labels


def main():
    labels = build_labels(read_csv(ROOT / "study/gold_expert.csv"),
                          read_csv(ROOT / "study/adjudication_proposals.csv"))
    paths = {"primary": ROOT / "study/gold_labels.csv",
             "adjudicated": BUILD / "gold_adjudicated.csv",
             "rater1": BUILD / "gold_bound_rater1.csv",
             "rater2": BUILD / "gold_bound_rater2.csv"}
    for name, path in paths.items():
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(labels[name])
        counts = collections.Counter(row["verdict"] for row in labels[name])
        summary = "  ".join(f"{verdict}={n}" for verdict, n in sorted(counts.items()))
        print(f"{path.relative_to(ROOT)}: {len(labels[name])} pairs  {summary}")
    print(f"disputed pairs: {len(labels['adjudicated']) - len(labels['primary'])}")


if __name__ == "__main__":
    main()
