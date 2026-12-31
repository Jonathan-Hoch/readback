"""Rebuild every table and figure in the paper from the released data.

    python reproduce.py

Writes intermediate results to analysis/build/ and the tables and figures to output/. Takes about
10 minutes on a laptop. No model is called and nothing is downloaded. Bootstraps are seeded, so a
rerun gives the same output.

The registered mixed model needs R with lme4 and is run separately:
    Rscript analysis/code/registered_mixed_model.R

Two analyses are not rebuilt because they need copyrighted source text: quote_fidelity.py and
retrieval_check.py in analysis/code/.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "analysis" / "build"
REPORTS = BUILD / "reports"
OUT = ROOT / "output"
GOLD = ROOT / "study" / "gold_labels.csv"


def run(script, *args, log=None):
    """Run a script, stopping on failure, and save its printed output if a log name is given."""
    print("running", script, flush=True)
    result = subprocess.run([sys.executable, "-X", "utf8", script, *map(str, args)], cwd=ROOT,
                            check=True, stdout=subprocess.PIPE if log else None, text=True,
                            encoding="utf-8")
    if log:
        (BUILD / log).write_text(result.stdout, encoding="utf-8")


def score_configurations():
    """Score every configuration, then the baselines, against the reference standard."""
    options = ["--weights", "study/sample_manifest.csv", "--bootstrap", 2000,
               "--confidence-col", "confidence"]
    configurations = sorted((BUILD / "cells").glob("*.csv"))
    rater1, rater2 = BUILD / "gold_bound_rater1.csv", BUILD / "gold_bound_rater2.csv"
    for name, labels, scheme, nonresponse in [
        ("strict_drop", GOLD, "lancet2strict", "drop"),  # primary analysis
        ("strict_score", GOLD, "lancet2strict", "score"),
        ("strict_bound_rater1", rater1, "lancet2strict", "drop"),
        ("strict_bound_rater2", rater2, "lancet2strict", "drop"),
        ("lenient_drop", GOLD, "lancet2", "drop"),
        ("three_drop", GOLD, "lancet3", "drop"),
        ("three_score", GOLD, "lancet3", "score"),
        ("three_bound_rater1", rater1, "lancet3", "drop"),
        ("three_bound_rater2", rater2, "lancet3", "drop"),
    ]:
        run("eval_harness.py", "--gold", labels, "--models", *configurations, *options,
            "--map", scheme, "--nonresponse", nonresponse, "--out", REPORTS / f"{name}.md")

    baselines = BUILD / "baselines"
    scores = [baselines / f"baseline__{name}.csv" for name in ("nli", "rerank", "lexical")]
    for scheme in ("lancet2strict", "lancet2"):
        run("eval_harness.py", "--gold", GOLD, "--models", baselines / "baseline__majority.csv",
            "--scores", *scores, *options, "--map", scheme,
            "--out", REPORTS / f"baselines_{scheme}.md")


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / "study/baselines", BUILD / "baselines", dirs_exist_ok=True)

    run("analysis/code/collect_cells.py", "--write", log="collect_cells.log")
    run("analysis/code/build_gold.py")
    score_configurations()
    run("analysis/code/parse_reports.py")

    run("analysis/code/human_agreement.py", log="human_agreement.log")
    run("analysis/code/expert_scale.py", log="expert_scale.log")
    run("analysis/code/model_vs_expert.py", log="model_vs_expert.log")
    for scheme, name in (("lancet2strict", "strict"), ("lancet2", "lenient")):
        run("analysis/code/contrasts.py", "--map", scheme, log=f"contrasts_{name}.log")
        run("analysis/code/tier_baseline.py", "--map", scheme, log=f"tier_baseline_{name}.log")
    run("analysis/code/sensitivity_analyses.py", log="sensitivity_analyses.log")
    run("analysis/code/adjudicated_check.py", log="adjudicated_check.log")
    run("analysis/code/registered_analyses.py", log="registered_analyses.log")
    run("analysis/code/power_analysis.py", log="power_analysis.log")

    run("analysis/code/paper_tables.py", "--out", OUT)
    run("analysis/code/paper_figures.py", "--out", OUT)
    run("analysis/code/supp_heatmaps.py", "--out", OUT, log="supp_heatmaps.log")
    print(f"done: tables and figures in {OUT}, intermediate results in {BUILD}")


if __name__ == "__main__":
    main()
