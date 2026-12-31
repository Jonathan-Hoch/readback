# readback

**Read-back verification for citations.** For each claim in a manuscript, readback finds the passages of the cited source that bear on it and asks a language model whether the source supports the claim: fully substantiated, partially substantiated, or unsubstantiated.

This repository holds the code and data for the paper:

> Hoch JW, He Z, Watso JC, Robinson AT. An evaluation design for checking citations with large language models, with an expert-adjudicated case study in physiology. Manuscript under review.

## Reproduce the paper

Python 3.12 or later. No model is called and nothing is downloaded.

```
pip install -r requirements.txt
python reproduce.py
pytest tests/test_statistics.py tests/test_eval_harness_keys.py
```

The other test files exercise the pipeline and need `requirements-pipeline.txt`. Tests that need files withheld from this release are skipped.

`reproduce.py` takes about 10 minutes. It writes the tables and figures to `output/` and the intermediate results to `analysis/build/`. Bootstraps are seeded, so the output is the same on every run. The registered mixed-effects model needs R with lme4 and is run separately, after `reproduce.py`: `Rscript analysis/code/registered_mixed_model.R`.

| Script in `analysis/code/` | Produces |
|---|---|
| `paper_tables.py` | Tables 1 to 4 |
| `paper_figures.py` | Figures 1 to 6 |
| `supp_heatmaps.py` | Figure S1 |
| `contrasts.py`, `tier_baseline.py` | The pre-registered comparisons (reasoning on and off, commercial and open-weight models, baselines), and few-shot examples, which are descriptive |
| `registered_analyses.py`, `registered_mixed_model.R` | The same comparisons as the [registration](https://doi.org/10.17605/OSF.IO/X2ZU4) specified them |
| `human_agreement.py`, `expert_scale.py`, `model_vs_expert.py` | Agreement between the experts, and between each model and each expert |
| `sensitivity_analyses.py`, `adjudicated_check.py` | Sensitivity analyses, including the adjudicated reference standard |
| `power_analysis.py` | Precision for the planned sample size |

Two analyses are not rebuilt, because they need the full text of the cited sources: quote fidelity (`quote_fidelity.py`) and the retrieval check (`retrieval_check.py`). The retrieval check's classifications are in `study/retrieval_check_judgments.csv`.

## What is here

| Path | Contents |
|---|---|
| `ingest.py`, `parse_claims.py`, `verify_citations.py`, `query.py`, `rerank.py`, `prompts.py`, `config.py` | The pipeline: index cited PDFs, extract claims, retrieve passages, ask the model |
| `eval_harness.py` | Scoring against the reference standard: κ, macro-F1, inverse-probability weights, cluster bootstrap |
| `baselines.py` | Non-language-model baselines (lexical overlap, cosine, NLI, reranker). The paper does not report the cosine baseline |
| `study/run_panel.py`, `study/run_frontier.py` | Drivers for the open-weight (Ollama) and commercial runs. They document how the runs were made; they need the withheld source index, and the Ollama scripts were written for Windows |
| `study/corpus_counts.csv` | Claims and claim-citation pairs per manuscript, and how many were sampled |
| `study/sample_manifest.csv` | The 117 sampled claim-citation pairs with strata and selection probabilities |
| `study/gold_expert.csv` | The two experts' ratings, one row per rating: verdict, sub-label, confidence, minutes |
| `study/prior_verdicts.csv` | Every distinct verdict an expert recorded on an item that was changed or re-saved, including the final one; used by the range-agreement check |
| `study/adjudication_proposals.csv` | Proposed resolutions of the 14 disputed pairs, reviewed by both experts (secondary analysis) |
| `study/panel_v12/`, `study/frontier_v1/` | The 100 reported configurations and their repeat runs: one CSV per manuscript per configuration, with run metadata. The 22 open-weight runs made before the compute backend was recorded have no `_backend.json` |
| `study/frontier_v1/_default_reasoning_2026-10/` | First runs of three Claude configurations, which left the reasoning setting at the vendor default (on). They were repeated with reasoning disabled, and `run1/` holds the repeats |
| `study/opus_resubmission.csv` | Verdicts on 25 pairs submitted to Claude Opus 5.5 a second time |
| `study/gpu_determinism/`, `study/gpu_rerun/` | Repeat runs on the GPU backend (Figure 5), and the same configurations run on the GPU and CPU |
| `study/baselines/` | Baseline outputs |
| `study/newman/` | Each manuscript's reference list as resolved to DOIs by script. A few entries are wrong (truncated DOIs, duplicated numbers, or the manuscript's own DOI); none belongs to a sampled pair |
| `analysis/code/` | The analysis scripts behind the tables, figures and statistics |
| `docs/fewshot_exemplars.txt` | The worked examples in the few-shot prompt |
| `tests/` | Unit tests of the statistics against hand calculations and reference libraries |

The experts are identified as `rater1` and `rater2`.

## What is not here

- **Free text.** The run CSVs keep each verdict, its metadata and timing, but not the retrieved source passages, the model's written explanation or reasoning trace, the claim sentences, or the experts' notes. The passages and claim sentences are quoted from copyrighted articles.
- **The cited PDFs and the vector store** built from them, for the same reason. `study/newman/` lists every DOI, so the corpus can be rebuilt from a library with access.

- **Two small comparisons.** The runs under the other Ollama installations and the five re-submitted refusals (Supplement S5) are reported in the paper but not released.

To run the pipeline on your own manuscript, install `requirements-pipeline.txt` and a local [Ollama](https://ollama.com) server, then see the usage notes at the top of `ingest.py`, `parse_claims.py` and `verify_citations.py`.

## License

Code: MIT (`LICENSE`). Data under `study/`: CC BY 4.0 (`LICENSE-DATA.md`).

## How to cite

Cite the paper above; `CITATION.cff` has the record.
