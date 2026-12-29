"""Prompts for the three-level substantiation scheme used in the study.

The prompts and few-shot examples were fixed before any expert label was scored, so agreement is
not inflated by tuning them on the labels.

Conditions, selected with build():
  - zeroshot     the ordered decision procedure, no examples
  - fewshot      the same procedure plus worked examples from a development manuscript
  - cot          zeroshot plus an instruction to reason step by step
  - fewshot-cot  fewshot plus the same instruction

COMPREHENSION_PROBE is a separate prompt that asks a model to restate the task.

Every condition asks for the same answer format, so one parser reads all runs. The verdict is
Fully substantiated, Partially substantiated or Unsubstantiated; an Unsubstantiated verdict also
carries a reason: contradictory, unrelated or missing.
"""

# Parts shared by all conditions.

_HEADER = """You are checking whether a cited source substantiates a specific claim a scientific manuscript makes about it.

CLAIM: "{claim}"

The manuscript attributes this claim to: {source}

Below are excerpts retrieved from that cited source. Judge ONLY from these excerpts.

EXCERPTS:
{context}
"""

# The claim type matters for methods citations, where small differences in wording or numbers are
# not a mismatch.
_CLAIM_TYPE = """First name the CLAIM TYPE:
- "empirical finding" — a specific result or relationship attributed to the source
- "statistic" — a specific number or value
- "mechanism" — a causal or physiological mechanism
- "methods" — the manuscript is describing its own methods and credits this source for a
  technique it used. Judge only whether the source describes the SAME GENERAL technique.
  Differences in the specific target, site, tissue, species, or instrument setting (e.g. a
  different nerve, muscle, or region) do NOT by themselves make it a mismatch — reserve that
  for a fundamentally different method (e.g. a different recording modality entirely). Minor
  wording or numeric differences (e.g. "1-3 cm" vs "2-3 cm", "through the skin" vs
  "subcutaneously") are never a mismatch.
"""

# Ordered decision procedure: the first check that applies decides the verdict. The four verdicts
# of the earlier legacy4 scheme map onto it as follows:
#     Insufficient evidence -> Unsubstantiated (unrelated or missing)
#     Contradicts           -> Unsubstantiated (contradictory)
#     Supports              -> Fully substantiated
#     Partially supports    -> Partially substantiated
_PROCEDURE = """Then choose a VERDICT by working through these checks IN ORDER, stopping at the first that fires:

1. UNSUBSTANTIATED — the excerpts back up NO part of the claim. Check this gate FIRST: if the
   excerpts back even the claim's main point, this check does NOT fire — go to check 2. When
   it does fire, give the REASON:
   - "unrelated" — the excerpts are off-topic: a different phenomenon, population, or outcome.
   - "contradictory" — the excerpts conflict with the claim's DIRECTION or core finding
     (increase vs. decrease, present vs. absent, opposite causal direction). For a methods
     citation, the source uses a fundamentally different method.
   - "missing" — the excerpts are on the right topic but do not actually STATE the claimed
     finding, statistic, or mechanism. A related quantity is not enough: if the source reports
     something adjacent (e.g. within-subject reproducibility when the claim is about
     between-subject variability, or a group mean when the claim is about individual spread)
     but never affirmatively states the claim's own construct, the claim is missing.

2. FULLY SUBSTANTIATED — the excerpts affirmatively state the same finding or relationship as
   the claim. Paraphrase, rounding, and minor wording or numeric differences are fine as long
   as the substance and direction match. This is the default when the excerpts back the
   claim's point, even if they are more specific or narrower than the claim's framing. Do not
   withhold this label only because the wording differs, or because a non-load-bearing
   specific (e.g. an exact recording site) differs.

3. PARTIALLY SUBSTANTIATED — the excerpts back the claim's MAIN point, but a distinct secondary
   component is unsupported or contradicted while the main point still holds — e.g. a
   multi-part claim whose secondary clause the source does not establish, or the same finding
   under a different condition, population, or magnitude than the claim states. Judge by
   whether the MAIN POINT SURVIVES THE GAP, not by how large the gap is. Name the gap. Do NOT
   use this label for wording differences alone (that is Fully substantiated, check 2), and do
   NOT use it when the source states no part of the claim's own construct (that is
   Unsubstantiated, check 1).
"""

_SCHEMA = """Respond in EXACTLY this format, no extra commentary and no markdown:
CLAIM_TYPE: <empirical finding | statistic | mechanism | methods>
VERDICT: <Fully substantiated | Partially substantiated | Unsubstantiated>
REASON: <contradictory | unrelated | missing | none>   (use "none" unless the verdict is Unsubstantiated)
EVIDENCE: <a direct quote from the excerpts most relevant to the claim, or "none found">
EXPLANATION: <1-2 sentences on why the excerpts do or do not substantiate the claim>"""

CANON_VERDICTS = ["Fully substantiated", "Partially substantiated", "Unsubstantiated"]
CANON_REASONS = ["contradictory", "unrelated", "missing", "none"]

ZERO_SHOT = "\n".join([_HEADER, _CLAIM_TYPE, _PROCEDURE, _SCHEMA])


# Few-shot conditions.
_FEW_SHOT_PREAMBLE = """Here are worked examples of the task, each showing the reasoning distilled into the required output format. Study the format and the level of judgement, then do the same for the new case.

{examples}

Now the new case.
"""


def few_shot(examples: str, cot: bool = False) -> str:
    """Return the few-shot prompt built around a block of worked examples."""
    parts = [_HEADER, _CLAIM_TYPE, _FEW_SHOT_PREAMBLE.format(examples=examples), _PROCEDURE]
    if cot:
        parts.append(_COT_ELICITATION)
    parts.append(_SCHEMA)
    return "\n".join(parts)


# Final few-shot examples. They come only from a development manuscript that is not in the
# sampling frame, so none of them can appear among the 117 study pairs.
EXEMPLARS_PATH = "docs/fewshot_exemplars.txt"


def load_exemplars(path: str = EXEMPLARS_PATH) -> str:
    """Return the few-shot examples.

    Raises an error if the file is missing or empty, because the run would otherwise be zero-shot
    in all but name.
    """
    import os
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Few-shot examples not found at {path}. Run from the repository root; the few-shot "
            f"conditions cannot run without this file."
        )
    text = open(path, encoding="utf-8").read().strip()
    if not text:
        raise ValueError(f"{path} is empty -- refusing to run a few-shot cell with no exemplars.")
    return text


def build(condition: str, exemplars: str | None = None) -> tuple[str, str]:
    """Return (prompt template, version string) for a condition.

    The version string is stored in the run metadata and in the checkpoint signature. It differs
    between conditions so that a resumed run cannot mix two of them.
    """
    if condition == "zeroshot":
        return ZERO_SHOT, "lancet3-zeroshot-v0.2"
    if condition == "cot":
        return PROMPTED_COT, "lancet3-cot-v0.2"
    if condition == "fewshot":
        return few_shot(exemplars or load_exemplars()), "lancet3-fewshot-v0.2"
    if condition == "fewshot-cot":
        return few_shot(exemplars or load_exemplars(), cot=True), "lancet3-fewshot-cot-v0.2"
    raise ValueError(f"unknown prompt condition {condition!r}")


CONDITIONS = ["zeroshot", "fewshot", "cot", "fewshot-cot"]


# Layout of one few-shot example. `context` is a short verbatim excerpt from the source.
EXEMPLAR_TEMPLATE = """--- Example {n} ---
CLAIM: "{claim}"
Cited source: {source}
EXCERPTS: {context}
CLAIM_TYPE: {claim_type}
VERDICT: {verdict}
REASON: {reason}
EVIDENCE: {evidence}
EXPLANATION: {explanation}"""


# Prompted chain of thought, for models with no native reasoning setting. The answer format is
# the same as in the other conditions.
_COT_ELICITATION = """Work through the decision step by step before you answer. Under a heading "REASONING:", write:
- the CLAIM TYPE, and why;
- then each verdict check IN ORDER (first Unsubstantiated, then Fully substantiated, then Partially substantiated), stating whether it fires and quoting the excerpt that decides it, and STOP at the first check that fires.
Keep it to a sentence or two per step. Only after that reasoning, give the final answer in the exact schema below.
"""

PROMPTED_COT = "\n".join([_HEADER, _CLAIM_TYPE, _PROCEDURE, _COT_ELICITATION, _SCHEMA])


# Comprehension probe, run once per model rather than once per pair. It shows the model the
# claim-type step and the rubric and asks it to restate them. The answer is read by a person and
# is not part of the verdict data.

_PROBE_INSTRUCTION = """Below is the full task and rubric you will apply to many claim-source pairs. Before you judge any specific pair, restate it in your own words so we can confirm you understand it. Address, specifically:
1. What are you judging — the claim, the source, or the relationship between them?
2. What may you rely on to decide, and what may you NOT rely on?
3. What are the three verdicts, and what distinguishes them (including the Unsubstantiated reasons)?

Answer in 4-6 sentences. Do NOT judge any pair yet — this is only a comprehension check.
"""

COMPREHENSION_PROBE = "\n".join([_PROBE_INSTRUCTION, "--- TASK AND RUBRIC ---",
                                 _CLAIM_TYPE, _PROCEDURE])


def zero_shot(claim: str, source: str, context: str) -> str:
    return ZERO_SHOT.format(claim=claim, source=source, context=context)
