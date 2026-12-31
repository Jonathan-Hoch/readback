"""Run the pipeline on every manuscript in the frame and write one verdict report for each.

    python study/scout.py

For each manuscript: parse_claims.py, prep_manuscript.py, ingest.py, verify_citations.py. The PDFs
in papers/, the resolved-DOI CSVs named in frame.py and the indexed corpus must already exist.

Writes study/<name>_report.* and study/scout_manifest.csv, which records the inputs and pair counts
behind each report. Model settings are in the <name>_report.meta.json file that verify_citations.py
writes. The reports define the pool that draw_sample.py samples, so all of them must come from the
same pipeline version: a report older than CUTOFF is archived and rerun, and a newer one is kept.
An interrupted run resumes at the pair it had reached. The exit status is 1 if any manuscript has no
report.
"""
import csv
import glob
import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frame import FRAME  # noqa: E402
from runlock import acquire  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

ARCHIVE = "study/scout_v1"
MANIFEST = "study/scout_manifest.csv"
# Reports from before this date were made before citations were matched to sources by reference
# number, which changes both the source judged and the number of checkable pairs. Advance the date
# after any change that alters which pairs are checkable.
CUTOFF = "2026-08-03"

MANS = list(FRAME.items())


def sh(cmd, timeout=14400):
    """Run a command, print the end of its output, and return its exit status."""
    print(">>>", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                       encoding="utf-8", errors="replace")
    print((r.stdout or "")[-2500:], flush=True)
    if r.returncode != 0:
        print(f"  [rc={r.returncode}] STDERR:", (r.stderr or "")[-1500:], flush=True)
    return r.returncode


def report_stats(short):
    """Return the pair counts and settings in a report's meta file, empty if it is unreadable."""
    path = f"study/{short}_report.meta.json"
    if not os.path.exists(path):
        return {}
    try:
        d = json.load(open(path, encoding="utf-8"))
    except Exception:
        return {}
    return {"claims": d.get("claims"), "pairs": d.get("citations"),
            "checkable": d.get("checked"), "not_in_corpus": d.get("not_in_corpus"),
            "run_utc": d.get("timestamp_utc"), "model": d.get("model"),
            "scheme": d.get("scheme")}


os.makedirs(ARCHIVE, exist_ok=True)
acquire("scout")
manifest = []
failures = []

for man, resolved_csv in MANS:
    short = man.lower().split("-")[0]
    print(f"\n===== {man} =====", flush=True)

    src = glob.glob(f"papers/{man}-*.pdf")
    if not src:
        print("  no manuscript PDF in papers/, skipping", flush=True)
        continue
    if not os.path.exists(resolved_csv):
        print(f"  missing {resolved_csv}, skipping", flush=True)
        continue

    # Staleness is judged by the run time recorded in the meta file, not by whether a report exists.
    # Archiving the checkpoint with the report makes --resume start clean.
    meta_path = f"study/{short}_report.meta.json"
    stale = False
    if os.path.exists(meta_path):
        try:
            stale = json.load(open(meta_path, encoding="utf-8")).get("timestamp_utc", "") < CUTOFF
        except Exception:
            stale = True  # an unreadable meta file is treated as stale
    if stale:
        moved = 0
        for path in glob.glob(f"study/{short}_report.*"):
            dest = os.path.join(ARCHIVE, os.path.basename(path))
            if os.path.exists(dest):
                os.remove(dest)
            shutil.move(path, dest)
            moved += 1
        print(f"  archived {moved} file(s) from before {CUTOFF} -> {ARCHIVE}", flush=True)

    if os.path.exists(f"study/{short}_report.csv"):
        print("  current report exists, skipping", flush=True)
        ingest_dir = f"study/ingest/{man}"
        n_src = len(os.listdir(ingest_dir)) if os.path.isdir(ingest_dir) else 0
        manifest.append({"manuscript": man, "manuscript_pdf": os.path.basename(src[0]),
                         "resolved_dois_csv": resolved_csv, "sources_ingested": n_src,
                         **report_stats(short)})
        continue

    # Claims depend only on the manuscript, so an existing claims file is reused.
    claims = f"study/{short}_claims.json"
    if not os.path.exists(claims):
        sh([sys.executable, "parse_claims.py", src[0], "--output", claims])
    if not os.path.exists(claims):
        print("  parse_claims.py produced nothing, skipping", flush=True)
        continue

    sh([sys.executable, "study/prep_manuscript.py", man, resolved_csv, "--claims", claims])

    ingest_dir = f"study/ingest/{man}"
    if not (os.path.isdir(ingest_dir) and os.listdir(ingest_dir)):
        print("  ingest folder empty, skipping", flush=True)
        continue
    n_src = len(os.listdir(ingest_dir))

    coll = f"{short}_scout"
    rc = sh([sys.executable, "ingest.py", "--reset", "--papers-dir", ingest_dir,
             "--collection", coll, "--chroma-dir", "study/chroma_scout"])
    if rc != 0:
        print(f"[{man}] failed at ingest (rc={rc}); no report written", flush=True)
        failures.append((man, "ingest", rc))
        continue
    rc = sh([sys.executable, "verify_citations.py", claims, "--collection", coll,
             "--chroma-dir", "study/chroma_scout", "--output", f"study/{short}_report.md",
             "--scheme", "legacy4", "--resume"])
    if rc != 0:
        print(f"[{man}] failed at verify (rc={rc}); no report written", flush=True)
        failures.append((man, "verify", rc))
        continue

    manifest.append({"manuscript": man, "manuscript_pdf": os.path.basename(src[0]),
                     "resolved_dois_csv": resolved_csv, "sources_ingested": n_src,
                     **report_stats(short)})
    print(f"[{man}] done", flush=True)

COLS = ["manuscript", "manuscript_pdf", "resolved_dois_csv", "sources_ingested", "claims", "pairs",
        "checkable", "not_in_corpus", "run_utc", "model", "scheme"]
with open(MANIFEST, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
    w.writeheader()
    w.writerows(manifest)

done = [m for m in manifest if m.get("checkable") is not None]
if done:
    print(f"\n{'manuscript':20s} {'src':>4s} {'claims':>7s} {'pairs':>6s} {'check':>6s} "
          f"{'cov':>5s}")
    for m in done:
        cov = f"{m['checkable'] / m['pairs'] * 100:4.0f}%" if m.get("pairs") else "   -"
        print(f"{m['manuscript']:20s} {m['sources_ingested']:4d} {m['claims']:7d} "
              f"{m['pairs']:6d} {m['checkable']:6d} {cov:>5s}")
    tp = sum(m["pairs"] for m in done)
    tc = sum(m["checkable"] for m in done)
    print(f"{'TOTAL':20s} {'':4s} {'':7s} {tp:6d} {tc:6d} {tc / tp * 100:4.0f}%")
print(f"\nManifest -> {MANIFEST}")
if failures:
    # A missing manuscript makes the pool wrong rather than smaller, so exit with an error.
    print(f"\nScout incomplete: {len(failures)} manuscript(s) produced no report:", flush=True)
    for man, stage, rc in failures:
        print(f"  {man:20s} failed at {stage} (rc={rc})", flush=True)
    print("Do not draw a sample from this run.", flush=True)
    sys.exit(1)
missing = [m for m, _ in MANS if not os.path.exists(f"study/{m.lower().split('-')[0]}_report.csv")]
if missing:
    print(f"\nScout incomplete: no report for: {', '.join(missing)}", flush=True)
    sys.exit(1)
print("Scout complete", flush=True)
