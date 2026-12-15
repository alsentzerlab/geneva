"""GENEVA command line.

    python -m geneva.cli prepare --config my.json --eval-dates dates.csv [--llm-steps]
    python -m geneva.cli run     --config my.json --eval-dates dates.csv [--start-index 0 --end-index 10]

prepare (local; LLM calls only with --llm-steps):
  1. GeneReviews: versions.tsv and the gene -> chapter map from the Wayback archive   (once per archive)
  2. OMIM: parse every saved gene page into snapshots.jsonl                            (once per archive)
  3. OMIM: the page each patient-gene gets, and which sentences cite later papers
  4. GeneReviews: the chapter versions the patients need, and which are summarised
  5. with --llm-steps: summarise the missing GeneReviews versions and rewrite the marked OMIM passages
     (public text only, no patient data; default model claude-haiku-5-5). Without it, the commands are printed.

run: the pipeline (geneva.pipeline): evidence as of each patient's index date, the five rankers, the
adjudicator. Finished patients are skipped, so an interrupted run resumes with the same command.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

from geneva import paths


def _py(args: list[str], env: dict) -> None:
    cmd = [sys.executable, "-m"] + args
    print("$ python -m", " ".join(args), flush=True)
    subprocess.run(cmd, check=True, env=env)


def prepare(config: str, eval_dates: str, llm_steps: bool) -> None:
    env = dict(os.environ, GENEVA_EVAL_DATES=eval_dates)
    if not (os.path.exists(os.path.join(paths.GR_META, "versions.tsv"))
            and os.path.exists(os.path.join(paths.GR_META, "gene_chapter_map.tsv"))):
        _py(["geneva.evidence.genereviews", "build"], env)
    if not os.path.exists(os.path.join(paths.OMIM_META, "snapshots.jsonl")):
        _py(["geneva.evidence.omim", "parse"], env)
    _py(["geneva.evidence.omim_trimming", "mark", "--config", config], env)
    _py(["geneva.evidence.genereviews", "preflight", "--config", config], env)
    name = os.path.basename(config).replace(".json", "")
    llm = [["geneva.evidence.genereviews_summaries", "--from-tsv", os.path.join(paths.GR_META, f"preflight_{name}.tsv")],
           ["geneva.evidence.omim_trimming", "trim", "--config", config]]
    if llm_steps:
        for a in llm:
            _py(a, env)
    else:
        print("\nLLM steps not run (they send public GeneReviews/OMIM text to the model, no patient data). Run:")
        for a in llm:
            print("   python -m " + " ".join(a))
        print("or re-run prepare with --llm-steps.")


def main():
    ap = argparse.ArgumentParser(prog="python -m geneva.cli", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["prepare", "run"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--eval-dates", required=True, help="CSV: patient_id, eval_date (YYYY-MM-DD)")
    ap.add_argument("--llm-steps", action="store_true", help="prepare: also run the GeneReviews/OMIM LLM steps")
    a, extra = ap.parse_known_args()
    if a.command == "prepare":
        prepare(a.config, a.eval_dates, a.llm_steps)
    else:
        env = dict(os.environ, GENEVA_EVAL_DATES=a.eval_dates)
        _py(["geneva.pipeline", "--config", a.config, "--eval-dates", a.eval_dates] + extra, env)


if __name__ == "__main__":
    main()
