"""Run the evaluation set and write CSV + HTML reports to artifacts/eval/.

Usage:  python scripts/run_eval.py data/labels/gold.jsonl
"""

from __future__ import annotations

import sys

from verity.api.dependencies import build_components
from verity.evaluation.report import write_csv, write_html
from verity.evaluation.runner import EvalCase, EvalRunner
from verity.finetune.pairs import load_labels


def main(labels_path: str) -> None:
    components = build_components()
    labels = load_labels(labels_path)
    cases = [EvalCase(query=lq.query, relevant_chunk_ids=lq.positive_chunk_ids) for lq in labels]

    runner = EvalRunner(lambda q: components.pipeline.answer(q), k=5)
    report = runner.run(cases)

    csv_path = write_csv(report, "artifacts/eval/report.csv")
    html_path = write_html(report, "artifacts/eval/report.html")
    print(f"evaluated {report.performance.n} queries")
    print(f"wrote {csv_path} and {html_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/labels/gold.jsonl")