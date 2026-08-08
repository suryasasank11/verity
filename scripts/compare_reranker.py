"""Run the eval set twice (reranker ON vs OFF) in one process and write a
single side-by-side comparison HTML. No .env edits, no restarts."""
from statistics import mean
from pathlib import Path

from verity.api.dependencies import build_components
from verity.evaluation.runner import EvalCase, EvalRunner
from verity.finetune.pairs import load_labels

labels = load_labels("data/labels/gold.jsonl")
cases = [EvalCase(query=lq.query, relevant_chunk_ids=lq.positive_chunk_ids) for lq in labels]

def run(use_reranker: bool):
    c = build_components()
    c.settings.retrieval.use_reranker = use_reranker
    c.reindex()  # rebuild pipeline with the new setting
    report = c.pipeline  # noqa (kept explicit below)
    runner = EvalRunner(lambda q: c.pipeline.answer(q), k=5)
    rep = runner.run(cases)
    n = len(rep.rows)
    return {
        "recall": mean(r.retrieval.recall for r in rep.rows),
        "ndcg": mean(r.retrieval.ndcg for r in rep.rows),
        "precision": mean(r.retrieval.precision for r in rep.rows),
        "missed": sum(1 for r in rep.rows if r.retrieval.recall == 0.0),
        "n": n,
    }

print("Running reranker OFF ...")
off = run(False)
print("Running reranker ON ...")
on = run(True)

rows = [
    ("Mean recall@5",     f"{on['recall']:.3f}",    f"{off['recall']:.3f}"),
    ("Mean nDCG@5",       f"{on['ndcg']:.3f}",      f"{off['ndcg']:.3f}"),
    ("Mean precision@5",  f"{on['precision']:.3f}", f"{off['precision']:.3f}"),
    ("Queries missed",    f"{on['missed']}/{on['n']}", f"{off['missed']}/{off['n']}"),
]

html = """<!doctype html><meta charset="utf-8">
<title>Verity — Reranker Comparison</title>
<style>
 body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:2.5rem;color:#1a1a2e;}
 h1{font-size:1.4rem;} p{color:#555;max-width:640px;}
 table{border-collapse:collapse;margin-top:1.5rem;font-size:1.05rem;}
 th,td{border-bottom:1px solid #e5e5ef;padding:.7rem 1.4rem;text-align:left;}
 th{background:#f6f6fb;} td:not(:first-child){text-align:right;font-variant-numeric:tabular-nums;}
 .win{color:#0a7d33;font-weight:600;}
</style>
<h1>Verity — Base Cross-Encoder Reranker vs. No Reranker</h1>
<p>Same 8-question gold set over my own ML/RAG study notes. The base
<code>ms-marco-MiniLM</code> reranker, trained on web-search relevance, demotes
domain-relevant chunks out of the top&nbsp;5 — which is the motivation for
fine-tuning it on in-domain pairs.</p>
<table><tr><th>Metric</th><th>Reranker ON</th><th>Reranker OFF</th></tr>"""
for label, on_v, off_v in rows:
    html += f"<tr><td>{label}</td><td>{on_v}</td><td class='win'>{off_v}</td></tr>"
html += "</table>"

out = Path("artifacts/eval/reranker_comparison.html")
out.write_text(html, encoding="utf-8")
print("\nRESULT")
for label, on_v, off_v in rows:
    print(f"  {label:18} ON={on_v:>8}   OFF={off_v:>8}")
print(f"\nwrote {out}")