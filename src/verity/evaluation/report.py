"""Render an EvalReport to CSV (pandas) and a standalone HTML page (jinja2).

The HTML is the artifact you screenshot: a summary card of the headline numbers
plus a per-query table. No external assets, so it opens anywhere.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from jinja2 import Template

from verity.evaluation.runner import EvalReport

_HTML = Template(
    """<!doctype html><html><head><meta charset="utf-8">
<title>Verity — Evaluation Report</title>
<style>
 body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:2rem;color:#1a1a2e;}
 h1{font-size:1.4rem;} .cards{display:flex;gap:1rem;flex-wrap:wrap;margin:1rem 0;}
 .card{border:1px solid #e0e0ec;border-radius:10px;padding:1rem 1.2rem;min-width:150px;}
 .card .v{font-size:1.5rem;font-weight:600;} .card .l{color:#6b6b83;font-size:.8rem;}
 table{border-collapse:collapse;width:100%;margin-top:1rem;font-size:.85rem;}
 th,td{border-bottom:1px solid #ececf4;padding:.5rem .6rem;text-align:left;}
 th{background:#f7f7fb;} .num{text-align:right;font-variant-numeric:tabular-nums;}
 .ragas{color:#6b6b83;font-style:italic;}
</style></head><body>
<h1>Verity — Evaluation Report</h1>
<div class="cards">
 <div class="card"><div class="v">{{ p.n }}</div><div class="l">queries</div></div>
 <div class="card"><div class="v">{{ '%.3f'|format(mean_precision) }}</div><div class="l">mean retrieval precision@{{ k }}</div></div>
 <div class="card"><div class="v">{{ '%.3f'|format(mean_recall) }}</div><div class="l">mean retrieval recall@{{ k }}</div></div>
 <div class="card"><div class="v">{{ '%.3f'|format(mean_ndcg) }}</div><div class="l">mean nDCG@{{ k }}</div></div>
 <div class="card"><div class="v">{{ '%.0f'|format(p.p95_total_ms) }} ms</div><div class="l">p95 latency</div></div>
 <div class="card"><div class="v">${{ '%.4f'|format(p.total_cost_usd) }}</div><div class="l">total cost</div></div>
</div>
{% if ragas %}<p class="ragas">RAGAS (LLM-judged): {% for k2,v in ragas.items() %}{{ k2 }}={{ '%.3f'|format(v) }} {% endfor %}</p>{% endif %}
<table><thead><tr>
 <th>Query</th><th class="num">ctx</th><th class="num">cites</th>
 <th class="num">P@{{ k }}</th><th class="num">R@{{ k }}</th><th class="num">nDCG</th>
 <th class="num">ms</th><th class="num">cost</th></tr></thead><tbody>
{% for r in rows %}<tr>
 <td>{{ r.query }}</td><td class="num">{{ r.n_contexts }}</td><td class="num">{{ r.n_citations }}</td>
 <td class="num">{{ '%.2f'|format(r.retrieval.precision) }}</td>
 <td class="num">{{ '%.2f'|format(r.retrieval.recall) }}</td>
 <td class="num">{{ '%.2f'|format(r.retrieval.ndcg) }}</td>
 <td class="num">{{ '%.1f'|format(r.total_ms) }}</td>
 <td class="num">${{ '%.5f'|format(r.cost_usd) }}</td></tr>{% endfor %}
</tbody></table></body></html>"""
)


def to_dataframe(report: EvalReport) -> pd.DataFrame:
    records = []
    for r in report.rows:
        records.append(
            {
                "query": r.query,
                "n_contexts": r.n_contexts,
                "n_citations": r.n_citations,
                "precision": r.retrieval.precision,
                "recall": r.retrieval.recall,
                "f1": r.retrieval.f1,
                "ndcg": r.retrieval.ndcg,
                "total_ms": r.total_ms,
                "cost_usd": r.cost_usd,
            }
        )
    return pd.DataFrame.from_records(records)


def write_csv(report: EvalReport, path: str | Path) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    to_dataframe(report).to_csv(p, index=False)
    return str(p)


def write_html(report: EvalReport, path: str | Path) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = report.rows
    k = rows[0].retrieval.k if rows else 5
    n = max(len(rows), 1)
    html = _HTML.render(
        p=report.performance,
        rows=rows,
        ragas=report.ragas,
        k=k,
        mean_precision=sum(r.retrieval.precision for r in rows) / n,
        mean_recall=sum(r.retrieval.recall for r in rows) / n,
        mean_ndcg=sum(r.retrieval.ndcg for r in rows) / n,
    )
    p.write_text(html, encoding="utf-8")
    return str(p)