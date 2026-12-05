"""Run the evaluation set against the built index and the configured LLM.

Writes eval/results/results.json (answers + short source snippets only) and eval/results/report.md.
Usage: python scripts/run_eval.py [--only t01,b02]
"""
import argparse
import json
import os
from datetime import datetime, timezone

import yaml

import _bootstrap  # noqa: F401
from lky.config import ROOT, load_config, p
from lky.evaluate import eval_behaviour, eval_topical, report_md, summarize
from lky.factory import make_agent
from lky.llm import chat_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--fresh", action="store_true", help="ignore cached per-item results")
    args = ap.parse_args()
    cfg = load_config()
    agent = make_agent(cfg)
    gold = yaml.safe_load((ROOT / "eval" / "golden.yaml").read_text(encoding="utf-8"))
    only = set(args.only.split(",")) if args.only else None
    ingested = {c["doc_id"] for c in agent.index.chunks}

    items_dir = ROOT / "eval" / "results" / "items"
    items_dir.mkdir(parents=True, exist_ok=True)

    def cached(item, fn):
        """Each item is saved as soon as it finishes, so an interrupted run resumes (rate limits, timeouts)."""
        f = items_dir / f"{item['id']}.json"
        if f.exists() and not args.fresh and not only:
            return json.loads(f.read_text(encoding="utf-8"))
        row = fn(item)
        f.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
        return row

    topical, behaviour = [], []
    for it in gold["topical"]:
        if not only or it["id"] in only:
            r = cached(it, lambda x: eval_topical(agent, x, ingested))
            topical.append(r)
            print(f"{r['id']} hit={r['retrieval_hit']} faith={r['checks'].get('faithfulness')} persona={r['checks'].get('persona')}", flush=True)
    for it in gold["behaviour"]:
        if not only or it["id"] in only:
            r = cached(it, lambda x: eval_behaviour(agent, x, chat_json))
            behaviour.append(r)
            print(f"{r['id']} {r['expect']} pass={r['pass']}", flush=True)

    summary = summarize(topical, behaviour)
    meta = {"run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": os.getenv("LLM_MODEL"),
            "embed_model": os.getenv("EMBED_MODEL") if agent.embed else None,
            "chunks": len(agent.index.chunks), "docs": len(ingested)}
    out = ROOT / "eval" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"meta": meta, "summary": summary, "topical": topical, "behaviour": behaviour},
                                                 ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "report.md").write_text(report_md(summary, topical, behaviour, meta), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
