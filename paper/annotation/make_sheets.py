"""Label sheets for the report's manual annotation (TODO 9) and error analysis (TODO 29).

    python paper/annotation/make_sheets.py      # needs runs/recent, bench_recent, data_recent (no API calls:
                                                # answer correctness comes from the cached LLM judge)

Writes, next to this file:
  error_analysis.csv    every wrong answer of BM25 + dense, the offline KG and query-time learning (repeat 1),
                        with computed retrieval columns and empty label columns (error_type, notes, annotator)
  benchmark_check.csv   40 random benchmark questions with both gold documents, for two annotators to check
  computed_rows.tex     the computed rows of the error-analysis table (copy into report.tex)
  computed_split.tex    accuracy split by whether the offline KG contains the question's hop-2 fact

Fill the label columns in a spreadsheet, save as CSV with the same name, then run summarize.py.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from biorag.common.schema import article_id
from biorag.eval.metrics import score_run

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RUNS = ROOT / "runs" / "recent"
SETUPS = {"recent_baseline_fusion": "BM25 + dense", "recent_kg_offline": "Offline KG",
          "recent_kg_learn": "Query-time learning"}
ERROR_TYPES = "MISS / IGNORED / KG-WRONG / HEDGE / JUDGE / QUESTION / OTHER"


def load_questions():
    qs = {json.loads(l)["qid"]: json.loads(l) for l in open(ROOT / "bench_recent" / "questions.jsonl", encoding="utf-8")}
    meta = json.loads((ROOT / "bench_recent" / "meta.json").read_text())
    return qs, meta


def offline_hop2_edges(qs):
    """qid -> True if the offline KG has any edge between the hop-2 concept pair (either direction)."""
    t = pq.read_table(ROOT / "data_recent" / "full_kg_recent.parquet", columns=["head", "tail"])
    pairs = {q: (x["hop_chain"][2], x["hop_chain"][4]) for q, x in qs.items()}
    nodes = list({n for p in pairs.values() for n in p})
    sub = t.filter(pc.or_(pc.is_in(t["head"], pa_set(nodes)), pc.is_in(t["tail"], pa_set(nodes))))
    have = set(zip(sub["head"].to_pylist(), sub["tail"].to_pylist()))
    return {q: (a, b) in have or (b, a) in have for q, (a, b) in pairs.items()}


def pa_set(values):
    import pyarrow as pa
    return pa.array(values)


def error_sheet(qs, meta, hop2_in_kg):
    rows, computed = [], {}
    for exp, name in SETUPS.items():
        scored = score_run(exp, RUNS).set_index("stream_idx")
        recs = [json.loads(l) for l in open(RUNS / exp / "records.jsonl", encoding="utf-8")]
        correct = {r["qid"]: bool(scored.loc[r["stream_idx"], "answer_acc"]) for r in recs}
        wrong = [r for r in recs if not correct[r["qid"]]]
        stats = {"n": len(wrong), "hop1": 0, "hop2": 0, "kg": 0}
        for r in wrong:
            q, m = qs[r["qid"]], meta[r["qid"]]
            top = list(dict.fromkeys(article_id(h["doc_id"]) for h in r["hits"]))[:10]
            h1, h2 = article_id(m["hop1_doc"]) in top, article_id(m["recent_doc"]) in top
            unsupported = sum(c["label"] == "unsupported" for c in r.get("claim_labels") or [])
            stats["hop1"] += h1
            stats["hop2"] += h2
            stats["kg"] += hop2_in_kg[r["qid"]]
            rows.append({"qid": r["qid"], "setup": name, "type": q["template"], "question": q["question"],
                         "gold_answer": q["answer"], "aliases": "; ".join(q.get("aliases") or []),
                         "model_answer": r["answer"].strip(),
                         "hop1_doc_in_top10": int(h1), "hop2_doc_in_top10": int(h2),
                         "offline_kg_has_hop2_fact": int(hop2_in_kg[r["qid"]]),
                         "unsupported_claims": unsupported if r.get("claim_labels") else "",
                         "hop1_doc": m["hop1_doc"], "hop2_doc": m["recent_doc"], "hop2_entered_pubmed": m["edat"],
                         "error_type": "", "notes": "", "annotator": ""})
        computed[name] = stats
    pd.DataFrame(rows).to_csv(HERE / "error_analysis.csv", index=False, encoding="utf-8-sig")
    return computed


def check_sheet(qs, meta, n=40, seed=0):
    corpus = pd.read_parquet(ROOT / "data_recent" / "corpus.parquet", columns=["doc_id", "title", "text"])
    corpus = corpus.set_index("doc_id")
    qids = sorted(random.Random(seed).sample(sorted(qs), n))
    rows = []
    for qid in qids:
        q, m = qs[qid], meta[qid]
        d1, d2 = corpus.loc[m["hop1_doc"]], corpus.loc[m["recent_doc"]]
        rows.append({"qid": qid, "question": q["question"], "gold_answer": q["answer"],
                     "hop1_doc": m["hop1_doc"], "hop1_text": d1["text"],
                     "hop2_doc": m["recent_doc"], "hop2_entered_pubmed": m["edat"], "hop2_text": d2["text"],
                     **{f"{a}_{c}": "" for a in ("A", "B")
                        for c in ("hop1_supported", "hop2_supported", "answer_unique", "notes")}})
    pd.DataFrame(rows).to_csv(HERE / "benchmark_check.csv", index=False, encoding="utf-8-sig")


SPLIT = {"recent_baseline_none": "No retrieval", "recent_baseline_fusion": "BM25 + dense (no KG)",
         "recent_kg_pop_none": "Seed KG only", "recent_kg_learn": "Query-time learning",
         "recent_kg_offline": "Offline-updated KG"}


def split_rows(hop2_in_kg):
    """Correct answers (repeat 1) on questions whose hop-2 fact is / is not in the offline KG."""
    lines = []
    yes = [q for q, v in hop2_in_kg.items() if v]
    no = [q for q, v in hop2_in_kg.items() if not v]
    for exp, name in SPLIT.items():
        scored = score_run(exp, RUNS).set_index("stream_idx")
        recs = [json.loads(l) for l in open(RUNS / exp / "records.jsonl", encoding="utf-8")]
        ok = {r["qid"]: bool(scored.loc[r["stream_idx"], "answer_acc"]) for r in recs}
        a, b = sum(ok[q] for q in yes), sum(ok[q] for q in no)
        lines.append(f"{name} & {a}/{len(yes)} ({100 * a / len(yes):.0f}) & {b}/{len(no)} ({100 * b / len(no):.0f}) \\\\")
    return lines


def main():
    qs, meta = load_questions()
    hop2_in_kg = offline_hop2_edges(qs)
    computed = error_sheet(qs, meta, hop2_in_kg)
    split = split_rows(hop2_in_kg)
    (HERE / "computed_split.tex").write_text("\n".join(split) + "\n", encoding="utf-8")
    print("\n".join(split))
    check_sheet(qs, meta)
    cols = list(SETUPS.values())
    pct = lambda s, k: f"{s[k]} ({100 * s[k] / s['n']:.0f})"
    lines = [" & ".join(["Wrong answers"] + [str(computed[c]["n"]) for c in cols]) + r" \\",
             " & ".join(["\\quad hop-1 paper in top 10"] + [pct(computed[c], "hop1") for c in cols]) + r" \\",
             " & ".join(["\\quad hop-2 paper in top 10"] + [pct(computed[c], "hop2") for c in cols]) + r" \\",
             " & ".join(["\\quad offline KG has the hop-2 fact"] + [pct(computed[c], "kg") for c in cols]) + r" \\"]
    (HERE / "computed_rows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
