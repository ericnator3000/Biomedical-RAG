#!/usr/bin/env python3
"""Fetch a biomedical corpus (PubMed abstracts + PMC Open Access reviews) via NCBI E-utilities.

Output: one JSONL file, one document per line:
  {pmid, pmcid, title, abstract, text, year, edat, pub_types, mesh_terms, source, query}
edat is the PubMed Entrez date (YYYY-MM-DD, when the record entered PubMed); "" for PMC articles.
pub_types is the PubMed publication type list (e.g. "Journal Article", "Review"); [] for PMC articles.
PMID is the document ID used everywhere in the project.

Query file format (tab-separated, '#' = comment):
  SOURCE<TAB>MAX_DOCS<TAB>QUERY
  SOURCE is `pubmed` or `pmc`. List `pmc` lines first: de-duplication is first-wins by PMID,
  so the full-text PMC version beats the abstract-only PubMed version.

Features: rate limiting, retries with backoff, resume (re-run the same command and it skips
finished queries and already-saved PMIDs), manifest file recording queries and fetch date.

Environment variables (optional):
  NCBI_API_KEY   raises the rate limit from 3 to 10 requests/second
  NCBI_EMAIL     contact email sent to NCBI (NCBI asks for one; keep yours out of the code)

Usage:
  python fetch_corpus.py --queries scripts/queries.tsv --out data/corpus/corpus.jsonl
  python fetch_corpus.py --queries scripts/queries.tsv --out data/corpus/sample.jsonl --max-per-query 10
  python -m biorag.data.fetch_corpus --queries scripts/queries_recent.tsv --out data_local/raw/recent.jsonl \
      --min-edat 2026/06/01        # post-cutoff papers only (see biorag/data/add_recent.py)
"""
import argparse
import datetime
import hashlib
import json
import os
import sys
import time
import xml.etree.ElementTree as ET

import requests

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
API_KEY = os.environ.get("NCBI_API_KEY")
EMAIL = os.environ.get("NCBI_EMAIL")
MIN_INTERVAL = 0.11 if API_KEY else 0.35
_last_call = 0.0
PMC_BODY_CAP = 30000  # characters of full text kept per PMC article


def call(endpoint, params, post=False):
    """Rate-limited E-utilities request with retries."""
    global _last_call
    params = dict(params)
    params["tool"] = "cmsc723_corpus_fetcher"
    if API_KEY:
        params["api_key"] = API_KEY
    if EMAIL:
        params["email"] = EMAIL
    for attempt in range(6):
        wait = MIN_INTERVAL - (time.time() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.time()
        try:
            url = f"{EUTILS}/{endpoint}"
            r = requests.post(url, data=params, timeout=60) if post else requests.get(url, params=params, timeout=60)
            if r.status_code == 200:
                return r.content
            if r.status_code not in (429, 500, 502, 503, 504):
                r.raise_for_status()
        except requests.RequestException as e:
            print(f"  request error ({e}); retrying", file=sys.stderr)
        time.sleep(2 ** attempt)
    raise RuntimeError(f"E-utilities call failed repeatedly: {endpoint}")


def search_ids(db, query, max_docs):
    """Return up to max_docs UIDs for a query (paged esearch)."""
    ids, start = [], 0
    while len(ids) < max_docs:
        n = min(5000, max_docs - len(ids))
        data = call("esearch.fcgi", {"db": db, "term": query, "retmax": n, "retstart": start,
                                      "retmode": "json", "sort": "relevance"})
        res = json.loads(data)["esearchresult"]
        got = res.get("idlist", [])
        if not got:
            break
        ids.extend(got)
        start += len(got)
        if start >= int(res.get("count", 0)) or start >= 9999:  # esearch paging cap
            break
    return ids[:max_docs]


def _text(el):
    return "".join(el.itertext()).strip() if el is not None else ""


def _edat(art):
    """Entrez date of a PubmedArticle as YYYY-MM-DD ('' if absent)."""
    for status in ("entrez", "pubmed"):
        d = art.find(f"PubmedData/History/PubMedPubDate[@PubStatus='{status}']")
        if d is not None and _text(d.find("Year")):
            return "-".join(_text(d.find(k)).zfill(2) for k in ("Year", "Month", "Day"))
    return ""


def parse_pubmed(xml_bytes):
    docs = []
    root = ET.fromstring(xml_bytes)
    for art in root.iter("PubmedArticle"):
        pmid = _text(art.find("MedlineCitation/PMID"))
        title = _text(art.find("MedlineCitation/Article/ArticleTitle"))
        parts = []
        for ab in art.findall("MedlineCitation/Article/Abstract/AbstractText"):
            label = ab.get("Label")
            t = _text(ab)
            if t:
                parts.append(f"{label}: {t}" if label else t)
        abstract = " ".join(parts)
        if not pmid or not abstract:
            continue
        year = _text(art.find("MedlineCitation/Article/ArticleDate/Year")) \
            or _text(art.find("MedlineCitation/Article/Journal/JournalIssue/PubDate/Year")) \
            or _text(art.find("MedlineCitation/Article/Journal/JournalIssue/PubDate/MedlineDate"))[:4]
        mesh = [_text(m) for m in art.findall("MedlineCitation/MeshHeadingList/MeshHeading/DescriptorName")]
        pub_types = [_text(t) for t in art.findall("MedlineCitation/Article/PublicationTypeList/PublicationType")]
        docs.append({"pmid": pmid, "pmcid": "", "title": title, "abstract": abstract,
                     "text": f"{title.rstrip('.')}. {abstract}", "year": year, "edat": _edat(art), "pub_types": pub_types, "mesh_terms": mesh,
                     "source": "pubmed"})
    return docs


def parse_pmc(xml_bytes):
    docs = []
    root = ET.fromstring(xml_bytes)
    for art in root.iter("article"):
        ids = {a.get("pub-id-type"): _text(a) for a in art.findall("front/article-meta/article-id")}
        pmid = ids.get("pmid", "")
        if not pmid:  # PMID is the project-wide document ID; skip articles without one
            continue
        pmcid = ids.get("pmcid") or ("PMC" + ids["pmc"] if ids.get("pmc") else "")
        title = _text(art.find("front/article-meta/title-group/article-title"))
        ab_el = art.find("front/article-meta/abstract")
        abstract = " ".join(t for t in (_text(e) for e in ab_el.iter() if e.tag in ("title", "p")) if t) \
            if ab_el is not None else ""
        body_parts, total = [], 0
        body = art.find("body")
        if body is not None:
            for p in body.iter("p"):
                t = _text(p)
                if t:
                    body_parts.append(t)
                    total += len(t)
                    if total > PMC_BODY_CAP:
                        break
        year = _text(art.find("front/article-meta/pub-date/year"))
        kwds = [_text(k) for k in art.findall("front/article-meta/kwd-group/kwd")]
        text = " ".join([title.rstrip(".") + ".", abstract] + body_parts)[: PMC_BODY_CAP + 5000]
        docs.append({"pmid": pmid, "pmcid": pmcid, "title": title, "abstract": abstract,
                     "text": text, "year": year, "edat": "", "pub_types": [], "mesh_terms": kwds,
                     "source": "pmc"})
    return docs


def fetch_docs(db, ids):
    if db == "pubmed":
        return parse_pubmed(call("efetch.fcgi", {"db": "pubmed", "id": ",".join(ids), "retmode": "xml"}, post=True))
    return parse_pmc(call("efetch.fcgi", {"db": "pmc", "id": ",".join(ids), "retmode": "xml"}, post=True))


def read_queries(path):
    out = []
    for line in open(path):
        line = line.rstrip("\n")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        src, n, q = line.split("\t", 2)
        if src not in ("pubmed", "pmc"):
            sys.exit(f"bad source '{src}' in query file")
        out.append((src, int(n), q.strip()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-per-query", type=int, default=None, help="cap each query (for samples/tests)")
    ap.add_argument("--min-year", type=int, default=None, help="only publications from this year on")
    ap.add_argument("--min-edat", default=None, metavar="YYYY/MM/DD",
                    help="only records that entered PubMed on or after this date (pubmed sources only)")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    state_path = args.out + ".state.json"
    manifest_path = args.out + ".manifest.json"
    state = json.load(open(state_path)) if os.path.exists(state_path) else {"done": []}

    seen = set()
    if os.path.exists(args.out):
        for line in open(args.out):
            try:
                seen.add(json.loads(line)["pmid"])
            except (json.JSONDecodeError, KeyError):
                pass
    print(f"resuming with {len(seen)} documents already saved")

    queries = read_queries(args.queries)
    log = []
    with open(args.out, "a") as out:
        for src, n, q in queries:
            if args.max_per_query:
                n = min(n, args.max_per_query)
            full_q = q
            if src == "pubmed":
                full_q += " AND hasabstract[text] AND english[lang]"
            else:
                full_q += " AND review[pt] AND open access[filter]"
            if args.min_year:
                full_q += f" AND {args.min_year}:3000[dp]"
            if args.min_edat:
                if src != "pubmed":
                    sys.exit("--min-edat applies to pubmed queries only")
                full_q += f' AND ("{args.min_edat}"[edat] : "3000"[edat])'
            key = hashlib.md5(f"{src}|{n}|{full_q}".encode()).hexdigest()
            if key in state["done"]:
                print(f"skip (done): {q[:60]}")
                continue
            ids = search_ids("pubmed" if src == "pubmed" else "pmc", full_q, n)
            batch = 200 if src == "pubmed" else 20
            added = 0
            for i in range(0, len(ids), batch):
                for d in fetch_docs(src, ids[i:i + batch]):
                    if d["pmid"] in seen:
                        continue
                    seen.add(d["pmid"])
                    d["query"] = q
                    out.write(json.dumps(d) + "\n")
                    added += 1
                out.flush()
            state["done"].append(key)
            json.dump(state, open(state_path, "w"))
            print(f"[{src}] {q[:60]!r}: {len(ids)} ids, {added} new docs (total {len(seen)})")
            log.append({"source": src, "query": q, "requested": n, "ids_found": len(ids), "new_docs": added})

    manifest = {"fetched_at": datetime.datetime.now().isoformat(timespec="seconds"),
                "total_docs": len(seen), "min_year": args.min_year, "min_edat": args.min_edat, "this_run": log}
    json.dump(manifest, open(manifest_path, "w"), indent=2)
    print(f"done: {len(seen)} documents in {args.out}")


if __name__ == "__main__":
    main()
