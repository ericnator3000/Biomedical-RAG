"""Writing guide for paper/report.tex: one entry per numbered red TODO.

    pip install reportlab   # not a project dependency
    python paper/make_writing_guide.py [OUT.pdf]      # default paper/Writing_Guide.pdf

Keep the TODO numbers here in sync with \\todo{n}{...} in report.tex (the script checks the count).
"""
import re
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, ListFlowable, ListItem, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

HERE = Path(__file__).resolve().parent
F = "C:/Windows/Fonts/"
pdfmetrics.registerFont(TTFont("Arial", F + "arial.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Bold", F + "arialbd.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Italic", F + "ariali.ttf"))
pdfmetrics.registerFont(TTFont("Arial-BoldItalic", F + "arialbi.ttf"))
pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold", italic="Arial-Italic",
                              boldItalic="Arial-BoldItalic")

ACCENT, RED = colors.HexColor("#1F4E79"), colors.HexColor("#C00000")
LIGHT, GRID = colors.HexColor("#EAF1F8"), colors.HexColor("#B7C9DC")
ss = getSampleStyleSheet()
body = ParagraphStyle("body", parent=ss["Normal"], fontName="Arial", fontSize=9.5, leading=12.8)
small = ParagraphStyle("small", parent=body, fontSize=8.5, leading=11)
title = ParagraphStyle("title", parent=body, fontName="Arial-Bold", fontSize=18, leading=22, textColor=ACCENT)
subtitle = ParagraphStyle("subtitle", parent=body, fontSize=10, textColor=colors.HexColor("#444444"))
h1 = ParagraphStyle("h1", parent=body, fontName="Arial-Bold", fontSize=13.5, leading=17, textColor=ACCENT,
                    spaceBefore=10, spaceAfter=4)
th = ParagraphStyle("th", parent=body, fontName="Arial-Bold", fontSize=11, leading=14, textColor=RED,
                    spaceBefore=10, spaceAfter=3)
lab = ParagraphStyle("lab", parent=body, fontName="Arial-Bold", fontSize=9, leading=12, spaceBefore=3)
cell = ParagraphStyle("cell", parent=body, fontSize=8.8, leading=11.2)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Arial-Bold")
note = ParagraphStyle("note", parent=body, fontSize=9.3, leading=12.3, backColor=LIGHT, borderColor=GRID,
                      borderWidth=0.5, borderPadding=6, spaceBefore=4, spaceAfter=8)
quote = ParagraphStyle("quote", parent=body, fontName="Arial-Italic", leftIndent=10, textColor=colors.HexColor("#333333"))


def P(t, s=body):
    return Paragraph(t, s)


def bullets(items):
    return ListFlowable([ListItem([P(i)], leftIndent=12, value="•") for i in items], bulletType="bullet",
                        start="•", leftIndent=12, bulletFontName="Arial", bulletFontSize=8.5, spaceAfter=2)


def table(rows, widths):
    t = Table([[P(c, cellb if r == 0 else cell) for c in row] for r, row in enumerate(rows)], colWidths=widths,
              repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), LIGHT), ("GRID", (0, 0), (-1, -1), 0.4, GRID),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]))
    return t


# --------------------------------------------------------------------------- TODO entries
# n, location, title, length, write (what the text must do), facts (numbers / content to use),
# extra: list of (label, [items]) blocks, e.g. proposal text left out or a suggested caption.
TODOS = [
    (1, "Abstract", "Abstract", "120–150 words, 5–6 sentences",
     ["One sentence each, in this order: the problem; the system; the benchmark; the main result; the "
      "negative result; the cost result.",
      "Framing: the contribution is empirical evidence about when KG population helps, not a new architecture. Offline KG-RAG and incremental KG updates already exist (see TODO 3); present the system as the vehicle for the findings."],
     ["Problem: multi-hop biomedical questions about findings published after the LLM's training cutoff.",
      "System: RAG with a knowledge graph keyed by UMLS concepts, seeded from PrimeKG, populated either during "
      "queries or offline (incrementally) from new papers.",
      "Benchmark: 101 two-hop questions whose second hop was published after the cutoff; the model alone scores "
      "32% here versus 94% on pre-cutoff questions.",
      "Main result: offline-updated KG 64.7% vs 52.1% for BM25 + dense retrieval without a KG "
      "(+12.5 points, p = 0.014, 3 repeats).",
      "Negative result: learning during queries lowers accuracy (−8.3 points, p = 0.007).",
      "Cost: the same per-question latency and cost as RAG without a KG (about 5 s, $0.0005); one-time build "
      "$24.70 for 56,348 papers."], []),
    (2, "1 Introduction", "Findings, benchmark motivation, contributions", "2 short paragraphs + list, ~200 words",
     ["Paragraph 1: the proposal's hypothesis and what we found instead.",
      "Paragraph 2: why a post-cutoff benchmark is needed.",
      "An itemized list of 4 contributions, all framed as findings (below).",
      "Framing: the contribution is empirical evidence about when KG population helps, not a new architecture. Offline KG-RAG and incremental KG updates already exist (see TODO 3); present the system as the vehicle for the findings."],
     ["Hypothesis: growing the KG from each user query gives comparable quality to an offline KG at lower cost. "
      "It did not hold: query-time learning hurt accuracy; an offline KG updated incrementally from new papers "
      "helped.",
      "On pre-cutoff questions (bench_v3) the model alone answers 93.8%, so retrieval and KGs cannot show a gain "
      "(Figure 2, top).",
      "Contribution 1 (benchmark): post-cutoff two-hop questions not filtered on retrievability or closed-book "
      "correctness; standard (pre-cutoff) questions are answered 93.8% from memory, which hides any KG benefit.",
      "Contribution 2 (where the gain comes from): against BM25 + dense search fused into the same pipeline, "
      "with paired tests over 3 repeats, an offline KG kept current with new papers gains +12.5 points "
      "(p = 0.014); the new facts carry the gain (+15.5 over the seed KG, p = 0.008), and graph structure alone "
      "adds nothing (seed KG 49.2% vs 52.1%).",
      "Contribution 3 (negative result with a mechanism): query-time KG population is significantly worse than "
      "plain search (−8.3 points, p = 0.007) because it only reads papers search already found (39 of the 101 "
      "papers holding the new findings, vs 92 for the offline build).",
      "Contribution 4 (cost): the offline KG matches no-KG RAG per question (~5 s, ~$0.0005) and stays current "
      "for ~$0.44 per 1,000 new papers.",
      "Mention as system details, not contributions: UMLS-keyed facts with per-paper provenance, the 2-paper "
      "promotion rule, and the incremental update that equals a full rebuild."],
     [("Also edit (grammar in the copied proposal text)", [
         "Paragraph 1, second sentence is broken. Suggested: “However, a complex question like ‘Which complication "
         "of disease X is treated by drug Y?’ may require more than one document retrieval, which can hurt "
         "performance and accuracy.”",
         "Goals paragraph, last sentence is missing a verb. Suggested: “A secondary goal is to check generated "
         "answers against graph and passage evidence and identify unsupported relations.”"]),
      ("Proposal text left out here", ["“We think exploring this concept is practical as many of us use RAGs on a "
                                       "daily basis …” (personal motivation)."])]),
    (3, "2 Related work", "Prior KG-RAG, fresh-knowledge QA, contamination", "1–2 paragraphs, ~150 words",
     ["State plainly that offline KG-RAG, including biomedical KG-RAG and KGs extracted from PubMed, already "
      "exists; then cover fresh-knowledge benchmarks and contamination; end with how our work differs (the "
      "evidence, not the architecture)."],
     ["KGs extracted from the literature: SemMedDB (subject–predicate–object facts from all of PubMed, "
      "rule-based extraction). Candidate citation; verify and add to yourbib.bib.",
      "Graph-based RAG: Microsoft GraphRAG; HippoRAG, KG²RAG and LightRAG are already cited.",
      "Biomedical KG-RAG: KG-RAG over the SPOKE graph (Soman et al., 2024) and MedGraphRAG (Wu et al., 2024). "
      "Candidate citations; verify before citing.",
      "Benchmarks for knowledge that changes over time or appears after a model's cutoff (candidates to check "
      "and add to yourbib.bib: RealTime QA, FreshQA).",
      "Retrieval benchmarks can be answered from the model's memory (contamination): our bench_v3 is answered "
      "93.8% closed-book; our benchmark avoids this by construction.",
      "Incremental updates are not new (LightRAG); ours differ in detail (UMLS keys, per-paper provenance, "
      "updates equal to a full rebuild) but do not claim novelty.",
      "How we differ: a controlled test of when KG population helps (post-cutoff questions, a fused no-KG "
      "baseline, seed vs updated KG, paired tests) and a direct comparison with query-time population."],
     [("All candidate citations are from memory", ["SemMedDB, GraphRAG, KG-RAG/SPOKE, MedGraphRAG, RealTime QA "
                                                   "and FreshQA are not in yourbib.bib yet; check each paper "
                                                   "exists and says what is claimed before citing."])]),
    (4, "2 Related work › Relation to Prior Work", "Contribution on KG population", "1 list item, 2–3 sentences",
     ["Add a second numbered item in the same style as “Ontology-grounded Facts” (bold title, then sentences)."],
     ["Suggested title: “Evidence on When KG Population Helps”.",
      "Content: previous systems build KGs offline; we test when keeping a KG current actually helps. On "
      "questions published after the model's cutoff, a KG kept current from new papers beats a strong no-KG "
      "baseline, while populating the KG from each query's retrieved papers (the proposal's original idea) "
      "lowers accuracy. Do not claim that earlier work never tested this unless the related-work search "
      "(TODO 3) confirms it.",
      "Do not claim incremental KG updates as novel (LightRAG already does this)."],
     [("Proposal text left out here", ["Item 1, “Incremental, Query-driven KG Population … Our main experiment is "
                                       "to see whether this approach results in comparable quality … while saving "
                                       "on overall compute costs.”"])]),
    (5, "3 Methodology", "Figure 1 caption", "1–2 sentences",
     ["Replace the red caption."],
     [], [("Suggested caption", ["System overview: the forward path per question (entity linking, 2-hop KG paths, "
                                 "PPR expansion fused with BM25/MedCPT search, context, answer); the KG populated "
                                 "offline from new papers (incremental) or at query time from the retrieved "
                                 "abstracts (dashed); the verifier labels the answer's claims."])]),
    (6, "3.1 Architecture Overview", "Architecture overview", "~80 words",
     ["Introduce the forward path, the reverse path and the verifier, referring to Figure 1. Say that the reverse "
      "path runs in one of two modes and which one is the main system."],
     ["Forward path: answers a question from KG paths plus retrieved abstracts.",
      "Reverse path: extracts facts from abstracts into the KG, either offline over all new papers (main system) "
      "or during queries from each question's retrieved abstracts (query-time learning).",
      "Verifier: labels the claims of each answer after it is written."],
     [("Proposal text left out here", ["“We will build a RAG system for biomedical question-answering using a "
                                       "self-populating KG. For each of the user's queries, the system will process "
                                       "it along a forward path and a reverse path.”"])]),
    (7, "3.1 › KG and Corpus", "Seed KG and corpus", "2–3 sentences, ~70 words",
     ["Follow the copied sentence with the seed KG and corpus details."],
     ["Seed KG: PrimeKG (Harvard Dataverse) mapped to UMLS concept identifiers; 4,032,162 triples; 30 relation "
      "types.",
      "Each triple stores the IDs of the papers that support it.",
      "Corpus: 271,891 PubMed abstracts and PubMed Central passages, plus 56,348 abstracts that entered PubMed "
      "after the cutoff (328,239 documents), indexed with BM25 and MedCPT."],
     [("Proposal text left out here", ["“Our KG will be initially seeded with the pre-existing PrimeKG and will grow "
                                       "with user's queries.” and “… our corpus of 100-150k PubMed research "
                                       "abstracts and pages.” (sizes and growth mode changed)."])]),
    (8, "3.1 › Forward Path (after the three strategies)", "Path ranking, fusion, context", "~90 words",
     ["Explain what happens after the strategies: path ranking, fusion with plain search, and the context, plus "
      "one sentence on why fusion is always on."],
     ["The three strategies plus the naive baseline (Section 5.1) make four; all main runs use PPR.",
      "Path ranking: paths whose edges are trusted and backed by documents come first; at most 200 paths; at most "
      "50 second-hop edges per hub node.",
      "Fusion: the strategy's ranking is merged by Reciprocal Rank Fusion (k = 60) with BM25 + MedCPT search on "
      "the raw question, so the KG adds to plain search instead of replacing it; the matching baseline without a "
      "KG (“BM25 + dense”) isolates the KG's contribution.",
      "Context: up to 30 KG fact lines, then the top 10 abstracts, at most 3,000 tokens."], []),
    (9, "3.1 › Reverse Path", "Layers, promotion, population modes", "~120 words",
     ["Describe the two layers and the promotion rule, then the two population modes and incremental updates."],
     ["Extracted triples enter the learned layer; a triple is promoted to trusted once at least 2 distinct papers "
      "state it. The two layers limit error propagation from one wrong abstract or a hallucinated extraction.",
      "Query-time mode: runs when the question's concepts have no document-backed edges; about 10 extraction "
      "calls per question.",
      "Offline mode: every new paper is extracted once (GPT-6 Luna, about $0.00044 per paper; 56,348 papers cost "
      "$24.70 and about 2.8 h). This added 104,537 learned and 11,403 trusted triples.",
      "Incremental update: loads the saved KG and extracts only papers not yet in it; it gives the same KG as a "
      "full rebuild because evidence merging and promotion do not depend on order. A full rebuild is needed only "
      "if the extraction prompt, relation list, extraction model, linker or seed KG changes."],
     [("Proposal text left out here", ["“… promoted to the trusted layer only when the fact is corroborated above a "
                                       "confidence threshold by multiple other sources.” (the rule is 2+ papers, no "
                                       "threshold) and “This design allows the KG to act as a cache and reduce "
                                       "compute costs …” (not supported by the results)."])]),
    (10, "3.2 Tools", "Data source, search, models", "2–3 sentences, ~50 words",
     ["Finish the tools list with what the proposal named incorrectly."],
     ["PubMed abstracts were fetched through NCBI E-utilities.",
      "Search: BM25S plus the MedCPT query and article encoders (the cross-encoder was not used).",
      "Models: GPT-6 Luna answers questions and extracts triples; GPT-6.1 Terra judges answers and verifies "
      "claims, so the judge always differs from the answering model."],
     [("Proposal text left out here", ["The NCBI sentence (with its local-copy alternative), “the three encoder "
                                       "models in MedCPT”, the LightRAG sentence, Ollama/Colab and the Claude API."])]),
    (11, "4 Benchmarks", "Both benchmarks and the metrics", "2 paragraphs + 1 sentence, ~200 words",
     ["Paragraph 1: the pre-cutoff benchmark and why it cannot show a gain.",
      "Paragraph 2: how the post-cutoff benchmark was built, referring to Table 1.",
      "Final sentence: the metrics."],
     ["bench_v3: 80 two-hop questions built from PrimeKG paths. Questions were kept only if plain search found "
      "their documents (favours search), and the model alone answers 93.8%.",
      "Post-cutoff benchmark: hop 1 is a PrimeKG fact with a supporting document; hop 2 is a finding from a paper "
      "that entered PubMed on or after 2026-06-01 (two weeks after the 2026-05-18 cutoff), and its concept pair "
      "has no PrimeKG edge. A judge confirms both facts against their documents.",
      "Not filtered on whether search finds the documents or whether the model can answer without retrieval.",
      "Funnel and question types: Table 1. Contraindication questions: none survived (too rare in abstracts).",
      "Metrics: answer accuracy judged by an LLM (aliases accepted); recall@10; all-hops recall@10 (all of a "
      "question's gold documents are in the top 10)."],
     [("Proposal text left out here", ["The proposal's Data section (100k abstracts and review articles)."])]),
    (12, "4 Benchmarks", "Table 1 caption", "1–2 sentences", ["Replace the red caption."], [],
     [("Suggested caption", ["Construction of the post-cutoff benchmark. Example question: “Which drug used to treat "
                             "lung cancer has been associated with central diabetes insipidus?” (nivolumab; hop-2 "
                             "paper entered PubMed 2026-12-05)."])]),
    (13, "5.1 Baselines (after the list)", "Added baselines, KG setups, protocol, statistics", "~150 words",
     ["Name the two baselines added after the proposal, the KG setups, the repeats and second model, and the "
      "statistics. State that the primary comparison was fixed before the runs."],
     ["Added baseline: BM25 + MedCPT dense search fused with RRF, no KG; the same search is fused into every KG "
      "run, so this is the primary comparison.",
      "Added baseline: seed KG only (never populated), separating the value of new facts from graph structure.",
      "KG setups: query-time learning; query-time learning with a second pass over the same questions; "
      "offline-updated KG. All use PPR with fusion.",
      "3 repeats per setup with freshly sampled answers (retrieval is deterministic). Second answering model: "
      "GPT-6.1 Terra on four setups, with Luna judging.",
      "Statistics: exact McNemar test per run; exact sign test over questions whose mean accuracy differs, pooled "
      "over repeats; paired bootstrap 95% confidence intervals."],
     [("Proposal text left out here", ["The Random Graph Population and Naive Verifier baselines (not run; mention "
                                       "them in Limitations, TODO 24)."])]),
    (14, "6 Results", "Table 2 caption", "2 sentences", ["Replace the red caption."], [],
     [("Suggested caption", ["Results on the post-cutoff benchmark (101 questions). Terra is a single run; seconds "
                             "per question are approximate (±1 s, sequential runs); cost excludes claim "
                             "verification; the offline KG adds a one-time build of $24.70."])]),
    (15, "6 Results", "Figure 2 caption", "1–2 sentences", ["Replace the red caption."], [],
     [("Suggested caption", ["Answer accuracy before and after the training cutoff. On pre-cutoff questions every "
                             "setup is at the ceiling; on post-cutoff questions only the offline-updated KG clearly "
                             "beats retrieval without a KG."])]),
    (16, "6 Results", "Figure 3 caption", "1–2 sentences", ["Replace the red caption."], [],
     [("Suggested caption", ["Paired accuracy differences on the post-cutoff benchmark with 95% bootstrap CIs. "
                             "Primary comparison: BM25 + dense → offline KG, +12.5 points, sign test p = 0.014."])]),
    (17, "6 › Pre-cutoff benchmark", "Pre-cutoff results", "~80 words",
     ["Report that the pre-cutoff benchmark is at the ceiling and that query-time learning does not help even "
      "with variants. Refer to Figure 2 (top) and Table 4."],
     ["All setups score 92–98%. BM25 + dense → KG: 74 → 78 correct, p = 0.125 (inconclusive).",
      "Held-out seed KG (benchmark facts removed): no learning 68/80 vs query-time learning 63/80, p = 0.30.",
      "Variants (all doc-backed paths first, no evidence-first ranking, learned facts marked unverified, no "
      "fusion, second pass) score 77.5–82.5%, all below no learning (85.0%).",
      "Expansion strategies without fusion: naive 96.3, append 88.7, RRF 96.3, PPR 97.5 — all at the ceiling."],
     []),
    (18, "6 › Post-cutoff benchmark", "Main results", "~150 words",
     ["Lead with the primary comparison, then the source of the gain, the negative result, retrieval, and the "
      "second model. Refer to Table 2 and Figures 2–3."],
     ["Primary: offline KG vs BM25 + dense, +12.5 points [95% CI +3.6, +21.8]; better on 24 questions, worse on "
      "9; p = 0.014 (single run: 52 → 64 correct, p = 0.029).",
      "Offline KG vs seed KG: +15.5 points, p = 0.008, so the gain comes from the new facts.",
      "Query-time learning vs BM25 + dense: −8.3 points, p = 0.007; second pass −8.3, p = 0.041; vs seed KG −5.3, "
      "p = 0.12.",
      "Closed book vs BM25 + dense: +19.8 points, p = 0.0007 (retrieval helps on post-cutoff questions).",
      "All-hops recall@10: 0.099 (offline KG) vs 0.040 (BM25 + dense).",
      "Terra: same direction; offline KG vs BM25 + dense +9.9 points, p = 0.087 (single run, not significant); "
      "vs seed KG p = 0.002."], []),
    (19, "6 › Cost", "Speed and cost", "~100 words",
     ["Compare per-question latency and cost, then the one-time build and when it pays off. Refer to Table 2 "
      "and Figure 4."],
     ["Offline KG vs BM25 + dense per question: 4.8 vs 5.0 s and $0.00054 vs $0.00057. Graph search adds about "
      "0.5 s, but answers are shorter (336 vs 552 output tokens).",
      "Query-time learning: about 21 s and $0.0044 per question (about 10 extraction calls each).",
      "Offline build: $24.70 once (56,348 papers); updates about $0.44 per 1,000 new papers. The offline KG "
      "becomes cheaper in total than query-time learning after about 6,400 questions."],
     [("Proposal text left out here", ["The Compute and Feasibility section (laptop-GPU plan, Claude API)."])]),
    (20, "6 › Cost", "Figure 4 caption", "1 sentence", ["Replace the red caption."], [],
     [("Suggested caption", ["Cumulative LLM cost including the one-time offline KG build; per-question cost "
                             "excludes claim verification."])]),
    (21, "6 › Verifier", "Verifier results", "~60 words",
     ["Report the share of unsupported claims per KG setup (Table 3) and what the verifier is."],
     ["Unsupported claims: 6.5% (14/217) with the offline KG vs 16.0% (33/206) for the seed KG and 18.2% "
      "(39/214) for query-time learning.",
      "Verifier: Luna splits the answer into claims; a claim is graph-supported if it is an edge in the KG, "
      "otherwise Terra checks it against the retrieved abstracts.",
      "The verifier labels answers after they are written; it does not change them. The naive verifier "
      "baselines were not run."], []),
    (22, "6 › Verifier", "Table 3 caption", "1 sentence", ["Replace the red caption."], [],
     [("Suggested caption", ["Verifier labels for the claims in the answers (repeat 1, 101 questions)."])]),
    (23, "7 Analysis and Discussion", "Why it works, why learning hurts, failure cases", "3 paragraphs, ~250 words",
     ["Paragraph 1: why query-time learning hurts. Paragraph 2: why the offline KG helps, and why the seed KG "
      "alone does not. Paragraph 3: 3 fixed and 3 broken examples from the primary comparison."],
     ["Query-time learning is circular: it only reads papers search already retrieved. Over the run it read "
      "541 papers but only 39 of the 101 papers holding the questions' new findings (offline build: 92), and "
      "those 39 were already in the answer model's context.",
      "It learns after answering, so facts help only later questions, which ask about unrelated pairs; only 52 "
      "of 1,748 learned facts (3%) reached 2 papers and became trusted, so the rest rank behind PrimeKG facts.",
      "Why it scores below plain search (less certain): learned facts change paths and ranking (recall@10 "
      "0.267 → 0.262) and single-paper extractions enter the context as facts (pre-cutoff example: "
      "“leflunomide treats Felty syndrome”). The drop vs the seed KG is not significant (−5.3, p = 0.12).",
      "Offline KG: supplies the missing bridge. Search on the question cannot reach the hop-2 paper; the KG path "
      "leads to it (all-hops recall@10 0.040 → 0.099). The seed KG alone (49.2%) is below BM25 + dense (52.1%): "
      "graph structure without the new facts adds nothing.",
      "Fixed in repeat 1 (19 in total), suggested: q0011 eribulin – pleural effusion; q0074 neostigmine – "
      "Tako-tsubo cardiomyopathy; q0005 dasatinib – constitutional thrombocytopenia.",
      "Broken in repeat 1 (7 in total, 6 of them drug-effect questions), suggested: q0033 ivermectin – prolonged "
      "QTc; q0037 losartan – fulminant hepatitis; q0057 acetylcysteine – obsessive-compulsive disorder.",
      "For each example, compare the two contexts and answers in runs/recent/recent_baseline_fusion/records.jsonl "
      "and runs/recent/recent_kg_offline/records.jsonl (full ID lists: fixed_qids and broken_qids in "
      "results/compare_recent_baseline_fusion_vs_recent_kg_offline.json)."], []),
    (24, "8 Limitations", "Limitations", "~120 words (a bulleted list is fine)",
     ["List the limitations plainly."],
     ["101 questions; one domain; one LLM family; accuracy judged by an LLM.",
      "No contraindication questions (too rare in abstracts).",
      "32% closed-book accuracy: some post-cutoff findings can be guessed.",
      "Proposal baselines not run: random graph population, trusted-layer-only, naive verifiers.",
      "Timings are approximate (sequential runs, some cached steps)."], []),
    (25, "9 Conclusion", "Conclusion and future work", "~80 words",
     ["One sentence of the finding, one of the recommendation, one or two of future work."],
     ["Finding: an offline KG updated from new papers beats RAG without a KG on post-cutoff questions; learning "
      "during queries hurts because it only reads what search already found; standard benchmarks cannot show "
      "either effect.",
      "Recommendation: keep the KG current offline; incremental updates make this cheap.",
      "Future work: query-time learning that searches again on the learned bridge entity, clustered question "
      "streams, contraindication questions, larger benchmarks, other model families."],
     []),
    (26, "Appendix A", "Table 4 caption", "1 sentence", ["Replace the red caption."], [],
     [("Suggested caption", ["Ablations on the pre-cutoff benchmark (80 questions, 1 run); query-time learning "
                             "never beats no learning."])]),
    (27, "Appendix A (end)", "Optional extra material", "optional",
     ["Either add any of the items below or delete the TODO."],
     ["Configuration table: configs/recent_*.yaml (each overrides a few settings of configs/default.yaml).",
      "Prompts: answer (biorag/pipeline/answer.py), extraction (biorag/kg/extractor.py), judge "
      "(biorag/eval/judge.py).",
      "2–3 more benchmark examples per question type (bench_recent/questions.jsonl)."],
     [("Proposal text left out here", ["The Schedule section."])]),
]


# Who writes each TODO (Person 2 takes the big-picture sections). Must match \todo{n}{person} in report.tex.
OWNER = {1: 2, 2: 2, 4: 2, 5: 2, 6: 2, 8: 2, 25: 2,
         3: 1, 7: 1, 10: 1, 19: 1, 20: 1, 27: 1,
         9: 3, 23: 3, 26: 3,
         11: 4, 12: 4, 14: 4, 15: 4, 16: 4, 17: 4, 18: 4,
         13: 5, 21: 5, 22: 5, 24: 5}
ROLES = {1: "data, retrieval, seed KG, offline build", 2: "forward path; big-picture sections",
         3: "KG store, extraction, promotion", 4: "benchmark and evaluation",
         5: "pipeline, verifier, experiment runs"}


def words(length: str) -> int:
    """Rough word target from a length string (captions ~30 words, optional items 0)."""
    m = re.findall(r"(\d+)(?=\s*words)", length.replace(",", ""))
    return int(m[-1]) if m else (0 if "optional" in length else 30)


def entry(n, where, name, length, write, facts, extra):
    flow = [P(f"TODO {n} · {name}", th),
            table([["Where in report.tex", "Owner", "Length"], [where, f"Person {OWNER[n]}", length]],
                  [3.7 * inch, 0.9 * inch, 1.9 * inch]),
            P("Write", lab), bullets(write)]
    if facts:
        flow += [P("Use these facts", lab), bullets(facts)]
    for label, items in extra:
        flow += [P(label, lab), bullets(items)]
    return [CondPageBreak(1.6 * inch), *flow]


def build(out):
    tex = (HERE / "report.tex").read_text(encoding="utf-8")
    found = [(int(n), int(o)) for n, o in re.findall(r"\\todo\{(\d+)\}\{(\d)\}", tex)]
    assert [n for n, _ in found] == list(range(1, len(TODOS) + 1)), f"report.tex TODOs {found} do not match the guide"
    assert dict(found) == OWNER, "report.tex owners differ from OWNER in the guide"

    S = [P("Writing Guide: Self-Evolving Knowledge Graphs for Biomedical RAG", title),
         P("CMSC723 final report · what to write for every red TODO in paper/report.tex", subtitle), Spacer(1, 8),
         P("<b>How to use this guide.</b> paper/report.tex keeps only text copied from the proposal; everything "
           "else is a numbered red <font color='#C00000'>[TODO n, Person k: …]</font>. Each TODO below has a matching "
           "entry: where it is, who writes it, how long it should be, what the text must do, and the facts and numbers to use. "
           "Write each in your own words, then delete the red marker. Every number comes from the repository "
           "(results/, runs/, biorag/eval/README.md); tables and figures are already in the report.", note),
         P("Headline numbers", h1),
         table([["Setup (101 post-cutoff questions, mean of 3 repeats)", "Accuracy", "Recall@10", "All-hops R@10"],
                ["No retrieval (closed book)", "32.3%", "–", "–"],
                ["BM25", "44.2%", "0.178", "0.030"],
                ["BM25 + dense, no KG", "52.1%", "0.267", "0.040"],
                ["Seed KG only", "49.2%", "0.267", "0.040"],
                ["Query-time learning", "43.9%", "0.262", "0.030"],
                ["<b>Offline-updated KG</b>", "<b>64.7%</b>", "<b>0.322</b>", "<b>0.099</b>"]],
               [3.4 * inch, 0.95 * inch, 0.95 * inch, 1.2 * inch]),
         Spacer(1, 6),
         P("Who writes what", h1),
         table([["Person", "Role", "TODOs", "≈ words"]] +
               [[f"Person {k}", ROLES[k], ", ".join(str(n) for n, *_ in TODOS if OWNER[n] == k),
                 f"{sum(words(e[3]) for e in TODOS if OWNER[e[0]] == k):,}"] for k in range(1, 6)],
               [0.75 * inch, 2.45 * inch, 2.4 * inch, 0.9 * inch]),
         P("Person 2 also edits the two broken proposal sentences listed under TODO 2. Each owner replaces the "
           "red marker and checks the numbers in their section against the source files.", small),
         P("TODO index", h1),
         table([["#", "Section", "What", "Owner"]] + [[str(n), w, t, f"P{OWNER[n]}"] for n, w, t, *_ in TODOS],
               [0.35 * inch, 2.6 * inch, 3.0 * inch, 0.55 * inch])]
    for e in TODOS:
        S += entry(*e)
    S += [CondPageBreak(3.5 * inch), P("Where to find things", h1),
          table([["What", "Where in the repo"],
                 ["Final results, statistics, speed and cost", "biorag/eval/README.md (“Post-cutoff benchmark”)"],
                 ["Paired comparisons (incl. fixed/broken question IDs)", "results/compare_recent_*.json (_reps = pooled)"],
                 ["Pre-cutoff (bench_v3) experiments", "results/compare_v3_*.json, runs/caveats/"],
                 ["Run records (answers, contexts, claim labels, cost)", "runs/recent, runs/recent_rep2, runs/recent_rep3"],
                 ["Experiment configs", "configs/README.md, configs/recent_*.yaml"],
                 ["Benchmarks", "bench_recent/, bench_v3/ (questions.jsonl, meta.json)"],
                 ["Figures (regenerate after new runs)", "paper/make_figures.py → paper/figures/"],
                 ["Graph store, extraction, promotion", "biorag/kg/ (README.md, store.py, extractor.py)"],
                 ["Linking, path ranking, expansion", "biorag/forward/ (README.md, graph_retrieval.py, expansion.py)"],
                 ["Offline build and incremental update", "biorag/data/build_full_kg.py (docstring)"]],
                [3.0 * inch, 3.5 * inch])]

    def footer(c, doc):
        c.saveState()
        c.setFont("Arial", 8)
        c.setFillColor(colors.grey)
        c.drawString(0.75 * inch, 0.5 * inch, "Writing guide for paper/report.tex")
        c.drawRightString(letter[0] - 0.75 * inch, 0.5 * inch, f"Page {doc.page}")
        c.restoreState()

    SimpleDocTemplate(str(out), pagesize=letter, leftMargin=0.85 * inch, rightMargin=0.85 * inch,
                      topMargin=0.75 * inch, bottomMargin=0.8 * inch, title="Writing Guide",
                      author="CMSC723 project team").build(S, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else HERE / "Writing_Guide.pdf")
    print("ok")
