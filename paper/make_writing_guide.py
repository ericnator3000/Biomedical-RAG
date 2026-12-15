"""Writing guide for paper/report.tex (course template): one entry per numbered red TODO.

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
# NEW marks TODOs added for the course template (not in the earlier skeleton).
NEW = {1, 3, 5, 7, 8, 9, 11, 12, 17, 18, 29, 30, 31, 33, 34}
TODOS = [
    (1, "2 What you proposed vs. what you accomplished", "Proposed vs. accomplished list",
     "a list of 8–10 items, at most one column (~150 words)",
     ["One item per thing the proposal promised. Strike through finished items with \\sout{...}. Put items that "
      "were not done or were changed in \\emph{...} followed by a one-line reason.",
      "Include the main hypothesis as an item: it was tested and refuted.",
      "Keep it a summary; the details live in later sections."],
     ["Done: seed KG from PrimeKG mapped to UMLS; entity linking with scispaCy + SapBERT; forward path with the "
      "three expansion strategies and the naive baseline; reverse path with learned and trusted layers; LLM "
      "verifier; no-retrieval and BM25 baselines; cost-benefit analysis (Table 5, Figure 5).",
      "Changed: the hypothesis (query-time population matches an offline KG at lower cost) was refuted; promotion "
      "needs 2+ papers and has no confidence threshold; the corpus is 272k pre-cutoff documents plus 56k new "
      "abstracts instead of 100–150k; models are GPT-6 Luna and GPT-6.1 Terra instead of Claude and Ollama; a "
      "new post-cutoff benchmark replaced the pre-cutoff one, which the model answers 93.8% closed-book.",
      "Added: the BM25 + dense fused baseline, the seed-KG-only control, the offline incremental KG, and paired "
      "statistics.",
      "Not done: Random Graph Population and Naive Verifier baselines; a trusted-layer-only ablation; feeding the "
      "verifier back into answers; the MedCPT cross-encoder."],
     [("Template rule", ["“If you failed to do something, briefly explain why.” One line per reason."])]),
    (2, "3 Related work (after the copied paragraphs)", "Prior KG-RAG, fresh-knowledge QA, contamination; 10+ citations",
     "1–2 paragraphs, ~300 words (whole section at most 1.5 columns)",
     ["The template requires at least 10 cited papers in this section. It also wants one connected story, not a "
      "list of paper summaries; describe the two or three closest papers and how we differ.",
      "State plainly that offline KG-RAG, including biomedical KG-RAG and KGs extracted from PubMed, already "
      "exists. Then cover fresh-knowledge benchmarks and contamination. End with how our work differs: the "
      "evidence, not the architecture.",
      "If the section runs past 1.5 columns, shorten the copied paragraphs. Use \\citep{} / \\citet{} or "
      "\\cite{} / \\newcite{} as the template shows."],
     ["Already cited (8): Arslan et al. survey, KG²RAG, HippoRAG, REBEL, LightRAG, GMeLLo, Xiong et al. "
      "(medicine RAG benchmark), MultiHop-RAG.",
      "KGs extracted from the literature: SemMedDB (subject–predicate–object facts from all of PubMed, "
      "rule-based extraction).",
      "Graph-based RAG: Microsoft GraphRAG.",
      "Biomedical KG-RAG: KG-RAG over the SPOKE graph (Soman et al., 2024) and MedGraphRAG (Wu et al., 2024).",
      "Benchmarks for knowledge that changes over time or appears after a model's cutoff: RealTime QA, FreshQA.",
      "Resources we use, also citable: PrimeKG (Chandak et al.), SapBERT (Liu et al.), MedCPT (Jin et al.), "
      "scispaCy (Neumann et al.).",
      "Contamination: retrieval benchmarks can be answered from memory; our bench_v3 is answered 93.8% "
      "closed-book. Our benchmark avoids this by construction.",
      "Incremental updates are not new (LightRAG). Ours differ in detail (UMLS keys, per-paper provenance, "
      "updates equal to a full rebuild), but do not claim novelty."],
     [("All candidate citations are from memory", ["None of the candidates are in yourbib.bib yet. Check that "
                                                   "each paper exists and says what is claimed before citing it."])]),
    (3, "4 Your dataset (top)", "The task, an input/output pair, why it is hard, both benchmarks, metrics",
     "3 paragraphs, ~280 words",
     ["Paragraph 1: the task. The input is a two-hop question that names two concepts; the output is the drug "
      "that links them. Refer to Figure 1 for the input/output pair.",
      "Paragraph 2: how the post-cutoff benchmark was built (Table 2) and what makes it hard.",
      "Paragraph 3: the pre-cutoff benchmark and why it cannot show a gain; then one sentence on the metrics."],
     ["Hop 1 is a PrimeKG fact with a supporting document. Hop 2 is a finding from a paper that entered PubMed "
      "on or after 2026-06-01 (two weeks after the 2026-05-18 cutoff), and its concept pair has no PrimeKG "
      "edge. A judge confirms both facts against their documents.",
      "Not filtered on whether search finds the documents or whether the model can answer without retrieval.",
      "Hard because: the model cannot know hop 2 (32.3% closed-book), search on the question rarely finds both "
      "papers (all-hops recall@10 0.040 for BM25 + dense), and answers rarely repeat (93 distinct answers over "
      "101 questions).",
      "Question types: 65 drug → effect and 36 drug → indication; no contraindication questions survived "
      "(too rare in abstracts).",
      "bench_v3: 80 two-hop questions from PrimeKG paths. Questions were kept only if plain search found their "
      "documents, and the model alone answers 93.8%, so every setup is at the ceiling (Figure 3, top).",
      "Metrics: answer accuracy judged by an LLM (aliases accepted); recall@10; all-hops recall@10 (all of a "
      "question's gold documents in the top 10)."],
     [("Template rule", ["The questions and answers were written by a model. Quote them only in figures "
                         "(Figure 1), not in the text or tables."]),
      ("Proposal text left out here", ["The proposal's Data section (100k abstracts and review articles)."])]),
    (4, "4 › KG and Corpus", "Seed KG and corpus", "2–3 sentences, ~70 words",
     ["Follow the copied sentence with the seed KG and corpus details, referring to Table 1."],
     ["Seed KG: PrimeKG (Harvard Dataverse) mapped to UMLS concept identifiers; 4,032,162 triples; 126,409 "
      "concepts; 30 relation types.",
      "Each triple stores the IDs of the papers that support it.",
      "Corpus: 91,364 PubMed abstracts and 180,527 passages from 9,179 PubMed Central articles (271,891 "
      "documents), plus 56,348 abstracts that entered PubMed after the cutoff, indexed with BM25 and MedCPT."],
     [("Proposal text left out here", ["“Our KG will be initially seeded with the pre-existing PrimeKG and will grow "
                                       "with user's queries.” and “… our corpus of 100-150k PubMed research "
                                       "abstracts and pages.” (sizes and growth mode changed)."])]),
    (5, "4 Your dataset", "Table 1: data statistics (build the table)", "a two-column table + caption",
     ["Make a two-column table (\\footnotesize; label column p{0.6\\columnwidth}, values right-aligned) with "
      "the numbers below, in your own labels, and a 1–2 sentence caption. Label it tab:data and refer to it in "
      "TODOs 3–4."],
     ["Corpus: 91,364 PubMed abstracts (pre-cutoff); 180,527 PMC passages from 9,179 articles; mean 166 words "
      "per document; 56,348 post-cutoff abstracts (Entrez date 2026-06-01 to 2026-12-11), mean 257 words.",
      "Knowledge graph: 4,032,162 seed triples (PrimeKG, UMLS-keyed); 126,409 concepts; 30 relation types; "
      "offline build adds 104,537 learned triples and 11,403 newly trusted ones.",
      "Benchmarks: bench_v3 80 questions (dev/test 30/50); bench_recent 101 (30/71); mean words per question "
      "13.7 / 13.4; gold documents per question 1.8 / 2.0; distinct answers 45 / 93; closed-book accuracy "
      "93.8% / 32.3%.",
      "Caption content: what the table shows, and that all numbers use every question (no tuning on "
      "bench_recent)."], []),
    (6, "4 Your dataset", "Table 2 caption (benchmark construction)", "1 sentence", ["Replace the red caption."], [],
     [("Caption should say (rephrase it)", ["Construction of the post-cutoff benchmark, from recent papers to questions that pass "
                             "the fact check, by question type."])]),
    (7, "4 Your dataset", "Figure 1: example questions (add the figure)", "figure + 2–3 sentence caption",
     ["Add a figure with one or two benchmark questions and, if useful, the two systems' answers to one of them. "
      "The template wants model-written text (our questions and answers) in figures, not in text or tables.",
      "A ready figure exists: paper/figures/fig_examples.pdf (from paper/make_figures.py). Its headings and field "
      "labels were generated by the script; check them, or remake the figure with your own labels. Include it "
      "with \\includegraphics[width=\\columnwidth]{figures/fig_examples.pdf} and label it fig:examples."],
     ["(a) q0001: lung cancer → nivolumab → central diabetes insipidus. Hop 1 from PMC11506529 (PrimeKG fact); "
      "hop 2 from PMID 43140915, which entered PubMed 2026-12-05; no PrimeKG edge for the pair.",
      "(b) q0011: liposarcoma → eribulin → pleural effusion; hop 2 from PMID 42752435 (2026-09-17). BM25 + "
      "dense answered trabectedin (wrong); the offline KG answered eribulin (correct). Neither retrieved the "
      "hop-2 paper; the offline KG had the fact as a learned graph line from that paper, and the verifier "
      "labelled both claims graph-supported.",
      "Caption content: what (a) and (b) show, and that questions and answers are model-written."], []),
    (8, "4.1 Data preprocessing", "Corpus, seed KG, indexes, question building", "2 paragraphs, ~200 words",
     ["Paragraph 1: how the seed KG and the corpus were prepared, and why.",
      "Paragraph 2: the search indexes and how the post-cutoff questions were generated."],
     ["PrimeKG → UMLS: entities were mapped to UMLS concept identifiers so the KG matches the linker; unmapped "
      "entities keep a PrimeKG ID (PKG:…); 30 relation types kept (biorag/data/build_primekg.py).",
      "Corpus: PubMed abstracts plus PMC articles split into passages (IDs like PMC…#p2). Post-cutoff abstracts "
      "were fetched through NCBI E-utilities by Entrez date ≥ 2026-06-01 (biorag/data/fetch_corpus.py, "
      "add_recent.py).",
      "Indexes: BM25S over every document; MedCPT article embeddings computed on the GPU; a SapBERT index of UMLS "
      "names for linking.",
      "Question generation (biorag/eval/build_benchmark_recent.py): Luna extracts candidate findings from each "
      "recent paper (9,755); keep pairs with no PrimeKG edge; chain each with a PrimeKG hop that shares the drug "
      "(661 chains); Terra writes the question and checks both facts (101 kept)."], []),
    (9, "4.2 Data annotation", "Automatic fact check and a manual check with agreement", "~200 words, after labelling",
     ["Describe the automatic fact check. Then do the manual check described below and report its numbers: "
      "agreement, Cohen's kappa, how many questions both annotators accept, and what the disagreements were about.",
      "If time runs out, report the automatic check only and say that no human check was done."],
     ["Automatic: Terra confirms both facts of every candidate against their documents (661 chains → 101 "
      "questions).",
      "Manual: Persons 5 and 2 each label all 40 rows of paper/annotation/benchmark_check.csv on their own, "
      "without discussing. Columns A_* belong to Person 5 and B_* to Person 2.",
      "Labels per question (y / n): hop1_supported (the hop-1 text states the drug–concept fact); "
      "hop2_supported (the post-cutoff abstract states the finding); answer_unique (y / n / unsure: the "
      "question has one clear answer). Notes are optional.",
      "Then run python paper/annotation/summarize.py. It prints agreement, kappa and the number of questions "
      "both annotators accept for each label.",
      "Takes about 1.5–2 hours per annotator (40 short abstracts)."], []),
    (10, "5 Baselines (after the list)", "Added baselines, KG setups, protocol, statistics", "~150 words",
     ["Name the two baselines added after the proposal, the KG setups, the repeats, the second model and the "
      "statistics. State that the primary comparison was fixed before the runs. End with one sentence on the "
      "baseline results (Table 5)."],
     ["Added baseline: BM25 + MedCPT dense search fused with RRF, no KG. The same search is fused into every KG "
      "run, so this is the primary comparison.",
      "Added baseline: seed KG only (never populated), separating the value of new facts from graph structure.",
      "KG setups: query-time learning; query-time learning with a second pass over the same questions; "
      "offline-updated KG. All use PPR with fusion.",
      "3 repeats per setup with freshly sampled answers (retrieval is deterministic). Second answering model: "
      "GPT-6.1 Terra on four setups, with Luna judging.",
      "Statistics: exact McNemar test per run; exact sign test over questions whose mean accuracy differs, "
      "pooled over repeats; paired bootstrap 95% confidence intervals.",
      "Baseline results: no retrieval 32.3%, BM25 44.2%, BM25 + dense 52.1%."],
     [("Proposal text left out here", ["The Random Graph Population and Naive Verifier baselines (not run; mention "
                                       "them in Limitations, TODO 32)."])]),
    (11, "5 › Hyperparameters and data splits", "Hyperparameters, how they were set, splits", "~120 words",
     ["Refer to Table 3, say how the values were chosen, and describe the splits. The template takes points off "
      "for tuning on the test set, so state clearly that nothing was tuned on the post-cutoff benchmark."],
     ["Nothing is trained: every component is a pre-trained model or an API model, so there is no training set.",
      "Values come from configs/default.yaml and were fixed during development on the pre-cutoff benchmarks "
      "(bench_v2/v3) before the post-cutoff runs.",
      "A 64-question pilot of the post-cutoff benchmark ran with identical configs (fusion 25/64 → offline KG "
      "38/64). It was then replaced by the 101-question version built from a larger paper set; no setting "
      "changed in between.",
      "Splits: bench_recent has dev/test lists (30/71) and bench_v3 has 30/50. Since nothing was tuned, all "
      "reported numbers use every question."], []),
    (12, "5 Baselines", "Table 3: hyperparameters (build the table)", "a two-column table + caption",
     ["Make a two-column table (\\footnotesize; label column p{0.6\\columnwidth} so it fits the column) with "
      "the settings below in your own labels, and a 1-sentence caption. Label it tab:hparams."],
     ["Entity-linking threshold (SapBERT cosine similarity) 0.7; 2 graph hops; at most 200 paths per question; "
      "50 second-hop edges per hub node; trusted, document-backed paths ranked first.",
      "PPR damping 0.85; RRF constant k = 60; 10 retrieved abstracts and 30 KG fact lines in the context; "
      "3,000-token context budget; promotion to trusted at 2 distinct papers.",
      "Append strategy: at most 15 terms; RRF strategy: 20 per-path searches.",
      "Models: GPT-6 Luna (answers, extraction); GPT-6.1 Terra (judge, verifier). 3 repeats per post-cutoff setup.",
      "Source: configs/default.yaml. Caption content: shared by all KG setups; none tuned on bench_recent."], []),
    (13, "6.1 Architecture Overview", "Architecture overview", "~100 words",
     ["Introduce the forward path, the reverse path and the verifier, referring to Figure 2. Say that the reverse "
      "path runs in one of two modes and which one is the main system."],
     ["Forward path: answers a question from KG paths plus retrieved abstracts.",
      "Reverse path: extracts facts from abstracts into the KG, either offline over all new papers (main system) "
      "or during queries from each question's retrieved abstracts (query-time learning).",
      "Verifier: labels the claims of each answer after it is written."],
     [("Proposal text left out here", ["“We will build a RAG system for biomedical question-answering using a "
                                       "self-populating KG. For each of the user's queries, the system will process "
                                       "it along a forward path and a reverse path.”"])]),
    (14, "6.1 › Forward Path (after the three strategies)", "Path ranking, fusion, context", "~100 words",
     ["Explain what happens after the strategies: path ranking, fusion with plain search, and the context, plus "
      "one sentence on why fusion is always on."],
     ["The three strategies plus the naive baseline make four; all main runs use PPR.",
      "Path ranking: paths whose edges are trusted and backed by documents come first; at most 200 paths; at most "
      "50 second-hop edges per hub node.",
      "Fusion: the strategy's ranking is merged by Reciprocal Rank Fusion (k = 60) with BM25 + MedCPT search on "
      "the raw question, so the KG adds to plain search instead of replacing it. The matching baseline without a "
      "KG (“BM25 + dense”) isolates the KG's contribution.",
      "Context: up to 30 KG fact lines, then the top 10 abstracts, at most 3,000 tokens."], []),
    (15, "6.1 › Reverse Path", "Layers, promotion, population modes", "~120 words",
     ["Describe the two layers and the promotion rule, then the two population modes and incremental updates."],
     ["Extracted triples enter the learned layer; a triple is promoted to trusted once at least 2 distinct papers "
      "state it. The two layers limit error propagation from one wrong abstract or a hallucinated extraction.",
      "Query-time mode: runs when the question's concepts have no document-backed edges; about 10 extraction "
      "calls per question.",
      "Offline mode: every new paper is extracted once (GPT-6 Luna, about $0.00044 per paper; 56,348 papers cost "
      "$24.70 and about 2.8 h). This added 104,537 learned and 11,403 trusted triples.",
      "Incremental update: loads the saved KG and extracts only papers not yet in it. It gives the same KG as a "
      "full rebuild because evidence merging and promotion do not depend on order. A full rebuild is needed only "
      "if the extraction prompt, relation list, extraction model, linker or seed KG changes."],
     [("Proposal text left out here", ["“… promoted to the trusted layer only when the fact is corroborated above a "
                                       "confidence threshold by multiple other sources.” (the rule is 2+ papers, no "
                                       "threshold) and “This design allows the KG to act as a cache and reduce "
                                       "compute costs …” (not supported by the results)."])]),
    (16, "6.2 Implementation and Tools (after the copied paragraphs)", "Data source, search, models",
     "2–3 sentences, ~60 words",
     ["Finish the tools list with what the proposal named incorrectly. Also change the copied “we plan to … / "
      "we will …” sentences above to the past tense."],
     ["PubMed abstracts were fetched through NCBI E-utilities.",
      "Search: BM25S plus the MedCPT query and article encoders (the cross-encoder was not used).",
      "Models: GPT-6 Luna answers questions and extracts triples. GPT-6.1 Terra judges answers and verifies "
      "claims, so the judge always differs from the answering model.",
      "NetworkX (PageRank for PPR) and ranx (recall@k, nDCG) were used as the proposal planned."],
     [("Proposal text left out here", ["The NCBI sentence (with its local-copy alternative), “the three encoder "
                                       "models in MedCPT”, the LightRAG sentence, Ollama/Colab and the Claude API."])]),
    (17, "6.2 Implementation and Tools", "Code, own vs. reused code, hardware, unsolved issues", "2 paragraphs, ~220 words",
     ["The template asks for each of the items below explicitly (in bold: which models or algorithms we "
      "implemented ourselves and which files hold them). Paragraph 1: code link, what we wrote, what we reused, "
      "and the hardware. Paragraph 2: issues we could not solve, and whether we expect the approach to fail like "
      "the baselines."],
     ["Code: https://github.com/ericnator3000/Biomedical-RAG (make sure it is public before submission). 242 "
      "tests (pytest); README per package; docs/OVERVIEW.md.",
      "Implemented ourselves: everything in Table 4 (KG store with layers and promotion, linker, path ranking, "
      "the three expansion strategies, fusion, extraction, offline/incremental build, verifier, benchmark "
      "builders, judge, paired statistics).",
      "Reused: pre-trained models only (scispaCy, SapBERT, MedCPT from Hugging Face; GPT-6 Luna and GPT-6.1 "
      "Terra through the OpenAI API) and libraries (NetworkX, BM25S, ranx, PyTorch). No existing KG-RAG code was "
      "used; HippoRAG and LightRAG were read for ideas.",
      "Hardware: one laptop with an NVIDIA RTX A2000 Laptop GPU and 32 GB RAM for linking, embeddings and the KG; "
      "no Colab.",
      "Unsolved or limiting: linking is serialized (about 5.6 papers/s in the offline build); loading the "
      "4.1M-triple KG takes about 55 s; contraindication questions never pass the fact check.",
      "Failure expectations: like the baselines, the KG setups fail when the new fact is missing; the offline KG "
      "is no better than BM25 + dense on the 43 questions whose hop-2 fact it lacks (Table 7)."], []),
    (18, "6.2 Tools", "Table 4: code map (build the table)", "a two-column table + caption",
     ["Make a table of the components we implemented and their files (paths under biorag/), in your own "
      "component names, with a 1-sentence caption. Use p{} columns whose widths add up to less than "
      "0.95\\columnwidth. Label it tab:code."],
     ["Seed KG: data/build_primekg.py. Corpus and indexes: data/fetch_corpus.py, add_recent.py, build_bm25.py, "
      "build_dense.py. Entity linking: forward/linker.py, build_linker_index.py.",
      "Path search and ranking: forward/graph_retrieval.py. Expansion, PPR, RRF, context: forward/expansion.py, "
      "forward.py. KG store, layers, promotion: kg/store.py.",
      "Extraction (reverse path): kg/extractor.py, reverse.py. Offline and incremental build: "
      "data/build_full_kg.py. Answering and pipeline: pipeline/answer.py, run.py.",
      "Verifier: verify/llm_judge.py. Baselines: eval/baselines.py. Benchmarks: eval/build_benchmark_v2.py, "
      "build_benchmark_recent.py. Judge, metrics, paired tests: eval/judge.py, metrics.py, compare.py."], []),
    (19, "6.3 Results", "Table 5 caption", "2 sentences", ["Replace the red caption."], [],
     [("Caption should say (rephrase it)", ["Results on the post-cutoff benchmark (101 questions). Terra is a single run; seconds "
                             "per question are approximate (±1 s, sequential runs); cost excludes claim "
                             "verification; the offline KG adds a one-time build of $24.70."])]),
    (20, "6.3 Results", "Figure 3 caption", "1–2 sentences", ["Replace the red caption."], [],
     [("Caption should say (rephrase it)", ["Answer accuracy before and after the training cutoff. On pre-cutoff questions every "
                             "setup is at the ceiling; on post-cutoff questions only the offline-updated KG clearly "
                             "beats retrieval without a KG."])]),
    (21, "6.3 Results", "Figure 4 caption", "1–2 sentences", ["Replace the red caption."], [],
     [("Caption should say (rephrase it)", ["Paired accuracy differences on the post-cutoff benchmark with 95% bootstrap CIs. "
                             "Primary comparison: BM25 + dense → offline KG, +12.5 points, sign test p = 0.014."])]),
    (22, "6.3 › Pre-cutoff benchmark", "Pre-cutoff results", "~100 words",
     ["Report that the pre-cutoff benchmark is at the ceiling and that query-time learning does not help even "
      "with variants. Refer to Figure 3 (top) and Table 9."],
     ["All setups score 92–98%. BM25 + dense → KG: 74 → 78 correct, p = 0.125 (inconclusive).",
      "Held-out seed KG (benchmark facts removed): no learning 68/80 vs query-time learning 63/80, p = 0.30.",
      "Variants (all doc-backed paths first, no evidence-first ranking, learned facts marked unverified, no "
      "fusion, second pass) score 77.5–82.5%, all below no learning (85.0%).",
      "Expansion strategies without fusion: naive 96.3, append 88.7, RRF 96.3, PPR 97.5, all at the ceiling."],
     []),
    (23, "6.3 › Post-cutoff benchmark", "Main results", "~180 words",
     ["Lead with the primary comparison, then the source of the gain, the negative result, retrieval, and the "
      "second model. Refer to Table 5 and Figures 3–4."],
     ["Primary: offline KG vs BM25 + dense, +12.5 points [95% CI +3.6, +21.8]; better on 24 questions, worse on "
      "9; p = 0.014 (single run: 52 → 64 correct, p = 0.029).",
      "Offline KG vs seed KG: +15.5 points, p = 0.008, so the gain comes from the new facts.",
      "Query-time learning vs BM25 + dense: −8.3 points, p = 0.007; second pass −8.3, p = 0.041; vs seed KG −5.3, "
      "p = 0.12.",
      "Closed book vs BM25 + dense: +19.8 points, p = 0.0007 (retrieval helps on post-cutoff questions).",
      "All-hops recall@10: 0.099 (offline KG) vs 0.040 (BM25 + dense).",
      "Terra: same direction; offline KG vs BM25 + dense +9.9 points, p = 0.087 (single run, not significant); "
      "vs seed KG p = 0.002."], []),
    (24, "6.3 › Cost", "Speed and cost", "~120 words",
     ["Compare per-question latency and cost, then the one-time build and when it pays off. Refer to Table 5 "
      "and Figure 5."],
     ["Offline KG vs BM25 + dense per question: 4.8 vs 5.0 s and $0.00054 vs $0.00057. Graph search adds about "
      "0.5 s, but answers are shorter (336 vs 552 output tokens).",
      "Query-time learning: about 21 s and $0.0044 per question (about 10 extraction calls each).",
      "Offline build: $24.70 once (56,348 papers); updates about $0.44 per 1,000 new papers. The offline KG "
      "becomes cheaper in total than query-time learning after about 6,400 questions."],
     [("Proposal text left out here", ["The Compute and Feasibility section (laptop-GPU plan, Claude API)."])]),
    (25, "6.3 › Cost", "Figure 5 caption", "1 sentence", ["Replace the red caption."], [],
     [("Caption should say (rephrase it)", ["Cumulative LLM cost including the one-time offline KG build; per-question cost "
                             "excludes claim verification."])]),
    (26, "6.3 › Verifier", "Verifier results", "~80 words",
     ["Report the share of unsupported claims per KG setup (Table 6) and what the verifier is."],
     ["Unsupported claims: 6.5% (14/217) with the offline KG vs 16.0% (33/206) for the seed KG and 18.2% "
      "(39/214) for query-time learning.",
      "Verifier: Luna splits the answer into claims; a claim is graph-supported if it is an edge in the KG, "
      "otherwise Terra checks it against the retrieved abstracts.",
      "The verifier labels answers after they are written; it does not change them. The naive verifier "
      "baselines were not run."], []),
    (27, "6.3 › Verifier", "Table 6 caption", "1 sentence", ["Replace the red caption."], [],
     [("Caption should say (rephrase it)", ["Verifier labels for the claims in the answers (repeat 1, 101 questions)."])]),
    (28, "7 Error analysis (top)", "Why query-time learning hurts, why the offline KG helps", "2 paragraphs, ~250 words",
     ["Paragraph 1: why query-time learning hurts. Paragraph 2: why the offline KG helps and when it does not, "
      "using Table 7."],
     ["Query-time learning is circular: it only reads papers that search already retrieved. Over the run it read "
      "541 papers but only 39 of the 101 papers holding the new findings (offline build: 92), and those 39 were "
      "already in the answer model's context.",
      "It learns after answering, so facts help only later questions, which ask about unrelated pairs. Only 52 "
      "of 1,748 learned facts (3%) reached 2 papers and became trusted.",
      "Why it scores below plain search (less certain): learned facts change paths and ranking (recall@10 "
      "0.267 → 0.262), and single-paper extractions enter the context as facts (pre-cutoff example: "
      "“leflunomide treats Felty syndrome”). The drop vs the seed KG is not significant (−5.3, p = 0.12).",
      "Table 7: the offline KG holds the exact hop-2 fact for 58 of 101 questions. On those it answers 78% "
      "(45/58) vs 50% for BM25 + dense. On the other 43 it is no better (44% vs 53%). The seed KG (45% / 49%) "
      "and query-time learning (43% / 44%) show no gain on either group.",
      "So the gain is the new facts, not graph structure. Even when the offline KG answers correctly it often "
      "does not retrieve the new paper; the graph line carries the fact (Figure 1b)."], []),
    (29, "7 Error analysis", "Table 7: accuracy split (build the table)", "a three-column table + caption",
     ["Make a table of correct answers per setup, split by whether the offline KG contains the question's "
      "hop-2 fact, with a 1–2 sentence caption. Label it tab:split. Numbers: "
      "python paper/annotation/make_sheets.py (computed_split.tex)."],
     ["Hop-2 fact in the offline KG: yes for 58 questions, no for 43 (repeat 1).",
      "No retrieval: 21/58 (36%) and 17/43 (40%). BM25 + dense: 29/58 (50%) and 23/43 (53%).",
      "Seed KG only: 26/58 (45%) and 21/43 (49%). Query-time learning: 25/58 (43%) and 19/43 (44%).",
      "Offline-updated KG: 45/58 (78%) and 19/43 (44%).",
      "Caption content: the offline KG gains only where it holds the new fact."], []),
    (30, "7.1 Manual error analysis", "Label 143 wrong answers, then report", "~280 words, after labelling",
     ["The template asks for a manual error analysis of 100–200 failed examples. We have 143 wrong answers from "
      "three setups (repeat 1) in paper/annotation/error_analysis.csv.",
      "Label every row's error_type (definitions below), fill notes where useful and put your name in annotator. "
      "Then run python paper/annotation/summarize.py and paste its rows into Table 8.",
      "Write: the error-type distribution per setup, what the offline KG still gets wrong compared with BM25 + "
      "dense, 2–3 concrete examples, and one fix per main error type. Quote model answers only in a figure."],
     ["Labelling split: Person 3 the BM25 + dense rows (49), Person 1 the offline KG rows (37), Person 4 the "
      "query-time learning rows (57). About 1–1.5 minutes per row.",
      "Computed columns already in the sheet: hop1/hop2_doc_in_top10, offline_kg_has_hop2_fact, "
      "unsupported_claims (KG setups), and the two gold document IDs. To read a document, look up its ID in "
      "data_recent/corpus.parquet or on PubMed.",
      "Already visible in Table 8: only 8–22% of wrong answers had the hop-2 paper in the top 10, and 65% of the "
      "offline KG's errors are on questions whose hop-2 fact it lacks."], []),
    (31, "7 Error analysis", "Table 8: wrong answers and error types (build the table)", "a four-column table + caption",
     ["Make a table with one column per setup (BM25 + dense, offline KG, query-time learning): first the "
      "computed rows below, then one row per error type from summarize.py. Add a 1–2 sentence caption and label "
      "it tab:errors."],
     ["Wrong answers (repeat 1): 49, 37, 57.",
      "Hop-1 paper in the top 10: 5 (10%), 2 (5%), 5 (9%). Hop-2 paper in the top 10: 4 (8%), 8 (22%), 5 (9%).",
      "Offline KG has the hop-2 fact: 29 (59%), 13 (35%), 33 (58%).",
      "Error-type rows: from python paper/annotation/summarize.py after labelling (TODO 30)."], []),
    (32, "8 Limitations", "Limitations", "~120 words (a bulleted list is fine)",
     ["List the limitations plainly."],
     ["101 questions; one domain; one LLM family; accuracy judged by an LLM.",
      "No contraindication questions (too rare in abstracts).",
      "32% closed-book accuracy: some post-cutoff findings can be guessed.",
      "Proposal baselines not run: random graph population, trusted-layer-only, naive verifiers.",
      "Timings are approximate (sequential runs, some cached steps).",
      "The manual checks cover 40 questions and one repeat's errors."], []),
    (33, "9 Contributions of group members", "Who did what", "one line per member, ~120 words",
     ["Fill in one line per member, then ask each member to confirm their own line."],
     ["Starting point: git shortlog -sn and the roles in the table at the top of this guide.",
      "Include the paper writing and the annotation work (TODOs 9 and 30) as well as the code."],
     [("Template note", ["Concerns about workload can be sent privately to the instructors' Gmail account "
                         "(cmsc723instructors@gmail.com)."])]),
    (34, "10 Conclusion", "Takeaways, difficulties, surprises, future work", "2 paragraphs, ~200 words",
     ["The template asks four questions. Answer each one: the takeaways; what proved surprisingly difficult; "
      "whether the results surprised us; and future directions."],
     ["Takeaway: an offline KG updated from new papers beats RAG without a KG on post-cutoff questions; learning "
      "during queries hurts because it only reads what search already found; standard benchmarks cannot show "
      "either effect.",
      "Difficult: building a benchmark the model could not already answer (93.8% closed-book on the first ones); "
      "making the comparison fair (fusing plain search into every KG run); linking speed.",
      "Surprising: query-time learning was worse than plain search, refuting the hypothesis; the offline KG "
      "often answers correctly without retrieving the new paper.",
      "Future work: query-time learning that searches again on the learned bridge entity; clustered question "
      "streams; contraindication questions; larger benchmarks; other model families."], []),
    (35, "Appendix A", "Table 9 caption", "1 sentence", ["Replace the red caption."], [],
     [("Caption should say (rephrase it)", ["Ablations on the pre-cutoff benchmark (80 questions, 1 run); query-time learning "
                             "never beats no learning."])]),
    (36, "Appendix A (end)", "Optional extra material", "optional",
     ["Either add any of the items below or delete the TODO."],
     ["Configuration table: configs/recent_*.yaml (each overrides a few settings of configs/default.yaml).",
      "Prompts: answer (biorag/pipeline/answer.py), extraction (biorag/kg/extractor.py), judge "
      "(biorag/eval/judge.py). Put prompt text in a figure, not a table.",
      "More benchmark examples (bench_recent/questions.jsonl), also as a figure."],
     [("Proposal text left out here", ["The Schedule section."])]),
]

ERROR_TYPES = [
    ["MISS", "Missing evidence", "Neither the passages nor the KG facts in the context state the hop-2 finding; "
                                 "the model guessed (often another drug for the hop-1 disease)."],
    ["IGNORED", "Evidence ignored", "The context states the answer (hop-2 paper in the top 10, or a KG line), but "
                                    "the model chose another drug."],
    ["KG-WRONG", "Wrong KG fact", "A wrong or misleading graph line led the answer (check unsupported_claims and "
                                  "the claim labels in the run record)."],
    ["HEDGE", "Hedged / several answers", "No single answer: refuses, lists several drugs, or says the evidence "
                                          "is insufficient."],
    ["JUDGE", "Judge error", "The answer is actually correct (synonym, brand name, salt form); the LLM judge "
                             "marked it wrong."],
    ["QUESTION", "Flawed question", "The question is ambiguous, has several valid answers, or its gold fact is "
                                    "not supported by its document."],
    ["OTHER", "Other", "Anything else; explain in notes."],
]

TEXT_FIXES = [
    "Problem statement, paragraph 1, second sentence is broken. Suggested: “However, a complex question like "
    "‘Which complication of disease X is treated by drug Y?’ may require more than one document retrieval, "
    "which can hurt performance and accuracy.”",
    "Problem statement, last paragraph: “Our main hypothesis that growing …” is missing a verb (“Our main "
    "hypothesis was that …”).",
    "Abstract: query-time learning is 43.8% there but 43.9% in Table 5 (mean of 43.6 / 44.6 / 43.6 = 43.9).",
    "Copied proposal text still uses the future tense: “We will compare …” (Forward Path), “We will use a separate "
    "LLM …” (Verifier), “we will use BM25 …” and “We propose …” (Baselines), “We plan to …” / “We will evaluate …” "
    "(Implementation and Tools), and “We will explore …” (Related work). Change these to the past tense.",
]


# Who writes each TODO (Person 2 takes the big-picture sections). Must match \todo{n}{person} in report.tex.
OWNER = {1: 2, 13: 2, 14: 2, 17: 2, 18: 2, 33: 2, 34: 2,
         2: 1, 4: 1, 12: 1, 16: 1, 24: 1, 25: 1, 36: 1,
         8: 3, 15: 3, 28: 3, 29: 3, 30: 3, 31: 3, 35: 3,
         3: 4, 5: 4, 6: 4, 19: 4, 20: 4, 21: 4, 22: 4, 23: 4,
         7: 5, 9: 5, 10: 5, 11: 5, 26: 5, 27: 5, 32: 5}
ROLES = {1: "data, retrieval, seed KG, offline build", 2: "forward path; big-picture sections",
         3: "KG store, extraction, promotion; error analysis", 4: "benchmark and evaluation",
         5: "pipeline, verifier, experiment runs; annotation"}
LABELLING = {1: "error sheet: 37 offline-KG rows", 2: "benchmark check: 40 questions (B)",
             3: "error sheet: 49 BM25 + dense rows", 4: "error sheet: 57 query-time rows",
             5: "benchmark check: 40 questions (A)"}


def words(length: str) -> int:
    """Rough word target from a length string (captions ~30 words, optional items 0)."""
    m = re.findall(r"(\d+)(?=\s*words)", length.replace(",", ""))
    return int(m[-1]) if m else (0 if "optional" in length else 30)


def entry(n, where, name, length, write, facts, extra):
    tag = "NEW · " if n in NEW else ""
    flow = [P(f"TODO {n} · {tag}{name}", th),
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
    assert [e[0] for e in TODOS] == list(range(1, len(TODOS) + 1)), "guide entries out of order"
    assert dict(found) == OWNER, "report.tex owners differ from OWNER in the guide"
    total = sum(words(e[3]) for e in TODOS)

    S = [P("Writing Guide: Self-Evolving Knowledge Graphs for Biomedical RAG", title),
         P("CMSC723 final report (course template) · what to write for every red TODO in paper/report.tex",
           subtitle), Spacer(1, 8),
         P("<b>How to use this guide.</b> paper/report.tex now follows the course's required template. It keeps "
           "only text copied verbatim from the authors' draft (proposal text and the parts already written) and "
           "the template's section headings. It contains no generated text: every gap is a bare red "
           "<font color='#C00000'>[TODO n, Person k]</font> marker, and its instructions are here. Each entry "
           "says where it is, who writes it, how long it should be, what the text must do, and the facts to use. "
           "Entries marked <b>NEW</b> were added for the template; six of them are tables or a figure to build "
           "from the data given. Write everything in your own words (including captions and table labels), then "
           "delete the red marker. The four results tables and four figures from the earlier draft are still in "
           "the report.", note),
         P("<b>Rules from the template that affect everyone.</b> (1) The report must score <b>100% human on "
           "Pangram</b>, or it gets a zero: write every sentence yourself; do not paste from this guide, from an "
           "LLM or from model output. (2) Model-written text (benchmark questions, model answers, prompts) goes "
           "<b>only in figures</b>, never in text or tables. (3) At least <b>8 pages</b> without references, with "
           "no filler; the word targets below add up to about " + f"{total:,}" + " words, which with the 14 "
           "tables and figures (once built) should give about 8.5–9 pages. (4) Related work needs <b>10 or more "
           "citations</b>. (5) Due <b>Dec 18, 11:59 pm ET</b>: PDF to Gradescope, and an email with a "
           "<b>public</b> code link to cmsc723instructors@gmail.com.", note),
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
         table([["Person", "Role", "TODOs", "≈ words", "Labelling"]] +
               [[f"Person {k}", ROLES[k], ", ".join(str(n) for n, *_ in TODOS if OWNER[n] == k),
                 f"{sum(words(e[3]) for e in TODOS if OWNER[e[0]] == k):,}", LABELLING[k]] for k in range(1, 6)],
               [0.7 * inch, 1.75 * inch, 1.6 * inch, 0.65 * inch, 1.8 * inch]),
         P("Labelling is the manual work behind TODOs 9 and 30; do it first, since those sections cannot be written "
           "without it. Person 2 also makes the fixes to copied text listed below.", small),
         P("Fixes to copied text (Person 2)", h1), bullets(TEXT_FIXES),
         P("TODO index", h1),
         table([["#", "Section", "What", "Owner"]] +
               [[str(n), w, ("<b>NEW</b> · " if n in NEW else "") + t, f"P{OWNER[n]}"] for n, w, t, *_ in TODOS],
               [0.35 * inch, 2.6 * inch, 3.0 * inch, 0.55 * inch])]
    for e in TODOS:
        S += entry(*e)
    S += [CondPageBreak(3.0 * inch), P("Error types for the manual error analysis (TODO 30)", h1),
          P("Pick the first type that applies, in this order. Write the code in the error_type column of "
            "paper/annotation/error_analysis.csv.", small),
          table([["Code", "Name in Table 8", "Use when"]] + ERROR_TYPES, [0.95 * inch, 1.45 * inch, 4.1 * inch]),
          CondPageBreak(3.5 * inch), P("Where to find things", h1),
          table([["What", "Where in the repo"],
                 ["Label sheets and their scripts", "paper/annotation/ (make_sheets.py, summarize.py, *.csv)"],
                 ["Final results, statistics, speed and cost", "biorag/eval/README.md (“Post-cutoff benchmark”)"],
                 ["Paired comparisons (incl. fixed/broken question IDs)", "results/compare_recent_*.json (_reps = pooled)"],
                 ["Pre-cutoff (bench_v3) experiments", "results/compare_v3_*.json, runs/caveats/"],
                 ["Run records (answers, hits, claim labels, cost)", "runs/recent, runs/recent_rep2, runs/recent_rep3"],
                 ["Experiment configs and hyperparameters", "configs/README.md, configs/default.yaml, configs/recent_*.yaml"],
                 ["Benchmarks", "bench_recent/, bench_v3/ (questions.jsonl, meta.json, splits.json)"],
                 ["Figures (regenerate after new runs)", "paper/make_figures.py → paper/figures/"],
                 ["Short project summary", "docs/OVERVIEW.md"],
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
