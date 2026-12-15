# Manual annotation for the report

`python paper/annotation/make_sheets.py` builds the sheets from `runs/recent` (repeat 1), `bench_recent/` and
`data_recent/`, with no API calls (answer correctness comes from the cached judge). Open a sheet in a spreadsheet,
fill the empty label columns, save it as CSV under the same name, then run `python paper/annotation/summarize.py`.

| File | Rows | Who labels | Used in |
| --- | --- | --- | --- |
| `error_analysis.csv` | 143 wrong answers: BM25 + dense (49), offline KG (37), query-time learning (57) | Persons 3, 1, 4 | TODO 30, Table 8 |
| `benchmark_check.csv` | 40 random benchmark questions with both gold documents | Persons 5 (A) and 2 (B), independently | TODO 9 |
| `computed_rows.tex`, `computed_split.tex` | computed table rows (already in `report.tex`) | none | Tables 7 and 8 |

Error types (`error_type` column; pick the first that applies):

| Code | Use when |
| --- | --- |
| MISS | Neither passages nor KG facts in the context state the hop-2 finding; the model guessed |
| IGNORED | The context states the answer (hop-2 paper in the top 10, or a KG line) but the model chose another drug |
| KG-WRONG | A wrong or misleading graph line led the answer (see `unsupported_claims` and the run record's claim labels) |
| HEDGE | No single answer: refuses, lists several drugs, or says the evidence is insufficient |
| JUDGE | The answer is actually correct (synonym, brand name, salt form) but the LLM judge marked it wrong |
| QUESTION | The question is ambiguous, has several valid answers, or its gold fact is not in its document |
| OTHER | Anything else; explain in `notes` |

Benchmark check columns (`A_*` / `B_*`): `hop1_supported` and `hop2_supported` take y / n (the document states the
fact); `answer_unique` takes y / n / unsure. `summarize.py` reports agreement and Cohen's kappa per column.
