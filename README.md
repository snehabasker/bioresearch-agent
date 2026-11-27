# bioresearch-agent

**A tool-using agent for biomedical research questions. It combines literature retrieval with a
drug-drug interaction graph, checks its own draft answer against both, and revises. It is
evaluated on 50 research questions whose answers are known from the data.**

```
question ─► tool loop ───────────────► draft answer (JSON) ─► check ──┬─ all pass ─► answer
              │  search_literature         verdict, pairs,     │      │
              │  regimen_risk              path, claims with   │      └─ failures ─► fed back,
              │  find_interaction_path     sources             │                    revise (≤ 2×)
              ▼                                                ▼
     SciFact abstracts (MedCPT re-ranked)          graph facts re-checked exactly;
     Decagon / TWOSIDES interaction graph          citations must be retrieved in this run;
     + drug targets + human interactome            a judge reads each cited abstract
```

## Results

Held-out set: 50 questions. Model: `qwen2.5:7b` (local, Ollama, temperature 0), with the same model
as judge. Hardware: RTX 5050 laptop GPU. Prompt version `2026-11-27.4`. Each question was run once.
Every number below comes from [results/eval_report.json](results/eval_report.json), and every run
is in [results/traces.jsonl](results/traces.jsonl).

| metric | first draft | after check + revise |
|---|---:|---:|
| **tool-selection accuracy** (exact tool set) | **1.00** | **1.00** |
| **answer accuracy** | 0.84 | **0.86** |
| **faithfulness** (claims passing the deterministic checks) | 0.95 | **0.96** |
| faithfulness, judged (also accepted by the judge; advisory) | 0.89 | 0.90 |
| **citation precision** (cited ids that are SciFact gold evidence; 18 questions) | 0.65 | 0.66 |
| **answers citing at least one gold abstract** | 0.89 | 0.89 |
| retrieval recall (a gold abstract was retrieved; the ceiling for both) | 1.00 | 1.00 |

Median time is 8 s per question, and 4 of the 50 questions went through a revision.

| kind | n | first draft | final |
|---|---:|---:|---:|
| literature | 14 | 0.71 | 0.71 |
| pair_check | 8 | 1.00 | 1.00 |
| regimen | 8 | 0.88 | 0.88 |
| path | 8 | 1.00 | 1.00 |
| compositional | 7 | 0.57 | **0.71** |
| negative (should say "insufficient evidence") | 5 | 1.00 | 1.00 |

What the numbers say:

- **Routing is solved at this scale.** The model always chose exactly the tools a question needed:
  never a missing tool, never an extra one. That includes the two-tool questions.
- **Graph answers are reliable, literature verdicts are not.** Questions answered from the graph
  score 0.96 (27 of 28 across pair checks, regimens, paths and negatives). Literature scores 0.71
  even though retrieval found a gold abstract in every case. All six literature misses (four plain
  ones and two inside compositional questions) are the 7B model misreading the direction of an
  abstract it had retrieved. For example, it read "CX3CR1 promotes Th2 survival in inflamed lungs"
  as support for "CX3CR1 suppresses airway inflammation".
- **The check-and-revise loop fixes what it can verify exactly.** On the held-out set it raised
  accuracy from 0.84 to 0.86 (compositional 0.57 to 0.71). In the fixed case, the draft answered
  "insufficient evidence" although the graph lookup it had made gave a definite "no", and the check
  said so. On dev, the same loop fixed pair lists, paths that dropped a protein, and side effects
  that were never looked up (0.90 → 0.92 in the last run, 0.72 → 0.76 in the first). It cannot
  fix a wrong reading of a paper, because nothing deterministic marks that as wrong.
- **The judge helps, but only as a warning.** It flagged 4 final literature answers, 3 of them wrong
  (precision 0.75), and caught 3 of the 6 wrong ones (recall 0.5). In the first dev run, letting its
  flags trigger revisions *lowered* literature accuracy from 0.79 to 0.64. It rejected correct
  citations, for example an abstract that names tirasemtiv by its code CK-2017357, and the model then
  retracted correct verdicts. So judged failures are reported but never trigger a revision.
- **One held-out failure is a tool robustness gap:** the model passed "decreased blood sodium" for
  "blood sodium decreased". Side-effect resolution does not handle reordered words, and the model
  ignored three rounds of feedback naming the exact string. It was found on the test set, so it is
  reported, not fixed for these numbers.

### Development history (dev set only)

Prompts and checker messages were changed three times, and each time only after reading the
failing traces on the dev set ([results/dev/](results/dev/)):

| prompt | change | dev first → final | dev literature (final) | revised |
|---|---|---:|---:|---:|
| .2 | baseline loop; the judge can trigger revisions | 0.72 → 0.76 | 0.64 | 19 / 50 |
| .3 | judge advisory; side effect copied verbatim; check that the named side effect was looked up; supported/contradicted with no papers read as yes/no | 0.82 → 0.88 | 0.79 | 12 / 50 |
| .4 | the pair-list feedback says what to do ("remove them: pairs is empty when the answer is no") | 0.90 → 0.92 | 0.79 | 5 / 50 |

The held-out numbers (0.84 → 0.86) are lower than the last dev run (0.90 → 0.92). The difference is
what tuning on dev bought, and the held-out number is the one to quote.

## The tools

| tool | backed by | what it returns |
|---|---|---|
| `search_literature` | [biomed-rag](https://github.com/snehabasker/biomed-rag)'s promoted retriever (all-MiniLM-L6-v2 dense + MedCPT cross-encoder re-ranking the top 20; nDCG@10 0.742 on SciFact) over the 5,183 SciFact abstracts | top-k abstracts with doc_id, title, text |
| `regimen_risk` | Decagon's polypharmacy graph built from TWOSIDES: 645 drugs, 63,473 drug pairs, 4.65M (pair, side effect) associations from FDA adverse-event reports, 1,317 side effect types | for each pair in a regimen: number of recorded side effects, the most distinctive ones (rarest across all pairs), and whether a named side effect is recorded |
| `find_interaction_path` | Decagon's drug→target edges (284 drugs, 18,690 edges) and human protein-protein interactions (19,081 proteins, 715,612 edges) | the shortest drug → target → … → target ← drug route, as gene symbols, plus shared targets |

The retriever is imported from biomed-rag (pinned commit), not copied.

Drug names: Decagon identifies drugs only by STITCH id. Names come from STITCH's own chemical
table, which is streamed and filtered (it is 2.2 GB) so it is never stored. PubChem titles are the
fallback and the aliases. Taking PubChem titles alone gave 76 unreadable names (IUPAC strings,
retired CIDs) and some wrong ones ("Atorvastatin EP Impurity B"). Each tool resolves names
case-insensitively, tolerates one-letter typos, and returns "did you mean" suggestions.

## The hypothesis check

The draft answer is structured: a verdict, the drug pairs it names, a protein path, and a list of
claims, each tagged as `literature` (with doc_ids) or `graph` (with drugs and a side effect). The
check tests every part.

- **Graph claims are checked exactly.** A claimed side effect has to exist for that pair, and so
  does a claimed absence. The listed pairs have to equal the pairs the lookup flagged, with none
  extra and none missing. Each step of a path has to be a real target or interaction edge, and the
  path can be no longer than the shortest one. A yes/no verdict has to agree with the lookup.
- **Literature claims are checked for provenance.** A claim must cite a doc_id, and only abstracts
  returned by `search_literature` *in this run* count. That stops invented or remembered ids.
- **Literature claims are also judged for support.** The model reads each cited abstract and says
  whether it backs the statement, including its direction.

Failures go back to the model as a message that names the failing claim and the correct fact
from the tool, for example "find_interaction_path returned [...]". The model may call tools again,
for up to two revisions. Every draft is kept, so the evaluation scores the first draft and the
revised answer on the same questions.

## The evaluation

50 questions with known answers ([eval/cases.jsonl](eval/cases.jsonl)), generated with a fixed
seed by `bioagent build-evalset`:

| kind | n | known answer from | expected tools |
|---|---:|---|---|
| literature | 14 | SciFact expert labels: the claim is supported (7) or contradicted (7) by named abstracts | search_literature |
| pair_check | 8 | is side effect S recorded for drugs A + B (4 yes, 4 no) | regimen_risk |
| regimen | 8 | which pairs of a 3-drug regimen are associated with S | regimen_risk |
| path | 8 | the shortest drug-target-interactome route (1 to 4 proteins) | find_interaction_path |
| compositional | 7 | a claim plus a pair check (4); a pair check plus a route (3) | two tools |
| negative | 5 | a drug outside the graph, a pair with no records, a drug with no targets: the right answer is "insufficient evidence" | the relevant tool |

Metrics:

- **Tool-selection accuracy**: the set of tools called equals the expected set. Under-calls and
  over-calls are also counted separately.
- **Answer accuracy**: the structured answer matches the known one: the verdict; the pair set
  (compared as unordered sets of resolved drugs); or a path that is valid, connects the right drugs
  and has the shortest length. Any shortest path counts.
- **Faithfulness**: the share of the answer's claims that pass the deterministic checks.
  *Judged* faithfulness also requires the judge to accept each cited abstract. It is advisory,
  because the judge is the same 7B model.
- **Citation correctness** (questions with SciFact gold evidence): precision of the cited doc_ids
  against the expert-labelled evidence abstracts, and the share of answers citing at least one gold
  abstract. Retrieval recall (whether a gold abstract was returned at all) is the ceiling for both.

**Held-out protocol.** Prompts and checker messages were tuned only on a separate dev set
([eval/dev_cases.jsonl](eval/dev_cases.jsonl): SciFact *train* claims, another seed, and no shared
questions). The 50 test questions were run once for the reported numbers. The SciFact test claims
come from its dev split, which biomed-rag never tuned on.

## Run it

Requires Python 3.11, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```bash
uv venv --python 3.11 .venv && uv pip install -e ".[dev]"
# NVIDIA RTX 50xx: uv pip install torch --index-url https://download.pytorch.org/whl/cu128
ollama pull qwen2.5:7b
bioagent download            # Decagon, SciFact, NCBI gene info, STITCH names -> $BIOAGENT_DATA
bioagent build               # processed graph + name tables
bioagent ask "A patient takes Losartan, Clonidine and Propranolol. Which combinations are associated with edema?"
bioagent evaluate            # results/eval_report.json + results/traces.jsonl
pytest && ruff check .       # offline: fakes for the model, the retriever and every HTTP call
```

## Limits

- **TWOSIDES associations are statistical signals** mined from adverse-event reports. They are
  confounded by indication and reporting bias, and they are not evidence of causation. A pair with
  no record is not evidence of safety. This is a research tool, not clinical advice, and the tool
  output says so.
- **A protein path is a hypothesis.** The interactome is dense, so most drug pairs connect within
  3 proteins.
- **Decagon's single-drug and combination side-effect vocabularies share no codes.** "Not explained
  by either drug alone" therefore cannot be computed. Distinctiveness (rarity across pairs) is used
  instead.
- **The judge is the same small model.** Deterministic faithfulness is the number to trust.
- **The questions are templated.** That tests tool routing, grounding and revision on known answers,
  not open-ended research questions without a ground truth. The literature questions only cover
  what SciFact's 5,183 abstracts contain.
- **Not done:** a ChEMBL tool (drug mechanism and indications). The tool interface would take one,
  but it is not built.

## Data and licences

Decagon (Zitnik et al., Bioinformatics 2018; data from TWOSIDES, Tatonetti et al., Sci Transl Med
2012), SciFact (Wadden et al., EMNLP 2020; CC BY-NC 2.0), STITCH v5, PubChem, NCBI Gene. None of
it is redistributed here: `bioagent download` fetches it. Code: MIT.
