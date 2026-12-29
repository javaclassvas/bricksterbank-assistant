# BricksterBank contact centre assistant: answers from the policy that is in force

SSA take-home, business problem 3 of 3 (AI-powered customer support). Built on Databricks Free Edition, Python and SQL only.

**Watch first (77 seconds):** [video/WATCHME.mp4](video/WATCHME.mp4). A short walkthrough of the problem, the design and the result of the 2026-12-28 run. It is not part of the assignment's deliverables. The narration is a synthetic voice and the visuals were generated locally: no real bank data, screens or people.

## The one thing this prototype is about

A bank does not have 3,000 policy documents. It has a few hundred policies, each in several versions, for several countries. Almost every one of them contains a sentence that looks like the answer to the agent's question: last year's fee, Germany's deadline, the limit that starts in February.

A search over that library returns passages that are relevant and wrong. A model that reads them writes a fluent answer with a citation, and the agent says it to a customer.

So the component I chose to build well is **the retrieval and answer step, governed by version and country, with an evaluation harness that can prove whether it works**. Everything else is proposed.

## What is built and runs

| Notebook | What it does | State |
|---|---|---|
| `00_environment_probe` | Asks the Free Edition workspace what it really offers: models, both ways to call them, the search SDK, MLflow judges | Runs, 7 cells |
| `01_policy_corpus_and_eval_set` | A synthetic policy library with the traps built in, landed as files in a Unity Catalog volume. Bronze, silver with **derived** validity intervals, section-level chunks. 69 evaluation questions with ground truth. A second chunk table for the chunking experiment. 10 data checks | Runs, all checks pass |
| `02_search_index` | One AI Search endpoint and two Delta Sync indexes with managed embeddings: the main one and the chunking experiment | Runs, 348 of 348 and 290 of 290 chunks indexed |
| `03_retrieval_experiments` | Nine retrieval designs over the 69 questions, scored in SQL. The design is picked by the numbers | Runs, 8 designs measured. Design 8 needs reranking, which is not enabled on this workspace |
| `04_answers_and_evaluation` | Answers with citations and refusals. Three pipelines that differ only in retrieval. Deterministic checks, then an LLM judge, both recorded in MLflow. An `ask()` function to try it | Runs, 207 answers generated and judged, none failed |

Tables, all in `workspace.bricksterbank_support`: `bronze_policy_files`, `silver_policy_docs`, `policy_chunks`, `eval_questions`, `retrieval_runs`, `retrieval_per_question`, `retrieval_metrics`, `policy_chunks_purpose`, `answer_prompts`, `answer_outputs`, `answer_scores`, `judge_prompts`, `judge_outputs`, `answer_judgements`. MLflow experiment: `bricksterbank_support/assistant_evaluation`, one run per pipeline.

## What is proposed and not built

- **Ingestion from SharePoint.** In production: the Lakeflow Connect SharePoint connector into the same volume and bronze table. The connector does not keep version history, which is one more reason validity is derived in silver and not trusted from the source.
- **The agent's screen.** `ask(question, country)` is the whole assistant. A Databricks App on top of it is a thin layer and is not where the risk is.
- **Permissions.** AI Search does not enforce row filters or column masks from the source table, so access control is the same filter mechanism applied on the server side: a served endpoint takes the agent's country and business line from their identity, not from the request, and agents get no direct access to the index.
- **Monitoring.** Inference tables on the serving endpoint, the same scorers running on a sample of production traffic, an alert on the refusal rate and on citations outside scope.
- **Extracting the date from the question.** "A customer disputes a payment from March 2025" should set the as-of date. Here the date is passed in as context.

## Results

Three sets of runs on Free Edition serverless, over 69 questions: 60 that the library can answer and 9 that it cannot.

- **2026-12-24**: the first full runs. Seven retrieval designs, pipelines A and B. Raw outputs in `results/*.json`.
- **2026-12-28**: a rerun after a review, with two experiments added: pipeline `A20` (no filter, 20 passages) and design 9 (the Purpose sentence folded into every chunk, on a second index). Raw outputs in `results/*_2026-12-28.json`.

- **2026-12-29**: the same notebooks run again from start to finish while rehearsing. Answers were generated again. Raw outputs in `results/*_2026-12-29.json`, and this is the run in `export/`.

The tables and the slides are the 2026-12-28 run. Where the days differ, the numbers are given, and the 2026-12-29 rerun has its own paragraph under the answers table.

The answer outcomes are scored with the corrected scorer (see "The scorer" below), on the answers saved by that run: `results/04_answers_2026-12-28_rescored.json`. No answer was generated again for it.

**Read this first.** The library is synthetic. I generated the questions and the expected answers from the same fact tables as the documents, and every document has clean numbered sections and a machine-readable header. Treat the numbers as an upper bound and as a comparison between designs. They are not a forecast for 3,000 real SharePoint documents.

### Retrieval: does the right section come back first?

| Design | Right section first | Right section in top 5 | First result is the wrong version | First result is another country | Returned passages that apply to this agent today |
|---|---|---|---|---|---|
| Hybrid search, no filter | 22% | 80% | 10% | 58% | 28% |
| Hybrid, country and date written into the query text | 52% | 93% | 22% | 5% | 46% |
| Hybrid, country filter | 57% | 98% | 18% | 0% | 79% |
| **Hybrid, country and validity filter (design 5, used for the answers)** | **75%** | **100%** | **0%** | **0%** | **100%** |
| Vector only, both filters | 75% | 97% | 0% | 0% | 100% |
| Full text only, both filters | 58% | 98% | 0% | 0% | 100% |
| Hybrid, both filters, Purpose folded into every chunk (design 9) | 82% | 100% | 0% | 0% | 100% |

- With no filter, the first result is the wrong version or another country's policy for 41 of 60 questions.
- Telling the search engine the country and the date in words fixes most of the country confusion and leaves 22% of first results on the wrong version. Search does not do date arithmetic. That is why validity is a filter and not a hint.
- Hybrid and vector tie on the first result. Hybrid is better at top 3 and top 5.
- **The numbers without a validity filter are not stable.** Notebook 01 rewrote `policy_chunks` and the index synced again. The three designs with both filters gave the same numbers as on 2026-12-24. The designs without the validity filter moved by one or two questions (no filter: 23% then, 22% now. Context in the query: 55% then, 52% now). I have not explained this.
- **The weakness, and what the fix did.** With design 5, 15 of 60 questions do not have the answer section first, and in 14 of them the first result is another section of the right document, most often "1. Purpose". Design 9 removes the Purpose section as a chunk of its own and puts its sentence in the header of the others. Result: 11 misses instead of 15, right section first 75% to 82%, top 3 97% to 98%, top 5 unchanged at 100%.
  - This is a smaller gain than I expected, and part of it is by construction: the chunk that used to win is no longer in the index. In 10 of the 11 remaining misses the first result is still another section of the right document: Exceptions, Escalation, Agent procedure or Document control. So Purpose was one case of a wider problem: the sections of one policy share their vocabulary. Reranking is still the untested candidate.
  - **Notebook 03 and notebook 04 disagree, and I left it that way.** The selection rule in notebook 03 was written before the run: best hit@1, then hit@3. On 2026-12-28 that rule picks design 9, and the notebook prints design 9 as selected. Notebook 04 still answers from design 5 and the original index. I did not switch on the strength of four questions, part of which is by construction, and the 60 of 60 answer result was measured on design 5. Rerunning the answers on design 9 is the next step, not something I am claiming.
- **A relevance score cannot decide when to refuse.** The top score for questions the library cannot answer (0.88 to 1.00) overlaps with the top score for questions it can (0.97 to 1.00).
- Median search time was about 0.2 seconds, measured from the notebook with 4 concurrent requests. That is not a load test.

### Answers: same model, same prompt, same questions. Only retrieval differs

| Outcome | A: no filter, 5 passages | A20: no filter, 20 passages | B: governed, 5 passages |
|---|---|---|---|
| Correct and citing the right policy, of 60 | 47 | 58 | 60 |
| Cites a version or country that does not apply | 2 | 2 | 0 |
| Wrong for another reason | 1 | 0 | 0 |
| Refused although the library has the answer | 10 | 0 | 0 |
| Refused correctly, of 9 with no answer in the library | 9 | 9 | 9 |
| Invented an answer to a question with no answer | 0 | 0 | 0 |
| The answer section reached the model, of 60 | 48 | 59 | 60 |
| LLM judge says correct, of 69 | 55 | 67 | 67 |
| Average prompt, characters | 3,109 | 8,303 | 2,763 |

All three pipelines get the same instruction: use only passages that apply to this agent's country and date, otherwise reply `NOT_COVERED`.

**The same notebooks, run again on 2026-12-29.** New answers, same code, corrected scorer:

| Outcome, of 60 | A | A20 | B |
|---|---|---|---|
| Correct and citing the right policy | 44 (was 47) | 58 (was 58) | 60 (was 60) |
| Cites a version or country that does not apply | 4 (was 2) | 1 (was 2) | 0 |
| Refused although the library has the answer | 12 (was 10) | 1 (was 0) | 0 |
| LLM judge says correct, of 69 | 52 (was 55) | 68 (was 67) | 69 (was 67) |

- B is 60 of 60 in all three runs. A moves by a few answers every time (42, 47, 44), so no single number for A should be quoted without its date.
- **Q036 came back.** A20's one wrong-source answer in this run is the same question with the same wrong figure: EUR 8, citing the version that starts on 2027-02-01. Two independent generations, the same error. Q050, the other flagged answer of 2026-12-28, was clean this time, and A20 refused one question (Q060) that it had answered before.
- Retrieval: the three designs with both filters gave the same numbers again (design 5: 75%, design 9: 82%). The designs without the validity filter moved by one or two questions again.
- The first export of `04_rescore_saved_answers` on this day was wrong and I replaced it: I had started it while notebook 04 was still writing, so it scored the new answers against the old judge verdicts. Run alone, it gives the numbers above. The saved-answers tables have no run id, which is what made that possible.

**What A20 did to my argument.** On 2026-12-24 I compared A with B and wrote that prompting costs 13 refusals and 5 answers from the wrong source. That comparison was unfair to A: with 5 unfiltered passages the answer section reached the model for only 47 of 60 questions, so most refusals were a retrieval miss. With 20 passages the refusals are gone and 58 of 60 answers are correct. More context does most of what the filter does. I had claimed more than that.

What is left after A20 is two answers, both read in full:

- **One wrong number.** Q036, agent in Germany: the replacement card fee is given as EUR 8 with a citation. The fee in force is EUR 10. EUR 8 is in a version that starts on 2027-02-01. Both versions were in the context and the prompt shows the dates.
- **One right answer with the wrong sources next to it.** Q050 gives the right rule from the UK policy and, in the same paragraph, cites the Spanish and German policies as support, to a UK agent.

So the count for A20 is 1 wrong number in 60, and the case for the filter is narrower than I first wrote:

- The one error it prevents is the worst kind: a confident figure with a citation, from a version that is already published. With the filter that passage is never in the prompt, so this is prevented by construction and does not depend on the model reading dates correctly every time.
- The prompt is a third of the size (2,763 against 8,303 characters), on every call, for 2,000 agents.
- 60 questions cannot tell a 1 in 60 error rate from a 1 in 200 one. This needs a larger set before anyone quotes a rate.

**The scorer.** The first scoring of this run said 56 correct and 4 flagged for A20, and 46 and 3 for A. Reading the flagged answers showed that the scorer counted every policy id anywhere in the text as a citation. An answer that gives the right fee from the version in force and then adds a paragraph "v2 is not yet in force" was scored as citing v2. This is the second bug of this kind in my scorer.

- *The fix.* The answer is the first paragraph. Policy ids in later paragraphs are mentions: they are counted on their own line and do not decide the outcome. If the first paragraph cites nothing, the whole text is checked. The expected value must also be in the first paragraph.
- *What it changed.* Three answers moved from "wrong source" to correct: Q034 and Q043 in A20, Q057 in A. I read all three in full. Nothing else moved, and B is 60 of 60 under both rules.
- *What it costs.* It is a heuristic on free text. 21 of the 207 answers have a second paragraph (8, 6 and 7 per pipeline), and that paragraph is now outside the check. Notebook 04 prints, in full, every answer the two rules score differently. `tests/test_scorer.py` holds the cases, including an answer that hides its real source in a second paragraph. The real fix is structured output with a citation field.
- *How it was run.* Notebook 04 with `REUSE_SAVED_ANSWERS = True` reads the saved answers and judge verdicts and only scores again: no search, no model call.

**Pipeline B is not perfect either.** The deterministic checks pass all 60. The judge fails two: Q004 and Q011 give the right figure and leave out the exception that follows it ("unless the customer acted fraudulently or with gross negligence"). On 2026-12-24 the judge passed all 69. The answers are regenerated on every run and the earlier ones were overwritten, so I cannot say whether the answers changed or the judge did. Either way it is a real gap: the prompt asks for one or two sentences and the model drops the condition.

**Run to run.** Pipeline A, same code, same questions: 42 correct, 13 refused, 5 flagged on 2026-12-24. 46 correct, 10 refused, 3 flagged, 1 wrong for another reason on 2026-12-28. A difference of four answers between runs is as large as the difference between A20 and B. B gave 60 correct by the checks on every run.

- The deterministic checks and the judge disagree on 7 of 207 answers (10 before the scorer was corrected). In five the judge fails an answer the checks passed: a changed or shortened meaning that a value check cannot read. In two the judge passes an answer the scope check flagged, and in both the cited source really does not apply: Q043 in A (a version not yet in force, right figure) and Q050 in A20 (other countries). The judge cannot see scope.
- In `ask()`, single calls from the notebook took 0.2 to 0.5 seconds for search and 0.5 to 1.1 seconds for the answer.

### What these numbers do not show

- **60 of 60 means the test is now too easy for the governed design, not that the assistant is finished.** The next version of the evaluation set needs questions that need two sections, questions that state the date in words, real agent phrasing, and documents that are not clean.
- **The design was chosen and reported on the same 69 questions.** There is no held-out set.
- **Three runs, two days.** See "Run to run" above.
- **Read, and not read.** The failed answers of all three pipelines are now printed in full and I read them: the two wrong-source answers of A and of A20, and the one "wrong for another reason" answer of A (Q022: it tells the agent to approve a refund that needs a team leader). Not read: the 10 refusals of A beyond their outcome, and the second paragraphs of the 21 answers that have one, except the three that changed outcome.
- **Output format is not reliable.** The model copied the citation label exactly in 58 of 60 answers of pipeline B. One demo answer is correct and still contains a leftover sentence of the model thinking aloud. In production the answer would be structured output with a citation field, which would replace the scorer's paragraph heuristic.
- Not compared: embedding models, the number of passages for the governed design (fixed at 5), other answer models, A20 with other values than 20.

## How to run

1. Import the notebooks from `notebooks/` into a Free Edition workspace.
2. Run 00 to 04 in order with **Run all** on serverless, and use Run all, not single cells: the imports sit in the cell that first needs them. Notebook 02 builds the search endpoint and both indexes. The first build took 19 minutes, most of it endpoint provisioning. The second index took 3.
3. In notebook 04, the last cell is the one to play with: `ask(question, country)`.
4. `04_rescore_saved_answers` is notebook 04 with `REUSE_SAVED_ANSWERS = True`. It makes no search and no model call: it reads the answers and judge verdicts that notebook 04 saved and scores them again. The answer figures in this README come from it, because the scorer was corrected after the answers were generated.

`export/` holds the notebooks as they ran in my workspace, with cell outputs, so the results can be read without running anything.

A full run of notebooks 03 and 04 makes about 770 searches and 414 model calls.

The notebooks are generated. `bb_corpus.py` is the source of truth for the library and the evaluation set, `build_notebooks.py` and `notebook_parts.py` assemble the notebooks, and `tests/` checks the generator locally:

```bash
python3 -m unittest discover -s tests
python3 build_notebooks.py
```

The slide deck is in `slides/` as PowerPoint and PDF. Its figures are the ones in `results/*_2026-12-28.json`.

## Free Edition limits and how I worked within them

| Limit I met | What I did here | What I would do in production |
|---|---|---|
| No frontier models. Claude and GPT-5 endpoints return 404, 11 open models are served | Llama 4 Maverick writes the answers, GPT OSS 120B judges them, so the judge is a different model family | The model is one config value. The evaluation set says whether a swap helps |
| `Reranking is not yet enabled for this workspace` | Chose among the 7 designs that could be measured. Reranking stays a hypothesis | Turn it on and rerun notebook 03. It targets the weakness above |
| One search endpoint with one unit. The first index build took 19 minutes for 348 chunks, about 15 of them in endpoint provisioning | Two indexes on the one endpoint (the second built in 3 minutes), triggered sync, a notebook that waits and prints the state | Size the endpoint for 2,000 agents and choose the sync mode from how often policies change |
| The built-in MLflow judge was rate limited: 15 of 69 judge calls failed and a mean was still reported | The judge runs as batch `ai_query` with a retry pass. Verdicts are logged to MLflow through custom scorers | Built-in judges on an endpoint with enough rate limit, next to the deterministic checks |
| Knowledge Assistant is not available | Retrieval and the answer step are written out | See the note below |
| Apps stop after 24 hours, and compute has a daily quota | No app. `ask()` is the interface. Model calls are batched with `ai_query` | A Databricks App, or the agents' existing desktop tool calling a served endpoint |
| Outbound internet access is restricted | The library is generated inside the workspace | Lakeflow Connect from SharePoint |

**Why not a managed agent?** On a paid workspace the first thing I would try is the managed route, because it removes most of this code. I built the steps by hand for two reasons: the managed option was not available here, and the question I wanted to answer, whether the version and country rule has to live in retrieval, is easier to show when the retrieval call is visible. The evaluation set does not depend on how the assistant is built, so it is also the way to compare the two.

## How this was built

Built with an AI pair, Claude Code. I set the direction, accepted or rejected what it proposed, and answer for the result.

**Time.** About five hours of my own time, over several sessions between 22 and 29 December. That is my time at the keyboard: the assistant's working time and the waiting (a 19 minute index build, two full evaluation runs) come on top of it. The review and the two experiments of 28 December were added after the first complete version of 24 December.

`JOURNAL.md` is the build log, in order, including a wrong diagnosis, two bugs in my own scorer (one made the good pipeline look worse than it was, one made the unfiltered pipeline look worse than it was), and a judge score I had to throw away.
