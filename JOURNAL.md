# Build journal: BricksterBank contact centre assistant

How this prototype was built, in order, including what went wrong.
Built with an AI pair, Claude Code. I set the direction, accepted or rejected what it proposed, and answer for the result. Where it matters who did what, for example a wrong first diagnosis or a claim that nobody checked, the text says "the assistant".

## 2026-12-22 · Choosing the problem

- The assistant compared the three problems against the Free Edition limits page and against my background, and recommended the support assistant:
  - Retrieval, agents and LLM evaluation is where my production experience is. Fraud would mean an hour of ML questions I have less ground to stand on.
  - The point of the fraud option is scoring before authorization. That needs an online feature lookup, and online tables are not supported on Free Edition, so the central claim would be a slide and not a prototype.
  - Free Edition does provide what the assistant needs: one AI Search endpoint, foundation model endpoints and Apps.
- I chose the support assistant (confirmed 2026-12-24).
- Knowledge Assistant is not available on Free Edition and is now a legacy offering, so retrieval is built explicitly. Expect the question "why not Genie Agents?" and have an answer.

## 2026-12-24 · Scope

- Proposed by the assistant, accepted by me: one component, built properly. A policy answer that cites the section it came from, and that says so when the library has no answer.
- Proposed only, not built: SharePoint ingestion, per-user permissions, monitoring, a polished UI.

## 2026-12-24 · Stale knowledge caught before any code was written

- The model's built-in knowledge said "Vector Search" and the `databricks-vectorsearch` package. The current docs say otherwise: the product is AI Search, the SDK is `databricks-ai-search` with `AISearchClient`, and a source table for a new index should have row tracking enabled. The code is written against the docs, not against memory.

## 2026-12-24 · Asked the platform before designing around it

Notebook `00_environment_probe` asks the workspace what it actually offers. Every probe is wrapped, so failures are recorded and not hidden. Run on serverless, 7 cells, all finished.

| Question | Answer on this Free Edition workspace |
|---|---|
| Runtime | Python 3.12.3, Spark 4.2.0, MLflow 3.12.2 |
| Models served | 11 endpoints: Llama 4 Maverick, Llama 3.3 70B, Llama 3.1 8B, GPT OSS 120B and 20B, Qwen3 Next 80B, Qwen 3.5 122B, Gemma 3 12B, and three embedding models |
| Claude, GPT-5 | **Not available.** `404 endpoint does not exist` by both names and through `ai_query` |
| Embedding models | `gte-large-en`, `bge-large-en`, `qwen3-embedding-0-6b`, all 1024 dimensions |
| Two ways to call a model | Both work: the new `system.ai.<model>` names through Unity Gateway and the legacy `databricks-<model>` endpoint names |
| AI Search | SDK installs and authenticates. No endpoint exists yet. Free Edition allows one |
| Evaluation | `mlflow.genai.evaluate` with built-in judges: Correctness, RetrievalGroundedness, RetrievalRelevance, RetrievalSufficiency, Guidelines |

- **Surprise worth keeping.** `gpt-oss-120b` answered "OK" through SQL `ai_query` but returned an empty string through the Python client with `max_tokens=8`. It is a reasoning model and spent the budget before writing anything. A small token limit silently gives empty answers, so the answer step sets a real limit and treats an empty answer as a failure, not as a refusal.
- **Consequence for the design.** The answer model has to be an open model (Llama or GPT OSS), not a frontier model. That raises the value of the parts around the model: filtering before generation, a refusal rule, and measurement. In production the model is a config value behind Unity Gateway, so swapping it is one line, and the evaluation set says whether the swap helped.

## Design decisions

The assistant drafted these nine. I went through each of them on 2026-12-29 and agree with all nine: they are the decisions I defend. What was not compared or not tried is said in the decision itself and in the README.

1. **Validity is derived, not stored.** A policy file carries `effective_from` only. Nobody edits version 1 when version 2 is published, so `effective_to` is the next version's `effective_from`, computed with one window function in silver. This is the SCD type 2 idea from the interview, applied to documents.
2. **Filter on dates at query time, not on an `is_current` flag.** A stored flag is wrong from midnight on the day a new version takes effect until the next sync. Three policies in the library already have a published version that starts on 2027-02-01, so "newest version wins" is also wrong. The same filter answers "what was the rule in March 2025" for free.
3. **Country is context, not part of the question.** An agent in Madrid does not say "in Spain". The country comes from the agent's profile and becomes a filter, with group policies always kept in scope.
4. **Ground truth by construction.** Documents and expected answers are rendered from the same fact tables, so the evaluation set cannot drift from the library.
5. **Chunk on structure.** One chunk per numbered section, prefixed with the document title and heading. Answers cite a section, so the section is the unit.
6. **Managed index, simplest sync.** A Delta Sync index over `policy_chunks` with managed embeddings and triggered sync. The embedding model is `qwen3-embedding-0-6b` because it is multilingual and the bank is multinational. I did not compare it with the other two.
7. **An open model answers, a different family judges.** Llama 4 Maverick writes, GPT OSS 120B grades. A model grading its own family's answers is a weaker check.
8. **Deterministic checks first, judge second.** Is the cited document in force for this agent today, and is the expected figure in the answer. These are cheap, exact and explainable. The judge covers what they cannot read.
9. **Refusal comes from a rule and a scoped context, not from a score threshold.** Measured in notebook 03: relevance scores for answerable and unanswerable questions overlap.

## What went wrong

- **Inconsistent evaluation row, caught by a test.** Q022 expected its answer in "3. Agent procedure", but the value it checks (the team leader limit) lives in "2. Policy rules". The test that looks for every expected value inside the expected chunk failed. Fixed by pointing the row at the rules section. This question really needs two sections, which is worth watching in the retrieval results.

- **First run of notebook 01 on Databricks failed in silver, and the first explanation was wrong.**
  - *Symptom.* `CAST_INVALID_INPUT`: the value parsed as `version` was `"1"` followed by the rest of the file. The front matter pattern was `(?m)^version:[ \t]*(.*)$`, which is correct by the book: `.` should stop at the line end.
  - *First diagnosis, wrong.* The assistant assumed the engine lets `.` cross line ends, changed the pattern to `[^\r\n]*`, and added a two-line reproduction on a literal string to the notebook. The reproduction printed `'1'`. So it did not reproduce anything, and the comment just written into the notebook ("the two lines below reproduce it") was false.
  - *Second look.* The reproduction ran on a constant, the failure happened on a table column. The probe now runs the old pattern three ways and prints: on a SQL literal `'1'`; on the table column, longest capture 1799 characters; the same without the trailing `$`, 1799 characters.
  - *What I can say.* The same `regexp_extract` gives different results on a literal and on a column in this runtime. A possible reading: the literal is folded by the optimizer on the driver, the column is evaluated by the vectorized engine, and the two disagree on whether `.` matches a newline. **That reading is not confirmed.** Nobody looked at the query plans.
  - *What was done about it.* The pattern names the line end explicitly, so it does not depend on the answer. A new check, "front matter parsed into single-line values", guards it. The probe stays in the silver cell.
  - *Lesson for a customer.* A unit test on a literal would have passed. The test has to run on a table.

- **The index looked stuck for 15 minutes. It was not.** The cell in notebook 02 kept printing `PROVISIONING_ENDPOINT` while the Compute page already showed the endpoint as ready. Before restarting anything, the assistant opened the index page in Catalog Explorer: still provisioning, waiting for the initial sync. So the status was true and the right action was to wait. The first build took 1152 seconds for 348 chunks.

- **A bug in my own scorer made the good pipeline look worse than it was.**
  - *Symptom.* First run of notebook 04: the governed pipeline scored 57 correct and 3 "wrong, other reason".
  - *What caught it.* The notebook prints every failure in full. The assistant read the three answers before quoting the score. All three were right. The model had written `[POL-UK-FRD-v1 s2.1]`, the citation pattern only accepted `s2`, so the citation was not recognised.
  - *The same bug hid a real error in the other direction.* In the unfiltered pipeline the model cited `POL-GLOBAL-FXF-v2`. That document does not exist in the library. The strict pattern did not parse it, so it was not flagged.
  - *Fix.* Any policy document id found in the answer counts as a citation and is checked against scope. Whether the label was copied exactly is now measured separately: 57 of 60 for the governed pipeline.
  - *Lesson for a customer.* A scorer is code and has bugs. Read the failures before you quote the score, in both directions.

- **A judge score I had to throw away.** The first version used the built-in `Correctness` judge in `mlflow.genai.evaluate`. On Free Edition it was rate limited. For the governed pipeline 15 of 69 judge calls failed, and it still reported a mean of 0.63, while the deterministic checks on the same answers said 0.957. A mean with a fifth of its inputs missing is not a score. The judge was moved to batch `ai_query` (the same way the answers are generated) with a second pass for failed rows, set `max_tokens` to 2000 because the judge is a reasoning model, and logged the verdicts to MLflow through custom scorers. Result: 138 of 138 judged in 76 seconds.

- **A production claim that was wrong, caught in review.** The README and slides 2 and 4 proposed Unity Catalog row filters on `policy_chunks` as the permission model. The assistant wrote that from general knowledge, and neither of us checked it. On 2026-12-28, while preparing answers for the panel, the docs were checked: AI Search does not support row and column level permissions, and an index cannot be created from a table that has row filters or column masks. The documented route is application-level access control through the filter API. The proposal now reads: the serving endpoint sets the country and business line filter from the agent's identity, and agents get no direct access to the index. Corrected in the README and the slides.
  - *Lesson for a customer.* The parts of a design that were not built are the parts nobody tested. They need a docs check before they go on a slide.

## What the measurements said

Full tables are in the README and in `results/`.

- **One query is the whole argument.** A UK agent asks how long a customer has to dispute a card payment. With no filter the top five are: Spain v2 (90 days), Spain v1 (60 days), Germany, UK v1 (90 days, superseded), and last the UK version in force (120 days). With the filter: the UK version in force, four sections of it.
- **Retrieval, 7 designs.** Right section first: 23% with no filter, 55% with the country and date written into the query text, 60% with a country filter, 75% with country and validity filters. Writing the context into the query fixes the country and leaves 18% of first results on the wrong version.
- **Reranking could not be measured.** `Reranking is not yet enabled for this workspace`. Each design gets one trial search before the full run, so the design was dropped with the platform's own message and not with 69 silent errors.
- **A weakness found, not fixed.** For 15 of 60 questions the answer section is not first. In 14 the first result is another section of the right document, most often "1. Purpose". It is second for 13 and fourth for 2.
- **Answers.** Same model, same prompt. No filter: 42 of 60 correct, 5 answered from a source that does not apply, 13 refused although the library has the answer. Governed: 60 of 60 correct. Both refused all 9 questions that have no answer.
- **The model follows the scope rule better than I expected.** In the unfiltered pipeline it refused far more often than it answered wrongly. The cost of putting governance in the prompt is mostly agents being told "not covered" for things that are covered, plus a few confident wrong answers.
- **Judge and checks disagree twice, usefully.** Q043: right figure, taken from a version not yet in force. The judge passed it, the scope check failed it. Q015: right document and "45 days" present, so the value check passed. The judge failed it because "restricted within 45 days" is not what the policy says.

## Rough edges left in

- 60 of 60 says the test is too easy for the governed design. It needs harder questions before it can tell two good designs apart.
- Answers are regenerated on every run. Pipeline A moved from 12 to 13 false refusals between two runs on the same day.
- The citation label is copied exactly in 57 of 60 answers. Free text is not a contract.
- One `ask()` demo answer is correct and contains a leftover sentence of the model thinking aloud. Neither check sees that.
- The as-of date is passed in. Reading it from the question text is not built.
- After Run all finishes, one cell (a different one each time) sometimes shows as "waiting to run" in the cell list while every cell, including the ones after it, has succeeded. Treated as a display issue, not explained.

## Verified and not verified

- Verified locally: 19 tests pass. 58 documents (44 in force, 11 superseded, 3 upcoming), 348 chunks, 69 questions (60 answerable).
- Verified locally: the scorer on hand-made cases, including the three answers it had scored wrongly and the cited id that does not exist.
- Verified on Databricks (serverless, Free Edition, 2026-12-24): all five notebooks run end to end with Run all and every cell succeeds. Notebook 01: all 8 checks pass. Notebook 02: 348 of 348 rows indexed. Notebook 03: 483 searches, no errors. Notebook 04: 138 answers, 138 verdicts, two MLflow runs.
- Not verified: anything at scale. Latency was measured from a notebook with 4 concurrent requests. Nothing here is a load test.
- Not verified: the explanation of the regex behaviour.

## 2026-12-28 · A review, two experiments, and a claim I had to narrow

I asked the assistant to review the submission as a judge would. Two of its objections could be answered with a measurement. I asked for both, then asked it to upload and run the notebooks. It did that through the workspace UI, into a new folder `experiments_2026-12-28`, so the notebooks with the 2026-12-24 outputs stay as they were.

- **"Give the model more passages."** Pipeline A gets 5 unfiltered passages and the answer section reaches the model for 47 of 60 questions, so most of its refusals are a retrieval miss. Pipeline `A20` was added: the same search with 20 passages. It was written down before the run that this could weaken the argument.
  - *Result.* 56 of 60 correct, no refusals, 4 flagged for an out-of-scope citation. B: 60 of 60.
  - *Reading the four.* One is a wrong number: Q036, EUR 8 from a version that starts in February, where EUR 10 is in force. One is a right answer that also cites two other countries' policies. Two give the right figure from the right version and then explain why the other version does not apply.
  - *What that means.* The README claimed that prompting costs 13 refusals and 5 wrong-source answers. The fair number is one wrong figure in 60. The filter still prevents the worst kind of error by construction and keeps the prompt a third of the size, and that is now what the README says.
- **A second bug in the scorer, found the same way as the first.** The scorer counts any document id in the answer as a citation. An answer that says "v2 is not yet in force, so I use v1" is scored as citing v2. It was found by reading the flagged answers before quoting the count. Not fixed: it needs the citation separated from the prose, which is what structured output would give. The count in the table is the scorer's, the reading is next to it.
- **"Purpose outranks the rule."** Added `policy_chunks_purpose`: the Purpose sentence in the header of every other chunk, no Purpose chunk of its own, a second index, design 9 in notebook 03.
  - *Not known beforehand:* whether Free Edition takes a second index on its one endpoint. It does. 290 chunks in 182 seconds.
  - *Result.* Right section first: 75% to 82%. Misses: 15 to 11. Top 5 unchanged at 100%.
  - *Reading the 11.* In 10 the first result is still another section of the right document: Exceptions, Escalation, Agent procedure, Document control. The diagnosis "Purpose outranks the rule" was too narrow. The sections of one policy share their words, and removing one of them moves the problem to the next. Notebook 04 was not switched to the new index.
- **Pipeline B lost its clean judge score.** Checks: 60 of 60. Judge: 67 of 69, where it was 69 of 69 on 2026-12-24. Q004 and Q011 state the figure and drop the "unless" clause after it. The 2026-12-24 answers were overwritten by this run, so whether the answers or the judge changed cannot be checked any more. *Lesson:* keep every run's answers. `CREATE OR REPLACE` on the outputs table threw away the evidence.
- **Run to run is noisier than I wrote.** Pipeline A on the same code: 42 correct on 2026-12-24, 46 today. The unfiltered retrieval designs also moved by one or two questions after the index synced again, the filtered ones did not. Not explained.
- Verified on Databricks (serverless, Free Edition, 2026-12-28): notebooks 01 to 04 run end to end with Run all. Notebook 01: 10 of 10 checks. Notebook 02: 348 of 348 and 290 of 290 rows indexed. Notebook 03: 552 searches, no errors, design 8 skipped with the platform's message. Notebook 04: 207 answers, 207 verdicts, three MLflow runs.
- Not verified at that point: the full text of the answers that the notebook cut at 230 characters. Closed in the next entry.
- Slides: slides 1 to 5 and the speaker notes updated to the 2026-12-28 numbers, PDF rendered again. Slide 1 has a third row for A20 and its headline claim is the narrower one.

## 2026-12-28 · The scorer, corrected and run again on the saved answers

I asked for the scorer fix. The assistant wrote it and ran it.

- **The rule.** The answer is the first paragraph. Policy ids after a blank line are mentions, counted separately. If the first paragraph cites nothing, the whole text is checked, so a source cannot hide in a second paragraph. The expected value must be in the first paragraph too.
- **Why not a smarter rule.** A rule that reads "not yet in force" next to an id would be a parser for the model's prose and would break on the next phrasing. The paragraph rule is crude and its failure mode is known. The real fix is structured output with a citation field, and that is still proposed, not built.
- **No new answers.** Notebook 04 got a switch, `REUSE_SAVED_ANSWERS`. With it the notebook reads the saved prompts, answers and judge verdicts and only scores again: no search, no model call. That variant was uploaded as `04_rescore_saved_answers` next to the others and ran it. The judge counts came back identical (55, 67, 67 of 69), which is the check that the answers were the same ones.
- **Result.** A: 46 correct and 3 wrong-source became 47 and 2. A20: 56 and 4 became 58 and 2. B: 60 and 0, unchanged. Three answers moved: Q034 and Q043 (A20), Q057 (A). Checks and judge now disagree on 7 of 207 answers, where it was 10.
- **Read in full this time.** The notebook now prints failed answers whole. Q043 in A20 and Q057 in A, which the previous entry called "probable" false alarms from 230 characters, are confirmed: right figure, right version cited, the other version named only to rule it out. The `wrong_other` answer of A is Q022: it tells the agent to approve a refund that needs a team leader, and then appends a note about having edited its own response.
- **What stays flagged in A20.** Q036, the wrong figure. Q050, where the Spanish and German policies are cited in the answer paragraph itself. Both are real.
- **Limit of the fix.** 21 of 207 answers have a second paragraph, and it is now outside the check. Only the three that changed outcome were read.
- Verified: `tests/test_scorer.py`, 9 cases built from the real answers, 28 local tests pass. On Databricks (serverless, Free Edition, 2026-12-28): `04_rescore_saved_answers`, 13 of 13 cells, Run all. Three more MLflow runs, with the parameter `rescored_saved_answers = True`.
- Not verified: a full run of notebook 04 with the new scorer and `REUSE_SAVED_ANSWERS = False`. The generation path was only re-indented, and it has not run since the edit.
- Slides: numbers on slides 1, 3 and 4 and the notes updated to the corrected counts.

## 2026-12-29 · Review before submitting

- **The nine design decisions.** I went through them one by one and agree with all nine. They were drafted by the assistant and they are mine to defend.
- **"Purpose outranks the rule".** Measured as design 9 on 2026-12-28 and presented as the next step: the gain is real but small and partly by construction, so the assistant still answers from design 5. Notebook 03 prints design 9 as selected by its own rule. That disagreement is stated in the README and not hidden.
- **Slides.** Drafted with the assistant from `results/*.json`. Every figure on them traces to a notebook output.
- **A failure while rehearsing.** I ran the cells of notebook 01 one at a time in a new session and the silver cell failed with `NameError: name 'F' is not defined`. The import sits in the bronze cell, whose green tick was five days old. Not a bug in the pipeline, but a real way to fail in front of an audience: the README now says to use Run all. Moving the imports to the first cell is the proper fix and is not done.
- **A fourth run, not planned.** While rehearsing I ran every notebook again, so the answers were generated a third time. Corrected scorer: A 44, A20 58, B 60 of 60 (2026-12-28: 47, 58, 60). The judge gave B 69 of 69 again. Q036 failed in A20 again with the same wrong figure, EUR 8 from the version that is not yet in force. Raw outputs in `results/*_2026-12-29.json`. The tables in the README and the slides stay on the 2026-12-28 run, with the rerun next to them.
- **A race I caused.** `04_rescore_saved_answers` was started while notebook 04 was still running. It finished without an error and its numbers were a mix: today's answers, the judge verdicts of 2026-12-28 (55, 67, 67, the old counts, which is how it was noticed). Run again on its own, it agrees with notebook 04. *Lesson:* the same one as on 2026-12-28. Output tables without a run id can be read half-written and nothing complains.
- **Notebook export.** `export/` holds six notebooks as HTML with their outputs: 00 from the first run folder, 01 to 04 and `04_rescore_saved_answers` from `experiments_2026-12-28`. All six carry the outputs of the 2026-12-29 run. The account email printed by notebook 00 is replaced with a placeholder in the export.
- How to submit was not stated in the assignment, so I asked. Answer on 2026-12-27: a repository link plus the notebook export.
