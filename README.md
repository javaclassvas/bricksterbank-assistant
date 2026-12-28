# BricksterBank contact centre assistant: answers from the policy that is in force

SSA take-home, business problem 3 of 3 (AI-powered customer support). Built on Databricks Free Edition, Python and SQL only.

## The one thing this prototype is about

A bank does not have 3,000 policy documents. It has a few hundred policies, each in several versions, for several countries. Almost every one of them contains a sentence that looks like the answer to the agent's question: last year's fee, Germany's deadline, the limit that starts in February.

A search over that library returns passages that are relevant and wrong. A model that reads them writes a fluent answer with a citation, and the agent says it to a customer.

So the component I chose to build well is **the retrieval and answer step, governed by version and country, with an evaluation harness that can prove whether it works**. Everything else is proposed.

## What is built and runs

| Notebook | What it does | State |
|---|---|---|
| `00_environment_probe` | Asks the Free Edition workspace what it really offers: models, both ways to call them, the search SDK, MLflow judges | Runs, 7 cells |
| `01_policy_corpus_and_eval_set` | A synthetic policy library with the traps built in, landed as files in a Unity Catalog volume. Bronze, silver with **derived** validity intervals, section-level chunks. 69 evaluation questions with ground truth. 8 data checks | Runs, all checks pass |
| `02_search_index` | One AI Search endpoint and a Delta Sync index with managed embeddings | Runs, 348 of 348 chunks indexed |
| `03_retrieval_experiments` | Eight retrieval designs over the 69 questions, scored in SQL. The design is picked by the numbers | Runs, 7 designs measured. The 8th needs reranking, which is not enabled on this workspace |
| `04_answers_and_evaluation` | Answers with citations and refusals. Two pipelines that differ only in retrieval. Deterministic checks, then an LLM judge, both recorded in MLflow. An `ask()` function to try it | Runs, 138 answers generated and judged, none failed |

Tables, all in `workspace.bricksterbank_support`: `bronze_policy_files`, `silver_policy_docs`, `policy_chunks`, `eval_questions`, `retrieval_runs`, `retrieval_per_question`, `retrieval_metrics`, `answer_prompts`, `answer_outputs`, `answer_scores`, `judge_prompts`, `judge_outputs`, `answer_judgements`. MLflow experiment: `bricksterbank_support/assistant_evaluation`, one run per pipeline.

## What is proposed and not built

- **Ingestion from SharePoint.** In production: the Lakeflow Connect SharePoint connector into the same volume and bronze table. The connector does not keep version history, which is one more reason validity is derived in silver and not trusted from the source.
- **The agent's screen.** `ask(question, country)` is the whole assistant. A Databricks App on top of it is a thin layer and is not where the risk is.
- **Permissions.** AI Search does not enforce row filters or column masks from the source table, so access control is the same filter mechanism applied on the server side: a served endpoint takes the agent's country and business line from their identity, not from the request, and agents get no direct access to the index.
- **Monitoring.** Inference tables on the serving endpoint, the same scorers running on a sample of production traffic, an alert on the refusal rate and on citations outside scope.
- **Extracting the date from the question.** "A customer disputes a payment from March 2025" should set the as-of date. Here the date is passed in as context.

## Results

All numbers come from runs on 2026-12-24 on Free Edition serverless, over 69 questions: 60 that the library can answer and 9 that it cannot. Raw outputs are in `results/` and in the notebook cells.

**Read this first.** The library is synthetic. I generated the questions and the expected answers from the same fact tables as the documents, and every document has clean numbered sections and a machine-readable header. Treat the numbers as an upper bound and as a comparison between designs. They are not a forecast for 3,000 real SharePoint documents.

### Retrieval: does the right section come back first?

| Design | Right section first | Right section in top 5 | First result is the wrong version | First result is another country | Returned passages that apply to this agent today |
|---|---|---|---|---|---|
| Hybrid search, no filter | 23% | 78% | 10% | 58% | 27% |
| Hybrid, country and date written into the query text | 55% | 95% | 18% | 5% | 46% |
| Hybrid, country filter | 60% | 98% | 18% | 0% | 77% |
| **Hybrid, country and validity filter (chosen)** | **75%** | **100%** | **0%** | **0%** | **100%** |
| Vector only, both filters | 75% | 97% | 0% | 0% | 100% |
| Full text only, both filters | 58% | 98% | 0% | 0% | 100% |

- With no filter, the first result is the wrong version or another country's policy for 41 of 60 questions.
- Telling the search engine the country and the date in words fixes most of the country confusion and leaves 18% of first results on the wrong version. Search does not do date arithmetic. That is why validity is a filter and not a hint.
- Hybrid and vector tie on the first result. Hybrid is chosen because it is better at top 3 and top 5.
- **A weakness I found and did not fix.** With the chosen design, 15 of 60 questions do not have the answer section first. In 14 of them the first result is another section of the right document, most often "1. Purpose", which repeats the topic words without the rule. The answer section is second for 13 and fourth for 2, so it always reaches the model. Two candidate fixes: fold the Purpose text into the header of every chunk, or rerank.
- **A relevance score cannot decide when to refuse.** The top score for questions the library cannot answer (0.90 to 1.00) overlaps with the top score for questions it can (0.95 to 1.00).
- Median search time was about 0.2 seconds, measured from the notebook with 4 concurrent requests. That is not a load test.

### Answers: same model, same prompt, same questions. Only retrieval differs

| Outcome | A: no filter | B: governed |
|---|---|---|
| Correct and citing the right policy, of 60 | 42 | 60 |
| Answered from a version or country that does not apply, or from a document that does not exist | 5 | 0 |
| Refused although the library has the answer | 13 | 0 |
| Refused correctly, of 9 with no answer in the library | 9 | 9 |
| Invented an answer to a question with no answer | 0 | 0 |
| The answer section reached the model, of 60 | 47 | 60 |
| LLM judge says correct, of 69 | 51 | 69 |

- Both pipelines get the same instruction: use only passages that apply to this agent's country and date, otherwise reply `NOT_COVERED`. Pipeline A is the "let the model sort it out" design, and the model mostly did sort it out. The price was 13 refusals on questions the library can answer and 5 confident answers from a source that does not apply.
- Three of those five give the customer a different number: 34.5% instead of 35.9% (a rate that only starts in February 2027), 120 days instead of 90 (the question was about March 2025), 2 months instead of 1 (a superseded version). One cites a document id that does not exist in the library.
- The deterministic checks and the judge disagree on 2 of 138 answers, and each disagreement shows what the other check cannot see. In one, the figure is right and the source is a version not yet in force: the judge compares facts and passed it, the scope check caught it. In the other, the answer cites the right document and contains "45 days": the value check passed it, the judge noticed that the sentence now says something different from the policy.
- In `ask()`, single calls from the notebook took about 0.2 seconds for search and 0.5 to 1.1 seconds for the answer.

### What these numbers do not show

- **60 of 60 means the test is now too easy for the governed design, not that the assistant is finished.** The next version of the evaluation set needs questions that need two sections, questions that state the date in words, real agent phrasing, and documents that are not clean.
- **One day, two runs.** Answers are regenerated on every run. Between the two runs pipeline A moved from 12 to 13 false refusals. Pipeline B gave 60 correct answers both times.
- **Output format is not reliable.** The model copied the citation label exactly in 57 of 60 answers of pipeline B, and wrote `s2.1` where the label says `s2` in the rest. One demo answer is correct and still contains a leftover sentence of the model thinking aloud. Neither check penalises that. In production the answer would be structured output with a citation field.
- Not compared: embedding models, chunk sizes, the number of passages (fixed at 5), other answer models.

## How to run

1. Import the five notebooks from `notebooks/` into a Free Edition workspace.
2. Run them in order with **Run all** on serverless. Notebook 02 builds the search endpoint and the index. The first build took 19 minutes.
3. In notebook 04, the last cell is the one to play with.

A full run of notebooks 03 and 04 makes about 630 searches and 280 model calls.

The notebooks are generated. `bb_corpus.py` is the source of truth for the library and the evaluation set, `build_notebooks.py` and `notebook_parts.py` assemble the notebooks, and `tests/` checks the generator locally:

```bash
python3 -m unittest discover -s tests
python3 build_notebooks.py
```

The slide deck is in `slides/` as PowerPoint and PDF. Its figures are the ones in `results/`.

## Free Edition limits and how I worked within them

| Limit I met | What I did here | What I would do in production |
|---|---|---|
| No frontier models. Claude and GPT-5 endpoints return 404, 11 open models are served | Llama 4 Maverick writes the answers, GPT OSS 120B judges them, so the judge is a different model family | The model is one config value. The evaluation set says whether a swap helps |
| `Reranking is not yet enabled for this workspace` | Chose among the 7 designs that could be measured. Reranking stays a hypothesis | Turn it on and rerun notebook 03. It targets the weakness above |
| One search endpoint with one unit. The first index build took 19 minutes for 348 chunks, about 15 of them in endpoint provisioning | One index, triggered sync, a notebook that waits and prints the state | Size the endpoint for 2,000 agents and choose the sync mode from how often policies change |
| The built-in MLflow judge was rate limited: 15 of 69 judge calls failed and a mean was still reported | The judge runs as batch `ai_query` with a retry pass. Verdicts are logged to MLflow through custom scorers | Built-in judges on an endpoint with enough rate limit, next to the deterministic checks |
| Knowledge Assistant is not available | Retrieval and the answer step are written out | See the note below |
| Apps stop after 24 hours, and compute has a daily quota | No app. `ask()` is the interface. Model calls are batched with `ai_query` | A Databricks App, or the agents' existing desktop tool calling a served endpoint |
| Outbound internet access is restricted | The library is generated inside the workspace | Lakeflow Connect from SharePoint |

**Why not a managed agent?** On a paid workspace the first thing I would try is the managed route, because it removes most of this code. I built the steps by hand for two reasons: the managed option was not available here, and the question I wanted to answer, whether the version and country rule has to live in retrieval, is easier to show when the retrieval call is visible. The evaluation set does not depend on how the assistant is built, so it is also the way to compare the two.

## How this was built

`JOURNAL.md` is the build log, in order, including a wrong diagnosis, a bug in my own scorer that made the good pipeline look worse than it was, and a judge score I had to throw away.
