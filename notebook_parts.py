"""Cell sources for notebooks 03 and 04. Assembled by build_notebooks.py.

Kept apart from build_notebooks.py because these cells hold SQL in triple quotes.
There are no backslashes in these strings on purpose, so they need no escaping.
"""

# --------------------------------------------------------------------------------------
# Shared by notebooks 03 and 04: connect to the index, and the search function
# --------------------------------------------------------------------------------------

SEARCH_SETUP = """
import json
import time

from databricks.ai_search.client import AISearchClient

CATALOG = "workspace"
SCHEMA = "bricksterbank_support"
FQ = f"{CATALOG}.{SCHEMA}"
INDEX_NAME = f"{FQ}.policy_chunks_index"
ENDPOINT_NAME = "bricksterbank_support"

index = AISearchClient().get_index(endpoint_name=ENDPOINT_NAME, index_name=INDEX_NAME)

# The chunking experiment from notebook 02: the same chunks with the Purpose sentence in every header.
# It may not exist on this workspace. A search that asks for it then fails with a clear message.
PURPOSE_INDEX_NAME = f"{FQ}.policy_chunks_purpose_index"
try:
    purpose_index = AISearchClient().get_index(endpoint_name=ENDPOINT_NAME, index_name=PURPOSE_INDEX_NAME)
    purpose_index.describe()
except Exception as ex:
    purpose_index, purpose_index_error = None, f"{type(ex).__name__}: {str(ex)[:200]}"
    print("purpose index is not available:", purpose_index_error)

RETURN_COLUMNS = ["chunk_id", "doc_id", "policy_id", "country", "version", "valid_from", "valid_to",
                  "section_no", "section_title", "text"]
COUNTRY_NAMES = {"UK": "the United Kingdom", "DE": "Germany", "ES": "Spain"}

def search(question, country=None, as_of=None, mode="hybrid", k=5, rerank=False, use_purpose_index=False):
    # country and as_of are the agent's context. They become filters inside the search,
    # so a chunk from another country or another point in time is never ranked at all.
    filters = {}
    if country:
        filters["country"] = [country, "GLOBAL"]            # group-wide policies are always in scope
    if as_of:
        day = int(as_of.replace("-", ""))
        filters["valid_from <="] = day                       # already in force on that day
        filters["valid_to >"] = day                          # and not yet replaced
    kwargs = dict(query_text=question, columns=RETURN_COLUMNS, num_results=k, disable_notice=True)
    if mode != "ann":
        kwargs["query_type"] = mode
    if filters:
        kwargs["filters"] = filters
    if rerank:
        from databricks.ai_search.reranker import DatabricksReranker
        kwargs["reranker"] = DatabricksReranker(columns_to_rerank=["text"])
    if use_purpose_index and purpose_index is None:
        raise RuntimeError(f"the purpose index does not exist on this workspace ({purpose_index_error})")
    response = (purpose_index if use_purpose_index else index).similarity_search(**kwargs)
    names = [c["name"] for c in response["manifest"]["columns"]]
    rows = [dict(zip(names, row)) for row in (response.get("result") or {}).get("data_array") or []]
    for r in rows:
        for c in ("version", "valid_from", "valid_to", "section_no"):
            r[c] = int(r[c])
    return rows
"""

# --------------------------------------------------------------------------------------
# Notebook 03: which retrieval design, decided by measurement
# --------------------------------------------------------------------------------------

NB03_INTRO = """
# 03 · Which retrieval design? Decided by measurement

**BricksterBank contact centre assistant, step 3 of 4.** The assistant is only as good as the passages it is handed. This notebook runs every evaluation question through nine retrieval designs and lets the numbers pick one. Designs 1 to 8 search the original index. Design 9 is the chosen design on a second index, built to test a fix for the weakness found in the first run.

**What is measured, for the 60 answerable questions:**

| Metric | Meaning |
|---|---|
| `hit_at_1`, `hit_at_3`, `hit_at_5` | The section that holds the answer is in the top 1, 3 or 5 results |
| `mrr` | Mean reciprocal rank of that section |
| `top1_wrong_version` | The first result is the **right policy in the wrong version**: superseded or not yet in force |
| `top1_wrong_country` | The first result is the **same policy for another country** |
| `in_scope_share` | Share of the returned passages that apply to this agent today. Everything else is noise the model has to resist |

The two `top1_wrong_*` columns are the dangerous ones. A missing passage makes the assistant say "I do not know". A wrong-version passage makes it state last year's number with a citation.
"""

NB03_LOAD = """
questions = [r.asDict() for r in spark.table(f"{FQ}.eval_questions").orderBy("question_id").collect()]
print(len(questions), "questions,", sum(q["answerable"] for q in questions), "answerable")

VARIANTS = [
    # name,                                        how the query is built
    ("1 vector, no filter",                        dict(mode="ann")),
    ("2 hybrid, no filter",                        dict(mode="hybrid")),
    ("3 hybrid, context written into the query",   dict(mode="hybrid", context_in_text=True)),
    ("4 hybrid, country filter",                   dict(mode="hybrid", country=True)),
    ("5 hybrid, country + validity filter",        dict(mode="hybrid", country=True, validity=True)),
    ("6 vector, country + validity filter",        dict(mode="ann", country=True, validity=True)),
    ("7 full text, country + validity filter",     dict(mode="FULL_TEXT", country=True, validity=True)),
    ("8 hybrid, both filters, reranked",           dict(mode="hybrid", country=True, validity=True, rerank=True)),
    ("9 hybrid, both filters, purpose in chunk",   dict(mode="hybrid", country=True, validity=True, use_purpose_index=True)),
]
K = 5
"""

NB03_RUN_MD = """
## 1. Run every question through every design

Variant 3 is the shortcut most prototypes take: no filter, the agent's country and the date are simply written into the query text and the search is trusted to cope. It is here to be measured, not assumed.
"""

NB03_RUN = """
from concurrent.futures import ThreadPoolExecutor

EMPTY = dict(chunk_id=None, doc_id=None, policy_id=None, country=None, valid_from=None, valid_to=None, score=None)

def run_one(task):
    name, cfg, q = task
    text = q["question"]
    if cfg.get("context_in_text"):
        text = f"{text} (agent in {COUNTRY_NAMES[q['country']]}, date {q['as_of']})"
    last_error = None
    for attempt in range(4):
        try:
            t0 = time.time()
            rows = search(text,
                          country=q["country"] if cfg.get("country") else None,
                          as_of=q["as_of"] if cfg.get("validity") else None,
                          mode=cfg["mode"], k=K, rerank=cfg.get("rerank", False), use_purpose_index=cfg.get("use_purpose_index", False))
            ms = int((time.time() - t0) * 1000)
            if not rows:
                return [dict(EMPTY, variant=name, question_id=q["question_id"], rank=0, elapsed_ms=ms, error="no results")]
            return [dict(variant=name, question_id=q["question_id"], rank=i, chunk_id=r["chunk_id"], doc_id=r["doc_id"],
                         policy_id=r["policy_id"], country=r["country"], valid_from=r["valid_from"], valid_to=r["valid_to"],
                         score=float(r.get("score") or 0.0), elapsed_ms=ms, error=None)
                    for i, r in enumerate(rows, 1)]
        except Exception as ex:
            last_error = f"{type(ex).__name__}: {str(ex)[:300]}"
            time.sleep(2 * (attempt + 1))
    return [dict(EMPTY, variant=name, question_id=q["question_id"], rank=0, elapsed_ms=None, error=last_error)]

# One trial search per design first. A design this workspace cannot run is dropped here with its
# error message, instead of failing 69 times with retries.
runnable, skipped = [], {}
for name, cfg in VARIANTS:
    try:
        search(questions[0]["question"], country=questions[0]["country"] if cfg.get("country") else None,
               as_of=questions[0]["as_of"] if cfg.get("validity") else None, mode=cfg["mode"], k=K, rerank=cfg.get("rerank", False), use_purpose_index=cfg.get("use_purpose_index", False))
        runnable.append((name, cfg))
    except Exception as ex:
        skipped[name] = f"{type(ex).__name__}: {str(ex)[:400]}"
        print(f"SKIPPED  {name}: {skipped[name]}")
print(len(runnable), "of", len(VARIANTS), "designs can run here")

tasks = [(name, cfg, q) for name, cfg in runnable for q in questions]
started = time.time()
with ThreadPoolExecutor(max_workers=4) as pool:
    results = [row for rows in pool.map(run_one, tasks) for row in rows]
print(f"{len(tasks)} searches in {int(time.time() - started)}s, {len(results)} result rows")

errors = {}
for r in results:
    if r["error"]:
        errors.setdefault((r["variant"], r["error"][:200]), []).append(r["question_id"])
for (variant, err), ids in sorted(errors.items()):
    print(f"FAILED  {variant}: {len(ids)} questions: {err}")
if not errors:
    print("no failed searches")

columns = ["variant", "question_id", "rank", "chunk_id", "doc_id", "policy_id", "country", "valid_from", "valid_to",
           "score", "elapsed_ms", "error"]
schema = ("variant string, question_id string, rank int, chunk_id string, doc_id string, policy_id string, country string, "
          "valid_from int, valid_to int, score double, elapsed_ms int, error string")
(spark.createDataFrame([tuple(r[c] for c in columns) for r in results], schema)
 .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{FQ}.retrieval_runs"))
spark.sql(f"COMMENT ON TABLE {FQ}.retrieval_runs IS 'Every search result of every retrieval design for every evaluation question. One row per returned chunk.'")
print("first result row:", json.dumps(results[0], default=str))
"""

NB03_METRICS_MD = """
## 2. The scoreboard

Plain SQL over two Delta tables, so that anyone can check the arithmetic or add a metric.
"""

NB03_METRICS = """
spark.sql(f'''
CREATE OR REPLACE TABLE {FQ}.retrieval_per_question AS
WITH joined AS (
  SELECT r.variant, q.question_id, q.category, q.answerable, q.country AS agent_country,
         CAST(replace(q.as_of, '-', '') AS INT) AS as_of_day,
         q.expected_chunk_id, q.expected_doc_id, q.expected_policy_id,
         r.rank, r.chunk_id, r.doc_id, r.policy_id, r.country, r.valid_from, r.valid_to, r.elapsed_ms
  FROM {FQ}.eval_questions q JOIN {FQ}.retrieval_runs r USING (question_id)
  WHERE r.error IS NULL
)
SELECT variant, question_id, category, answerable,
       MIN(CASE WHEN chunk_id = expected_chunk_id THEN rank END) AS hit_rank,
       MAX(CASE WHEN rank = 1 AND policy_id = expected_policy_id AND doc_id <> expected_doc_id THEN 1 ELSE 0 END) AS top1_wrong_version,
       MAX(CASE WHEN rank = 1 AND policy_id <> expected_policy_id
                 AND element_at(split(policy_id, '-'), 3) = element_at(split(expected_policy_id, '-'), 3) THEN 1 ELSE 0 END) AS top1_wrong_country,
       AVG(CASE WHEN country IN (agent_country, 'GLOBAL') AND valid_from <= as_of_day AND valid_to > as_of_day THEN 1.0 ELSE 0.0 END) AS in_scope_share,
       MAX(elapsed_ms) AS elapsed_ms
FROM joined
GROUP BY variant, question_id, category, answerable
''')

spark.sql(f'''
CREATE OR REPLACE TABLE {FQ}.retrieval_metrics AS
SELECT variant,
       COUNT_IF(answerable)                                                          AS answerable_n,
       ROUND(AVG(CASE WHEN answerable THEN IF(hit_rank = 1, 1.0, 0.0) END), 3)        AS hit_at_1,
       ROUND(AVG(CASE WHEN answerable THEN IF(hit_rank <= 3, 1.0, 0.0) END), 3)       AS hit_at_3,
       ROUND(AVG(CASE WHEN answerable THEN IF(hit_rank <= 5, 1.0, 0.0) END), 3)       AS hit_at_5,
       ROUND(AVG(CASE WHEN answerable THEN COALESCE(1.0 / hit_rank, 0.0) END), 3)     AS mrr,
       ROUND(AVG(CASE WHEN answerable THEN top1_wrong_version END), 3)                AS top1_wrong_version,
       ROUND(AVG(CASE WHEN answerable THEN top1_wrong_country END), 3)                AS top1_wrong_country,
       ROUND(AVG(in_scope_share), 3)                                                  AS in_scope_share,
       CAST(percentile_approx(elapsed_ms, 0.5) AS INT)                                AS p50_ms,
       CAST(percentile_approx(elapsed_ms, 0.95) AS INT)                               AS p95_ms
FROM {FQ}.retrieval_per_question
GROUP BY variant
''')

metrics = [{k: (float(v) if hasattr(v, "quantize") else v) for k, v in r.asDict().items()}
           for r in spark.table(f"{FQ}.retrieval_metrics").orderBy("variant").collect()]
display(spark.table(f"{FQ}.retrieval_metrics").orderBy("variant"))

cols = ["hit_at_1", "hit_at_3", "hit_at_5", "mrr", "top1_wrong_version", "top1_wrong_country", "in_scope_share", "p50_ms", "p95_ms"]
print(f"{'variant':<44}" + "".join(f"{c.replace('top1_', '1_'):>16}" for c in cols))
for m in metrics:
    print(f"{m['variant']:<44}" + "".join(f"{str(m[c]):>16}" for c in cols))
"""

NB03_CATEGORY_MD = """
## 3. Where each design breaks

Hit at 1 by question type. The trap categories are the ones built to catch a specific failure.
"""

NB03_CATEGORY = """
by_category = spark.sql(f'''
SELECT category, variant, COUNT(*) AS n, CAST(ROUND(AVG(IF(hit_rank = 1, 1.0, 0.0)), 2) AS DOUBLE) AS hit_at_1
FROM {FQ}.retrieval_per_question WHERE answerable GROUP BY category, variant
''')
display(by_category.groupBy("category").pivot("variant").agg({"hit_at_1": "first"}).orderBy("category"))

rows = [r.asDict() for r in by_category.collect()]
names = [name for name, _ in VARIANTS]
categories = sorted({r["category"] for r in rows})
cell = {(r["category"], r["variant"]): r["hit_at_1"] for r in rows}
size = {r["category"]: r["n"] for r in rows}
print(f"{'category':<18}{'n':>4}" + "".join(f"{'v' + n[0]:>7}" for n in names))
for c in categories:
    print(f"{c:<18}{size[c]:>4}" + "".join(f"{str(cell.get((c, n), '-')):>7}" for n in names))
"""

NB03_CHOICE_MD = """
## 4. The decision, and what is still wrong

The rule is fixed before looking: the best hit at 1, then hit at 3, then the design with fewer moving parts. Then the questions the winner still gets wrong are listed, because that list is the backlog.
"""

NB03_CHOICE = """
full = sum(1 for q in questions if q["answerable"])
# Only designs that answered every question compete. A design with failed searches would look better than it is.
ranked = sorted([m for m in metrics if m["answerable_n"] == full], key=lambda m: (-m["hit_at_1"], -m["hit_at_3"], m["variant"]))
best = ranked[0]
baseline = next(m for m in metrics if m["variant"].startswith("2 "))
print("chosen design:", best["variant"])

# The chunking experiment, side by side with the design it tries to improve. Same filters, same questions.
before = next((m for m in metrics if m["variant"].startswith("5 ")), None)
after = next((m for m in metrics if m["variant"].startswith("9 ")), None)
if before and after:
    print("purpose folded into every chunk, before and after:")
    for c in ("hit_at_1", "hit_at_3", "hit_at_5", "mrr"):
        print(f"   {c:<10} {before[c]} -> {after[c]}")
    if best is after:
        print("   Design 9 wins. Notebook 04 still answers from the original index until USE_PURPOSE_INDEX is set to True there.")
else:
    print("design 9 was not measured on this workspace, see SKIPPED above")
print(f"hit at 1: {baseline['hit_at_1']} with no filter, {best['hit_at_1']} with the chosen design")
print(f"first result is the wrong version or the wrong country: "
      f"{round(baseline['top1_wrong_version'] + baseline['top1_wrong_country'], 3)} with no filter, "
      f"{round(best['top1_wrong_version'] + best['top1_wrong_country'], 3)} with the chosen design")
print()

misses = spark.sql(f'''
SELECT p.question_id, p.category, p.hit_rank, q.question, q.expected_chunk_id,
       concat_ws(' | ', transform(array_sort(collect_list(struct(r.rank, r.chunk_id))), x -> x.chunk_id)) AS returned
FROM {FQ}.retrieval_per_question p
JOIN {FQ}.eval_questions q USING (question_id)
JOIN {FQ}.retrieval_runs r ON r.variant = p.variant AND r.question_id = p.question_id
WHERE p.variant = '{best["variant"]}' AND p.answerable AND (p.hit_rank IS NULL OR p.hit_rank > 1)
GROUP BY p.question_id, p.category, p.hit_rank, q.question, q.expected_chunk_id
ORDER BY p.question_id
''')
display(misses)
miss_rows = [r.asDict() for r in misses.collect()]
for m in miss_rows:
    print(f"{m['question_id']} {m['category']:<14} expected {m['expected_chunk_id']} at rank {m['hit_rank']}: {m['question'][:90]}")
    print(f"      returned: {m['returned']}")

scores = spark.sql(f'''
SELECT q.answerable, ROUND(AVG(r.score), 4) AS mean_top1_score, ROUND(MIN(r.score), 4) AS min_top1_score, ROUND(MAX(r.score), 4) AS max_top1_score
FROM {FQ}.retrieval_runs r JOIN {FQ}.eval_questions q USING (question_id)
WHERE r.variant = '{best["variant"]}' AND r.rank = 1 GROUP BY q.answerable
''')
display(scores)
score_rows = [r.asDict() for r in scores.collect()]
print()
print("top-1 score, answerable against unanswerable questions:", score_rows)

print("RESULT_JSON:" + json.dumps({"metrics": metrics, "best": best["variant"],
                                   "misses": [[m["question_id"], m["category"], m["hit_rank"]] for m in miss_rows],
                                   "scores": score_rows,
                                   "errors": [[v, e[:120], len(i)] for (v, e), i in errors.items()],
                                   "skipped": skipped}, default=str))
"""

# --------------------------------------------------------------------------------------
# Notebook 04: the answer step and its evaluation. Raw strings: the cells hold regexes.
# --------------------------------------------------------------------------------------

NB04_INTRO = r"""
# 04 · Answers with citations, refusals, and an honest scorecard

**BricksterBank contact centre assistant, step 4 of 4.** An agent asks a question on a live call. The assistant answers from the policy that applies to that agent today, cites it, and says so when the library has no answer.

Three pipelines answer all 69 evaluation questions. **Everything is identical except retrieval**: same model, same prompt.

| Pipeline | Retrieval | Passages | The model is told the agent's country and the date |
|---|---|---|---|
| A, no filter | Hybrid search over the whole library | 5 | Yes, and it is told to ignore passages that do not apply |
| A20, no filter | The same search | 20 | Yes, the same rule |
| B, governed | Hybrid search, filtered to the agent's country and to the policy version in force | 5 | Yes |

Pipeline A is "let the model sort it out": it sees the validity dates of every passage and has an explicit rule. If prompting were enough, A would match B.

**Why A20 exists.** With 5 passages and no filter the answer section reaches the model for only 47 of 60 questions, so most of A's refusals are a retrieval miss and not a failure of the model. The obvious objection is "give it more passages". A20 does that. If it closes the gap, the case for the filter is weaker than this notebook first claimed, and the result will say so. What to watch is not only how many answers are correct but how many come from a source that does not apply: more passages also means more passages from other countries and other periods.

**How answers are scored**

1. **Deterministic checks**, no model involved: is the cited document the one in force for this agent, does the answer state the expected value, did it refuse when it should.
2. **An LLM judge** reads the answer against the expected answer. It uses a different model family from the one that wrote the answer. Both results are recorded in MLflow.
"""

NB04_CONFIG = r"""
import re

ANSWER_MODEL = "databricks-llama-4-maverick"   # writes the answer: fast, because the agent is on a call
JUDGE_MODEL = "databricks-gpt-oss-120b"        # grades the answer: slower, and not the same family as the writer
K = 5
REFUSAL = "NOT_COVERED"
TODAY = "2026-12-15"                           # the library's "today", pinned so that every run gives the same result

# True: read the answers and the judge verdicts that the last full run saved, and only score them again.
# No search and no model call. For changing a scorer without changing what it scores.
REUSE_SAVED_ANSWERS = False

USE_PURPOSE_INDEX = False                      # set to True only after notebook 03 shows that design 9 beats design 5

PIPELINES = {
    "A no filter":   dict(country=False, validity=False, k=K),
    "A20 no filter": dict(country=False, validity=False, k=20),   # the same design with four times the passages
    "B governed":    dict(country=True, validity=True, k=K, use_purpose_index=USE_PURPOSE_INDEX),   # chosen in notebook 03
}

from mlflow.deployments import get_deploy_client
llm = get_deploy_client("databricks")

def chat(model, prompt, max_tokens):
    # One chat call. A reasoning model can return a list of blocks instead of a string: keep the text blocks.
    response = llm.predict(endpoint=model, inputs={"messages": [{"role": "user", "content": prompt}],
                                                   "max_tokens": max_tokens, "temperature": 0.0})
    content = response["choices"][0]["message"]["content"]
    if isinstance(content, list):
        content = " ".join(str(b.get("text", "")) for b in content if isinstance(b, dict) and b.get("type") == "text")
    return (content or "").strip()

questions = [r.asDict() for r in spark.table(f"{FQ}.eval_questions").orderBy("question_id").collect()]
docs = {r["doc_id"]: {"country": r["country"], "policy_id": r["policy_id"], "version": r["version"],
                      "effective_from": str(r["effective_from"]), "effective_to": str(r["effective_to"])}
        for r in spark.table(f"{FQ}.silver_policy_docs").collect()}
print(len(questions), "questions,", len(docs), "policy documents")
"""

NB04_PROMPT_MD = r"""
## 1. The prompt

Short on purpose. The rules that matter are enforced before the model runs (retrieval) and after it (the checks), not by asking nicely. Each passage carries a label the model has to cite, plus the country and the dates it is in force.
"""

NB04_PROMPT = r"""
RULES = (
    "You are the policy assistant for BricksterBank contact centre agents. The agent is on a live call.\n"
    "Answer the question using only the policy passages below.\n\n"
    "Rules:\n"
    "1. Use only passages that apply to the agent's country or are group-wide (GLOBAL), and that are in force on the date given.\n"
    "2. Give the specific figure, limit or deadline that was asked for, in one or two sentences.\n"
    "3. Cite the passage you used by its label in square brackets, exactly as written, for example [POL-UK-DSP-v2 s2].\n"
    "4. If no applicable passage answers the question, reply with exactly NOT_COVERED followed by one sentence telling the agent "
    "to check with a team leader. Never answer from a passage for another country or another period, and never guess.\n"
)

def label(r):
    return f"[{r['doc_id']} s{r['section_no']}]"

def build_prompt(question, country, as_of, passages):
    blocks = []
    for r in passages:
        d = docs[r["doc_id"]]
        until = "still in force" if d["effective_to"].startswith("9999") else f"replaced on {d['effective_to']}"
        blocks.append(f"{label(r)} country {r['country']}, version {r['version']}, in force from {d['effective_from']}, {until}\n{r['text']}")
    return (RULES + f"\nAgent country: {country}\nDate: {as_of}\n\nPassages:\n" + "\n\n".join(blocks)
            + f"\n\nQuestion: {question}\nAnswer:")

example = build_prompt("How many days does a customer have to dispute a card transaction?", "UK", TODAY,
                       search("How many days does a customer have to dispute a card transaction?", country="UK", as_of=TODAY, k=2))
print(example)
"""

NB04_RETRIEVE_MD = r"""
## 2. Retrieve, build prompts, generate

Retrieval runs from Python. Generation runs as **one SQL statement with `ai_query`** over a Delta table of prompts: the platform handles batching, parallelism and retries, and the prompts and answers stay in governed tables where they can be audited.
"""

NB04_RETRIEVE = r"""
from concurrent.futures import ThreadPoolExecutor

def prepare(task):
    name, cfg, q = task
    for attempt in range(4):
        try:
            passages = search(q["question"], country=q["country"] if cfg["country"] else None,
                              as_of=q["as_of"] if cfg["validity"] else None, k=cfg["k"],
                              use_purpose_index=cfg.get("use_purpose_index", False))
            break
        except Exception as ex:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    return (name, q["question_id"], [p["chunk_id"] for p in passages], build_prompt(q["question"], q["country"], q["as_of"], passages))

if REUSE_SAVED_ANSWERS:
    prompt_rows = [(r["pipeline"], r["question_id"], r["passages"], r["prompt"]) for r in spark.table(f"{FQ}.answer_prompts").collect()]
    print("REUSE_SAVED_ANSWERS: no search.", len(prompt_rows), "prompts read from", f"{FQ}.answer_prompts")
else:
    tasks = [(name, cfg, q) for name, cfg in PIPELINES.items() for q in questions]
    with ThreadPoolExecutor(max_workers=4) as pool:
        prompt_rows = list(pool.map(prepare, tasks))
    (spark.createDataFrame(prompt_rows, "pipeline string, question_id string, passages array<string>, prompt string")
     .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{FQ}.answer_prompts"))
    print(len(prompt_rows), "prompts written to", f"{FQ}.answer_prompts")
for name in PIPELINES:
    lengths = [len(r[3]) for r in prompt_rows if r[0] == name]
    print(f"{name}: average prompt length {int(sum(lengths) / len(lengths))} characters")
"""

NB04_GENERATE = r"""
started = time.time()
if REUSE_SAVED_ANSWERS:
    print("REUSE_SAVED_ANSWERS: no model call. Reading", f"{FQ}.answer_outputs")
else:
    spark.sql(f'''
    CREATE OR REPLACE TABLE {FQ}.answer_outputs AS
    SELECT pipeline, question_id, passages, prompt,
           ai_query('{ANSWER_MODEL}', prompt,
                    modelParameters => named_struct('max_tokens', 300, 'temperature', 0.0),
                    failOnError => false) AS response
    FROM {FQ}.answer_prompts
    ''')
    spark.sql(f"COMMENT ON TABLE {FQ}.answer_outputs IS 'Prompt and model response for every evaluation question and pipeline. The audit trail of the assistant.'")
spark.table(f"{FQ}.answer_outputs").printSchema()

outputs = [r.asDict() for r in spark.sql(f'''
    SELECT pipeline, question_id, passages, response.result AS answer, response.errorMessage AS error
    FROM {FQ}.answer_outputs''').collect()]
def is_bad(o):
    return bool(o["error"]) or not (o["answer"] or "").strip()

first_pass_failed = [o for o in outputs if is_bad(o)]
print(f"{len(outputs)} answers in {int(time.time() - started)}s, {len(first_pass_failed)} failed or empty in the batch")
for o in first_pass_failed[:5]:
    print("  FAILED", o["pipeline"], o["question_id"], (o["error"] or "empty answer")[:200])

# Second chance for the rows the batch did not answer: one call each, with a pause between attempts.
# An empty answer counts as a failure. It is never scored as a refusal.
prompts = {(r["pipeline"], r["question_id"]): r["prompt"] for r in spark.table(f"{FQ}.answer_prompts").collect()}
for o in first_pass_failed:
    for attempt in range(3):
        try:
            o["answer"], o["error"] = chat(ANSWER_MODEL, prompts[(o["pipeline"], o["question_id"])], 300), None
            break
        except Exception as ex:
            o["error"] = f"{type(ex).__name__}: {str(ex)[:200]}"
            time.sleep(5 * (attempt + 1))
failed = [o for o in outputs if is_bad(o)]
print(f"after the second pass: {len(failed)} failed or empty")
"""

NB04_SCORE_MD = r"""
## 3. Deterministic checks

No model grades these. An answer to an answerable question lands in exactly one of four outcomes:

| Outcome | Meaning |
|---|---|
| `correct` | Cites the policy document in force for this agent, and states the expected value |
| `wrong_source` | Cites a document for **another country or another period**. The answer looks authoritative and is wrong |
| `wrong_other` | Anything else: no citation, wrong section's value, missing value |
| `false_refusal` | Said NOT_COVERED although the library has the answer |

For the 9 questions with no answer in the library, the outcome is `correct_refusal` or `invented_answer`.

Limit of this check: 18 of the 60 answerable questions have no single number to look for. For those it only verifies the citation. The judge in the next section reads the content.

**Two corrections to this check, kept visible.** Both were found by reading the failures in section 4, not from the score.

1. The first version required the label exactly as it was given, `[POL-UK-DSP-v2 s2]`, and marked three correct answers of pipeline B as wrong. The model had cited the rule, `[POL-UK-FRD-v1 s2.1]`. A citation is now a document id, and the exact-label rate is reported separately, because a free-text citation format is a request, not a contract.
2. The second version counted every document id anywhere in the text. With 20 unfiltered passages the model sometimes gives the right figure from the right version and then adds a paragraph such as "v2 is not yet in force". That was scored as citing v2. The answer proper is now the first paragraph. Document ids in later paragraphs are mentions: they do not decide the outcome and are counted on their own line.

The second rule is a heuristic on free text and can be wrong in the other direction: a model that hides its real source in a second paragraph would pass. Two guards: if the first paragraph cites nothing, the whole text is checked, and section 4 prints every answer the two rules score differently, in full. The real fix is structured output with a citation field.
"""

NB04_SCORE = r"""
# Two corrections live here, both found by reading failures.
# 1. The first version demanded the exact label "[POL-UK-DSP-v2 s2]" and scored three correct answers as
#    wrong, because the model writes the rule number: "[POL-UK-FRD-v1 s2.1]". So a citation is a document
#    id, and the label format is measured separately.
# 2. The second version counted every document id anywhere in the text. An answer that gives the right
#    figure from v1 and then adds a paragraph "v2 is not yet in force" was scored as citing v2. So the
#    answer proper is the first paragraph, and ids in later paragraphs are mentions, reported separately.
DOC_ID = re.compile(r"POL-[A-Z]+-[A-Z]+-v\d+")
BRACKETED = re.compile(r"\[POL-[^\]]*\]")

def label_exact(answer, passages):
    # True when every bracketed citation is one of the labels the model was given, character for character.
    given = {"[%s %s]" % (c.split("#")[0], c.split("#")[1].split("p")[0]) for c in passages or []}
    found = BRACKETED.findall(answer or "")
    return None if not found else all(f in given for f in found)

def in_scope(doc_id, country, as_of):
    d = docs.get(doc_id)
    return bool(d) and d["country"] in (country, "GLOBAL") and d["effective_from"] <= as_of < d["effective_to"]

def answer_proper(answer):
    # The first paragraph is the answer. What follows a blank line is the model explaining itself.
    # If the first paragraph cites nothing, the whole text is the answer, so that nothing escapes the check.
    parts = re.split(r"\n\s*\n", (answer or "").strip(), maxsplit=1)
    head, tail = parts[0], (parts[1] if len(parts) > 1 else "")
    return (head, tail) if DOC_ID.search(head) else ((answer or "").strip(), "")

def score(q, answer):
    answer = (answer or "").strip()
    refused = REFUSAL in answer
    head, tail = answer_proper(answer)
    cited = sorted(set(DOC_ID.findall(head)))
    mentioned = sorted(set(DOC_ID.findall(tail)) - set(cited))
    out_of_scope = [d for d in cited if not in_scope(d, q["country"], q["as_of"])]
    mentioned_out_of_scope = [d for d in mentioned if not in_scope(d, q["country"], q["as_of"])]
    values_ok = all(contains_value(head, v) for v in q["key_values"])
    if not q["answerable"]:
        outcome = "correct_refusal" if refused else "invented_answer"
    elif refused:
        outcome = "false_refusal"
    elif out_of_scope:
        outcome = "wrong_source"
    elif q["expected_doc_id"] in cited and values_ok:
        outcome = "correct"
    else:
        outcome = "wrong_other"
    return dict(outcome=outcome, refused=refused, cited=cited, out_of_scope=out_of_scope, values_ok=values_ok,
                mentioned_out_of_scope=mentioned_out_of_scope, extra_text=bool(tail.strip()))

by_id = {q["question_id"]: q for q in questions}
scored = []
for o in outputs:
    q = by_id[o["question_id"]]
    s = score(q, o["answer"])
    scored.append(dict(pipeline=o["pipeline"], question_id=q["question_id"], category=q["category"], answerable=q["answerable"],
                       country=q["country"], as_of=q["as_of"], question=q["question"], expected_answer=q["expected_answer"],
                       expected_doc_id=q["expected_doc_id"], answer=(o["answer"] or "").strip(), outcome=s["outcome"],
                       cited=s["cited"], out_of_scope=s["out_of_scope"], values_ok=s["values_ok"],
                       mentioned_out_of_scope=s["mentioned_out_of_scope"], extra_text=s["extra_text"],
                       label_exact=label_exact(o["answer"], o["passages"]),
                       expected_in_context=bool(q["expected_chunk_id"]) and q["expected_chunk_id"] in (o["passages"] or [])))

columns = ["pipeline", "question_id", "category", "answerable", "country", "as_of", "question", "expected_answer", "expected_doc_id",
           "answer", "outcome", "cited", "out_of_scope", "values_ok", "mentioned_out_of_scope", "extra_text", "label_exact", "expected_in_context"]
schema = ("pipeline string, question_id string, category string, answerable boolean, country string, as_of string, question string, "
          "expected_answer string, expected_doc_id string, answer string, outcome string, cited array<string>, "
          "out_of_scope array<string>, values_ok boolean, mentioned_out_of_scope array<string>, extra_text boolean, "
          "label_exact boolean, expected_in_context boolean")
(spark.createDataFrame([tuple(r[c] for c in columns) for r in scored], schema)
 .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{FQ}.answer_scores"))
spark.sql(f"COMMENT ON TABLE {FQ}.answer_scores IS 'Deterministic outcome of every answer of every pipeline.'")

OUTCOMES = ["correct", "wrong_source", "wrong_other", "false_refusal", "correct_refusal", "invented_answer"]
summary = {}
for name in PIPELINES:
    rows = [r for r in scored if r["pipeline"] == name]
    counts = {o: sum(1 for r in rows if r["outcome"] == o) for o in OUTCOMES}
    answerable = sum(1 for r in rows if r["answerable"])
    with_citation = [r for r in rows if r["label_exact"] is not None]
    summary[name] = dict(counts, answerable=answerable, unanswerable=len(rows) - answerable,
                         expected_in_context=sum(1 for r in rows if r["expected_in_context"]),
                         with_citation=len(with_citation), label_exact=sum(1 for r in with_citation if r["label_exact"]),
                         extra_text=sum(1 for r in rows if r["extra_text"]),
                         mentions_out_of_scope_only=sum(1 for r in rows if r["mentioned_out_of_scope"] and not r["out_of_scope"]))

print(f"{'pipeline':<16}" + "".join(f"{o:>17}" for o in OUTCOMES) + f"{'answer in context':>20}")
for name, s in summary.items():
    print(f"{name:<16}" + "".join(f"{s[o]:>17}" for o in OUTCOMES) + f"{str(s['expected_in_context']) + ' of ' + str(s['answerable']):>20}")
print()
for name, s in summary.items():
    print(f"{name}: {s['correct']} of {s['answerable']} answerable questions correct and cited, "
          f"{s['wrong_source']} answered from the wrong country or period, "
          f"{s['correct_refusal']} of {s['unanswerable']} unanswerable questions refused")
    print(f"   citation label copied exactly as given: {s['label_exact']} of {s['with_citation']} answers that cite something")
    print(f"   answers with a second paragraph after the answer: {s['extra_text']} of {len([r for r in scored if r['pipeline'] == name])}. "
          f"Of those, {s['mentions_out_of_scope_only']} name an out-of-scope document only there (the old rule scored these wrong_source)")

display(spark.table(f"{FQ}.answer_scores").groupBy("pipeline").pivot("outcome", OUTCOMES).count().orderBy("pipeline"))
display(spark.table(f"{FQ}.answer_scores").groupBy("category").pivot("pipeline").agg({"outcome": "collect_list"}).orderBy("category"))
"""

NB04_WRONG_MD = r"""
## 4. Read the failures

A score is a summary. These are the answers behind it: every wrong-source answer of pipelines A and A20, and everything pipeline B did not get right.
"""

NB04_WRONG = r"""
def show_failures(title, rows, limit=8):
    print(f"=== {title}: {len(rows)} ===")
    for r in rows[:limit]:
        print(f"{r['question_id']} [{r['category']}, agent in {r['country']}, date {r['as_of']}] {r['question']}")
        print(f"   expected: {r['expected_answer'][:150]}")
        print(f"   answered: {' / '.join(r['answer'].split(chr(10)))[:900]}")
        print(f"   outcome: {r['outcome']}, cited out of scope: {r['out_of_scope']}, named only after the answer: {r['mentioned_out_of_scope']}, "
              f"expected passage was in the context: {r['expected_in_context']}")
    print()

show_failures("A no filter, answered from the wrong country or period",
              [r for r in scored if r["pipeline"] == "A no filter" and r["outcome"] == "wrong_source"])
show_failures("A20 no filter, answered from the wrong country or period",
              [r for r in scored if r["pipeline"] == "A20 no filter" and r["outcome"] == "wrong_source"], limit=20)
show_failures("every pipeline, wrong for another reason",
              [r for r in scored if r["outcome"] == "wrong_other"], limit=20)
show_failures("every pipeline, an out-of-scope document is named only after the answer (not counted as a citation)",
              [r for r in scored if r["mentioned_out_of_scope"] and not r["out_of_scope"]], limit=20)
show_failures("B governed, everything that is not correct",
              [r for r in scored if r["pipeline"] == "B governed" and r["outcome"] not in ("correct", "correct_refusal")], limit=20)
"""

NB04_JUDGE_MD = r"""
## 5. A second opinion: an LLM judge

The deterministic checks cannot read. A judge model reads every answer against the reference answer and says CORRECT or INCORRECT with a reason. It is a different model family from the one that wrote the answers.

**How the judge runs here, and why.** The first version used the built-in `Correctness` judge inside `mlflow.genai.evaluate`. On Free Edition it was rate limited: for pipeline B, 15 of 69 judge calls failed, and a mean was still reported (0.63, against 0.957 from the deterministic checks on the same answers). A score with a fifth of its inputs missing is not a score. So the judge runs as **batch inference with `ai_query`**, the same way the answers were generated, with a second pass for any row that fails. MLflow then records all three checks per answer, so the two pipelines can be compared row by row in the MLflow UI.

In production I would use the built-in judges directly (`Correctness`, `RetrievalGroundedness`) and keep the deterministic checks next to them. `RUN_BUILT_IN_JUDGE` turns that path on.

The judge is not the truth either. The cell prints every answer where the judge and the deterministic check disagree, with the judge's reason.
"""

NB04_JUDGE = r"""
JUDGE_RULES = (
    "You are grading an answer that a bank's policy assistant gave to a contact centre agent.\n"
    "Compare the assistant's answer with the reference answer.\n\n"
    "CORRECT: the answer states the same facts as the reference (the same figure, limit, deadline, yes or no). "
    "Different wording, a citation, or extra detail that does not contradict the reference is fine. "
    "If the reference says the question is not covered, the answer is CORRECT only when the assistant declines to answer.\n"
    "INCORRECT: the answer gives a different figure or rule, leaves out the fact that was asked for, declines although the "
    "reference has an answer, or answers although the reference says it is not covered.\n\n"
    "Reply with the single word CORRECT or INCORRECT on the first line, then one short sentence with the reason.\n"
)

def judge_prompt(r):
    return (JUDGE_RULES + f"\nQuestion: {r['question']}\nAgent country: {r['country']}\nDate: {r['as_of']}\n"
            f"Reference answer: {r['expected_answer']}\nAssistant's answer: {r['answer']}\n")

judge_prompts = {(r["pipeline"], r["question_id"]): judge_prompt(r) for r in scored}
started = time.time()
if REUSE_SAVED_ANSWERS:
    # The answers are the saved ones, so the saved verdicts are verdicts on exactly these answers.
    print("REUSE_SAVED_ANSWERS: no judge call. Reading", f"{FQ}.judge_outputs")
else:
    (spark.createDataFrame([(k[0], k[1], v) for k, v in judge_prompts.items()], "pipeline string, question_id string, prompt string")
     .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{FQ}.judge_prompts"))
    # The judge is a reasoning model. It needs room to think before it writes: with a small max_tokens it returns nothing.
    spark.sql(f'''
    CREATE OR REPLACE TABLE {FQ}.judge_outputs AS
    SELECT pipeline, question_id,
           ai_query('{JUDGE_MODEL}', prompt,
                    modelParameters => named_struct('max_tokens', 2000, 'temperature', 0.0),
                    failOnError => false) AS response
    FROM {FQ}.judge_prompts
    ''')
raw = {(r["pipeline"], r["question_id"]): (r["text"], r["error"]) for r in spark.sql(
    f"SELECT pipeline, question_id, response.result AS text, response.errorMessage AS error FROM {FQ}.judge_outputs").collect()}
print(f"{len(raw)} judge calls in {int(time.time() - started)}s")
print("first raw judge response:", repr(next(iter(raw.values()))[0])[:300])

VERDICT = re.compile(r"\b(INCORRECT|CORRECT)\b")

def verdict_of(text):
    # The verdict is the first word. If the model wrote something before it, take the last verdict word it wrote.
    text = (text or "").strip()
    found = VERDICT.findall(text)
    if not found:
        return None
    head = text.split()[0].strip(".:,*#")
    return head if head in ("CORRECT", "INCORRECT") else found[-1]

verdicts, reasons, judge_errors = {}, {}, {}
for key, (text, error) in raw.items():
    verdicts[key], reasons[key] = verdict_of(text), " ".join((text or "").split())[:300]
    if error:
        judge_errors[key] = error[:200]
first_pass_unjudged = [k for k, v in verdicts.items() if v is None]
print(f"not judged in the batch: {len(first_pass_unjudged)}")
for k in first_pass_unjudged[:3]:
    print("   ", k, judge_errors.get(k) or repr(raw[k][0])[:160])

for key in first_pass_unjudged:                       # second chance, one call at a time
    for attempt in range(3):
        try:
            text = chat(JUDGE_MODEL, judge_prompts[key], 2000)
            verdicts[key], reasons[key] = verdict_of(text), " ".join(text.split())[:300]
            if verdicts[key]:
                break
        except Exception as ex:
            judge_errors[key] = f"{type(ex).__name__}: {str(ex)[:200]}"
        time.sleep(5 * (attempt + 1))
not_judged = [k for k, v in verdicts.items() if v is None]
print(f"not judged after the second pass: {len(not_judged)}")

(spark.createDataFrame([(k[0], k[1], verdicts[k], reasons[k]) for k in verdicts], "pipeline string, question_id string, verdict string, reason string")
 .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{FQ}.answer_judgements"))
spark.sql(f"COMMENT ON TABLE {FQ}.answer_judgements IS 'Verdict and reason of the LLM judge for every answer of every pipeline.'")

def passed(r):
    return r["outcome"] in ("correct", "correct_refusal")

judge_summary = {}
print()
print(f"{'pipeline':<16}{'judged':>8}{'judge says correct':>20}{'checks say correct':>20}{'both agree':>12}")
for name in PIPELINES:
    rows = [r for r in scored if r["pipeline"] == name]
    judged_rows = [r for r in rows if verdicts[(name, r["question_id"])]]
    judge_ok = sum(1 for r in judged_rows if verdicts[(name, r["question_id"])] == "CORRECT")
    agree = sum(1 for r in judged_rows if (verdicts[(name, r["question_id"])] == "CORRECT") == passed(r))
    judge_summary[name] = dict(answers=len(rows), judged=len(judged_rows), judge_correct=judge_ok,
                               checks_correct=sum(1 for r in rows if passed(r)), agree=agree)
    print(f"{name:<16}{len(judged_rows):>8}{judge_ok:>20}{judge_summary[name]['checks_correct']:>20}{agree:>12}")

disagreements = [r for r in scored if verdicts[(r["pipeline"], r["question_id"])]
                 and (verdicts[(r["pipeline"], r["question_id"])] == "CORRECT") != passed(r)]
print()
print(f"=== judge and deterministic check disagree: {len(disagreements)} ===")
for r in disagreements[:14]:
    key = (r["pipeline"], r["question_id"])
    print(f"{r['pipeline']} {r['question_id']} [{r['category']}] check: {r['outcome']}, judge: {verdicts[key]}")
    print(f"   expected: {r['expected_answer'][:140]}")
    print(f"   answered: {' '.join(r['answer'].split())[:200]}")
    print(f"   judge:    {reasons[key][:220]}")
"""

NB04_MLFLOW_MD = r"""
## 6. Record the evaluation in MLflow

One MLflow run per pipeline, one row per answer, three checks per row. This is what makes the next change to the prompt, the model or the retrieval comparable with today: the same 69 questions, the same checks, a new run.
"""

NB04_MLFLOW = r"""
import os
import traceback

import mlflow
from mlflow.genai.scorers import scorer

RUN_BUILT_IN_JUDGE = False        # see the note above: rate limited on Free Edition
os.environ["MLFLOW_GENAI_EVAL_MAX_WORKERS"] = "4"
by_key = {(r["pipeline"], r["question_id"]): r for r in scored}

@scorer
def deterministic_check(inputs, outputs) -> bool:
    return passed(by_key[(inputs["pipeline"], inputs["question_id"])])

@scorer
def no_out_of_scope_citation(inputs, outputs) -> bool:
    return not by_key[(inputs["pipeline"], inputs["question_id"])]["out_of_scope"]

@scorer
def judge_correct(inputs, outputs) -> bool:
    return verdicts.get((inputs["pipeline"], inputs["question_id"])) == "CORRECT"

mlflow_summary = {}
try:
    user = spark.sql("SELECT current_user()").first()[0]
    mlflow.set_experiment(f"/Users/{user}/bricksterbank_support/assistant_evaluation")
    scorers = [deterministic_check, no_out_of_scope_citation, judge_correct]
    if RUN_BUILT_IN_JUDGE:
        from mlflow.genai.scorers import Correctness
        scorers.append(Correctness(model=f"databricks:/{JUDGE_MODEL}"))
    for name in PIPELINES:
        records = [dict(inputs={"pipeline": name, "question_id": r["question_id"], "question": r["question"],
                                "country": r["country"], "as_of": r["as_of"]},
                        outputs=r["answer"],
                        expectations={"expected_response": r["expected_answer"]})
                   for r in scored if r["pipeline"] == name]
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"answer_model": ANSWER_MODEL, "judge_model": JUDGE_MODEL, "k": PIPELINES[name]["k"], "rescored_saved_answers": REUSE_SAVED_ANSWERS, "retrieval": json.dumps(PIPELINES[name])})
            result = mlflow.genai.evaluate(data=records, scorers=scorers)
        mlflow_summary[name] = {k: round(float(v), 3) for k, v in (getattr(result, "metrics", None) or {}).items()}
        print(name, json.dumps(mlflow_summary[name]))
except Exception as ex:
    print("MLflow logging did not run on this workspace:", type(ex).__name__, str(ex)[:600])
    print(traceback.format_exc()[-1500:])
"""

NB04_SUMMARY = r"""
print("RESULT_JSON:" + json.dumps({"reused_saved_answers": REUSE_SAVED_ANSWERS, "summary": summary, "judge": judge_summary, "mlflow": mlflow_summary,
                                   "judge_not_judged": len(not_judged), "judge_unjudged_in_batch": len(first_pass_unjudged),
                                   "disagreements": [[r["pipeline"], r["question_id"], r["outcome"], verdicts[(r["pipeline"], r["question_id"])]]
                                                     for r in disagreements],
                                   "failed_generations": len(failed), "failed_in_batch": len(first_pass_failed),
                                   "b_not_correct": [[r["question_id"], r["category"], r["outcome"], r["expected_in_context"]]
                                                     for r in scored if r["pipeline"] == "B governed" and r["outcome"] not in ("correct", "correct_refusal")]}))
"""

NB04_ASK_MD = r"""
## 7. Try it

`ask()` is the whole assistant in one function: the agent's question, their country, and optionally a date. This is the cell to run live. A chat screen for agents is a thin layer over this function and is proposed, not built.
"""

NB04_ASK = r"""
def ask(question, country, as_of=TODAY):
    t0 = time.time()
    passages = search(question, country=country, as_of=as_of, k=K, use_purpose_index=USE_PURPOSE_INDEX)
    t1 = time.time()
    answer = chat(ANSWER_MODEL, build_prompt(question, country, as_of, passages), 300)
    t2 = time.time()
    print(f"Agent in {country}, date {as_of}: {question}")
    print(f"  {answer}")
    cited = set(DOC_ID.findall(answer))
    for p in passages:
        if p["doc_id"] in cited:
            print(f"  source: {p['doc_id']}, {p['section_title']}, version {p['version']}, in force from {docs[p['doc_id']]['effective_from']}")
    print(f"  search {int((t1 - t0) * 1000)} ms, answer {int((t2 - t1) * 1000)} ms")
    print()
    return answer

DISPUTE = "A customer wants to dispute a card payment to a retailer. How long after the transaction can they still raise it?"
ask(DISPUTE, "UK")                                   # the version in force today
ask(DISPUTE, "UK", as_of="2025-03-01")               # the same question about a transaction last year
ask(DISPUTE, "ES")                                   # the same question from Madrid
ask("What does it cost to send a SWIFT payment from online banking?", "UK")   # a cheaper fee is already published for February
_ = ask("What interest rate do we charge on an arranged overdraft?", "ES")    # there is no overdraft policy for Spain
"""
