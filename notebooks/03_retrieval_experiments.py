# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Which retrieval design? Decided by measurement
# MAGIC
# MAGIC **BricksterBank contact centre assistant, step 3 of 4.** The assistant is only as good as the passages it is handed. This notebook runs every evaluation question through nine retrieval designs and lets the numbers pick one. Designs 1 to 8 search the original index. Design 9 is the chosen design on a second index, built to test a fix for the weakness found in the first run.
# MAGIC
# MAGIC **What is measured, for the 60 answerable questions:**
# MAGIC
# MAGIC | Metric | Meaning |
# MAGIC |---|---|
# MAGIC | `hit_at_1`, `hit_at_3`, `hit_at_5` | The section that holds the answer is in the top 1, 3 or 5 results |
# MAGIC | `mrr` | Mean reciprocal rank of that section |
# MAGIC | `top1_wrong_version` | The first result is the **right policy in the wrong version**: superseded or not yet in force |
# MAGIC | `top1_wrong_country` | The first result is the **same policy for another country** |
# MAGIC | `in_scope_share` | Share of the returned passages that apply to this agent today. Everything else is noise the model has to resist |
# MAGIC
# MAGIC The two `top1_wrong_*` columns are the dangerous ones. A missing passage makes the assistant say "I do not know". A wrong-version passage makes it state last year's number with a citation.

# COMMAND ----------

# DBTITLE 1,Install the search SDK
# MAGIC %pip install -q databricks-ai-search
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Connect to the index and define the search function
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

# COMMAND ----------

# DBTITLE 1,Evaluation questions and the nine designs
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

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Run every question through every design
# MAGIC
# MAGIC Variant 3 is the shortcut most prototypes take: no filter, the agent's country and the date are simply written into the query text and the search is trusted to cope. It is here to be measured, not assumed.

# COMMAND ----------

# DBTITLE 1,Run all searches and keep every result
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

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. The scoreboard
# MAGIC
# MAGIC Plain SQL over two Delta tables, so that anyone can check the arithmetic or add a metric.

# COMMAND ----------

# DBTITLE 1,Metrics per design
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

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Where each design breaks
# MAGIC
# MAGIC Hit at 1 by question type. The trap categories are the ones built to catch a specific failure.

# COMMAND ----------

# DBTITLE 1,Hit at 1 by question type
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

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. The decision, and what is still wrong
# MAGIC
# MAGIC The rule is fixed before looking: the best hit at 1, then hit at 3, then the design with fewer moving parts. Then the questions the winner still gets wrong are listed, because that list is the backlog.

# COMMAND ----------

# DBTITLE 1,Pick the design and list its misses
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
