# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Answers with citations, refusals, and an honest scorecard
# MAGIC
# MAGIC **BricksterBank contact centre assistant, step 4 of 4.** An agent asks a question on a live call. The assistant answers from the policy that applies to that agent today, cites it, and says so when the library has no answer.
# MAGIC
# MAGIC Three pipelines answer all 69 evaluation questions. **Everything is identical except retrieval**: same model, same prompt.
# MAGIC
# MAGIC | Pipeline | Retrieval | Passages | The model is told the agent's country and the date |
# MAGIC |---|---|---|---|
# MAGIC | A, no filter | Hybrid search over the whole library | 5 | Yes, and it is told to ignore passages that do not apply |
# MAGIC | A20, no filter | The same search | 20 | Yes, the same rule |
# MAGIC | B, governed | Hybrid search, filtered to the agent's country and to the policy version in force | 5 | Yes |
# MAGIC
# MAGIC Pipeline A is "let the model sort it out": it sees the validity dates of every passage and has an explicit rule. If prompting were enough, A would match B.
# MAGIC
# MAGIC **Why A20 exists.** With 5 passages and no filter the answer section reaches the model for only 47 of 60 questions, so most of A's refusals are a retrieval miss and not a failure of the model. The obvious objection is "give it more passages". A20 does that. If it closes the gap, the case for the filter is weaker than this notebook first claimed, and the result will say so. What to watch is not only how many answers are correct but how many come from a source that does not apply: more passages also means more passages from other countries and other periods.
# MAGIC
# MAGIC **How answers are scored**
# MAGIC
# MAGIC 1. **Deterministic checks**, no model involved: is the cited document the one in force for this agent, does the answer state the expected value, did it refuse when it should.
# MAGIC 2. **An LLM judge** reads the answer against the expected answer. It uses a different model family from the one that wrote the answer. Both results are recorded in MLflow.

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

# DBTITLE 1,Models, pipelines and data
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

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. The prompt
# MAGIC
# MAGIC Short on purpose. The rules that matter are enforced before the model runs (retrieval) and after it (the checks), not by asking nicely. Each passage carries a label the model has to cite, plus the country and the dates it is in force.

# COMMAND ----------

# DBTITLE 1,Prompt with labelled passages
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

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Retrieve, build prompts, generate
# MAGIC
# MAGIC Retrieval runs from Python. Generation runs as **one SQL statement with `ai_query`** over a Delta table of prompts: the platform handles batching, parallelism and retries, and the prompts and answers stay in governed tables where they can be audited.

# COMMAND ----------

# DBTITLE 1,Retrieve and write the prompts to Delta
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

# COMMAND ----------

# DBTITLE 1,Generate every answer with ai_query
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

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Deterministic checks
# MAGIC
# MAGIC No model grades these. An answer to an answerable question lands in exactly one of four outcomes:
# MAGIC
# MAGIC | Outcome | Meaning |
# MAGIC |---|---|
# MAGIC | `correct` | Cites the policy document in force for this agent, and states the expected value |
# MAGIC | `wrong_source` | Cites a document for **another country or another period**. The answer looks authoritative and is wrong |
# MAGIC | `wrong_other` | Anything else: no citation, wrong section's value, missing value |
# MAGIC | `false_refusal` | Said NOT_COVERED although the library has the answer |
# MAGIC
# MAGIC For the 9 questions with no answer in the library, the outcome is `correct_refusal` or `invented_answer`.
# MAGIC
# MAGIC Limit of this check: 18 of the 60 answerable questions have no single number to look for. For those it only verifies the citation. The judge in the next section reads the content.
# MAGIC
# MAGIC **Two corrections to this check, kept visible.** Both were found by reading the failures in section 4, not from the score.
# MAGIC
# MAGIC 1. The first version required the label exactly as it was given, `[POL-UK-DSP-v2 s2]`, and marked three correct answers of pipeline B as wrong. The model had cited the rule, `[POL-UK-FRD-v1 s2.1]`. A citation is now a document id, and the exact-label rate is reported separately, because a free-text citation format is a request, not a contract.
# MAGIC 2. The second version counted every document id anywhere in the text. With 20 unfiltered passages the model sometimes gives the right figure from the right version and then adds a paragraph such as "v2 is not yet in force". That was scored as citing v2. The answer proper is now the first paragraph. Document ids in later paragraphs are mentions: they do not decide the outcome and are counted on their own line.
# MAGIC
# MAGIC The second rule is a heuristic on free text and can be wrong in the other direction: a model that hides its real source in a second paragraph would pass. Two guards: if the first paragraph cites nothing, the whole text is checked, and section 4 prints every answer the two rules score differently, in full. The real fix is structured output with a citation field.

# COMMAND ----------

# DBTITLE 1,Value checks shared with the corpus tests
def parse_front_matter(md):
    """Split a policy file into its metadata block and its body."""
    meta = {}
    m = re.match(r"^---\n(.*?)\n---\n", md, re.S)
    if not m:
        return meta, md
    for line in m.group(1).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    return meta, md[m.end():]


def chunk_markdown(md, max_words=220):
    """Structure-aware chunking: one chunk per '## ' section. Every chunk is prefixed with
    the document title and the section heading, so that it still makes sense on its own.
    A section longer than max_words is split on paragraph boundaries.

    Self-contained on purpose (imports inside): it runs as a Spark UDF on the workers.
    """
    import re as _re
    m = _re.match(r"^---\n.*?\n---\n", md, _re.S)
    body = md[m.end():] if m else md
    title, sections = "", []
    for line in body.splitlines():
        if line.startswith("# ") and not title:
            title = line[2:].strip()
        elif line.startswith("## "):
            sections.append([line[3:].strip(), []])
        elif sections:
            sections[-1][1].append(line)
        elif line.strip():
            sections.append(["Overview", [line]])
    chunks = []
    for index, (heading, lines) in enumerate(sections, 1):
        lead = _re.match(r"^(\d+)\.", heading)
        section_no = int(lead.group(1)) if lead else index
        paragraphs = [p.strip() for p in _re.split(r"\n\s*\n", "\n".join(lines)) if p.strip()]
        parts, current, words = [], [], 0
        for p in paragraphs:
            n = len(p.split())
            if current and words + n > max_words:
                parts.append(current)
                current, words = [], 0
            current.append(p)
            words += n
        if current:
            parts.append(current)
        for part_no, part in enumerate(parts, 1):
            chunks.append({"section_no": section_no, "part_no": part_no, "section_title": heading,
                           "text": "%s > %s\n\n%s" % (title, heading, "\n\n".join(part))})
    return chunks


_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers_in(text):
    """Every number in a text as a float: '25,000' -> 25000.0 and '1.50' -> 1.5."""
    found = set()
    for m in _NUMBER.finditer(text):
        try:
            found.add(float(m.group(0).rstrip(",").replace(",", "")))
        except ValueError:
            pass
    return found


def contains_value(answer, value):
    """Deterministic check that an answer states an expected value. Numbers are compared
    as numbers, so '£7.5' matches '7.50' while '100' does not match '10'."""
    value = value.strip()
    if _NUMBER.fullmatch(value):
        return float(value.replace(",", "")) in numbers_in(answer)
    return value.lower() in answer.lower()

# COMMAND ----------

# DBTITLE 1,Score every answer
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

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Read the failures
# MAGIC
# MAGIC A score is a summary. These are the answers behind it: every wrong-source answer of pipelines A and A20, and everything pipeline B did not get right.

# COMMAND ----------

# DBTITLE 1,The failures, in full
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

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. A second opinion: an LLM judge
# MAGIC
# MAGIC The deterministic checks cannot read. A judge model reads every answer against the reference answer and says CORRECT or INCORRECT with a reason. It is a different model family from the one that wrote the answers.
# MAGIC
# MAGIC **How the judge runs here, and why.** The first version used the built-in `Correctness` judge inside `mlflow.genai.evaluate`. On Free Edition it was rate limited: for pipeline B, 15 of 69 judge calls failed, and a mean was still reported (0.63, against 0.957 from the deterministic checks on the same answers). A score with a fifth of its inputs missing is not a score. So the judge runs as **batch inference with `ai_query`**, the same way the answers were generated, with a second pass for any row that fails. MLflow then records all three checks per answer, so the two pipelines can be compared row by row in the MLflow UI.
# MAGIC
# MAGIC In production I would use the built-in judges directly (`Correctness`, `RetrievalGroundedness`) and keep the deterministic checks next to them. `RUN_BUILT_IN_JUDGE` turns that path on.
# MAGIC
# MAGIC The judge is not the truth either. The cell prints every answer where the judge and the deterministic check disagree, with the judge's reason.

# COMMAND ----------

# DBTITLE 1,Judge every answer with ai_query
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

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Record the evaluation in MLflow
# MAGIC
# MAGIC One MLflow run per pipeline, one row per answer, three checks per row. This is what makes the next change to the prompt, the model or the retrieval comparable with today: the same 69 questions, the same checks, a new run.

# COMMAND ----------

# DBTITLE 1,One MLflow run per pipeline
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

# COMMAND ----------

# DBTITLE 1,Summary
print("RESULT_JSON:" + json.dumps({"reused_saved_answers": REUSE_SAVED_ANSWERS, "summary": summary, "judge": judge_summary, "mlflow": mlflow_summary,
                                   "judge_not_judged": len(not_judged), "judge_unjudged_in_batch": len(first_pass_unjudged),
                                   "disagreements": [[r["pipeline"], r["question_id"], r["outcome"], verdicts[(r["pipeline"], r["question_id"])]]
                                                     for r in disagreements],
                                   "failed_generations": len(failed), "failed_in_batch": len(first_pass_failed),
                                   "b_not_correct": [[r["question_id"], r["category"], r["outcome"], r["expected_in_context"]]
                                                     for r in scored if r["pipeline"] == "B governed" and r["outcome"] not in ("correct", "correct_refusal")]}))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Try it
# MAGIC
# MAGIC `ask()` is the whole assistant in one function: the agent's question, their country, and optionally a date. This is the cell to run live. A chat screen for agents is a thin layer over this function and is proposed, not built.

# COMMAND ----------

# DBTITLE 1,ask(): the assistant in one function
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
