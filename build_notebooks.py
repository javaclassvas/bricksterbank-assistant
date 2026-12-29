"""Assemble the Databricks notebooks from the locally tested modules.

bb_corpus.py is the single source of truth and is covered by tests/. This script
inlines it into the notebook, so that the notebook runs on its own with Run all.

    python3 build_notebooks.py
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))


def corpus_cells():
    """Split bb_corpus.py on its '# === CELL: title ===' markers."""
    src = open(os.path.join(HERE, "bb_corpus.py"), encoding="utf-8").read()
    parts = re.split(r"^# === CELL: (.+?) ===\n", src, flags=re.M)
    return [(parts[i], parts[i + 1].strip("\n")) for i in range(1, len(parts), 2)]


def notebook(cells):
    out = ["# Databricks notebook source"]
    for i, cell in enumerate(cells):
        if i:
            out += ["", "# COMMAND ----------", ""]
        if cell[0] == "md":
            out += ["# MAGIC %md"] + ["# MAGIC " + line if line else "# MAGIC" for line in cell[1].strip("\n").split("\n")]
        elif cell[0] == "magic":     # a cell that starts with a % command, e.g. %pip
            out += ["# DBTITLE 1," + cell[1]] + ["# MAGIC " + line for line in cell[2].strip("\n").split("\n")]
        else:
            out += ["# DBTITLE 1," + cell[1], cell[2].strip("\n")]
    return "\n".join(out) + "\n"


NB01_INTRO = """
# 01 · Policy library, validity intervals and evaluation set

**BricksterBank contact centre assistant, step 1 of 4.** This notebook builds the data the assistant answers from, and the questions it is measured against.

| Step | What happens | Output |
|---|---|---|
| Generate | A synthetic policy library with the same problems as a real SharePoint library | Markdown files in a Unity Catalog volume |
| Bronze | Files are read as they are | `bronze_policy_files` |
| Silver | Metadata is parsed, and the validity interval of every version is derived | `silver_policy_docs` |
| Chunks | Section-aware chunks that carry country and validity | `policy_chunks` (source of the search index), `policy_chunks_purpose` (a chunking experiment) |
| Evaluate | Questions with ground truth that is correct by construction | `eval_questions` |

**Why synthetic, and why these traps.** The assistant will be judged on the cases where naive retrieval gives a confident wrong answer, so the library is built to contain them:

- **Superseded versions** that are still in the library and give a different number.
- **Upcoming versions** that are already published but not yet in force. "Take the newest" is wrong.
- **Country variants** of the same policy with different numbers. The agent does not say which country they are in.
- **Look-alike values** inside one document (Standard, Plus, Premier).
- **Group policies** that apply in every country.
- **Questions with no answer**, including policies that exist in another country only.

All content is invented for this exercise. It is not real bank policy.
"""

NB01_CONFIG = '''
CATALOG = "workspace"
SCHEMA = "bricksterbank_support"
VOLUME = "policy_landing"

FQ = f"{CATALOG}.{SCHEMA}"
LANDING = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}/policies"   # stands in for the SharePoint library

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {FQ}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {FQ}.{VOLUME}")
print("schema:", FQ)
print("landing zone:", LANDING)
'''

NB01_LANDING = '''
import os
import shutil

DOCS = build_documents()

shutil.rmtree(LANDING, ignore_errors=True)   # full rebuild, so that Run all is repeatable
for d in DOCS:
    folder = f"{LANDING}/{d['country']}"
    os.makedirs(folder, exist_ok=True)
    with open(f"{folder}/{d['doc_id']}.md", "w", encoding="utf-8") as f:
        f.write(d["markdown"])

print(f"wrote {len(DOCS)} policy files to {LANDING}")
print()
print(DOCS[0]["markdown"])
'''

NB01_BRONZE = '''
from pyspark.sql import functions as F, Window

bronze = (
    spark.read.format("binaryFile")
    .option("recursiveFileLookup", "true")
    .option("pathGlobFilter", "*.md")
    .load(LANDING)
    .select(
        F.col("path").alias("source_path"),
        F.col("modificationTime").alias("file_modified_at"),
        F.col("length").alias("size_bytes"),
        F.decode(F.col("content"), "UTF-8").alias("content"),
    )
    .withColumn("ingested_at", F.current_timestamp())
)
bronze.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{FQ}.bronze_policy_files")
spark.sql(f"COMMENT ON TABLE {FQ}.bronze_policy_files IS 'Policy files exactly as landed from the document library. One row per file.'")
print("bronze rows:", spark.table(f"{FQ}.bronze_policy_files").count())
'''

NB01_SILVER_MD = """
### Silver: a document does not know that it has been superseded

The file carries `effective_from` only. Nobody edits version 1 when version 2 is published, so the end of a version's life has to be **derived**: it is the `effective_from` of the next version of the same policy. This is a type 2 history built with one window function.

`status_today` is for reporting only. Retrieval never filters on it, because a stored flag goes stale at midnight on the day a new version takes effect. Retrieval filters on the two dates instead.
"""

NB01_SILVER = '''
# Rough edge, kept visible. The first version of this cell read a front matter field with
#     (?m)^version:[ \\t]*(.*)$
# and the cast to int failed with CAST_INVALID_INPUT: the captured value was "1" plus the
# rest of the file, not the rest of the line. The probe below runs that same pattern on this
# runtime three ways, so the behaviour is on record and not just in my notes. The pattern in
# use now names the line end explicitly and does not depend on how "." and "$" are treated.
OLD_PATTERN = r"(?m)^version:[ \\t]*(.*)$"
bronze_t = spark.table(f"{FQ}.bronze_policy_files")
on_literal = spark.sql("SELECT regexp_extract(concat('version: 1', chr(10), 'x: 2'), '(?m)^version:[ ]*(.*)$', 1) AS r").first()["r"]
on_column = bronze_t.select(F.max(F.length(F.regexp_extract("content", OLD_PATTERN, 1))).alias("n")).first()["n"]
on_column_no_anchor = bronze_t.select(F.max(F.length(F.regexp_extract("content", OLD_PATTERN[:-1], 1))).alias("n")).first()["n"]
print("old pattern on a SQL literal captures:", repr(on_literal))
print("old pattern on the table column, longest capture:", on_column, "characters")
print("same without the trailing $, longest capture:", on_column_no_anchor, "characters")

def front_matter(field):
    return F.regexp_extract("content", rf"(?m)^{field}:[ \\t]*([^\\r\\n]*)", 1)

by_policy = Window.partitionBy("policy_id").orderBy("version")

silver = (
    spark.table(f"{FQ}.bronze_policy_files")
    .select(
        front_matter("doc_id").alias("doc_id"),
        front_matter("policy_id").alias("policy_id"),
        front_matter("title").alias("title"),
        front_matter("country").alias("country"),
        front_matter("product").alias("product"),
        front_matter("owner").alias("owner"),
        front_matter("version").cast("int").alias("version"),
        F.to_date(front_matter("effective_from")).alias("effective_from"),
        "source_path",
        "content",
    )
    .withColumn("effective_to", F.coalesce(F.lead("effective_from").over(by_policy), F.to_date(F.lit(OPEN_END))))
    .withColumn(
        "status_today",
        F.when(F.col("effective_from") > F.to_date(F.lit(AS_OF)), "upcoming")
        .when(F.col("effective_to") <= F.to_date(F.lit(AS_OF)), "superseded")
        .otherwise("current"),
    )
)
silver.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{FQ}.silver_policy_docs")
spark.sql(f"COMMENT ON TABLE {FQ}.silver_policy_docs IS 'One row per policy version with its derived validity interval [effective_from, effective_to).'")

display(
    spark.table(f"{FQ}.silver_policy_docs")
    .groupBy("country").pivot("status_today", ["current", "superseded", "upcoming"]).count()
    .orderBy("country")
)
display(
    spark.table(f"{FQ}.silver_policy_docs")
    .where("policy_id IN ('POL-UK-DSP', 'POL-UK-TRF')")
    .select("doc_id", "version", "effective_from", "effective_to", "status_today")
    .orderBy("policy_id", "version")
)
'''

NB01_CHUNKS_MD = """
### Chunks: split on structure, keep the governance metadata

Policies are written in numbered sections, and an answer cites a section. So the chunk is the section, prefixed with the document title and the heading so that it still makes sense on its own. Every chunk carries `country` and the validity interval as integers (`yyyymmdd`), which is what the search index filters on.
"""

NB01_CHUNKS = '''
chunk_type = "array<struct<section_no:int,part_no:int,section_title:string,text:string>>"
chunk_udf = F.udf(
    lambda md: [(c["section_no"], c["part_no"], c["section_title"], c["text"]) for c in chunk_markdown(md)],
    chunk_type,
)

chunks = (
    spark.table(f"{FQ}.silver_policy_docs")
    .withColumn("c", F.explode(chunk_udf("content")))
    .select(
        F.format_string("%s#s%dp%d", "doc_id", "c.section_no", "c.part_no").alias("chunk_id"),
        "doc_id", "policy_id", "title", "country", "product", "version",
        "effective_from", "effective_to",
        F.date_format("effective_from", "yyyyMMdd").cast("int").alias("valid_from"),
        F.date_format("effective_to", "yyyyMMdd").cast("int").alias("valid_to"),
        F.col("c.section_no").alias("section_no"),
        F.col("c.section_title").alias("section_title"),
        F.col("c.text").alias("text"),
        "source_path",
    )
)
chunks.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{FQ}.policy_chunks")
# The search index syncs from this table incrementally, which needs row-level change data.
spark.sql(f"ALTER TABLE {FQ}.policy_chunks SET TBLPROPERTIES (delta.enableRowTracking = true)")
spark.sql(f"COMMENT ON TABLE {FQ}.policy_chunks IS 'Section-level chunks of every policy version, with country and validity interval. Source table of the search index.'")

print("chunks:", spark.table(f"{FQ}.policy_chunks").count())
display(spark.table(f"{FQ}.policy_chunks").where("doc_id = 'POL-UK-DSP-v2'").select("chunk_id", "country", "valid_from", "valid_to", "text").orderBy("chunk_id"))
'''

NB01_PURPOSE_MD = """
### A second chunk table: the Purpose sentence folded into every chunk

Notebook 03 found one weakness in the chosen design: for 15 of 60 questions the answer section is not ranked first, and in 14 of them the section ranked above it is another section of the right document, most often "1. Purpose". The Purpose section repeats the topic words and holds no rule.

The candidate fix is a chunking change, so it gets its own table and its own index and is measured against the original: the Purpose sentence becomes a line in the header of every other chunk, and the Purpose section is no longer a chunk of its own. No text is lost. `chunk_id` is unchanged, so the same evaluation set scores both.
"""

NB01_PURPOSE = r'''
spark.sql(f"""
CREATE OR REPLACE TABLE {FQ}.policy_chunks_purpose AS
WITH purpose AS (
  SELECT doc_id, substring(text, instr(text, '\n\n') + 2) AS purpose
  FROM {FQ}.policy_chunks WHERE section_no = 1
)
SELECT c.* EXCEPT (text),
       concat(substring(c.text, 1, instr(c.text, '\n\n') - 1), '\nPurpose: ', p.purpose,
              substring(c.text, instr(c.text, '\n\n'))) AS text
FROM {FQ}.policy_chunks c JOIN purpose p USING (doc_id)
WHERE c.section_no <> 1
""")
spark.sql(f"ALTER TABLE {FQ}.policy_chunks_purpose SET TBLPROPERTIES (delta.enableRowTracking = true)")
spark.sql(f"COMMENT ON TABLE {FQ}.policy_chunks_purpose IS 'Chunking experiment: the Purpose sentence of each policy is folded into the header of every other chunk, and the Purpose section is not a chunk of its own. Same chunk_id as policy_chunks.'")

print("chunks:", spark.table(f"{FQ}.policy_chunks_purpose").count())
print(spark.table(f"{FQ}.policy_chunks_purpose").where("chunk_id = 'POL-UK-DSP-v2#s2p1'").first()["text"][:420])
'''

NB01_EVAL_MD = """
### Evaluation set: ground truth that is correct by construction

The expected answers are rendered from the same fact tables as the documents, so they cannot drift from the library. Each question records the agent's country and an as-of date, the document and section that hold the answer, and the values a correct answer has to state.
"""

NB01_EVAL = '''
EVAL = build_eval_set()

eval_columns = ["question_id", "category", "country", "as_of", "question", "answerable",
                "expected_doc_id", "expected_policy_id", "expected_chunk_id", "expected_answer", "key_values"]
eval_schema = ("question_id string, category string, country string, as_of string, question string, answerable boolean, "
               "expected_doc_id string, expected_policy_id string, expected_chunk_id string, expected_answer string, "
               "key_values array<string>")

(spark.createDataFrame([tuple(r[c] for c in eval_columns) for r in EVAL], schema=eval_schema)
 .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{FQ}.eval_questions"))
spark.sql(f"COMMENT ON TABLE {FQ}.eval_questions IS 'Evaluation questions with the agent context (country, as-of date) and ground truth derived from the policy fact tables.'")

display(spark.table(f"{FQ}.eval_questions").groupBy("category", "answerable").count().orderBy("category"))
display(spark.table(f"{FQ}.eval_questions").where("question_id IN ('Q023', 'Q034', 'Q057', 'Q061')"))
'''

NB01_CHECKS_MD = """
### Checks

The pipeline derived the validity intervals with a window function. The generator knows which version is really in force. The two must agree before anything is indexed.
"""

NB01_CHECKS = '''
docs_t = spark.table(f"{FQ}.silver_policy_docs")
chunks_t = spark.table(f"{FQ}.policy_chunks")
purpose_t = spark.table(f"{FQ}.policy_chunks_purpose")
eval_t = spark.table(f"{FQ}.eval_questions")

as_of_date = f"DATE'{AS_OF}'"
in_force = {r["policy_id"]: r["doc_id"] for r in
            docs_t.where(f"effective_from <= {as_of_date} AND effective_to > {as_of_date}").select("policy_id", "doc_id").collect()}
expected_in_force = {policy_id_of(t, c): "%s-v%d" % (policy_id_of(t, c), version_valid_on(t, c))
                     for t, spec in TOPICS.items() for c in spec["countries"]}

n_docs, n_chunks = docs_t.count(), chunks_t.count()
bad_front_matter = docs_t.where(
    "doc_id NOT RLIKE '^POL-[A-Z]+-[A-Z]+-v[0-9]+$' OR country NOT IN ('UK', 'DE', 'ES', 'GLOBAL') "
    "OR version IS NULL OR effective_from IS NULL OR length(title) > 80"
).count()
missing_expected_chunks = (eval_t.where("answerable").join(chunks_t, eval_t.expected_chunk_id == chunks_t.chunk_id, "left_anti").count())
n_purpose = purpose_t.count()
missing_in_purpose = (eval_t.where("answerable").join(purpose_t, eval_t.expected_chunk_id == purpose_t.chunk_id, "left_anti").count())
purpose_not_folded = purpose_t.where("instr(text, 'Purpose: ') = 0").count()
overlaps = spark.sql(f"""
    SELECT count(*) AS n FROM {FQ}.silver_policy_docs a JOIN {FQ}.silver_policy_docs b
      ON a.policy_id = b.policy_id AND a.version < b.version AND a.effective_to > b.effective_from
""").first()["n"]

checks = [
    ("every generated file reached silver", n_docs == len(DOCS), f"{n_docs} of {len(DOCS)}"),
    ("doc_id is unique", docs_t.select("doc_id").distinct().count() == n_docs, f"{n_docs} rows"),
    ("front matter parsed into single-line values", bad_front_matter == 0, f"{bad_front_matter} bad rows"),
    ("six sections per document", n_chunks == n_docs * 6, f"{n_chunks} chunks"),
    ("chunk_id is unique", chunks_t.select("chunk_id").distinct().count() == n_chunks, f"{n_chunks} rows"),
    ("validity intervals of a policy never overlap", overlaps == 0, f"{overlaps} overlaps"),
    ("derived version in force matches the generator", in_force == expected_in_force, f"{len(in_force)} policies in force on {AS_OF}"),
    ("every answerable question points at an existing chunk", missing_expected_chunks == 0, f"{missing_expected_chunks} missing"),
    ("purpose table: five chunks per document, each with the Purpose line", n_purpose == n_docs * 5 and purpose_not_folded == 0, f"{n_purpose} chunks, {purpose_not_folded} without the line"),
    ("purpose table: every answerable question still has its chunk", missing_in_purpose == 0, f"{missing_in_purpose} missing"),
]
display(spark.createDataFrame(checks, "check string, passed boolean, detail string"))

failed = [name for name, ok, _ in checks if not ok]
assert not failed, f"Checks failed: {failed}"
print("All checks passed")
'''


def build_01():
    cells = [("md", NB01_INTRO), ("code", "Configuration: catalog, schema and landing volume", NB01_CONFIG)]
    notes = {
        "Corpus configuration": "## 1. The synthetic policy library\n\nThe library is defined as data: one entry per policy family, with the facts that differ by country and by version. Documents and ground truth are both rendered from these definitions.",
        "Rendering documents from the definitions": None,
        "Evaluation set": None,
        "Chunking and answer checks": None,
    }
    deferred = {}
    for title, code in corpus_cells():
        if title in ("Evaluation set", "Chunking and answer checks"):
            deferred[title] = code
            continue
        if notes.get(title):
            cells.append(("md", notes[title]))
        cells.append(("code", title, code))
    cells += [
        ("md", "## 2. Landing zone\n\nThe files are written to a Unity Catalog volume, one folder per country. In production this is the SharePoint library, ingested with the Lakeflow Connect SharePoint connector."),
        ("code", "Write the policy files to the volume", NB01_LANDING),
        ("md", "## 3. Bronze, silver and chunks"),
        ("code", "Bronze: read the files as they are", NB01_BRONZE),
        ("md", NB01_SILVER_MD),
        ("code", "Silver: parse metadata and derive validity intervals", NB01_SILVER),
        ("md", NB01_CHUNKS_MD),
        ("code", "Chunking function and answer checks", deferred["Chunking and answer checks"]),
        ("code", "Chunks: one row per section", NB01_CHUNKS),
        ("md", NB01_PURPOSE_MD),
        ("code", "Chunks with the Purpose sentence in the header", NB01_PURPOSE),
        ("md", "## 4. Evaluation set\n" + NB01_EVAL_MD),
        ("code", "Evaluation questions as data", deferred["Evaluation set"]),
        ("code", "Write the evaluation set", NB01_EVAL),
        ("md", "## 5. Checks\n" + NB01_CHECKS_MD),
        ("code", "Validate the pipeline against the generator", NB01_CHECKS),
    ]
    return notebook(cells)


# --------------------------------------------------------------------------------------
# Notebook 02: the search index
# --------------------------------------------------------------------------------------

PIP_SEARCH = """%pip install -q databricks-ai-search
dbutils.library.restartPython()"""

NB02_INTRO = """
# 02 · Search index over the policy chunks

**BricksterBank contact centre assistant, step 2 of 4.** This notebook turns `policy_chunks` into a governed search index.

| Choice | What | Why |
|---|---|---|
| Index type | Delta Sync, managed embeddings | The index follows the Delta table. No embedding pipeline of my own to keep in step with the documents |
| Sync mode | Triggered | Policies change a few times a month. A continuous pipeline would cost money for nothing |
| Embedding model | `databricks-qwen3-embedding-0-6b` | Multilingual. The bank works in English, German and Spanish, and the library will not stay English-only |
| Filter columns | `country`, `valid_from`, `valid_to` | Synced into the index so that country and validity are applied **inside** the search, before ranking |

**Free Edition:** one search endpoint with one search unit, and no Direct Vector Access index. Both are fine here: a Delta Sync index is the right type anyway, and 348 chunks need a fraction of one unit.
"""

NB02_CONFIG = """
import json
import time

from databricks.ai_search.client import AISearchClient

CATALOG = "workspace"
SCHEMA = "bricksterbank_support"
FQ = f"{CATALOG}.{SCHEMA}"

SOURCE_TABLE = f"{FQ}.policy_chunks"
INDEX_NAME = f"{FQ}.policy_chunks_index"
ENDPOINT_NAME = "bricksterbank_support"
EMBEDDING_MODEL = "databricks-qwen3-embedding-0-6b"

# Only these columns are copied into the index. Everything a filter or a citation needs, nothing else.
INDEX_COLUMNS = ["chunk_id", "doc_id", "policy_id", "title", "country", "product", "version",
                 "valid_from", "valid_to", "section_no", "section_title", "text"]

client = AISearchClient()
source_rows = spark.table(SOURCE_TABLE).count()
print("source table:", SOURCE_TABLE, "rows:", source_rows)
"""

NB02_ENDPOINT = """
started = time.time()
if client.endpoint_exists(ENDPOINT_NAME):
    print("endpoint already exists:", ENDPOINT_NAME)
else:
    client.create_endpoint(name=ENDPOINT_NAME, endpoint_type="STANDARD")
    print("requested endpoint:", ENDPOINT_NAME)

def endpoint_state():
    info = client.get_endpoint(ENDPOINT_NAME)
    return (info.get("endpoint_status") or {}).get("state"), info

deadline = time.time() + 30 * 60
while True:
    state, info = endpoint_state()
    print(f"{int(time.time() - started):>5}s  endpoint state: {state}")
    if state == "ONLINE":
        break
    if state in ("OFFLINE", "FAILED") or time.time() > deadline:
        raise RuntimeError(f"endpoint did not come online: {json.dumps(info, default=str)[:800]}")
    time.sleep(30)

print(json.dumps({k: v for k, v in info.items() if k in ("name", "endpoint_type", "endpoint_status", "num_indexes")}, default=str))
"""

NB02_INDEX = """
def ensure_index(index_name, source_table, expected_rows):
    # Create the Delta Sync index if it is missing, otherwise trigger a sync. Then wait until every row is indexed.
    try:
        ix = client.get_index(endpoint_name=ENDPOINT_NAME, index_name=index_name)
        ix.describe()
        created_now = False
    except Exception as ex:
        print("index not found yet:", type(ex).__name__, str(ex)[:160])
        client.create_delta_sync_index(
            endpoint_name=ENDPOINT_NAME,
            index_name=index_name,
            primary_key="chunk_id",
            source_table_name=source_table,
            pipeline_type="TRIGGERED",
            embedding_source_column="text",
            embedding_model_endpoint_name=EMBEDDING_MODEL,
            columns_to_sync=INDEX_COLUMNS,
        )
        print("requested index:", index_name)
        ix = client.get_index(endpoint_name=ENDPOINT_NAME, index_name=index_name)
        created_now = True

    def index_status():
        d = ix.describe()
        s = d.get("status") or {}
        return bool(s.get("ready")), s.get("detailed_state"), s.get("indexed_row_count"), s.get("message"), d

    ready, state, rows, message, description = index_status()
    if not created_now and ready:
        ix.sync()          # the index exists: pick up whatever changed in the Delta table
        print("triggered a sync of the existing index")
        time.sleep(20)

    started = time.time()
    deadline = time.time() + 30 * 60
    while True:
        ready, state, rows, message, description = index_status()
        print(f"{int(time.time() - started):>5}s  ready={ready}  state={state}  indexed_rows={rows}")
        if ready and rows == expected_rows:
            break
        if time.time() > deadline:
            raise RuntimeError(f"index is not ready: {json.dumps(description, default=str)[:1200]}")
        time.sleep(30)

    print(json.dumps({k: v for k, v in description.items() if k in ("name", "endpoint_name", "primary_key", "index_type", "status")}, default=str)[:900])
    return ix, rows, state

index, rows, state = ensure_index(INDEX_NAME, SOURCE_TABLE, source_rows)
"""

NB02_PURPOSE_MD = """
## 3. A second index for the chunking experiment

Same endpoint, same embedding model, same columns. The only difference is the source table: `policy_chunks_purpose`, where the Purpose sentence sits in the header of every chunk. Notebook 03 measures it as design 9 against the chosen design.

Free Edition allows one search endpoint. Whether it accepts a second index on that endpoint is something to find out, not to assume, so this cell does not stop the notebook if the platform says no. It records the message, and notebook 03 then skips design 9 with the reason.
"""

NB02_PURPOSE = """
PURPOSE_TABLE = f"{FQ}.policy_chunks_purpose"
PURPOSE_INDEX_NAME = f"{FQ}.policy_chunks_purpose_index"

try:
    purpose_rows = spark.table(PURPOSE_TABLE).count()
    print("source table:", PURPOSE_TABLE, "rows:", purpose_rows)
    _, purpose_indexed, purpose_state = ensure_index(PURPOSE_INDEX_NAME, PURPOSE_TABLE, purpose_rows)
    purpose_result = {"source_rows": purpose_rows, "indexed_rows": purpose_indexed, "index_state": purpose_state}
except Exception as ex:
    purpose_result = {"error": f"{type(ex).__name__}: {str(ex)[:600]}"}
    print("The second index was not built on this workspace:", purpose_result["error"])
    print("Notebook 03 skips design 9 and prints the reason.")

print("RESULT_JSON:" + json.dumps({"purpose_index": purpose_result}))
"""

NB02_SMOKE_MD = """
## The problem in one query

The same question, asked the way an agent in the UK would ask it, searched twice. First with no filter, the way a first prototype is usually built. Then with the agent's country and today's date applied inside the search.

Look at the `country` and `valid` columns of the first result list, and at how many different answers to "how many days" it contains.
"""

NB02_SMOKE = """
import re

RETURN_COLUMNS = ["chunk_id", "doc_id", "country", "version", "valid_from", "valid_to", "section_title", "text"]

def search(question, country=None, as_of=None, mode="hybrid", k=5):
    # Search the policy index. country and as_of become filters inside the search.
    filters = {}
    if country:
        filters["country"] = [country, "GLOBAL"]            # group-wide policies are always in scope
    if as_of:
        day = int(as_of.replace("-", ""))
        filters["valid_from <="] = day                       # already in force on that day
        filters["valid_to >"] = day                          # and not yet replaced
    kwargs = dict(query_text=question, columns=RETURN_COLUMNS, num_results=k)
    if mode != "ann":
        kwargs["query_type"] = mode
    if filters:
        kwargs["filters"] = filters
    response = index.similarity_search(**kwargs)
    names = [c["name"] for c in response["manifest"]["columns"]]
    return [dict(zip(names, row)) for row in (response.get("result") or {}).get("data_array") or []]

def show(title, rows):
    print(title)
    for i, r in enumerate(rows, 1):
        days = sorted(set(re.findall(r"(\\d+) days", r["text"])), key=int)
        print(f"  {i}. {r['doc_id']:<16} {r['country']:<6} valid {int(r['valid_from'])} to {int(r['valid_to'])}  "
              f"{r['section_title'][:22]:<22} days mentioned: {', '.join(days) or '-'}")
    print()

QUESTION = "How many days does a customer have to dispute a card transaction?"
unfiltered = search(QUESTION)
filtered = search(QUESTION, country="UK", as_of="2026-12-15")
print("first raw row, to show what the search returns:", json.dumps(unfiltered[0], default=str)[:400])
print()
show("NO FILTER", unfiltered)
show("FILTERED: country UK, in force on 2026-12-15", filtered)

print("RESULT_JSON:" + json.dumps({
    "source_rows": source_rows, "indexed_rows": rows, "index_state": state,
    "unfiltered": [[r["doc_id"], r["country"]] for r in unfiltered],
    "filtered": [[r["doc_id"], r["country"]] for r in filtered],
}))
"""


def build_02():
    return notebook([
        ("md", NB02_INTRO),
        ("magic", "Install the search SDK", PIP_SEARCH),
        ("code", "Configuration", NB02_CONFIG),
        ("md", "## 1. Endpoint\n\nThe endpoint is the compute that serves the index. It is created once and reused. Creating it takes several minutes, so the cell polls and prints the state."),
        ("code", "Create the endpoint, or reuse it", NB02_ENDPOINT),
        ("md", "## 2. Index\n\nA Delta Sync index with managed embeddings: Databricks embeds the `text` column with the model named above and keeps the index in step with the table. On a second run the cell triggers a sync and does not rebuild."),
        ("code", "Create the index, or sync it", NB02_INDEX),
        ("md", NB02_SMOKE_MD),
        ("code", "One question, with and without the agent's context", NB02_SMOKE),
        ("md", NB02_PURPOSE_MD),
        ("code", "Create the second index, or record why not", NB02_PURPOSE),
    ])


# --------------------------------------------------------------------------------------
# Notebook 03: retrieval experiments. Cell sources live in notebook_parts.py
# --------------------------------------------------------------------------------------

import notebook_parts as P


def build_03():
    return notebook([
        ("md", P.NB03_INTRO),
        ("magic", "Install the search SDK", PIP_SEARCH),
        ("code", "Connect to the index and define the search function", P.SEARCH_SETUP),
        ("code", "Evaluation questions and the nine designs", P.NB03_LOAD),
        ("md", P.NB03_RUN_MD),
        ("code", "Run all searches and keep every result", P.NB03_RUN),
        ("md", P.NB03_METRICS_MD),
        ("code", "Metrics per design", P.NB03_METRICS),
        ("md", P.NB03_CATEGORY_MD),
        ("code", "Hit at 1 by question type", P.NB03_CATEGORY),
        ("md", P.NB03_CHOICE_MD),
        ("code", "Pick the design and list its misses", P.NB03_CHOICE),
    ])


def build_04():
    checks = dict(corpus_cells())["Chunking and answer checks"]
    return notebook([
        ("md", P.NB04_INTRO),
        ("magic", "Install the search SDK", PIP_SEARCH),
        ("code", "Connect to the index and define the search function", P.SEARCH_SETUP),
        ("code", "Models, pipelines and data", P.NB04_CONFIG),
        ("md", P.NB04_PROMPT_MD),
        ("code", "Prompt with labelled passages", P.NB04_PROMPT),
        ("md", P.NB04_RETRIEVE_MD),
        ("code", "Retrieve and write the prompts to Delta", P.NB04_RETRIEVE),
        ("code", "Generate every answer with ai_query", P.NB04_GENERATE),
        ("md", P.NB04_SCORE_MD),
        ("code", "Value checks shared with the corpus tests", checks),
        ("code", "Score every answer", P.NB04_SCORE),
        ("md", P.NB04_WRONG_MD),
        ("code", "The failures, in full", P.NB04_WRONG),
        ("md", P.NB04_JUDGE_MD),
        ("code", "Judge every answer with ai_query", P.NB04_JUDGE),
        ("md", P.NB04_MLFLOW_MD),
        ("code", "One MLflow run per pipeline", P.NB04_MLFLOW),
        ("code", "Summary", P.NB04_SUMMARY),
        ("md", P.NB04_ASK_MD),
        ("code", "ask(): the assistant in one function", P.NB04_ASK),
    ])


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "notebooks"), exist_ok=True)
    for name, build in [("01_policy_corpus_and_eval_set.py", build_01), ("02_search_index.py", build_02), ("03_retrieval_experiments.py", build_03), ("04_answers_and_evaluation.py", build_04)]:
        text = build()
        assert "\u2014" not in text, "em dash in " + name
        path = os.path.join(HERE, "notebooks", name)
        open(path, "w", encoding="utf-8").write(text)
        compile("\n".join(l for l in text.split("\n") if not l.startswith("# MAGIC")), name, "exec")  # syntax check
        print("built", name, len(text.split("\n")), "lines,", text.count("# COMMAND ----------") + 1, "cells")
    # Notebook 04 again with one switch flipped: it scores the answers the last full run saved,
    # with no search and no model call. The figures in the README come from this one.
    text = build_04()
    flag = "REUSE_SAVED_ANSWERS = False"
    assert text.count(flag) == 1
    text = text.replace(flag, "REUSE_SAVED_ANSWERS = True")
    name = "04_rescore_saved_answers.py"
    open(os.path.join(HERE, "notebooks", name), "w", encoding="utf-8").write(text)
    print("built", name, "(notebook 04 with REUSE_SAVED_ANSWERS = True)")
