# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Search index over the policy chunks
# MAGIC
# MAGIC **BricksterBank contact centre assistant, step 2 of 4.** This notebook turns `policy_chunks` into a governed search index.
# MAGIC
# MAGIC | Choice | What | Why |
# MAGIC |---|---|---|
# MAGIC | Index type | Delta Sync, managed embeddings | The index follows the Delta table. No embedding pipeline of my own to keep in step with the documents |
# MAGIC | Sync mode | Triggered | Policies change a few times a month. A continuous pipeline would cost money for nothing |
# MAGIC | Embedding model | `databricks-qwen3-embedding-0-6b` | Multilingual. The bank works in English, German and Spanish, and the library will not stay English-only |
# MAGIC | Filter columns | `country`, `valid_from`, `valid_to` | Synced into the index so that country and validity are applied **inside** the search, before ranking |
# MAGIC
# MAGIC **Free Edition:** one search endpoint with one search unit, and no Direct Vector Access index. Both are fine here: a Delta Sync index is the right type anyway, and 348 chunks need a fraction of one unit.

# COMMAND ----------

# DBTITLE 1,Install the search SDK
# MAGIC %pip install -q databricks-ai-search
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Configuration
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

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Endpoint
# MAGIC
# MAGIC The endpoint is the compute that serves the index. It is created once and reused. Creating it takes several minutes, so the cell polls and prints the state.

# COMMAND ----------

# DBTITLE 1,Create the endpoint, or reuse it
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

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Index
# MAGIC
# MAGIC A Delta Sync index with managed embeddings: Databricks embeds the `text` column with the model named above and keeps the index in step with the table. On a second run the cell triggers a sync and does not rebuild.

# COMMAND ----------

# DBTITLE 1,Create the index, or sync it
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

# COMMAND ----------

# MAGIC %md
# MAGIC ## The problem in one query
# MAGIC
# MAGIC The same question, asked the way an agent in the UK would ask it, searched twice. First with no filter, the way a first prototype is usually built. Then with the agent's country and today's date applied inside the search.
# MAGIC
# MAGIC Look at the `country` and `valid` columns of the first result list, and at how many different answers to "how many days" it contains.

# COMMAND ----------

# DBTITLE 1,One question, with and without the agent's context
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
        days = sorted(set(re.findall(r"(\d+) days", r["text"])), key=int)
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

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. A second index for the chunking experiment
# MAGIC
# MAGIC Same endpoint, same embedding model, same columns. The only difference is the source table: `policy_chunks_purpose`, where the Purpose sentence sits in the header of every chunk. Notebook 03 measures it as design 9 against the chosen design.
# MAGIC
# MAGIC Free Edition allows one search endpoint. Whether it accepts a second index on that endpoint is something to find out, not to assume, so this cell does not stop the notebook if the platform says no. It records the message, and notebook 03 then skips design 9 with the reason.

# COMMAND ----------

# DBTITLE 1,Create the second index, or record why not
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
