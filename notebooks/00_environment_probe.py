# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Environment probe
# MAGIC
# MAGIC **What does this Free Edition workspace actually give me?** Before designing anything, this notebook asks the platform instead of assuming: which models answer, which embedding models answer, what the search SDK looks like, and which evaluation judges exist.
# MAGIC
# MAGIC Every probe is wrapped so that one failure does not stop the run. The failures are part of the result.

# COMMAND ----------

# DBTITLE 1,Install the search SDK and the OpenAI client
# MAGIC %pip install -q databricks-ai-search openai
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Runtime versions
import sys

def probe(label, fn):
    """Run one probe and print a single line with the outcome."""
    try:
        print(f"OK    {label}: {fn()}")
    except Exception as ex:
        print(f"FAIL  {label}: {type(ex).__name__}: {str(ex)[:260]}")

probe("python", lambda: sys.version.split()[0])
probe("spark", lambda: spark.version)
probe("mlflow", lambda: __import__("mlflow").__version__)
probe("databricks-sdk", lambda: __import__("databricks.sdk.version", fromlist=["__version__"]).__version__)
probe("openai", lambda: __import__("openai").__version__)
probe("current catalog", lambda: spark.sql("SELECT current_catalog()").first()[0])

# COMMAND ----------

# DBTITLE 1,Serving endpoints visible to me (legacy experience)
from databricks.sdk import WorkspaceClient

w = WorkspaceClient()

def list_endpoints():
    eps = list(w.serving_endpoints.list())
    return f"{len(eps)} endpoints: " + ", ".join(sorted(e.name for e in eps))[:1500]

probe("serving endpoints", list_endpoints)

# COMMAND ----------

# DBTITLE 1,Which chat models answer through SQL ai_query?
CHAT_CANDIDATES = [
    "system.ai.claude-sonnet-5-6",
    "system.ai.gpt-oss-120b",
    "system.ai.llama-4-maverick",
    "system.ai.meta-llama-3-3-70b-instruct",
    "system.ai.gpt-5-4-mini",
    "databricks-claude-sonnet-5-6",
    "databricks-gpt-oss-120b",
    "databricks-llama-4-maverick",
    "databricks-meta-llama-3-3-70b-instruct",
]

def ask_sql(model):
    return spark.sql(f"SELECT ai_query('{model}', 'Reply with the single word OK.') AS r").first()["r"].strip()[:60]

for model in CHAT_CANDIDATES:
    probe(f"ai_query {model}", lambda m=model: ask_sql(m))

# COMMAND ----------

# DBTITLE 1,Which chat and embedding models answer through the Python client?
from openai import OpenAI

host = w.config.host.rstrip("/")
token = w.config.authenticate()["Authorization"].split(" ", 1)[1]   # the notebook's own credentials, never printed

legacy = OpenAI(api_key=token, base_url=f"{host}/serving-endpoints")
gateway = OpenAI(api_key=token, base_url=f"{host}/ai-gateway/mlflow/v1")

def chat(client, model):
    r = client.chat.completions.create(model=model, max_tokens=8, messages=[{"role": "user", "content": "Reply with the single word OK."}])
    return (r.choices[0].message.content or "").strip()[:40]

def embed(client, model):
    r = client.embeddings.create(model=model, input="How long can a customer dispute a card payment?")
    return f"dimension {len(r.data[0].embedding)}"

for model in ["system.ai.claude-sonnet-5-6", "system.ai.gpt-oss-120b", "system.ai.llama-4-maverick", "system.ai.meta-llama-3-3-70b-instruct"]:
    probe(f"gateway chat {model}", lambda m=model: chat(gateway, m))
for model in ["databricks-claude-sonnet-5-6", "databricks-gpt-oss-120b", "databricks-llama-4-maverick", "databricks-meta-llama-3-3-70b-instruct"]:
    probe(f"legacy chat {model}", lambda m=model: chat(legacy, m))

for model in ["system.ai.gte-large-en", "system.ai.qwen3-embedding-0-6b"]:
    probe(f"gateway embeddings {model}", lambda m=model: embed(gateway, m))
for model in ["databricks-gte-large-en", "databricks-qwen3-embedding-0-6b", "databricks-bge-large-en"]:
    probe(f"legacy embeddings {model}", lambda m=model: embed(legacy, m))

# COMMAND ----------

# DBTITLE 1,What does the AI Search SDK look like here?
import inspect

def search_sdk():
    from databricks.ai_search.client import AISearchClient
    client = AISearchClient()
    methods = [m for m in dir(client) if not m.startswith("_")]
    return "methods: " + ", ".join(methods)

probe("AISearchClient", search_sdk)

def signature(name):
    from databricks.ai_search.client import AISearchClient
    return str(inspect.signature(getattr(AISearchClient, name)))

for name in ["create_endpoint", "create_delta_sync_index", "list_endpoints", "get_index"]:
    probe(f"signature {name}", lambda n=name: signature(n))

def query_signature():
    from databricks.ai_search import index as index_module
    cls = [c for _n, c in inspect.getmembers(index_module, inspect.isclass) if hasattr(c, "similarity_search")][0]
    return f"{cls.__name__}.similarity_search{inspect.signature(cls.similarity_search)}"

probe("signature similarity_search", query_signature)

def existing_search_endpoints():
    from databricks.ai_search.client import AISearchClient
    return AISearchClient().list_endpoints()

probe("existing AI Search endpoints", existing_search_endpoints)

# COMMAND ----------

# DBTITLE 1,Which evaluation judges ship with this MLflow?
def judges():
    from mlflow.genai import scorers
    return ", ".join(n for n in dir(scorers) if n[0].isupper())

probe("mlflow.genai.scorers", judges)
probe("mlflow.genai.evaluate", lambda: str(inspect.signature(__import__("mlflow").genai.evaluate))[:400])
