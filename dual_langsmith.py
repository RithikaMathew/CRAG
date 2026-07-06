"""
dual_langsmith.py — LangSmith tracing setup + @traceable decorators

HOW TO USE:
  Add ONE line at the very top of dual_pipeline.py (before other imports):
      import dual_langsmith  # noqa: F401

  That's it. The env vars are set at import time so LangChain picks them up
  before any graph is compiled. LangGraph node calls are traced automatically.

  To also trace individual functions (vision, ideation, architect),
  copy the @traceable decorators shown at the bottom of this file
  onto those functions in their respective modules.

WHAT YOU'LL SEE IN LANGSMITH:
  - One trace per pipeline run (thread_id is the run name)
  - Each LangGraph node appears as a child span: vision → query_rewrite → ...
  - Qwen 72B calls appear as LLM spans with token counts
  - Navigator/OpenAI-compatible judge calls appear as separate LLM spans
  - You can tag runs as "generic" or "specific" in the LangSmith UI
    to compare prompt versions (A/B test your golden examples)

LANGSMITH URL:  https://smith.langchain.com
PROJECT:        crag-interventions
"""

import os

# ── Credentials + project ─────────────────────────────────────────────────────
_key = (
    os.environ.get("LANGSMITH_API_KEY", "").strip()
    or os.environ.get("LANGCHAIN_API_KEY", "").strip()
    or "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"  # Hardcoded API key
)
_project = (
    os.environ.get("LANGSMITH_PROJECT", "").strip()
    or os.environ.get("LANGCHAIN_PROJECT", "").strip()
    or "crag-interventions"
)
_endpoint = os.environ.get("LANGSMITH_ENDPOINT", "").strip() or "https://api.smith.langchain.com"

if _key:
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = _key
    os.environ["LANGSMITH_PROJECT"] = _project
    os.environ["LANGSMITH_ENDPOINT"] = _endpoint
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = _key
    os.environ["LANGCHAIN_PROJECT"] = _project
    os.environ["LANGCHAIN_ENDPOINT"] = _endpoint
    print(f"[LangSmith] Tracing enabled → project: {_project}")
else:
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ["LANGSMITH_TRACING"] = "false"
    print("[LangSmith] Tracing disabled — set LANGSMITH_API_KEY or LANGCHAIN_API_KEY.")

# ── Optional: verify connection (won't crash if unreachable) ──────────────────
def _verify_connection():
    try:
        from langsmith import Client
        client = Client()
        projects = list(client.list_projects())
        names = [p.name for p in projects]
        if _project in names:
            print(f"[LangSmith] ✓ Connected. Project '{_project}' exists.")
        else:
            print(f"[LangSmith] ✓ Connected. Project '{_project}' will be created on first run.")
    except Exception as e:
        print(f"[LangSmith] ⚠ Could not verify connection: {e}")
        print("  Check: pip install langsmith  and  network access to api.smith.langchain.com")

if _key:
    _verify_connection()


# ── @traceable decorator examples ─────────────────────────────────────────────
# Copy these onto the functions in their source files for deeper tracing.
# The decorator adds each function as a named child span in LangSmith.
#
# In dual_personas.py, wrap generate_interventions():
#
#   from langsmith import traceable
#
#   @traceable(name="generate_interventions", tags=["ideation", "qwen"])
#   def generate_interventions(query, context_chunks, n=6, vision_desc=""):
#       ...  # existing body unchanged
#
# In dual_personas.py, wrap run_parallel_persona_evaluation():
#
#   @traceable(name="persona_evaluation", tags=["personas", "qwen"])
#   def run_parallel_persona_evaluation(interventions, context_chunks, query="", vision_desc=""):
#       ...
#
# In dual_hitl.py, wrap llm_as_judge():
#
#   @traceable(name="llm_judge", tags=["judge", "gpt4o"])
#   def llm_as_judge(original_interventions, approved_interventions, query, vision_desc):
#       ...
#
# In dual_vision.py, wrap describe_road_image() if it exists there:
#
#   @traceable(name="vision_description", tags=["vision", "qwen"])
#   def describe_road_image(image_path: str) -> str:
#       ...
#
# ── Tagging runs as generic vs specific (do this in CRAGinteractive.ipynb) ────
#
# After a run completes, tag it in LangSmith so you can filter/compare:
#
#   from langsmith import Client
#   client = Client()
#   # Find the run by thread_id (it's the run name)
#   runs = list(client.list_runs(project_name="crag-interventions"))
#   target = next(r for r in runs if thread_id in (r.name or ""))
#   client.update_run(target.id, tags=["generic"])   # or ["specific"]
#
# Then in LangSmith UI: filter by tag → compare prompts side by side.
