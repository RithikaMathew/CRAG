import os
import logging as _logging
import subprocess
import sys
from pathlib import Path

# Notebooks sometimes import this file from a different working directory
# (especially on HiPerGator). Ensure sibling modules like dual_ingest.py are
# importable from the directory containing this file, not from cwd.
_MODULE_DIR = Path(__file__).resolve().parent
if str(_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(_MODULE_DIR))

# Minimal configuration kept here so other modules can remain simple.
RUNNING_ON = os.environ.get("ROAD_PIPELINE_ENV", "hipergator").lower()

if RUNNING_ON == "hipergator":
    MAIN_LLM    = os.environ.get("MAIN_MODEL",   "Qwen/Qwen2.5-72B-Instruct-GPTQ-Int4")
    VISION_LLM  = os.environ.get("VISION_MODEL",  MAIN_LLM)
    EMBED_MODEL = os.environ.get("EMBED_MODEL",   "BAAI/bge-m3")
    USE_QDRANT  = True
    QDRANT_URL  = ":memory:"
    ROOT        = os.environ.get("CRAG_ROOT", "/blue/xiangyan/rithika/CRAG")
    USE_OLLAMA  = False
else:
    MAIN_LLM    = "qwen2.5:7b"
    VISION_LLM  = "llava:7b"
    EMBED_MODEL = "nomic-embed-text"
    USE_QDRANT  = False
    QDRANT_URL  = None
    ROOT        = "/content/drive/MyDrive/road_safety_pipeline"
    USE_OLLAMA  = True

# ── Vision provider config ────────────────────────────────────────────────────
# To use Gemini Flash instead of vLLM for vision:
#   export VISION_PROVIDER=gemini
#   export GEMINI_API_KEY=your_key_here
#
# To keep using your local vLLM server (default):
#   export VISION_PROVIDER=vllm   (or just don't set it)
#
# GEMINI_MODEL defaults to "gemini-2.5-flash-lite" in dual_vision.py
# but can be overridden: export GEMINI_VISION_MODEL=gemini-2.5-flash
# ─────────────────────────────────────────────────────────────────────────────
VISION_PROVIDER = os.environ.get("VISION_PROVIDER", "vllm").lower()
GEMINI_API_KEY  = "AIzaSyCZP5hpgsJTtqhy7Y8ho6qz4FSPoGXj4FE"

if GEMINI_API_KEY and VISION_PROVIDER != "gemini":
    VISION_PROVIDER = "gemini"
    os.environ["VISION_PROVIDER"] = "gemini"

print(f"Environment     : {RUNNING_ON.upper()}")
print(f"Main LLM        : {MAIN_LLM}")
print(f"Vision provider : {VISION_PROVIDER.upper()}"
      + (f" ({os.environ.get('GEMINI_VISION_MODEL', 'gemini-2.0-flash')})"
         if VISION_PROVIDER == "gemini" else f" ({VISION_LLM})"))
print(f"Vector DB       : {'Qdrant' if USE_QDRANT else 'ChromaDB'}")

# Ensure directories exist
for d in [
    f"{ROOT}/docs/raw", f"{ROOT}/docs/processed", f"{ROOT}/vectorstore",
    f"{ROOT}/outputs", f"{ROOT}/logs", f"{ROOT}/images",
]:
    os.makedirs(d, exist_ok=True)

print("Dirs ready.")

# Tracing / LangSmith setup
_logging.getLogger("langsmith").setLevel(_logging.ERROR)
LANGSMITH_KEY = (
    os.environ.get("LANGSMITH_API_KEY", "").strip()
    or os.environ.get("LANGCHAIN_API_KEY", "").strip()
)
_LS_ENDPOINT  = "https://api.smith.langchain.com"
_LS_PROJECT   = (
    os.environ.get("LANGSMITH_PROJECT", "").strip()
    or os.environ.get("LANGCHAIN_PROJECT", "").strip()
    or "crag-interventions"
)


def _ls_disable(reason):
    for _k in (
        "LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_ENDPOINT",
        "LANGSMITH_PROJECT", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING",
        "LANGCHAIN_API_KEY", "LANGCHAIN_PROJECT", "LANGCHAIN_ENDPOINT",
    ):
        os.environ.pop(_k, None)
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ["LANGSMITH_TRACING"]    = "false"
    print(f"LangSmith: disabled — {reason}")


if LANGSMITH_KEY:
    import requests as _req
    try:
        _r = _req.get(
            f"{_LS_ENDPOINT}/info",
            headers={"x-api-key": LANGSMITH_KEY},
            timeout=5,
        )
        if _r.status_code in (200, 201):
            os.environ.update({
                "LANGSMITH_TRACING":    "true",
                "LANGSMITH_ENDPOINT":   _LS_ENDPOINT,
                "LANGSMITH_API_KEY":    LANGSMITH_KEY,
                "LANGSMITH_PROJECT":    _LS_PROJECT,
                "LANGCHAIN_TRACING_V2": "true",
                "LANGCHAIN_API_KEY":    LANGSMITH_KEY,
                "LANGCHAIN_PROJECT":    _LS_PROJECT,
                "LANGCHAIN_ENDPOINT":   _LS_ENDPOINT,
            })
            print(f"LangSmith: enabled → {_LS_ENDPOINT}  project={_LS_PROJECT}")
        else:
            _ls_disable(f"key rejected (HTTP {_r.status_code})")
    except Exception as _e:
        _ls_disable(f"unreachable ({_e})")
else:
    _ls_disable("no LANGSMITH_API_KEY or LANGCHAIN_API_KEY")

# Dependency install (no-op on HiPerGator)
if USE_OLLAMA:
    subprocess.run(
        "sudo apt-get install -y tesseract-ocr libgl1 poppler-utils curl > /dev/null 2>&1",
        shell=True,
    )
    subprocess.run(
        "pip install -q langchain langchain-community langchain-ollama langgraph "
        "langsmith chromadb FlagEmbedding pymupdf pdfplumber unstructured pytesseract "
        "tavily-python deepeval rank-bm25 Pillow tqdm nest-asyncio",
        shell=True,
    )
    print("Packages installed.")
else:
    print("HiPerGator: skipping install (use run_pipeline.sh deps).")

# File path constants
DOCS_RAW_DIR     = f"{ROOT}/docs/raw"
PROCESSED_FILE   = f"{ROOT}/docs/processed/chunks.json"
VECTORSTORE_DIR  = f"{ROOT}/vectorstore"
VECTORSTORE_LOCAL = "/tmp/chroma_vectorstore"
COLLECTION_NAME  = "complete_streets_standards"
EMBED_BATCH      = 50

# Import split modules
from dual_io        import _qdrant_health, _tail_file, _try_start_qdrant_server, _port_in_use, _find_free_port
from dual_ingest    import load_all_chunks_from_dir, extract_pdf_hierarchical, sliding_chunks, classify_tier, extract_year
from dual_vector    import init_vectorstore, load_chunks_if_fresh, save_chunks
from dual_vision    import describe_road_image as _describe_road_image, describe_road_images as _describe_road_images
from dual_retrieval import (
    hybrid_retrieve       as _hybrid_retrieve,
    full_crag_retrieve    as _full_crag_retrieve,
    query_rewriter        as _query_rewriter,
    _extract_json_payload as _extract_json_payload_impl,
    _llm_text             as _llm_text_impl,
)

# Load document chunks — use cache if PDFs haven't changed, else re-ingest
print("Loading document chunks...")
all_chunks = load_chunks_if_fresh(PROCESSED_FILE, DOCS_RAW_DIR)
if all_chunks is None:
    all_chunks = load_all_chunks_from_dir(DOCS_RAW_DIR)
print(f"Chunks loaded: {len(all_chunks)}")

# Corpus integrity: warn when indexed sources are missing from docs/raw
try:
    from collections import Counter as _Counter
    _raw_on_disk = {
        f for f in os.listdir(DOCS_RAW_DIR)
        if not f.startswith(".") and os.path.isfile(os.path.join(DOCS_RAW_DIR, f))
    }
    _src_counts = _Counter(
        (getattr(c, "metadata", None) or {}).get("source", "")
        for c in (all_chunks or [])
    )
    for _src, _n in _src_counts.items():
        if _src and _src not in _raw_on_disk:
            print(
                f"[CorpusIntegrity] WARN: chunks reference source not on disk: "
                f"{_src} ({_n} chunks). Consider FORCE_REINDEX=1."
            )
except Exception as _ci_err:
    print(f"[CorpusIntegrity] startup check skipped ({_ci_err})")

# ── Resolve vLLM port ─────────────────────────────────────────────────────────
if not USE_OLLAMA:
    if "VLLM_BASE_URL" in os.environ:
        _vllm_base_url = os.environ["VLLM_BASE_URL"]
    else:
        _preferred_port = int(os.environ.get("VLLM_PORT", "8767"))
        if _port_in_use(_preferred_port):
            _actual_port = _find_free_port(_preferred_port)
            print(f"[vLLM] Port {_preferred_port} in use — using {_actual_port} instead.")
            os.environ["VLLM_PORT"] = str(_actual_port)
        else:
            _actual_port = _preferred_port
        _vllm_base_url = f"http://localhost:{_actual_port}/v1"
    os.environ["VLLM_BASE_URL"] = _vllm_base_url
    print(f"[vLLM] base_url = {_vllm_base_url}")
else:
    _vllm_base_url = ""

# Initialize vectorstore / embeddings / LLM
print("Initializing vectorstore and embeddings...")
embeddings, vectorstore, llm, _bm25_index, docs_to_embed, bm25_corpus, bm25_metadata, bm25_texts, corpus_sources = init_vectorstore(
    all_chunks, VECTORSTORE_DIR, VECTORSTORE_LOCAL, COLLECTION_NAME,
    EMBED_MODEL, EMBED_BATCH, USE_OLLAMA, MAIN_LLM, _vllm_base_url,
    processed_file=PROCESSED_FILE, docs_raw_dir=DOCS_RAW_DIR,
)


def hybrid_retrieve(query, k=8):
    return _hybrid_retrieve(vectorstore, _bm25_index, bm25_corpus, bm25_metadata, bm25_texts, query, k=k)


def full_crag_retrieve(query, k=8, vision_desc="", interventions=None, allow_web_fallback=True):
    """
    Full CRAG retrieval with fallback logic.
    
    Parameters:
    - query: search query
    - k: number of chunks to retrieve
    - vision_desc: vision description (for Tavily fallback if query is weak)
    - interventions: approved interventions (for Tavily fallback extraction)
    - allow_web_fallback: False keeps this as local RAG only
    """
    return _full_crag_retrieve(
        vectorstore,
        _bm25_index,
        bm25_corpus,
        bm25_metadata,
        bm25_texts,
        llm,
        os.environ.get("TAVILY_API_KEY", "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"),
        query,
        k=k,
        vision_desc=vision_desc,
        interventions=interventions,
        allow_web_fallback=allow_web_fallback,
    )


def query_rewriter(original_query: str, vision_description: str = "",
                   corpus_sources: list = None, correction_memory: list = None,
                   identified_issues: list = None,
                   typology: str = "", road_classification: str = "",
                   direction: str = ""):
    return _query_rewriter(llm, original_query, vision_description,
                           corpus_sources=corpus_sources,
                           correction_memory=correction_memory,
                           identified_issues=identified_issues,
                           typology=typology,
                           road_classification=road_classification,
                           direction=direction)


def _extract_json_payload(text: str):
    return _extract_json_payload_impl(text)


def _llm_text(response):
    return _llm_text_impl(response)


def describe_road_image(image_path: str) -> str:
    return _describe_road_image(
        image_path,
        VISION_LLM,
        _port_in_use,
        int(os.environ.get("VLLM_VISION_PORT", "8768")),
    )


def describe_road_images(image_inputs: list, use_sample: bool = False) -> str:
    """Multi-image vision entry point — processes every image in image_inputs."""
    return _describe_road_images(
        image_inputs,
        VISION_LLM,
        _port_in_use,
        int(os.environ.get("VLLM_VISION_PORT", "8768")),
        use_sample=use_sample,
    )


# ── Optional GPT-4o client (UFL proxy) for intervention generation ────────────
# Do NOT hardcode the key. Set it in the environment before running:
#   export UFL_API_KEY=sk-...
# The client is created lazily so the pipeline still imports when the key/SDK
# is absent; callers fall back to the Qwen vLLM `llm` path in that case.
UFL_API_KEY  = "sk-3OkZDBmGv_QAFYRs1Uw-MQ"
UFL_BASE_URL = os.environ.get("UFL_BASE_URL", "https://api.ai.it.ufl.edu")
gpt_client = None


def get_gpt_client():
    """Return a cached OpenAI client for the UFL proxy, or None if unavailable."""
    global gpt_client
    if gpt_client is not None:
        return gpt_client
    if not UFL_API_KEY:
        print("[GPT] UFL_API_KEY not set — GPT-4o path unavailable; using Qwen.")
        return None
    try:
        import openai
        gpt_client = openai.OpenAI(api_key=UFL_API_KEY, base_url=UFL_BASE_URL)
        return gpt_client
    except Exception as e:
        print(f"[GPT] client init failed ({e}); using Qwen.")
        return None


def gpt_complete(prompt: str, model: str = "gpt-4o", max_tokens: int = 2000) -> str:
    """Single-prompt completion via the UFL GPT-4o proxy. Returns raw text."""
    client = get_gpt_client()
    if client is None:
        raise RuntimeError("GPT client unavailable (set UFL_API_KEY).")
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content


# ── Token counting for context window monitoring ─────────────────────────────
def count_tokens(text: str, model_name: str = "qwen2.5:7b") -> int:
    """
    Estimate token count for a given text using simple heuristics.
    Qwen2.5 uses approximately 1 token per 3-4 characters on average.
    For more accurate counts with real tokenizer, replace with tiktoken or
    the model's actual tokenizer.
    
    Args:
        text: The text to count tokens for
        model_name: Model identifier (for future extensibility)
    
    Returns:
        Estimated token count
    """
    if not text:
        return 0
    # Heuristic: ~1 token per 3.5 chars (conservative for Qwen)
    return max(1, len(text) // 3)


def model_context_limit() -> int:
    """The vLLM model's HARD total-context ceiling (input + output ≤ this).

    Sourced from the notebook's vLLM launch (--max-model-len), which exports it as
    VLLM_MAX_MODEL_LEN. Falls back to 32768 (Qwen2.5 default) only if unset. This is
    the REAL window — distinct from the cosmetic 120000 display denominator some
    log_token_usage calls pass.
    """
    return int(
        os.environ.get("VLLM_MAX_MODEL_LEN")
        or os.environ.get("MODEL_MAX_CONTEXT")
        or "32768"
    )


def vllm_output_budget(prompt_text: str, safety_margin: int = 2048, min_tokens: int = 256):
    """Max output tokens that fit in the window AFTER the given prompt.

    A non-streaming llm.invoke with no max_tokens lets the model generate until the
    context fills, and a fixed max_tokens can overflow the window (vLLM 400s) or, on a
    long prompt, drive a generation long enough to trip the httpx read-timeout. Sizing
    max_tokens to the REMAINING window makes input + output fit by construction while
    letting the model emit as much as it needs and stop at EOS.

    count_tokens is a ~len/3 estimate that can under-count JSON/punctuation-heavy text
    and the chat template adds a little, so hold back safety_margin. Returns
    (max_tokens, input_tokens, context_limit); max_tokens is clamped to >= min_tokens
    (if the input alone nearly fills the window the response may truncate — the real
    fix there is trimming the input, not a larger cap).
    """
    limit = model_context_limit()
    used = count_tokens(prompt_text)
    return max(min_tokens, limit - used - safety_margin), used, limit


def log_token_usage(node_name: str, prompt_text: str, total_tokens_so_far: int = 0,
                    max_context: int = 120000) -> int:
    """
    Log token usage for a pipeline node and, when VERBOSE_PROMPTS=1,
    print the full substituted prompt so every LLM call is inspectable
    in the notebook without touching individual node files.

    VERBOSE_PROMPTS_MAX_CHARS (default 0 = unlimited) truncates the printed
    prompt to that many characters — useful when a single prompt is very long
    and you only want the first N chars for a quick sanity-check.
    """
    node_tokens = count_tokens(prompt_text)
    total = total_tokens_so_far + node_tokens
    percent = (total / max_context * 100) if max_context else 0

    print(f"[TOKEN] {node_name:20s} | Tokens: {node_tokens:5d} | "
          f"Total: {total:6d} / {max_context:6d} ({percent:5.1f}%)")

    if os.environ.get("VERBOSE_PROMPTS", "0").strip() == "1":
        _sep = "─" * 72
        _body = prompt_text
        _max_chars = int(os.environ.get("VERBOSE_PROMPTS_MAX_CHARS", "0") or "0")
        if _max_chars and len(_body) > _max_chars:
            _body = _body[:_max_chars] + f"\n… [truncated at {_max_chars} chars]"
        print(f"[PROMPT:{node_name}]\n{_sep}\n{_body}\n{_sep}")

    return total


__all__ = [
    "DOCS_RAW_DIR", "VECTORSTORE_DIR", "vectorstore", "llm", "embeddings",
    "corpus_sources", "extract_pdf_hierarchical", "describe_road_image", "describe_road_images",
    "query_rewriter",
    "full_crag_retrieve", "hybrid_retrieve", "_extract_json_payload", "_llm_text",
    "count_tokens", "log_token_usage", "model_context_limit", "vllm_output_budget",
    "get_gpt_client", "gpt_complete",
]