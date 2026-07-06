import json
import os
import pickle as _pickle
import shutil

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi


# ── Chunk cache helpers ───────────────────────────────────────────────────────

def _pdf_fingerprint(docs_raw_dir: str) -> float:
    """
    Return the most-recent mtime across all PDFs in docs_raw_dir.
    Returns 0.0 if the directory is empty or missing.
    """
    try:
        mtimes = [
            os.path.getmtime(os.path.join(docs_raw_dir, f))
            for f in os.listdir(docs_raw_dir)
            if f.lower().endswith(".pdf")
        ]
        return max(mtimes) if mtimes else 0.0
    except Exception:
        return 0.0


def load_chunks_if_fresh(processed_file: str, docs_raw_dir: str) -> list | None:
    """
    Return cached chunks from processed_file only if it exists AND its mtime
    is newer than the newest PDF in docs_raw_dir.
    Returns None when the cache is missing, empty, or stale.
    """
    if not os.path.exists(processed_file):
        print(f"[ChunkCache] No cache at {processed_file} — will ingest PDFs.")
        return None

    cache_mtime = os.path.getmtime(processed_file)
    pdf_mtime   = _pdf_fingerprint(docs_raw_dir)

    if pdf_mtime > cache_mtime:
        print(
            f"[ChunkCache] PDFs updated since last cache "
            f"(pdf={pdf_mtime:.0f} > cache={cache_mtime:.0f}) — re-ingesting."
        )
        return None

    try:
        with open(processed_file, "r", encoding="utf-8") as fh:
            chunks = json.load(fh)
        if not chunks:
            print("[ChunkCache] Cache is empty — will re-ingest.")
            return None
        print(f"[ChunkCache] Loaded {len(chunks)} chunks from cache (PDFs unchanged).")
        return chunks
    except Exception as e:
        print(f"[ChunkCache] Cache read failed ({e}) — will re-ingest.")
        return None


def save_chunks(processed_file: str, chunks: list) -> None:
    """
    Write chunks to processed_file as JSON, creating parent dirs as needed.
    Atomic write via temp file so a mid-write crash never corrupts the cache.
    """
    os.makedirs(os.path.dirname(processed_file), exist_ok=True)
    tmp = processed_file + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(chunks, fh)
        shutil.move(tmp, processed_file)
        size_mb = os.path.getsize(processed_file) / 1_048_576
        print(f"[ChunkCache] Saved {len(chunks)} chunks → {processed_file} ({size_mb:.1f} MB)")
    except Exception as e:
        print(f"[ChunkCache] Save failed ({e}) — continuing without cache.")
        try:
            os.remove(tmp)
        except Exception:
            pass


# ── GPU selection helper ──────────────────────────────────────────────────────

def _pick_embed_device() -> str:
    """
    Return the least-loaded CUDA device for the embedding model.

    Strategy:
      1. If EMBED_DEVICE is set in the environment, use it directly.
      2. Otherwise scan all visible GPUs and return the one with the most
         free memory — this keeps the embed model off GPU 0 when vLLM is
         already resident there.
      3. Fall back to "cpu" if torch / CUDA is unavailable.
    """
    explicit = os.environ.get("EMBED_DEVICE", "").strip()
    if explicit:
        print(f"[Embed] Using device from EMBED_DEVICE env: {explicit}")
        return explicit

    try:
        import torch
        if not torch.cuda.is_available():
            print("[Embed] CUDA not available — using CPU.")
            return "cpu"

        best_device, best_free = 0, -1
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            print(f"[Embed] GPU {i}: {free / 1e9:.1f} GB free / {total / 1e9:.1f} GB total")
            if free > best_free:
                best_free, best_device = free, i

        device = f"cuda:{best_device}"
        print(f"[Embed] Selected {device} ({best_free / 1e9:.1f} GB free)")
        return device
    except Exception as e:
        print(f"[Embed] GPU selection failed ({e}) — using CPU.")
        return "cpu"


# ── Vectorstore init ──────────────────────────────────────────────────────────

def init_vectorstore(
    all_chunks, VECTORSTORE_DIR, VECTORSTORE_LOCAL, COLLECTION_NAME,
    EMBED_MODEL, EMBED_BATCH, USE_OLLAMA, MAIN_LLM, VLLM_BASE_URL,
    processed_file=None, docs_raw_dir=None,
):
    # Build docs_to_embed
    docs_to_embed = [
        Document(
            page_content=c["text"],
            metadata={
                "source":        c["source"],
                "tier":          c["tier"],
                "chunk_level":   c["chunk_level"],
                "section_title": c["section_title"],
                "page":          c["page"],
            },
        )
        for c in all_chunks
        if c.get("chunk_level") in ("L2", "L3")
    ]

    # Only Qdrant supported (HPC deployment) — local Ollama+Chroma not maintained
    if not USE_OLLAMA:
        from langchain_huggingface import HuggingFaceEmbeddings
        from langchain_qdrant import QdrantVectorStore
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams
        from langchain_openai import ChatOpenAI

    # ── Pick the least-loaded GPU so the embed model doesn't collide with vLLM ─
    import torch
    torch.cuda.empty_cache()          # release fragmented reserved memory first
    embed_device = _pick_embed_device()

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": embed_device},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 16},
    )
    _probe  = embeddings.embed_query("dimension probe")
    new_dim = len(_probe)

    # ── Persistent Qdrant server (survives kernel restarts) ───────────────────
    # Connect to the Qdrant server started in Cell 1 at localhost:6333.
    # A fingerprint file records the PDF mtime at the time of the last embed so
    # we can skip re-embedding on kernel restarts when PDFs haven't changed.
    #
    # Invalidation rules (same as chunk cache):
    #   • New/modified PDF      → fingerprint mtime > stamp → re-embed
    #   • Collection missing    → always re-embed
    #   • Dimension mismatch    → model changed → re-embed
    #   • Everything matches    → attach to existing collection, skip embed
    _qdrant_url         = os.environ.get("QDRANT_URL", "http://localhost:6333")
    _stamp_path         = os.path.join(VECTORSTORE_DIR, "qdrant_embed.stamp")

    def _stamp_is_fresh() -> bool:
        """Return True when the Qdrant collection exists, has the right dim,
        and was embedded after the most recent PDF change."""
        if not os.path.exists(_stamp_path):
            return False
        try:
            stamp_mtime = os.path.getmtime(_stamp_path)
            pdf_mtime   = _pdf_fingerprint(docs_raw_dir) if docs_raw_dir else 0.0
            if pdf_mtime > stamp_mtime:
                print(f"[Qdrant] PDFs changed since last embed — will re-embed.")
                return False
            # Verify the collection still exists on the server with the right dim
            _tmp = QdrantClient(url=_qdrant_url)
            info = _tmp.get_collection(COLLECTION_NAME)
            server_dim = info.config.params.vectors.size
            if server_dim != new_dim:
                print(f"[Qdrant] Dimension mismatch ({server_dim} vs {new_dim}) — re-embedding.")
                return False
            count = info.points_count
            print(f"[Qdrant] ✓ Persistent collection '{COLLECTION_NAME}' is fresh "
                  f"({count} points, {new_dim}-dim). Skipping embed.")
            return True
        except Exception as e:
            print(f"[Qdrant] Freshness check failed ({e}) — will re-embed.")
            return False

    try:
        _qclient = QdrantClient(url=_qdrant_url)
        _qclient.get_collections()
    except Exception as e:
        print(f"[Qdrant] Connection to {_qdrant_url} failed ({e}) — falling back to in-memory Qdrant.")
        _qclient = QdrantClient(location=":memory:")
    _skip_embed = _stamp_is_fresh()

    if not _skip_embed:
        # Recreate the collection from scratch (drops stale data if present)
        try:
            _qclient.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
        _qclient.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=new_dim, distance=Distance.COSINE),
        )
        print(f"[Qdrant] Collection '{COLLECTION_NAME}' created ({new_dim}-dim COSINE).")

    vectorstore = QdrantVectorStore(
        client=_qclient,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )

    # temperature=0 caused mode collapse — identical interventions across different images.
    # 0.4 gives enough variance for the model to respond to different vision evidence
    # while staying grounded. Do NOT go above 0.6 or JSON output becomes unreliable.
    # timeout/max_retries added — previously unset, so any local-vLLM hiccup under
    # concurrent specialist load (ThreadPoolExecutor firing N simultaneous requests
    # at one engine) surfaced immediately as an unretried connection error instead
    # of being retried with backoff.
    # WindowAwareChatOpenAI (not plain ChatOpenAI): every call it makes gets a generous
    # per-request timeout and a max_tokens sized to the context window remaining after
    # the prompt, unless the caller sets them explicitly. This stops both the httpx
    # read-timeout (APITimeoutError) and the input+output>window 400 across ALL call
    # sites — current and future — instead of per-call. See dual_llm.py.
    from dual_llm import WindowAwareChatOpenAI
    llm = WindowAwareChatOpenAI(
        model=MAIN_LLM,
        base_url=VLLM_BASE_URL,
        api_key="EMPTY",
        temperature=0.4,
        timeout=120,
        max_retries=3,
    )

    # ── BM25 index — load from disk or rebuild ────────────────────────────────
    _bm25_path = f"{VECTORSTORE_DIR}/bm25_index.pkl"
    if _skip_embed and os.path.exists(_bm25_path):
        print(f"[BM25] Loading cached index from {_bm25_path}...")
        with open(_bm25_path, "rb") as _bf:
            _bm25_data = _pickle.load(_bf)
        bm25_corpus   = _bm25_data["corpus"]
        bm25_metadata = _bm25_data["metadata"]
        if "texts" not in _bm25_data:
            raise RuntimeError(
                "BM25 cache at " + _bm25_path + " predates the true-case text fix "
                "(missing 'texts' key). Delete this cache file and rerun to rebuild "
                "it -- refusing to silently fall back to lowercased text."
            )
        bm25_texts    = _bm25_data["texts"]
        _bm25_index   = BM25Okapi(bm25_corpus)
        print(f"BM25 index: {len(bm25_corpus)} docs (loaded from cache)")
    else:
        bm25_corpus, bm25_metadata, bm25_texts = [], [], []
        for d in docs_to_embed:
            if d.page_content and len(d.page_content.split()) >= 5:
                bm25_corpus.append(d.page_content.lower().split())
                bm25_metadata.append(d.metadata)
                bm25_texts.append(d.page_content)
        _bm25_index = BM25Okapi(bm25_corpus) if bm25_corpus else None
        if bm25_corpus:
            with open(_bm25_path, "wb") as _bf:
                _pickle.dump(
                    {"corpus": bm25_corpus, "metadata": bm25_metadata, "texts": bm25_texts},
                    _bf,
                )
        print(f"BM25 index: {len(bm25_corpus)} docs (built fresh)")

    if not _skip_embed:
        # ── Embed and upsert in batches ───────────────────────────────────────
        # EMBED_BATCH from dual_core is the outer loop size passed to add_documents.
        # encode_kwargs batch_size=16 (set above) is the inner sentence-transformers
        # batch — the two together cap peak GPU memory per forward pass.
        print(f"Embedding {len(docs_to_embed)} documents "
              f"(outer={EMBED_BATCH}, inner=16, device={embed_device})...")
        for i in range(0, len(docs_to_embed), EMBED_BATCH):
            batch = docs_to_embed[i : i + EMBED_BATCH]
            vectorstore.add_documents(batch)
            if (i // EMBED_BATCH) % 10 == 0:
                print(f"  embedded {min(i + EMBED_BATCH, len(docs_to_embed))}/{len(docs_to_embed)}")
        print("Embedding complete.")

        # Write stamp so next restart knows the collection is current
        os.makedirs(VECTORSTORE_DIR, exist_ok=True)
        with open(_stamp_path, "w") as _sf:
            _sf.write(str(_pdf_fingerprint(docs_raw_dir) if docs_raw_dir else ""))
        print(f"[Qdrant] Stamp written → {_stamp_path}")

    # ── Save chunks to disk now that embedding succeeded ─────────────────────
    # Written here (after embedding) so a failed embed run doesn't leave a
    # cache that claims to be current but was never vectorised.
    if not _skip_embed and processed_file and all_chunks:
        save_chunks(processed_file, all_chunks)

    # Collect unique source filenames so the query rewriter can see what
    # standards are actually indexed — prevents hallucinated standard names.
    corpus_sources = sorted(set(
        c["source"] for c in all_chunks
        if c.get("source") and c.get("chunk_level") in ("L1", "L2", "L3")
    ))
    print(f"[Corpus] {len(corpus_sources)} unique sources indexed: {corpus_sources}")

    return (
        embeddings, vectorstore, llm, _bm25_index,
        docs_to_embed, bm25_corpus, bm25_metadata, bm25_texts, corpus_sources,
    )