"""
dual_ingest.py  –  PDF ingestion pipeline for RAG / Qdrant

Key optimisations over the original:
  1. pdfplumber opened ONCE per PDF (not once per page) via _PlumberHandle.
  2. PDFs processed in parallel with ProcessPoolExecutor using spawn context
     (safe for SLURM, avoids fitz/pdfplumber fd leaks on fork).
  3. Worker count read from SLURM_CPUS_PER_TASK; falls back to os.cpu_count().
  4. `import re` hoisted to module level (was re-imported on every header test).
  5. `sliding_chunks` tracks buffer length with an int instead of re-joining
     the whole list on every overlap pop.
  6. image-only page check deferred until text is confirmed short (avoids
     fitz image-list scan on normal pages).
  7. tqdm + os imported at module level.
"""

import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from tqdm import tqdm

import fitz  # PyMuPDF – text + annotations

try:
    import pdfplumber
    _HAS_PDFPLUMBER = True
except ImportError:
    pdfplumber = None
    _HAS_PDFPLUMBER = False

# ── tunables ──────────────────────────────────────────────────────────────────
CHUNK_SIZE, CHUNK_OVERLAP = 600, 120

TIER_MAP = {
    "fdot":        "standard",
    "fhwa":        "standard",
    "ada":         "standard",
    "aashto":      "standard",
    "prowag":      "standard",
    "mutcd":       "standard",
    "nacto":       "complete_streets_guide",
    "ite":         "complete_streets_guide",
    "pps":         "complete_streets_guide",
    "streetdesign":"complete_streets_guide",
    "nchrp":       "proven_research",
    "trb":         "proven_research",
    "journal":     "proven_research",
    "accident":    "proven_research",
    "conference":  "emerging",
    "pilot":       "emerging",
    "preprint":    "emerging",
}

# ── pre-compiled header patterns (avoids re.compile overhead per call) ────────
_HDR_PATTERNS = [
    re.compile(r"^\d+[\.\d\-]*\s+[A-Z]"),
    re.compile(r"^(CHAPTER|SECTION|ARTICLE)\s", re.I),
    re.compile(r"^[A-Z][A-Z\s\-&]{8,}$"),
    re.compile(r"^\d+[\-\.]\d+\s"),
]


# ── helpers ───────────────────────────────────────────────────────────────────

def classify_tier(filename: str) -> str:
    low = filename.lower()
    for kw, tier in TIER_MAP.items():
        if kw in low:
            return tier
    return "proven_research"


def extract_year(filename: str) -> int:
    m = re.search(r"(20\d{2}|19\d{2})", filename)
    return int(m.group(1)) if m else 0


def truncate_at_sentence(text: str, max_chars: int = 2000) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rfind(". ")
    return text[: cut + 1] if cut > 0 else text[:max_chars]


def _is_section_header(s: str) -> bool:
    """Return True if *s* looks like a section heading."""
    if len(s) >= 100:
        return False
    if s.isupper():
        return True
    return any(p.match(s) for p in _HDR_PATTERNS)


def sliding_chunks(
    text: str, source: str, tier: str,
    section_title: str, page_num: int, year: int,
) -> list[dict]:
    """Split *text* into overlapping sentence-boundary chunks."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    buf: list[str] = []
    buf_len = 0
    results: list[dict] = []

    base = {"source": source, "tier": tier, "chunk_level": "L3",
            "section_title": section_title, "page": page_num, "year": year}

    for sent in sentences:
        buf.append(sent)
        buf_len += len(sent) + 1          # +1 for the space separator

        if buf_len >= CHUNK_SIZE:
            results.append({**base, "text": " ".join(buf)})

            # trim front until buffer is ≤ CHUNK_OVERLAP chars
            while buf and buf_len > CHUNK_OVERLAP:
                removed = buf.pop(0)
                buf_len -= len(removed) + 1

    if buf:
        results.append({**base, "text": " ".join(buf)})

    return results


# ── pdfplumber single-open context ────────────────────────────────────────────

class _PlumberHandle:
    """
    Opens pdfplumber once and exposes per-page table extraction.
    Falls back silently if pdfplumber is unavailable.
    """
    def __init__(self, filepath: str):
        self._pdf = None
        if _HAS_PDFPLUMBER:
            try:
                self._pdf = pdfplumber.open(filepath)
            except Exception as e:
                print(f"  [PLUMBER OPEN] {os.path.basename(filepath)}: {e}")

    def extract_tables(self, page_num: int) -> list[dict]:
        if self._pdf is None:
            return []
        try:
            if page_num >= len(self._pdf.pages):
                return []
            tables = self._pdf.pages[page_num].extract_tables()
            structured: list[dict] = []
            for table in tables:
                if not table or len(table) < 2:
                    continue
                headers = [str(h).strip() for h in table[0]]
                for row in table[1:]:
                    row_dict = {
                        headers[i]: str(v).strip() if v else ""
                        for i, v in enumerate(row)
                        if i < len(headers)
                    }
                    structured.append(row_dict)
            return structured
        except Exception as e:
            print(f"  [TABLE p{page_num}]: {e}")
            return []

    def close(self):
        if self._pdf is not None:
            try:
                self._pdf.close()
            except Exception:
                pass


# ── per-page helpers ──────────────────────────────────────────────────────────

def _extract_annotations(page) -> list[str]:
    annots: list[str] = []
    try:
        for annot in page.annots() or []:
            info = annot.info
            text = (info.get("content", "") or info.get("title", "")).strip()
            if text:
                annots.append(f"[ANNOTATION] {text}")
    except Exception:
        pass
    return annots


# ── main per-PDF worker (runs inside child process) ───────────────────────────

def extract_pdf_hierarchical(filepath: str) -> list[dict]:
    """
    Parse one PDF and return all chunks.
    Designed to be called from a worker process — opens each library handle
    exactly once and closes them on exit.
    """
    fname = os.path.basename(filepath)
    tier  = classify_tier(fname)
    year  = extract_year(fname)

    # Open both handles once
    try:
        fitz_doc = fitz.open(filepath)
    except Exception as e:
        print(f"  [FITZ OPEN] {fname}: {e}")
        return []

    plumber = _PlumberHandle(filepath)

    chunks: list[dict] = [
        {
            "text": f"Document: {fname}. Tier: {tier}. Pages: {len(fitz_doc)}.",
            "source": fname, "tier": tier, "chunk_level": "L1",
            "section_title": "Document Overview", "page": 0, "year": year,
        }
    ]

    current_section = "Introduction"
    section_buffer: list[str] = []

    try:
        for page_num, page in enumerate(fitz_doc):
            # ── text + annotations ──────────────────────────────────────────
            text = page.get_text().strip()

            annot_texts = _extract_annotations(page)
            if annot_texts:
                text += " " + " ".join(annot_texts)

            # ── table rows serialised as readable text ──────────────────────
            for row in plumber.extract_tables(page_num):
                row_str = " | ".join(f"{k}: {v}" for k, v in row.items() if v)
                if row_str:
                    text += f"\n[TABLE ROW] {row_str}"

            # ── skip empty / image-only pages ───────────────────────────────
            if not text or len(text) < 30:
                # Only call get_images() on pages that are actually short
                if page.get_images():
                    print(f"  [SKIP] image-only page {page_num} in {fname}")
                continue

            # ── section detection + chunking ────────────────────────────────
            for line in text.split("\n"):
                s = line.strip()
                if not s:
                    continue
                if _is_section_header(s) and len(section_buffer) > 50:
                    section_text = " ".join(section_buffer)
                    chunks.append({
                        "text": truncate_at_sentence(section_text, 2000),
                        "source": fname, "tier": tier, "chunk_level": "L2",
                        "section_title": current_section,
                        "page": page_num + 1, "year": year,
                    })
                    chunks.extend(sliding_chunks(
                        section_text, fname, tier,
                        current_section, page_num + 1, year,
                    ))
                    current_section = s
                    section_buffer  = []
                else:
                    section_buffer.append(s)

    finally:
        fitz_doc.close()
        plumber.close()

    return chunks


# ── parallel entry-point ──────────────────────────────────────────────────────

def _worker(filepath: str) -> tuple[str, list[dict] | None, str | None]:
    """Top-level function for the worker process (must be picklable)."""
    try:
        return filepath, extract_pdf_hierarchical(filepath), None
    except Exception as exc:
        return filepath, None, str(exc)


def load_all_chunks_from_dir(docs_raw_dir: str) -> list[dict]:
    """
    Load and chunk all PDFs in *docs_raw_dir* using parallel workers.

    Worker count: SLURM_CPUS_PER_TASK → os.cpu_count() → 1.
    Uses the 'spawn' multiprocessing context so it is safe on SLURM nodes
    where fitz/pdfplumber may not survive a raw fork.
    """
    pdf_files = [
        os.path.join(docs_raw_dir, f)
        for f in os.listdir(docs_raw_dir)
        if f.lower().endswith(".pdf")
    ]

    if not pdf_files:
        print("  [WARN] No PDFs found – returning built-in sample chunk.")
        return [
            {
                "text": (
                    "NACTO Urban Street Design Guide: protected bike lanes "
                    "require a minimum 5-ft cycle track with a 2-ft buffer "
                    "from moving traffic."
                ),
                "source": "sample_nacto.pdf",
                "tier": "complete_streets_guide",
                "chunk_level": "L2",
                "section_title": "Protected Bike Lanes",
                "page": 1,
                "year": 2023,
            }
        ]

    # ── SLURM-aware worker count ──────────────────────────────────────────────
    n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    # Cap at number of PDFs – no point spawning more workers than files
    n_workers = min(n_workers, len(pdf_files))
    print(f"  [INFO] Processing {len(pdf_files)} PDFs with {n_workers} workers.")

    all_chunks: list[dict] = []
    ctx = get_context("spawn")   # safe for SLURM; avoids fd-leak on fork

    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
        futures = {pool.submit(_worker, fp): fp for fp in pdf_files}
        for fut in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="PDFs",
            unit="pdf",
        ):
            fp, chunks, err = fut.result()
            fname = os.path.basename(fp)
            if err:
                print(f"  [PDF] {fname}: {err}")
            elif chunks:
                all_chunks.extend(chunks)

    return all_chunks