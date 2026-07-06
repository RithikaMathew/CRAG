import json
import re
from langchain_core.documents import Document

# Module-level caches for cross-encoder reranker
_CROSS_ENCODER = None
_CROSS_ENCODER_LOADED = False
_RERANK_FALLBACK_NOTED = False

_TOC_DOT_LEADER_RE = re.compile(r"(?:\.\s*){5,}")
_NUMERIC_ROW_RE    = re.compile(r"^[\s\d.,;:%$/-]{10,}$", re.M)

def _repair_unescaped_quotes(s: str) -> str:
    """Escape stray double-quotes that appear *inside* a JSON string value.

    LLMs frequently emit natural-language fields containing literal quote
    marks (e.g. ``"reason": "the driver's "stop and go" pattern"``). A naive
    in_string toggle on every unescaped ``"`` treats that inner quote as the
    string terminator, which desyncs bracket/brace counting and produces
    errors like "Expecting property name enclosed in double quotes" or
    "Expecting ',' delimiter" deep into the payload — even though the JSON
    is otherwise well-formed.

    This walks the string and re-escapes any quote that is NOT structurally
    valid as a string delimiter — i.e. not immediately followed (modulo
    whitespace) by one of `, : } ]` or end-of-string — while leaving
    correctly-placed delimiters and existing ``\\"`` escapes untouched.
    Shared by ``_repair_json_array`` and ``_extract_json_payload`` since both
    parse free-text LLM output that can contain this same malformation.
    """
    out = []
    in_string = False
    escape = False
    n = len(s)
    i = 0
    while i < n:
        ch = s[i]
        if escape:
            out.append(ch)
            escape = False
            i += 1
            continue
        if ch == "\\":
            out.append(ch)
            escape = True
            i += 1
            continue
        if ch == '"':
            if not in_string:
                in_string = True
                out.append(ch)
                i += 1
                continue
            j = i + 1
            while j < n and s[j] in " \t\r\n":
                j += 1
            _valid_follow = (j >= n) or (s[j] in ",:}]")
            if _valid_follow:
                in_string = False
                out.append(ch)
            else:
                out.append('\\"')
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _repair_json_array(text: str):
    """
    Parse a JSON array from an LLM response that may be malformed.
    """
    clean = text.strip().replace("```json", "").replace("```", "").strip()

    # Fast path: already valid
    try:
        result = json.loads(clean)
        if isinstance(result, list):
            return result
        raise ValueError(f"Expected list, got {type(result).__name__}")
    except json.JSONDecodeError:
        pass

    # Slow path: try to collect every [...] block on its own line and merge
    merged: list = []
    for line in clean.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            chunk = json.loads(line)
            if isinstance(chunk, list):
                merged.extend(chunk)
            elif isinstance(chunk, (str, dict)):
                merged.append(chunk)
        except json.JSONDecodeError:
            try:
                # A single malformed line (e.g. an unescaped inner quote) would
                # otherwise be silently dropped here, quietly shrinking the
                # returned array instead of surfacing the malformation.
                repaired_line = _repair_unescaped_quotes(line)
                chunk = json.loads(repaired_line)
                if isinstance(chunk, list):
                    merged.extend(chunk)
                elif isinstance(chunk, (str, dict)):
                    merged.append(chunk)
            except Exception as _line_repair_exc:
                # Either the repair still didn't produce valid JSON, or the
                # repair step itself hit something unexpected. Either way,
                # one bad line should not abort an otherwise-recoverable
                # multi-line array — log it and move on to the next line.
                print(
                    f"  [JSONRepair] ⚠ skipping unrepairable line in "
                    f"_repair_json_array ({type(_line_repair_exc).__name__}: "
                    f"{_line_repair_exc}): {line[:120]!r}"
                )
                continue

    if merged:
        return merged

    # Last resort: extract the outermost [...] span
    start = clean.find("[")
    end   = clean.rfind("]")
    if start != -1 and end > start:
        candidate = re.sub(r",\s*([}\]])", r"\1", clean[start : end + 1])
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            return json.loads(_repair_unescaped_quotes(candidate))

    raise json.JSONDecodeError("No JSON array found", clean, 0)


def _llm_text(response):
    return response.content if hasattr(response, "content") else str(response)


def _rrf_fusion(dense, sparse, k=60):
    bucket = {}
    for rank, (doc, _) in enumerate(dense):
        key = doc.page_content[:80]
        entry = bucket.setdefault(key, {"doc": doc, "score": 0.0})
        entry["score"] += 1.0 / (k + rank + 1)
    for rank, (doc, _) in enumerate(sparse):
        key = doc.page_content[:80]
        entry = bucket.setdefault(key, {"doc": doc, "score": 0.0})
        entry["score"] += 1.0 / (k + rank + 1)
    return [
        (item["doc"], item["score"])
        for item in sorted(bucket.values(), key=lambda x: x["score"], reverse=True)
    ]


def _get_cross_encoder():
    global _CROSS_ENCODER, _CROSS_ENCODER_LOADED
    if _CROSS_ENCODER_LOADED:
        return _CROSS_ENCODER
    _CROSS_ENCODER_LOADED = True
    try:
        from sentence_transformers import CrossEncoder
        _CROSS_ENCODER = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    except Exception:
        _CROSS_ENCODER = None
    return _CROSS_ENCODER


def _is_structurally_noisy(text: str, min_words: int = 8,
                            min_alpha_ratio: float = 0.4) -> bool:
    stripped = (text or "").strip()
    if not stripped:
        return True

    words = stripped.split()
    if len(words) < min_words:
        return True

    non_space = sum(1 for ch in stripped if not ch.isspace())
    alpha     = sum(1 for ch in stripped if ch.isalpha())
    if non_space and (alpha / non_space) < min_alpha_ratio:
        return True

    if _TOC_DOT_LEADER_RE.search(stripped):
        return True

    if _NUMERIC_ROW_RE.search(stripped):
        return True

    return False


def _extract_json_payload(text: str):
    clean = (text or "").strip()
    clean = clean.replace("```json", "```").replace("```JSON", "```")
    if "```" in clean:
        parts = [p.strip() for p in clean.split("```") if p.strip()]
        jsonish = [p for p in parts if p.startswith(("{", "["))]
        if jsonish:
            clean = jsonish[0]

    # Fast path: already valid JSON
    try:
        return json.loads(clean)
    except Exception:
        pass

    starts = [i for i in [clean.find("{"), clean.find("[")] if i != -1]
    if not starts:
        raise ValueError("No JSON object or array found in model response")
    start = min(starts)
    opener = clean[start]
    closer = "}" if opener == "{" else "]"

    depth = 0
    in_string = False
    escape = False
    end = -1
    for i, ch in enumerate(clean[start:], start):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                end = i
                break

    if end <= start:
        end = clean.rfind(closer)
    if end <= start:
        raise ValueError("Found JSON opener but no matching closing bracket")

    candidate = clean[start:end + 1]
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        # Most common real-world cause at this point: the LLM emitted a
        # literal unescaped quote inside a string value (e.g. a persona's
        # narrative text), which desyncs the brace/bracket counting above
        # and produces errors like "Expecting property name enclosed in
        # double quotes" deep into the payload even though the JSON is
        # otherwise well-formed. Repair and retry once; if it still fails,
        # let the JSONDecodeError propagate rather than swallow it, so a
        # genuinely malformed payload surfaces to the caller instead of
        # silently returning nothing.
        repaired = _repair_unescaped_quotes(candidate)
        return json.loads(repaired)


def _queries_from_json(infra: dict, land_use: str, road_env: str) -> list:
    return []