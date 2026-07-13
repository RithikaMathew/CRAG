"""Stage 10 — AI-rendered cross-section images for the 3 shortlisted
alternatives (innovative / balanced-transitional / conventional), replacing
the removed ReportLab/ASCII diagram rendering.

Uses gpt-image-1 via UF's OpenAI-compatible proxy. `images.edit` (image-in,
image-out) is currently broken on this proxy — confirmed with a bare curl
repro, no SDK involved: consistent 500 "Attempted to access streaming
request content, without having called read()" from the LiteLLM->Azure
multipart routing layer. `images.generate` (text-only prompt, no source
image upload) avoids that code path and works, at the cost of no direct
image-to-image geometry anchor — the existing cross-section's geometry has
to be described in the prompt text instead. Swap back to `images.edit` once
UF Research Computing fixes the proxy.

Flag this to UF Research Computing before relying on this in production.
"""
import base64
import os
import re
from dual_agents.formatter import _cross_section_for_alternative

import openai
from prompt_logger import _log_prompt

# TODO(rm): move to an env var before sharing/committing this notebook/module
# — left hardcoded per explicit instruction.
_UF_PROXY_API_KEY = "sk-iTFVCmQXXMo7ILjgwQZUrw"
_UF_PROXY_BASE_URL = "https://api.ai.it.ufl.edu"

_OUTPUT_DIR = os.environ.get("CROSS_SECTION_IMAGE_DIR", "/tmp/cross_section_images")

# On by default — prints the exact prompt text sent to the image model right
# before the API call, so you can eyeball-verify width/ROW fidelity in the
# notebook output. Set CROSS_SECTION_LOG_PROMPT=0 to silence it.
_LOG_PROMPT = os.environ.get("CROSS_SECTION_LOG_PROMPT", "1") != "0"


def _client() -> openai.OpenAI:
    return openai.OpenAI(api_key=_UF_PROXY_API_KEY, base_url=_UF_PROXY_BASE_URL)


def _describe_existing_geometry(cross_section: dict) -> str:
    """Verbal geometry summary standing in for the reference image that
    images.edit would normally take — this is the piece that has to make up
    for not being able to pass the original photo/diagram directly."""
    row_ft = cross_section.get("confirmed_row_ft")
    elements = cross_section.get("elements") or []
    direction = "one-way" if cross_section.get("oneway") else "two-way"
    parts = []
    if row_ft:
        parts.append(f"existing right-of-way of approximately {row_ft:.0f} ft")
    parts.append(f"a {direction} street")
    if elements:
        el_txt = ", ".join(
            f"{e.get('label', '?')} ({e.get('width_ft', 0):.0f} ft)" for e in elements
        )
        parts.append(f"current cross-section elements: {el_txt}")
    return "; ".join(parts) if parts else "existing conditions as described above"


def _extract_proposed_pairs(alternative: dict) -> list:
    """Returns the raw [(label, width_ft), ...] pairs for the PROPOSED
    cross-section. Factored out of `_describe_proposed_geometry` so the
    same extraction can back both the prompt-text description AND a
    numeric ROW-sum check (previously the sum was never checked at all —
    the prompt just asked for widths with no verification that they
    reconciled to the corridor's confirmed ROW).

    Mirrors report_pdf/builder.py's `_alt_cross_section_elements` extraction
    order/fallbacks exactly, so the image prompt and the PDF never disagree
    about which widths exist for a given alternative:
      1. alternative["cross_section"] — direct list,
         [{"label": ..., "width_ft": ...}, ...] (feet).
      2. alternative["interventions"][*]["before_after_widths"] (or, if
         absent, ["cross_section"]) — [{"label": ..., "proposed_m"|
         "width_m"|"width_ft": ...}, ...]. Meter keys are converted to feet;
         "width_ft" is used directly if present.
      3. alternative["interventions"][*]["quantitative_specs"]
         ["before_after_widths"] — dict shape, {label: {"proposed_m"|
         "existing_m": ...}}, meters converted to feet.
    """
    pairs = []
    seen = set()

    def _add(label, width_ft):
        label = str(label or "").strip()
        if not label or width_ft <= 0:
            # Loud, not silent: an element with a label but no usable width
            # would otherwise vanish from the render prompt with no trace —
            # print so this is visible in pipeline logs instead of only
            # showing up as a mysteriously blank/unlabeled block in the image.
            if label:
                print(f"  [CrossSectionRender] ⚠ dropping element '{label}' — "
                      f"no usable width_ft ({width_ft!r})")
            return
        key = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
        if key in seen:
            return
        seen.add(key)
        pairs.append((label, width_ft))

    for el in (_cross_section_for_alternative(alternative) or []):
        if not isinstance(el, dict) or not el.get("label"):
            continue
        try:
            w_ft = float(el.get("width_ft") or 0)
        except (TypeError, ValueError):
            continue
        _add(el["label"], w_ft)

    if not pairs:
        for iv in (alternative.get("interventions") or []):
            if not isinstance(iv, dict):
                continue
            for el in (iv.get("before_after_widths") or iv.get("cross_section") or []):
                if not isinstance(el, dict) or not el.get("label"):
                    continue
                raw = el.get("proposed_m") or el.get("width_m") or el.get("width_ft")
                try:
                    width = float(str(raw).replace("(est.)", "").strip())
                except (TypeError, ValueError):
                    continue
                _add(el["label"], width if el.get("width_ft") is not None else width * 3.28084)

            baw = (iv.get("quantitative_specs") or {}).get("before_after_widths")
            if isinstance(baw, dict):
                for label, widths in baw.items():
                    if not isinstance(widths, dict):
                        continue
                    raw = widths.get("proposed_m") or widths.get("existing_m")
                    try:
                        w_m = float(str(raw).replace("(est.)", "").strip())
                    except (TypeError, ValueError):
                        continue
                    if w_m > 0:
                        _add(label, w_m * 3.28084)

    return pairs


def _describe_proposed_geometry(alternative: dict) -> str:
    """Literal 'label: width ft' text for the PROPOSED cross-section, so the
    image model is given the exact numbers the pipeline already computed
    and validated instead of having to infer widths from prose alone.

    Returns "" if no source has usable data — callers should treat that as
    "no proposed geometry available" and omit the block rather than emit an
    empty label list.
    """
    pairs = _extract_proposed_pairs(alternative)
    if not pairs:
        return ""
    return ", ".join(f"{label}: {w:.1f} ft" for label, w in pairs)


def _check_row_balance(alternative: dict, confirmed_cross_section: dict, tolerance_ft: float = 2.0) -> None:
    """Mutates `alternative` in place, setting row_flag/row_flag_reason if
    the proposed element widths don't sum to the corridor's confirmed ROW —
    and haven't already been flagged upstream. Previously the render prompt
    asked for a total ROW to be respected but nothing ever checked whether
    the widths handed to it actually summed to that total, so mismatches
    (like a corridor confirmed at 80 ft rendering as ~59 ft) went through
    silently. This is a cheap local check, no extra API call."""
    if alternative.get("row_flag"):
        return  # already flagged by an earlier stage — don't overwrite that reason
    row_ft = (confirmed_cross_section or {}).get("confirmed_row_ft")
    if not row_ft:
        return
    pairs = _extract_proposed_pairs(alternative)
    if not pairs:
        return
    total = sum(w for _, w in pairs)
    if abs(total - row_ft) > tolerance_ft:
        alternative["row_flag"] = True
        alternative["row_flag_reason"] = (
            f"proposed elements sum to {total:.1f} ft, but confirmed ROW is "
            f"{row_ft:.0f} ft"
        )
        print(f"  [CrossSectionRender] ⚠ ROW mismatch for "
              f"'{alternative.get('name', 'Alternative')}': {total:.1f} ft vs "
              f"confirmed {row_ft:.0f} ft")


def render_alternative_cross_section(
    alternative: dict,
    confirmed_cross_section: dict,
    user_query: str = "",
    road_classification: str = "",
    direction: str = "",
) -> dict:
    """Generates one cross-section image for a shortlisted alternative.
    Returns a dict with either 'image_path' or 'unavailable': True — never
    raises, per the change plan's "never let a failed image call take down
    the whole report" requirement.
    """
    name = alternative.get("name") or "Alternative"
    geometry_summary = _describe_existing_geometry(confirmed_cross_section or {})
    proposed_widths = _describe_proposed_geometry(alternative)
    _check_row_balance(alternative, confirmed_cross_section or {})
    _row_flagged = bool(alternative.get("row_flag"))
    _confirmed_row_ft = (confirmed_cross_section or {}).get("confirmed_row_ft")
    row_total_block = (
        (
            f"\nTOTAL RIGHT-OF-WAY: {_confirmed_row_ft:.0f} ft. Every element width "
            f"listed above must be labeled on the diagram exactly as given, and the "
            f"full set of labeled widths must sum to {_confirmed_row_ft:.0f} ft. Do "
            f"not omit, merge, or leave unlabeled any element that was given a width "
            f"above.\n"
        )
        if _confirmed_row_ft and not _row_flagged else
        (
            f"\nCORRIDOR RIGHT-OF-WAY: {_confirmed_row_ft:.0f} ft. Every element width "
            f"listed above must be labeled on the diagram exactly as given — do not "
            f"omit, merge, or leave unlabeled any element that was given a width — "
            f"even though the total does not reconcile to {_confirmed_row_ft:.0f} ft "
            f"(see the ROW mismatch caveat below; do not silently force the widths "
            f"to add up).\n"
            if _confirmed_row_ft else ""
        )
    )
    proposed_block = (
        (
            f"\nUse these EXACT proposed widths"
            f"{' (NOTE: see ROW caveat below — do not describe these as balanced)' if _row_flagged else ' (already ROW-balanced and feasibility-checked'}"
            f"{'' if _row_flagged else ' — render to these numbers, do not infer or round differently)'}"
            f": {proposed_widths}.\n"
        )
        if proposed_widths else ""
    )
    row_flag_block = ""
    if _row_flagged:
        _reason = alternative.get("row_flag_reason") or "proposed allocation does not match the corridor's confirmed right-of-way"
        row_flag_block = (
            f"\nCAVEAT — ROW MISMATCH (validate-and-flag, Option A: render anyway, "
            f"but make this visible rather than silently rendering it as if it fit): "
            f"{_reason}. Add a small, clearly legible text callout directly on the "
            f"diagram — e.g. \"⚠ Does not fit confirmed ROW — see report\" — so this "
            f"is visible to someone looking at the image alone, not only to a reader "
            f"of the surrounding report text.\n"
        )
        print(f"  [CrossSectionRender] ⚠ ROW flag on '{name}': {_reason} — "
              f"rendering with an in-image caveat, not refusing.")

    prompt = (
        f"A clean, labeled engineering-style road cross-section diagram "
        f"(horizontal cut, head-on view down the road) for a Complete "
        f"Streets design alternative called \"{name}\".\n\n"
        f"Draw ONLY the proposed cross-section listed below. Do NOT draw, "
        f"label, or otherwise depict the existing/current cross-section — "
        f"it is given here as background context only, not something to "
        f"render.\n\n"
        f"Existing conditions being replaced (context only, do not render): "
        f"{geometry_summary}. Road classification: "
        f"{road_classification or 'unspecified'}, direction: "
        f"{direction or 'unspecified'}.\n"
        f"{proposed_block}"
        f"{row_total_block}"
        f"{row_flag_block}\n"
        f"CRITICAL PROPORTIONAL RENDERING REQUIREMENTS:\n"
        f"- Draw every cross-section element STRICTLY PROPORTIONAL to its "
        f"explicit width in feet. A 6 ft element must be visually 60% the "
        f"width of a 10 ft element — do NOT make all elements equal width.\n"
        f"- Label EVERY element with BOTH its name AND its exact width (e.g. "
        f"'Sidewalk 6 ft', 'Travel Lane 11 ft'). No element may be unlabeled.\n"
        f"- The diagram must visually read as a to-scale engineering cross-section, "
        f"not a schematic icon strip.\n\n"
        f"Rendering requirements: color-code travel lanes gray, bike facilities "
        f"green, sidewalks light tan, parking blue-gray, medians/green "
        f"space olive green, furniture/utility zone light yellow; include a "
        f"scale bar and the title \"{name}\"; clean technical illustration "
        f"style suitable for a planning report. This image shows the "
        f"PROPOSED design only."
    )

    if _LOG_PROMPT:
        print(f"  [CrossSectionRender] ── prompt for '{name}' ──────────────────")
        print(prompt)
        print(f"  [CrossSectionRender] ── end prompt ─────────────────────────")

    # concerns2.md Issue #7: log the image-generation prompt to logs/prompts/
    _log_prompt("gemini_cross_section_image", prompt)

    try:
        result = _client().images.generate(
            model="gpt-image-1",
            prompt=prompt,
            size="1536x1024",
        )
        image_b64 = result.data[0].b64_json
        os.makedirs(_OUTPUT_DIR, exist_ok=True)
        safe_name = "".join(c if c.isalnum() else "_" for c in name)[:60]
        path = os.path.join(_OUTPUT_DIR, f"{safe_name}.png")
        with open(path, "wb") as f:
            f.write(base64.b64decode(image_b64))
        return {"image_path": path}
    except Exception as e:
        print(f"  [CrossSectionRender] ⚠ Image generation failed for '{name}': {e}")
        return {"unavailable": True, "error": str(e)}


def render_shortlisted_alternatives(
    alternatives: list,
    tier_indices: dict,
    confirmed_cross_section: dict,
    user_query: str = "",
    road_classification: str = "",
    direction: str = "",
) -> None:
    """Mutates `alternatives` in place, stamping cross_section_image_path or
    cross_section_image_unavailable — matching the keys formatter.py already
    reads. Only the 3 shortlisted tiers get an image; everything else is
    left untouched (no key at all), which formatter.py already treats as
    'no image was ever attempted for this one'."""
    for tier_key in ("conventional", "transitional", "innovative"):
        idx = tier_indices.get(tier_key)
        if idx is None or not (0 <= idx < len(alternatives)):
            continue
        alt = alternatives[idx]
        result = render_alternative_cross_section(
            alt, confirmed_cross_section, user_query=user_query,
            road_classification=road_classification, direction=direction,
        )
        if result.get("image_path"):
            alt["cross_section_image_path"] = result["image_path"]
            print(f"  [CrossSectionRender] ✓ {tier_key}: '{alt.get('name')}' -> {result['image_path']}")
        else:
            alt["cross_section_image_unavailable"] = True