import json
import re
from dual_core import llm
from .definition import DESIGN_DIMENSIONS


def _as_int_id(v):
    """Coerce an intervention id to int. LLM-returned JSON may carry a string
    id ('5'), which breaks max() when mixed with int ids. Non-numeric/None -> 0."""
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def _unique_dimension(base: str, seen: set) -> str:
    base = re.sub(r"_\d+$", "", (base or "").strip()) or "design_dimension"
    if base not in seen:
        return base
    n = 2
    while f"{base}_{n}" in seen:
        n += 1
    return f"{base}_{n}"


def _validate_interventions(ivs: list, vision_desc: str = "") -> list:
    issues = []
    _osm_lane_m = re.search(
        r"LANE COUNT \(OSM authoritative\):\s*(\d+)", vision_desc or "", re.I
    )
    if _osm_lane_m:
        _osm_lane_count = int(_osm_lane_m.group(1))
        for iv in ivs:
            rc = iv.get("road_context") or {}
            lc_str = rc.get("lane_config", "")
            lc_nums = re.findall(r"\d+", lc_str)
            if lc_nums:
                _model_lane_count = int(lc_nums[0])
                if _model_lane_count != _osm_lane_count:
                    issues.append(
                        f"⚠ Lane count contradiction: model road_context reports "
                        f"{_model_lane_count} lanes ('{lc_str}') but OSM authoritative "
                        f"says {_osm_lane_count}. Overriding road_context to OSM value."
                    )
                    rc["lane_config"] = re.sub(
                        r"\d+", str(_osm_lane_count), lc_str, count=1
                    )
                    iv["road_context"] = rc
                break

    split_additions = []
    for iv in ivs:
        title_lower = iv.get("title", "").lower()
        has_sidewalk = any(k in title_lower for k in ["sidewalk", "pedestrian path", "ped path"])
        has_bike = any(k in title_lower for k in ["bike lane", "cycle track", "bicycle lane", "buffered bike", "bike lanes"])
        if has_sidewalk and has_bike:
            next_id = max((_as_int_id(x.get("id")) for x in ivs), default=0) + len(split_additions) + 1
            orig_title = iv.get("title", "")
            orig_desc  = iv.get("description", "")

            sidewalk_iv = dict(iv)
            sidewalk_iv["id"] = iv["id"]
            for kw in ["sidewalk", "pedestrian path", "ped path"]:
                if kw in orig_title.lower():
                    sidewalk_iv["title"] = orig_title
                    break
            else:
                sidewalk_iv["title"] = orig_title.replace("Bike Lane", "").replace("Bicycle Lane", "").replace("Cycle Track", "").strip(" and ,/")
            sidewalk_iv["track"] = "compliance"
            sidewalk_iv["design_dimension"] = "pedestrian_cyclist_access"
            sidewalk_iv["standard_cited"] = "ADA PROWAG 2023 §R301–R305"
            if any(k in orig_desc.lower() for k in ["sidewalk", "pedestrian", "ped path", "prowag"]):
                sidewalk_iv["description"] = orig_desc
            else:
                sidewalk_iv["description"] = (
                    f"Pedestrian component of bundled item: {orig_desc}"
                )

            bike_iv = dict(iv)
            bike_iv["id"] = next_id
            for kw in ["bike lane", "bicycle lane", "cycle track", "buffered bike"]:
                if kw in orig_title.lower():
                    bike_iv["title"] = orig_title
                    break
            else:
                bike_iv["title"] = orig_title.replace("Sidewalk", "").replace("Pedestrian Path", "").strip(" and ,/")
            bike_iv["track"] = "innovation"
            bike_iv["design_dimension"] = "multimodal_separation"
            bike_iv["standard_cited"] = "NACTO Urban Bikeway Design Guide"
            if any(k in orig_desc.lower() for k in ["bike", "cycle", "bicycle", "nacto"]):
                bike_iv["description"] = orig_desc
            else:
                bike_iv["description"] = (
                    f"Cycling component of bundled item: {orig_desc}"
                )

            iv.update(sidewalk_iv)
            split_additions.append(bike_iv)
            issues.append(
                f"id:{iv['id']} — bundled 'sidewalks + bike lanes' split into "
                f"two items: compliance sidewalk (id:{iv['id']}) + "
                f"innovation bike lane (id:{next_id})."
            )
    ivs.extend(split_additions)

    for iv in ivs:
        typo_key = "why_designers skip"
        if typo_key in iv:
            if not iv.get("why_designers_skip", "").strip():
                iv["why_designers_skip"] = iv[typo_key]
            del iv[typo_key]
            issues.append(
                f"id:{iv['id']} — removed typo key 'why_designers skip' "
                f"(kept 'why_designers_skip')."
            )

    seen_dims: set = set()
    for iv in ivs:
        dim = iv.get("design_dimension", "").strip()
        if not dim:
            raise ValueError(
                f"Intervention id:{iv.get('id', '?')} has blank design_dimension. "
                f"Fix ideation LLM output — no dimension fallback is applied."
            )
        elif dim in seen_dims:
            new_dim = _unique_dimension(dim, seen_dims)
            issues.append(
                f"id:{iv['id']} — dimension '{dim}' already used; "
                f"renamed to '{new_dim}' to preserve intent."
            )
            iv["design_dimension"] = new_dim
            dim = new_dim
        seen_dims.add(dim)

    if len(ivs) > 15:
        issues.append(
            f"⚠ Generated {len(ivs)} items (unusual). Verify for duplicates."
        )

    for iv in ivs:
        iv.pop("prerequisite_for", None)
        iv.pop("depends_on", None)

    _HEDGE_MARKERS = re.compile(
        r"not (?:clearly )?visible|could not be confirmed|cannot be confirmed|"
        r"\[no [^\[\]]*visible|not visible in (?:either|this) view|"
        r"presence (?:is )?unknown|unable to (?:determine|confirm)",
        re.I,
    )
    _ABSOLUTE_ABSENCE_CLAIM = re.compile(
        r"\bthere (?:is|are) no\b|\bno (?:marked )?(?:crosswalks?|curb ramps?|"
        r"sidewalks?|tactile (?:warning )?(?:surfaces?|domes?)|signals?)\b "
        r"(?:exist|are present|are provided)|\babsen(?:ce|t)\b|"
        r"\bcompletely (?:lacks|missing)\b|\bdoes not (?:have|exist)\b",
        re.I,
    )
    for iv in ivs:
        if iv.get("track") == "probable":
            continue
        evidence_text = " ".join(
            (iv.get(k) or "") for k in ("image_evidence", "vision_evidence")
        )
        claim_text = f"{iv.get('title','')} {iv.get('description','')}"
        if _HEDGE_MARKERS.search(evidence_text) and _ABSOLUTE_ABSENCE_CLAIM.search(claim_text):
            issues.append(
                f"id:{iv['id']} — escalation guard: evidence is hedged "
                f"('not visible'/'could not be confirmed') but title/description "
                f"asserts absolute absence on a confirmed track. Downgrading to "
                f"'probable' and rewriting evidence per the not-visible≠absent rule."
            )
            iv["track"] = "probable"
            if not (iv.get("title") or "").startswith("[PROBABLE]"):
                iv["title"] = f"[PROBABLE] {iv.get('title', '')}".strip()
            iv["image_evidence"] = (
                "Feature presence could not be confirmed from the available "
                "view(s); recommend field verification."
            )
            iv["vision_evidence"] = iv["image_evidence"]
            if not (iv.get("why_needed") or "").strip():
                iv["why_needed"] = (
                    "Field verification required to confirm presence/absence — "
                    "cannot determine from mid-block photography."
                )

    if vision_desc and ivs:
        _n_before = len(ivs)
        fix_prompt = (
            "You are auditing Complete Streets intervention FIELDS (not the interventions themselves). "
            "You MUST return ALL interventions — do NOT remove, merge, or drop any item. "
            f"The input list has EXACTLY {_n_before} items. Your output MUST also have EXACTLY {_n_before} items. "
            "Your only job is to fix field values that are physically impossible:\n"
            "  • If an intervention proposes a signal device where vision says no signal exists: "
            "change track='probable' and prefix title with '[PROBABLE] '.\n"
            "  • If image_evidence contains boilerplate ('vision description notes...', 'as described'): "
            "replace with a specific phrase from the vision text, or '[SPECULATIVE]'.\n"
            "  • If why_designers_skip is generic ('budget constraints', 'lack of political will'): "
            "replace with a specific institutional barrier.\n"
            "NEVER remove interventions. NEVER reduce the list length. "
            "Return ONLY a valid JSON array of ALL intervention objects, no markdown fences.\n\n"
            f"VISION DESCRIPTION:\n{vision_desc}\n\n"
            f"INTERVENTIONS JSON:\n{json.dumps(ivs, indent=2)}"
        )
        try:
            from dual_retrieval import _extract_json_payload, _llm_text
            # This field-fix call sends ALL interventions as JSON plus ~3 KB of
            # vision text, so it is far heavier than a normal call and can exceed
            # the shared 120 s llm timeout. Give this one call more headroom via a
            # per-call override (kwargs forward to the OpenAI client's request
            # timeout) without slowing every other call. The except below is the
            # graceful backstop if it still times out.
            resp = _llm_text(llm.invoke(fix_prompt, timeout=240))
            corrected = _extract_json_payload(resp)
            if isinstance(corrected, dict) and isinstance(corrected.get("interventions"), list):
                corrected = corrected["interventions"]
            if isinstance(corrected, list):
                corrected_dicts = [iv for iv in corrected if isinstance(iv, dict)]
                if len(corrected_dicts) < _n_before:
                    print(
                        f"  [Validation] ⚠ Field-fix pass returned {len(corrected_dicts)} items "
                        f"(expected {_n_before}) — rejected to prevent culling. "
                        f"Original {_n_before} items preserved."
                    )
                else:
                    for pos, (orig_iv, fixed_iv) in enumerate(zip(ivs, corrected_dicts)):
                        fixed_iv["id"] = orig_iv.get("id", pos + 1)
                    ivs = corrected_dicts[:_n_before]
                    issues.append(
                        f"LLM field-fix pass applied (fields only, {_n_before} items preserved)."
                    )
        except Exception as e:
            print(f"  [Validation] field-fix skipped ({e}).")

    _PHASES = {"SHORT_TERM", "MEDIUM_TERM", "LONG_TERM"}
    _MODES = {"pedestrian", "cyclist", "transit", "vehicle"}
    for iv in ivs:
        ve = (iv.get("vision_evidence") or "").strip()
        if not ve:
            ve = (iv.get("image_evidence") or "").strip()
        if not ve or iv.get("track") == "probable":
            ve = ve or "[SPECULATIVE]"
        iv["vision_evidence"] = ve

        spec = iv.get("design_spec")
        if not isinstance(spec, dict):
            spec = {}
        for k in ("width", "buffer", "colour", "placement"):
            if not (spec.get(k) or "").strip():
                spec[k] = "per local standard"
        iv["design_spec"] = spec

        mode = (iv.get("modal_priority") or "").strip().lower()
        if mode not in _MODES:
            text = (iv.get("title", "") + " " + iv.get("description", "")).lower()
            if any(k in text for k in ("freight", "truck", "loading", "turning radius")):
                mode = "vehicle"
            elif any(k in text for k in ("bike", "cycle", "bicycle")):
                mode = "cyclist"
            elif "transit" in text or "bus" in text:
                mode = "transit"
            else:
                mode = "pedestrian"
        iv["modal_priority"] = mode

        if not (iv.get("responsible_party") or "").strip():
            iv["responsible_party"] = "Local roadway authority (infer; verify jurisdiction)"
        phase = (iv.get("phasing") or "").strip().upper()
        iv["phasing"] = phase if phase in _PHASES else "MEDIUM_TERM"
        if not (iv.get("coordination_required") or "").strip():
            iv["coordination_required"] = "n/a"

    if issues:
        print("  [Validation] Post-parse corrections applied:")
        for issue in issues:
            print(f"    ⚠  {issue}")

    if vision_desc:
        greening_ivs = [
            iv for iv in ivs
            if "placemaking_greening" in (iv.get("design_dimension") or "").lower()
            or ("green" in (iv.get("design_dimension") or "").lower()
                and "placemaking" in (iv.get("design_dimension") or "").lower())
        ]
        if len(greening_ivs) > 1:
            surplus = greening_ivs[1:]
            ivs = [iv for iv in ivs if iv not in surplus]
            print(f"  [Validation] ⚠ Greening cap: removed {len(surplus)} surplus "
                  f"placemaking_greening item(s) — max 1 allowed. "
                  f"Removed: {[iv.get('title','?')[:50] for iv in surplus]}")
        for iv in greening_ivs[:1]:
            other_titles = [
                x.get("title", "") for x in ivs
                if x is not iv
            ]
            judge_prompt = (
                "You are auditing one 'placemaking_greening' intervention from a "
                "Complete Streets design alternative for whether it stands alone as "
                "pure decoration/amenity, or is genuinely tied to a structural change "
                "(e.g. a road diet, bioswale, sidewalk widening, buffer zone, median, "
                "traffic-calming redesign, cross-section change).\n\n"
                "A greening item counts as structurally tied if its OWN description "
                "describes a structural change, OR if it explicitly integrates with "
                "another intervention in this same alternative that is structural.\n\n"
                f"GREENING ITEM:\nTitle: {iv.get('title','')}\n"
                f"Description: {iv.get('description','')}\n\n"
                f"OTHER INTERVENTIONS IN THIS ALTERNATIVE:\n"
                + "\n".join(f"- {t}" for t in other_titles) + "\n\n"
                f"VISION DESCRIPTION (corridor context):\n{vision_desc}\n\n"
                "Respond with ONLY a JSON object, no other text:\n"
                '{"is_standalone_decoration": true|false, "reason": "<one sentence>"}'
            )
            try:
                from dual_retrieval import _extract_json_payload, _llm_text
                resp = _llm_text(llm.invoke(judge_prompt, timeout=60))
                verdict = _extract_json_payload(resp)
                if isinstance(verdict, dict) and verdict.get("is_standalone_decoration") is True:
                    if iv.get("confidence_override") != "low_confidence":
                        iv["confidence_override"] = "low_confidence"
                        iv["confidence_reason"] = (
                            "Greening/placemaking check: "
                            + (str(verdict.get("reason", "")).strip()
                               or "Flagged as standalone decoration not tied to a "
                                  "structural change.")
                        )
                        print(f"  [Validation] ⚠ Greening item '{iv.get('title','?')[:60]}' "
                              f"flagged low_confidence (LLM judged standalone decoration): "
                              f"{verdict.get('reason','')}")
            except Exception as e:
                print(f"  [Validation] Greening structural check skipped ({e}).")

    if vision_desc:
        _ENV_CLAIM_TERMS = ("stormwater", "heat island", "flooding", "drainage",
                             "urban heat", "ponding", "runoff")
        for iv in ivs:
            blob = (iv.get("title","") + " " + iv.get("description","")).lower()
            if not any(t in blob for t in _ENV_CLAIM_TERMS):
                continue
            if iv.get("confidence_override") == "low_confidence":
                continue  # already flagged by an earlier check
            judge_prompt = (
                "You are auditing one Complete Streets intervention for whether its "
                "environmental claim (stormwater management, heat-island reduction, "
                "flooding, drainage, runoff) is actually supported by the vision "
                "description, or fabricated from generic surface-condition observations "
                "like cracked/degraded pavement alone.\n\n"
                "The claim is SUPPORTED only if the vision description mentions "
                "something beyond generic pavement wear — e.g. actual drainage issues, "
                "ponding/standing water, heat exposure, lack of shade/tree canopy, or "
                "flooding history. Cracks, patching, or general surface degradation "
                "ALONE do not support an environmental claim.\n\n"
                f"INTERVENTION:\nTitle: {iv.get('title','')}\n"
                f"Description: {iv.get('description','')}\n\n"
                f"VISION DESCRIPTION:\n{vision_desc}\n\n"
                "Respond with ONLY a JSON object, no other text:\n"
                '{"is_fabricated_environmental_claim": true|false, "reason": "<one sentence>"}'
            )
            try:
                from dual_retrieval import _extract_json_payload, _llm_text
                resp = _llm_text(llm.invoke(judge_prompt, timeout=60))
                verdict = _extract_json_payload(resp)
                if isinstance(verdict, dict) and verdict.get("is_fabricated_environmental_claim") is True:
                    iv["confidence_override"] = "low_confidence"
                    iv["confidence_reason"] = (
                        "Environmental-claim check: "
                        + (str(verdict.get("reason", "")).strip()
                           or "Environmental claim not supported by vision evidence "
                              "beyond generic surface wear.")
                    )
                    print(f"  [Validation] ⚠ '{iv.get('title','?')[:55]}' flagged "
                          f"low_confidence (LLM judged fabricated environmental claim): "
                          f"{verdict.get('reason','')}")
            except Exception as e:
                print(f"  [Validation] Environmental-claim check skipped ({e}).")

    _CHICANE_PATTERN = re.compile(
        r"\b(chicane|alternating narrowing|raised median.*traffic.calm|"
        r"traffic.calm.*raised median|choker)\b",
        re.I,
    )
    _COMMERCIAL_SIGNALS_PAT = re.compile(
        r"\b(commercial|retail|storefront|parking turnover|downtown|"
        r"main street|mixed.use|transit|freight|loading zone|curb.side)\b",
        re.I,
    )
    _is_commercial_context = bool(_COMMERCIAL_SIGNALS_PAT.search(vision_desc or ""))
    for iv in ivs:
        blob = (iv.get("title", "") + " " + iv.get("description", ""))
        if _CHICANE_PATTERN.search(blob) and _is_commercial_context:
            if iv.get("confidence_override") != "low_confidence":
                iv["confidence_override"] = "low_confidence"
                iv["confidence_reason"] = (
                    "Chicanes and alternating-narrowing treatments are rarely appropriate "
                    "on corridors with active commercial frontage, parking turnover, or "
                    "freight/transit access. Verify suitability with a context-sensitive "
                    "traffic calming study before including in a design alternative."
                )
                print(f"  [Validation] ⚠ '{iv.get('title','?')[:55]}' flagged low_confidence: "
                      f"chicane on commercial context.")

    return ivs


def _scrub_vision(text: str) -> str:
    if not text:
        return text
    import re as _re
    for _ in range(4):
        text = _re.sub(r"\\boxed\{([^{}]*)\}", r"\1", text)
        text = _re.sub(r"\\text\{([^{}]*)\}", r"\1", text)
    text = _re.sub(r"\\[a-zA-Z]+\{([^{}]{0,300})\}", r"\1", text)
    text = _re.sub(r"\\[a-zA-Z]+\b", "", text)
    text = _re.sub(r"\n*#{0,4}\s*Final Answer\b.*$", "", text,
                   flags=_re.DOTALL | _re.IGNORECASE)
    # Collapse pipeline-internal lane-count reconciliation brackets before this
    # text reaches any downstream LLM prompt. Previously only stripped at final
    # report-render time (dual_report/helpers.py::strip_hitl_correction_leaks),
    # so every persona-eval, roadway-engineer, ideation, and mediator prompt was
    # seeing the raw "[VISION STATED X — OVERRIDDEN BY OSM: Y]" annotation as
    # part of the vision description text, not just its resolved value Y.
    # Same regex as strip_hitl_correction_leaks, kept in sync intentionally.
    text = _re.sub(
        r"\[VISION STATED [^\]]+ OVERRIDDEN BY OSM:\s*([^\]]+)\]",
        r"\1",
        text,
        flags=_re.IGNORECASE,
    )
    text = _re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _recover_partial_interventions(text: str) -> list:
    import re as _re

    m = _re.search(r'"interventions"\s*:\s*\[', text)
    if not m:
        return []

    pos = m.end()
    depth = 0
    obj_start = None
    objects = []

    while pos < len(text):
        ch = text[pos]
        if ch == '{':
            if depth == 0:
                obj_start = pos
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0 and obj_start is not None:
                candidate = text[obj_start:pos + 1]
                candidate = _re.sub(r",\s*([}\]])", r"\1", candidate)
                try:
                    obj = json.loads(candidate)
                    if isinstance(obj, dict):
                        objects.append(obj)
                except Exception:
                    pass
                obj_start = None
        elif ch == ']' and depth == 0:
            break
        pos += 1

    return objects