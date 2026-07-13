"""OpenStreetMap (Overpass API) road-corridor lookup.

Used to populate Section 2 (Current Knowledge) with real-world road attributes
when the caller supplies a `lat`/`lon`. Entirely optional — if no coordinate is
provided the pipeline skips this lookup and Section 2 falls back to vision-only
inference.
"""

import math
import requests


# ── Stopwords filtered out before name-matching ───────────────────────────────
# These are common prepositions / articles that appear in road names across
# multiple languages and would cause false-positive matches if two roads both
# happen to contain the same stopword (e.g. Italian "di", English "of", "the").
# Tokens in this set are stripped from BOTH the hint and the OSM tag value before
# any overlap test.  Only meaningful content words (street name proper nouns,
# numbers, directional codes) are compared.
_STOPWORDS = {
    # English
    "the", "of", "at", "in", "on", "to", "by", "and", "or", "via", "for",
    "from", "with", "near", "old", "new",
    # Spanish
    "de", "del", "la", "el", "los", "las", "al", "en", "y",
    # Italian
    "di", "del", "della", "degli", "delle", "da", "dal", "dalle", "agli",
    "alla", "alle", "allo", "ai", "il", "lo", "le", "gli", "un", "una",
    # French
    "du", "des", "les", "sur", "sous", "aux", "au",
    # Portuguese
    "das", "dos", "do", "da",
    # German
    "der", "die", "das", "dem", "den", "am", "im", "an",
}


# ── State → DOT abbreviation map ─────────────────────────────────────────────
# Used to prevent FDOT appearing in Texas reports, Caltrans in New York, etc.
# Extend as needed.  Pipeline should call `get_state_dot(osm)` and use the
# returned abbreviation wherever agency names appear in prompts or report text.
STATE_DOT = {
    "AL": "ALDOT",  "AK": "DOT&PF", "AZ": "ADOT",   "AR": "ARDOT",
    "CA": "Caltrans","CO": "CDOT",  "CT": "ConnDOT", "DE": "DelDOT",
    "FL": "FDOT",   "GA": "GDOT",   "HI": "HDOT",   "ID": "ITD",
    "IL": "IDOT",   "IN": "INDOT",  "IA": "Iowa DOT","KS": "KDOT",
    "KY": "KYTC",   "LA": "LADOTD", "ME": "MaineDOT","MD": "MDOT SHA",
    "MA": "MassDOT","MI": "MDOT",   "MN": "MnDOT",  "MS": "MDOT",
    "MO": "MoDOT",  "MT": "MDT",    "NE": "NDOT",    "NV": "NDOT",
    "NH": "NHDOT",  "NJ": "NJDOT",  "NM": "NMDOT",  "NY": "NYSDOT",
    "NC": "NCDOT",  "ND": "NDDOT",  "OH": "ODOT",    "OK": "ODOT",
    "OR": "ODOT",   "PA": "PennDOT","RI": "RIDOT",   "SC": "SCDOT",
    "SD": "SDDOT",  "TN": "TDOT",   "TX": "TxDOT",  "UT": "UDOT",
    "VT": "VTrans", "VA": "VDOT",   "WA": "WSDOT",  "WV": "WVDOT",
    "WI": "WisDOT", "WY": "WYDOT",  "DC": "DDOT",
}


def get_state_dot(osm: dict) -> str:
    """Return the correct state DOT abbreviation for this road's jurisdiction.

    Reads ``osm["addr_state"]`` (populated by ``parse_osm_elements`` from the
    dominant way's ``addr:state`` tag, or from a reverse-geocode result stored
    by the pipeline).  Falls back to a generic placeholder when the state is
    unknown so that no incorrect agency name leaks into the report.
    """
    state = (osm or {}).get("addr_state", "")
    if isinstance(state, str):
        state = state.strip().upper()
    return STATE_DOT.get(state, "State DOT (verify jurisdiction)")


def fetch_osm_data(lat, lon, radius_m=100, road_name_hint=None):
    """Query OSM Overpass API for road corridor data around a coordinate.

    Returns a parsed dict (see ``parse_osm_elements``) or ``None`` on failure so
    the pipeline can degrade gracefully without a hard error.

    Retry logic: if parse_osm_elements rejects the dominant way (wrong type or
    name mismatch), the radius is doubled and the query retried once. This handles
    the common case where the coordinate is slightly offset from the road centreline.
    """
    def _run_query(r):
        query = f"""
    [out:json][timeout:25];
    (
      way(around:{r},{lat},{lon})["highway"];
      node(around:{r},{lat},{lon})["highway"="traffic_signals"];
      node(around:{r},{lat},{lon})["crossing"];
    );
    out body; >; out skel qt;
    """
        headers = {
            "User-Agent": "CRAG-RoadPipeline/1.0 (academic research; rithika@ufl.edu)",
            "Accept": "application/json",
        }
        endpoints = [
            "https://overpass-api.de/api/interpreter",
            "https://overpass.kumi.systems/api/interpreter",
        ]
        for url in endpoints:
            try:
                response = requests.get(
                    url, params={"data": query}, headers=headers, timeout=30
                )
                response.raise_for_status()
                return response.json()
            except Exception as e:
                print(f"  [OSM] lookup failed at {url}: {e}")
        return None

    print(f"  [OSM] Fetching corridor data for ({lat}, {lon})...")
    data = _run_query(radius_m)
    if data is None:
        print(f"  [OSM] all endpoints failed for ({lat}, {lon}) — continuing without OSM data.")
        return None

    result = parse_osm_elements(data, lat=lat, lon=lon, road_name_hint=road_name_hint)
    if result is not None:
        return result

    # parse_osm_elements returned None — no valid dominant way found within radius_m.
    # Retry with 2× radius (one retry only to avoid hammering Overpass).
    retry_r = radius_m * 2
    print(f"  [OSM] Retrying with radius {retry_r}m...")
    data2 = _run_query(retry_r)
    if data2 is None:
        print(f"  [OSM] Retry also failed — continuing without OSM data.")
        return None
    result2 = parse_osm_elements(data2, lat=lat, lon=lon, road_name_hint=road_name_hint)
    if result2 is None:
        print(f"  [OSM] No valid dominant way found even at {retry_r}m — skipping OSM data.")
    return result2


def parse_osm_elements(data, lat=None, lon=None, road_name_hint=None):
    """Extract relevant road attributes from OSM response.

    When lat/lon are provided, selects the dominant way by proximity —
    the way whose nodes are on average closest to the query point.
    This prevents a nearby side-street from overriding the target road.
    """
    result = {
        "road_classification": None,
        "road_name": None,
        "lane_count": None,
        "speed_limit_kmh": None,
        "sidewalk": None,
        "cycleway": None,
        "crossing_nodes": 0,
        "traffic_signals": 0,
        "dual_carriageway": None,
        "divider": None,
        "median": None,
        "oneway": None,
        "surface": None,
        "width_m": None,
        "lit": None,
        "bus_route": None,
        "parking_lane_left": None,
        "parking_lane_right": None,
        "ref": None,
        "addr_state": None,   # populated from addr:state tag; used for STATE_DOT lookup
    }

    elements = data.get("elements", [])

    # Build node id → (lat, lon) lookup
    node_coords = {}
    for el in elements:
        if el["type"] == "node" and "lat" in el and "lon" in el:
            node_coords[el["id"]] = (el["lat"], el["lon"])

    ways = [el for el in elements if el["type"] == "way"]

    def _way_distance(way):
        """Mean distance (metres) from way nodes to query point."""
        if lat is None or lon is None:
            return 0.0
        node_ids = way.get("nodes", [])
        coords = [node_coords[n] for n in node_ids if n in node_coords]
        if not coords:
            return float("inf")
        mean_lat = sum(c[0] for c in coords) / len(coords)
        mean_lon = sum(c[1] for c in coords) / len(coords)
        dlat = (mean_lat - lat) * 111320
        dlon = (mean_lon - lon) * 111320 * math.cos(math.radians(lat))
        return math.sqrt(dlat**2 + dlon**2)

    _CLASS_PRIORITY = [
        "motorway", "trunk", "primary", "secondary", "tertiary",
        "unclassified", "residential", "living_street", "service",
    ]

    # Normalise hint for fuzzy matching.
    # Strip stopwords from the raw token list so that common prepositions /
    # articles shared by many road names cannot cause a false-positive match
    # (e.g. Italian "di" appearing in both the hint "Via di Roma" and an
    # unrelated road "Corso di Porta Ticinese").
    #
    # We keep two filtered sets:
    #   _hint_words_long  — content tokens >3 chars (meaningful proper nouns)
    #   _hint_words_all   — ALL non-stopword tokens, catches short refs like
    #                        "A1", "SR7", "US1" that are ≤3 chars but meaningful
    _raw_hint_tokens = (road_name_hint or "").lower().split()
    _hint_words_all  = {w for w in _raw_hint_tokens if w not in _STOPWORDS}
    _hint_words_long = {w for w in _hint_words_all  if len(w) > 3}

    if road_name_hint:
        print(f"  [OSM] Road name hint: {road_name_hint!r} "
              f"→ long-tokens={sorted(_hint_words_long)}, all-tokens={sorted(_hint_words_all)}")
    else:
        print("  [OSM] Road name hint: (none — dominant way selected by proximity + class only)")

    def _strip_stopwords(token_seq):
        """Return a set of tokens with stopwords removed."""
        return {t for t in token_seq if t not in _STOPWORDS}

    def _name_matches(tags):
        """True if any name/ref tag shares a meaningful (non-stopword) token with the hint.

        Matching strategy (in priority order):
          1. Long-token overlap (>3 chars, non-stopword) against name/alt_name/name:en tags.
          2. Any non-stopword token overlap against ref/route-ref tags (catches "SR 7", "A1").
          3. Any non-stopword token overlap against name tags (catches short names like "Oak").

        Stopwords are filtered from OSM tag values as well as the hint so that
        a road named "Corso di Porta" cannot match hint "Via di Roma" on the
        shared token "di".
        """
        if not _hint_words_all:
            return False
        # Long-token match on descriptive name fields
        for key in ("name", "name:en", "name:it", "alt_name"):
            val_tokens = _strip_stopwords((tags.get(key) or "").lower().split())
            if _hint_words_long and (_hint_words_long & val_tokens):
                return True
        # Any-token match on ref fields (road numbers, route codes)
        for key in ("ref", "route_ref", "network_ref"):
            val_tokens = _strip_stopwords((tags.get(key) or "").lower().split())
            if _hint_words_all & val_tokens:
                return True
        # Any-token match on name fields (handles short names after stopword removal)
        for key in ("name", "name:en", "alt_name"):
            val_tokens = _strip_stopwords((tags.get(key) or "").lower().split())
            if _hint_words_all & val_tokens:
                return True
        return False

    # Ways that are pedestrian/cycling infrastructure — never the target road
    _EXCLUDE_HW = {"pedestrian", "footway", "cycleway", "path", "steps",
                   "bridleway", "track", "corridor"}

    def _way_priority(way):
        tags = way.get("tags", {})
        hw = tags.get("highway", "")
        # Hard-exclude non-vehicular ways so they can never beat a road
        if hw in _EXCLUDE_HW:
            return (9999, 9999)
        try:
            cls_rank = _CLASS_PRIORITY.index(hw)
        except ValueError:
            cls_rank = len(_CLASS_PRIORITY)
        dist = _way_distance(way)
        # Name-match boost: treat a matching road as 60m closer in priority
        dist_adj = max(0, dist - 60) if _name_matches(tags) else dist
        # Bucket distance to 30m so roads within 30m are treated as equally close;
        # within a bucket, higher-class road wins.
        return (int(dist_adj / 30), cls_rank)

    ways_sorted = sorted(ways, key=_way_priority)

    # ── Guard: reject a dominant way that is pedestrian/cycling infrastructure ──
    # Fires when Overpass returns no driveable ways within the radius (coordinate
    # slightly off, or road is mapped further away than radius_m).
    # Also rejects when a road_name_hint is supplied but the dominant way shares no
    # meaningful token with it — avoids silently returning data for the wrong street.
    def _dominant_is_valid(way):
        tags = way.get("tags", {})
        hw   = tags.get("highway", "")
        if hw in _EXCLUDE_HW:
            return False
        if road_name_hint and not _name_matches(tags):
            return False
        return True

    # Log which road won so mismatches are visible in the console
    if ways_sorted:
        top = ways_sorted[0]
        top_tags = top.get("tags", {})
        top_valid = _dominant_is_valid(top)
        print(f"  [OSM] Dominant way selected: '{top_tags.get('name', '(unnamed)')}' "
              f"[{top_tags.get('highway', '?')}] "
              f"dist≈{_way_distance(top):.0f}m"
              + (" ✓" if top_valid else " ✗ REJECTED (excluded type or name mismatch)"))
        if not top_valid:
            for runner in ways_sorted[1:4]:
                rt = runner.get("tags", {})
                print(f"  [OSM]   runner-up: '{rt.get('name','(unnamed)')}' "
                      f"[{rt.get('highway','?')}] dist≈{_way_distance(runner):.0f}m "
                      f"name_match={_name_matches(rt)}")
            print(f"  [OSM] ⚠ No valid dominant way found within radius — "
                  f"OSM data will be skipped to avoid reporting data for the wrong road.")
            return None
    else:
        print(f"  [OSM] No ways found within radius.")
        return None

    # Fill from dominant way first, supplement from others for missing fields.
    # When a name hint is supplied, only pull supplementary data from ways that
    # also match the hint (or have no name — they may be unnumbered segments of
    # the same road). This prevents cross-street attributes bleeding in.
    def _supplement_ok(way):
        if not road_name_hint:
            return True
        tags = way.get("tags", {})
        hw   = tags.get("highway", "")
        if hw in _EXCLUDE_HW:
            return False
        name = tags.get("name") or tags.get("name:en") or ""
        if not name:
            return True   # unnamed segment — likely the same road, include it
        return _name_matches(tags)

    for way in ways_sorted:
        if not _supplement_ok(way):
            continue
        tags = way.get("tags", {})
        result["road_classification"] = result["road_classification"] or tags.get("highway")
        result["road_name"] = result["road_name"] or tags.get("name") or tags.get("name:en")
        result["lane_count"] = result["lane_count"] or tags.get("lanes")
        result["speed_limit_kmh"] = result["speed_limit_kmh"] or tags.get("maxspeed")
        result["sidewalk"] = result["sidewalk"] or tags.get("sidewalk")
        result["cycleway"] = result["cycleway"] or tags.get("cycleway")
        result["dual_carriageway"] = result["dual_carriageway"] or tags.get("dual_carriageway")
        result["divider"] = result["divider"] or tags.get("divider")
        result["median"] = result["median"] or tags.get("median")
        result["oneway"] = result["oneway"] or tags.get("oneway")
        result["surface"] = result["surface"] or tags.get("surface")
        result["width_m"] = result["width_m"] or tags.get("width")
        result["lit"] = result["lit"] or tags.get("lit")
        result["parking_lane_left"] = result["parking_lane_left"] or tags.get("parking:lane:left")
        result["parking_lane_right"] = result["parking_lane_right"] or tags.get("parking:lane:right")
        result["ref"] = result["ref"] or tags.get("ref")
        result["addr_state"] = result["addr_state"] or tags.get("addr:state")
        if tags.get("bus") == "yes" or tags.get("route_ref"):
            result["bus_route"] = result["bus_route"] or tags.get("route_ref") or "yes"

    for el in elements:
        if el["type"] == "node":
            tags = el.get("tags", {})
            if tags.get("highway") == "traffic_signals":
                result["traffic_signals"] += 1
            if "crossing" in tags:
                result["crossing_nodes"] += 1

    return result


def format_osm_for_context(osm):
    """Render parsed OSM attributes as a short readable block for prompts/report.

    Returns "" when there is nothing useful, so callers can simply skip it.
    Also returns a separate ``median_flag`` key used by the pipeline to inject
    a cross-check warning when OSM signals a divided road but vision may have
    missed the median.
    """
    if not osm:
        return ""

    # ── Detect divided/boulevard road from explicit OSM divided-road tags only ──
    # IMPORTANT: oneway=yes alone must NOT trigger this flag.  A one-way street
    # is not necessarily divided — E. 6th St in Austin is one-way but has no
    # median.  Only explicit divided-road tags qualify:
    #   • dual_carriageway=yes   (the definitive OSM divided-road tag)
    #   • divider=*              (physical divider present)
    #   • median=*               (median present)
    # Two separate parallel one-way ways in OSM (the dual-carriageway pattern)
    # would each carry oneway=yes, but that is resolved at the way-selection
    # level, not here.
    is_divided = (
        osm.get("dual_carriageway") == "yes"
        or osm.get("divider") not in (None, "", "no")
        or osm.get("median") not in (None, "", "no")
    )

    rows = [
        ("Road name", osm.get("road_name")),
        ("Road ref / route number", osm.get("ref")),
        ("Road classification", osm.get("road_classification")),
        ("Lane count", osm.get("lane_count")),
        ("One-way", osm.get("oneway")),
        ("Speed limit", osm.get("speed_limit_kmh")),
        ("Surface", osm.get("surface")),
        ("Width (m)", osm.get("width_m")),
        ("Lit", osm.get("lit")),
        ("Sidewalk", osm.get("sidewalk")),
        ("Cycleway", osm.get("cycleway")),
        ("Dual carriageway", osm.get("dual_carriageway")),
        ("Divider / median type", osm.get("divider") or osm.get("median")),
        ("Parking lane (left)", osm.get("parking_lane_left")),
        ("Parking lane (right)", osm.get("parking_lane_right")),
        ("Bus route", osm.get("bus_route")),
        ("Crossing nodes (within radius)", osm.get("crossing_nodes")),
        ("Traffic signals (within radius)", osm.get("traffic_signals")),
        ("Jurisdiction / state DOT", get_state_dot(osm)),
    ]
    _PLACEHOLDER_DOT = "State DOT (verify jurisdiction)"
    lines = [
        f"- **{label}:** {val}"
        for label, val in rows
        if val not in (None, "", 0) and val != _PLACEHOLDER_DOT
    ]
    # Always surface counts even when zero, since "0 crossings" is informative.
    if osm.get("crossing_nodes") == 0:
        lines.append("- **Crossing nodes (within radius):** 0")
    if osm.get("traffic_signals") == 0:
        lines.append("- **Traffic signals (within radius):** 0")

    # Prominent divided-road notice so the ideation LLM cannot miss it
    if is_divided:
        lines.insert(0,
            "- **⚠ DIVIDED ROAD / BOULEVARD DETECTED** — OSM tags indicate a central "
            "median, divider, or dual-carriageway layout. Ensure the vision audit and "
            "all interventions account for the central reservation as a design opportunity."
        )

    if not lines:
        return ""
    return "OpenStreetMap corridor data (source of truth for existing geometry):\n" + "\n".join(lines)


def osm_is_divided(osm) -> bool:
    """Return True when OSM data confirms a physically divided road / boulevard.

    Only explicit divided-road tags qualify.  ``oneway=yes`` alone does NOT
    indicate a divided road — a one-way street without a median is not divided.
    The divided-road pattern in OSM (two parallel one-way ways) is handled at
    the way-selection level in ``parse_osm_elements``, not here.
    """
    if not osm:
        return False
    return (
        osm.get("dual_carriageway") == "yes"
        or osm.get("divider") not in (None, "", "no")
        or osm.get("median") not in (None, "", "no")
    )


# ══════════════════════════════════════════════════════════════════════════════
#  HITL CROSS-SECTION CONFIRMATION
# ══════════════════════════════════════════════════════════════════════════════

# Tolerance for ROW balance checks (~6 inches / 0.15 m)
ROW_SUM_TOLERANCE_FT = 2.0


def _classify_cross_section_label(raw: str) -> str:
    """Map freeform label text to a canonical element label."""
    low = (raw or "").lower().strip()
    if any(k in low for k in ("travel lane", "through lane", "carriage", "vehicle lane")):
        return "travel_lane"
    if low in ("lane", "lanes") or low.endswith(" lane"):
        return "travel_lane"
    if "sidewalk" in low or "footway" in low or "pedestrian" in low:
        return "sidewalk"
    if "parking" in low or "park lane" in low:
        return "parking"
    if any(k in low for k in ("bike", "cycle", "bicycle")):
        return "bike"
    if any(k in low for k in ("median", "separator", "refuge", "centre", "center")):
        return "median"
    if "buffer" in low or "strip" in low:
        return "buffer"
    if "shoulder" in low:
        return "shoulder"
    return "other"


def _to_feet(value: float, unit: str) -> float:
    u = (unit or "ft").lower().strip().rstrip("'")
    if u in ("m", "metre", "metres", "meter", "meters"):
        return round(value * 3.28084, 2)
    return round(float(value), 2)


def _extract_standalone_widths(raw_lines: list[str]) -> list[float]:
    """Return bare width-only lines such as ``11'`` or ``10.5 ft``."""
    import re as _re

    pat = _re.compile(r"^(\d+(?:\.\d+)?)\s*(?:'|\u2019|ft|feet)?\s*$", _re.I)
    widths: list[float] = []
    for ln in raw_lines:
        low = ln.lower()
        if any(k in low for k in ("total right", "row total", "total row", "number of", "lane count")):
            continue
        m = pat.match(ln.strip())
        if m:
            widths.append(float(m.group(1)))
    return widths


def _classify_width_sequence(widths: list[float]) -> list[tuple[str, float]]:
    """Infer element kinds from a left-to-right list of bare widths."""
    n = len(widths)
    if n < 4:
        return []

    best_start, best_len = 1, 1
    i = 1
    while i < n - 1:
        j = i + 1
        while j < n - 1 and abs(widths[j] - widths[i]) < 0.05:
            j += 1
        run_len = j - i
        if run_len > best_len:
            best_len = run_len
            best_start = i
        i = max(i + 1, j)

    if best_len < 2:
        return []

    lane_start = best_start
    lane_end = best_start + best_len
    before = widths[:lane_start]
    after = widths[lane_end:]
    elems: list[tuple[str, float]] = []

    def _emit_edge(seq: list[float], *, left: bool) -> None:
        if not seq:
            return
        if len(seq) == 1:
            elems.append(("sidewalk", seq[0]))
        elif len(seq) == 2:
            if left:
                elems.extend([("sidewalk", seq[0]), ("parking", seq[1])])
            else:
                elems.extend([("parking", seq[0]), ("sidewalk", seq[1])])
        else:
            elems.append(("sidewalk", seq[0]))
            for w in seq[1:-1]:
                elems.append(("parking", w))
            elems.append(("parking" if left else "sidewalk", seq[-1]))

    _emit_edge(before, left=True)
    for w in widths[lane_start:lane_end]:
        elems.append(("travel_lane", w))
    _emit_edge(after, left=False)
    return elems


def _elements_from_classified_rows(classified: list[tuple[str, float]]) -> list[dict]:
    elements: list[dict] = []
    lane_i = 0
    has_left_sw = has_left_pk = has_left_bk = False
    for kind, width_ft in classified:
        if kind == "travel_lane":
            lane_i += 1
            elements.append({
                "label": f"Travel Lane {lane_i}",
                "width_ft": width_ft,
                "source": "nl_parse",
            })
        elif kind == "sidewalk":
            side = "Left" if not has_left_sw else "Right"
            has_left_sw = True
            elements.append({"label": f"{side} Sidewalk", "width_ft": width_ft, "source": "nl_parse"})
        elif kind == "parking":
            side = "Left" if not has_left_pk else "Right"
            has_left_pk = True
            elements.append({"label": f"{side} Parking", "width_ft": width_ft, "source": "nl_parse"})
        elif kind == "bike":
            side = "Left" if not has_left_bk else "Right"
            has_left_bk = True
            elements.append({"label": f"{side} Bike Lane", "width_ft": width_ft, "source": "nl_parse"})
        elif kind == "median":
            elements.append({"label": "Median", "width_ft": width_ft, "source": "nl_parse"})
        else:
            elements.append({"label": "Element", "width_ft": width_ft, "source": "nl_parse"})
    return elements


def _finalize_nl_geometry_result(
    elements: list[dict],
    stated_total_ft: float | None,
) -> dict | None:
    if len(elements) < 2:
        return None
    inferred_total = round(sum(e["width_ft"] for e in elements), 2)
    result: dict = {"elements": elements, "source": "nl_parse"}
    if stated_total_ft is not None:
        delta = abs(inferred_total - stated_total_ft)
        result["stated_row_ft"] = stated_total_ft
        result["inferred_row_ft"] = inferred_total
        if delta <= ROW_SUM_TOLERANCE_FT:
            print(
                f"  [NL parse] ✓ Inferred ROW {inferred_total:.1f} ft matches stated "
                f"total {stated_total_ft:.1f} ft (Δ={delta:.1f} ft)."
            )
            result["confirmed_row_ft"] = stated_total_ft
        else:
            print(
                f"  [NL parse] ⚠ Inferred ROW {inferred_total:.1f} ft vs stated "
                f"{stated_total_ft:.1f} ft (Δ={delta:.1f} ft) — using inferred geometry."
            )
            result["confirmed_row_ft"] = inferred_total
    else:
        result["confirmed_row_ft"] = inferred_total
    lane_count = sum(1 for e in elements if "travel lane" in e["label"].lower())
    if lane_count:
        result["lane_count"] = lane_count
    return result


def parse_nl_cross_section_geometry(text: str) -> dict | None:
    """Parse freeform or bulleted cross-section prose into structured elements.

  Extracts every numeric+unit pair, associates each with the nearest label
  keyword on the same line, infers lane count from travel-lane entries, and
  validates the inferred sum against any stated total ROW.  Returns a dict
  with ``elements`` when at least two labelled widths are found.
    """
    import re as _re
    if not (text or "").strip():
        return None

    raw_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not raw_lines:
        raw_lines = [text.strip()]
    raw_lines = [_re.sub(r"^[\s•\-*]+", "", ln).strip() for ln in raw_lines]

    stated_total_ft: float | None = None
    for ln in raw_lines:
        low = ln.lower()
        m = _re.search(
            r"(?:total\s+(?:right[\s\-]?of[\s\-]?way|row|width)|row\s+total|"
            r"right[\s\-]?of[\s\-]?way(?:\s+width)?)\s*[:=]?\s*"
            r"(\d+(?:\.\d+)?)\s*(ft|feet|m|metres?|meters?|')?",
            low,
        )
        if m:
            stated_total_ft = _to_feet(float(m.group(1)), m.group(2) or "ft")
            break
        m2 = _re.search(
            r"(\d+(?:\.\d+)?)\s*(ft|feet|m|metres?|meters?|')\s+total\b",
            low,
        )
        if m2:
            stated_total_ft = _to_feet(float(m2.group(1)), m2.group(2))
            break

    standalone_widths = _extract_standalone_widths(raw_lines)
    if len(standalone_widths) >= 4:
        classified = _classify_width_sequence(standalone_widths)
        if classified:
            elements = _elements_from_classified_rows(classified)
            result = _finalize_nl_geometry_result(elements, stated_total_ft)
            if result:
                print(
                    f"  [NL parse] Parsed {len(elements)} element(s) from "
                    f"{len(standalone_widths)} standalone width line(s)."
                )
                return result

    width_pat = _re.compile(
        r"(?:(?:^|[\s•\-*]+)(?P<label>[a-zA-Z][a-zA-Z\s/\-]{0,40}?)\s+)?"
        r"(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>ft|feet|m|metres?|meters?|')\b",
        _re.I,
    )

    parsed_rows: list[tuple[str, float]] = []
    for ln in raw_lines:
        low_ln = ln.lower()
        if any(k in low_ln for k in ("total right", "row total", "number of", "lane count")):
            continue
        for m in width_pat.finditer(ln):
            label_raw = (m.group("label") or "").strip(" -•*\t")
            if not label_raw:
                # Associate with nearest keyword on the same line before the number.
                before = ln[: m.start()].lower()
                for kw, aliases in (
                    ("travel_lane", ("travel lane", "through lane", " lane")),
                    ("sidewalk", ("sidewalk", "footway")),
                    ("parking", ("parking",)),
                    ("bike", ("bike", "cycle")),
                    ("median", ("median",)),
                ):
                    if any(a in before for a in aliases):
                        label_raw = kw
                        break
            kind = _classify_cross_section_label(label_raw or ln)
            width_ft = _to_feet(float(m.group("value")), m.group("unit"))
            if width_ft <= 0:
                continue
            parsed_rows.append((kind, width_ft))

    if len(parsed_rows) < 2:
        return None

    elements = _elements_from_classified_rows(parsed_rows)
    return _finalize_nl_geometry_result(elements, stated_total_ft)


def _parse_nl_corrections(text: str) -> dict:
    """Parse free-text cross-section corrections into a key=value dict.

    Handles common natural-language descriptions a user might type instead of
    the ``key=value`` format.  Returns a (possibly empty) corrections dict that
    ``apply_hitl_corrections`` can consume directly.

    Recognised patterns
    -------------------
    parking:
        "parking on both sides", "parking on each side", "parking lanes",
        "parking on left/right", "no parking", "remove parking"
    lanes:
        "X lanes", "X travel lanes", "X through lanes"
    oneway:
        "one way", "one-way", "two way", "two-way", "bidirectional"
    sidewalk:
        "sidewalk is X ft", "X ft sidewalk"
    median:
        "median", "no median", "remove median"
    """
    import re as _re
    t = text.lower()
    corrections: dict = {}

    row_match = _re.search(
        r"(?:total\s+(?:right[\s\-]?of[\s\-]?way|row|width)|"
        r"right[\s\-]?of[\s\-]?way(?:\s+width)?|row)\s*[:=]?\s*"
        r"(\d+(?:\.\d+)?)\s*(ft|feet|m|metres?|meters?|')?",
        t,
    )
    if row_match:
        corrections["row_ft"] = str(_to_feet(float(row_match.group(1)), row_match.group(2) or "ft"))

    # ── parking ──────────────────────────────────────────────────────────────
    def _width_near(keyword: str) -> str | None:
        patterns = (
            rf"(\d+(?:\.\d+)?)\s*(?:ft|feet|')\s*(?:[a-z\s\-]*\s)?{keyword}",
            rf"{keyword}[a-z\s\-]*?(\d+(?:\.\d+)?)\s*(?:ft|feet|')",
        )
        for pat in patterns:
            m = _re.search(pat, t)
            if m:
                return m.group(1)
        return None

    if _re.search(r"no parking|remove parking", t):
        corrections["parking"] = "0"
    elif _re.search(r"parking.*(both|each|either|two|2).*side|"
                    r"(both|each|either|two|2).*side.*parking|"
                    r"parking on both", t):
        # User confirmed parking on both sides; use 8 ft default unless explicit.
        corrections["parking"] = _width_near("parking") or "8"
    elif _re.search(r"parking", t):
        # Generic mention of parking — add at default 8 ft
        corrections["parking"] = _width_near("parking") or "8"

    # ── lane count ───────────────────────────────────────────────────────────
    lane_match = _re.search(r"(\d+)\s*(?:travel\s+|through\s+)?lanes?", t)
    if lane_match:
        corrections["lanes"] = lane_match.group(1)

    for line in text.splitlines():
        ll = line.lower().strip()
        lane_width_match = _re.search(
            r"(\d+(?:\.\d+)?)[ \t]*(?:ft|feet|')[ \t]*(?:travel[ \t]+|through[ \t]+)?lanes?\b|"
            r"(?:travel[ \t]+|through[ \t]+)?lane(?:[ \t]+width)?[ \t]*(?:is|=|:)?[ \t]*"
            r"(\d+(?:\.\d+)?)[ \t]*(?:ft|feet|')",
            ll,
        )
        if lane_width_match:
            corrections["lane_width"] = lane_width_match.group(1) or lane_width_match.group(2)
            break

    # ── oneway ───────────────────────────────────────────────────────────────
    # Two-way/bidirectional patterns are checked FIRST and win outright. This
    # matters when the correction text quotes OSM's (wrong) claim inline, e.g.
    # "OSM says oneway:yes but this is incorrect, it's two-way" — the literal
    # substring "one way" appears in that sentence even though the user's
    # actual correction is two-way. Checking two-way first means an explicit
    # two-way statement always overrides an incidental "one way" substring.
    if _re.search(r"two[\s\-]?way|bidirectional|both\s+direction", t):
        corrections["oneway"] = "no"
    elif _re.search(r"one[\s\-]?way", t):
        corrections["oneway"] = "yes"

    # ── sidewalk width ───────────────────────────────────────────────────────
    sw_match = _re.search(
        r"(\d+(?:\.\d+)?)\s*(?:ft|feet|')\s*sidewalk|"
        r"sidewalks?\s+(?:width\s+)?(?:is\s+)?(\d+(?:\.\d+)?)\s*(?:ft|feet|')", t)
    if sw_match:
        corrections["sidewalk"] = sw_match.group(1) or sw_match.group(2)

    # ── median ───────────────────────────────────────────────────────────────
    if _re.search(r"no median|remove median", t):
        corrections["median"] = "0"
    elif _re.search(r"median", t):
        med_match = _re.search(
            r"(\d+(?:\.\d+)?)\s*ft\s*median|median\s+(?:is\s+)?(\d+(?:\.\d+)?)\s*ft", t)
        if med_match:
            corrections["median"] = med_match.group(1) or med_match.group(2)

    return corrections


def _prompt_user_note(prompt: str) -> str:
    """Notebook-safe prompt: prefer IPython kernel.input (Jupyter often EOFs on stdlib input())."""
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        from IPython import get_ipython
        ip = get_ipython()
        if ip is not None and getattr(ip, "kernel", None) is not None:
            return ip.kernel.input(prompt)
    except Exception:
        pass
    try:
        return input(prompt)
    except EOFError:
        try:
            from IPython import get_ipython
            ip = get_ipython()
            if ip is not None and getattr(ip, "kernel", None) is not None:
                return ip.kernel.input(prompt)
        except Exception:
            pass
        raise


def _ensure_cross_section_element_ids(elements: list) -> list:
    """Assign a fresh, position-based id to each cross-section element,
    ALWAYS overwriting any existing id.

    IDs are only meant to be stable within a single LLM-ops round-trip
    (catalog -> operations -> apply). Elements can carry stale ids left
    over from an earlier HITL round -- e.g. apply_hitl_corrections()
    rebuilds the known-category elements fresh but preserves
    non-known-category elements (bike lanes, turn lanes, buffers) as-is,
    stale id and all. If those stale ids are left alone here, they can
    collide with the freshly numbered elements (e.g. two different
    elements both ending up as "elem-3"), which silently collapses one
    of them when the ops-application step keys by id. Renumbering
    unconditionally on every call closes that collision path. This
    mirrors apply_cross_section_operations(), which already renumbers
    unconditionally on its output side.
    """
    out = []
    for i, elem in enumerate(elements or []):
        row = dict(elem)
        row["id"] = f"elem-{i + 1}"
        out.append(row)
    return out


def _parse_cross_section_operations_llm(note: str, elements: list) -> list:
    """Use the LLM to convert a freeform cross-section correction note into
    structured add/edit/delete operations against the current element catalog.
    Mirrors dual_hitl.py's _parse_issue_operations_llm for identified issues.
    """
    from dual_core import llm, log_token_usage
    from dual_retrieval import _extract_json_payload, _llm_text
    import json as _json

    catalog = [
        {"id": e["id"], "label": e.get("label", ""), "width_ft": e.get("width_ft")}
        for e in elements
    ]
    prompt = (
        "You are applying human corrections to a road cross-section's element list.\n\n"
        f"CURRENT ELEMENTS (JSON):\n{_json.dumps(catalog, indent=2)}\n\n"
        f"HUMAN NOTE:\n{note}\n\n"
        "Return JSON ONLY — a list of operations, each object exactly:\n"
        '{"op": "add"|"edit"|"delete", "id": "<element-id>", "fields": {"label": "...", '
        '"width_ft": <number>}, "match_reason": "<why this element was chosen>"}\n\n'
        "Rules:\n"
        "- op=add: id may be omitted; fields must include label and width_ft.\n"
        "- op=edit: id must reference an existing element; fields contains ONLY changed keys "
        "(label and/or width_ft).\n"
        "- op=delete: id must reference an existing element.\n"
        "- Only emit an operation for something the note actually addresses — do not restate "
        "or modify elements the note doesn't mention.\n"
        "- Do NOT return a full rewritten element list — operations only. Return an empty list "
        "if the note doesn't describe any element-level change.\n"
        'Example: [{"op":"edit","id":"elem-3","fields":{"width_ft":6.0},'
        '"match_reason":"note says widen the bike lane to 6 ft"}]'
    )
    log_token_usage("cross_section_hitl_ops", prompt, max_context=60000)
    resp = _llm_text(llm.invoke(prompt))
    parsed = _extract_json_payload(resp)
    if isinstance(parsed, dict) and "operations" in parsed:
        parsed = parsed["operations"]
    if not isinstance(parsed, list):
        raise ValueError("LLM did not return a JSON list of operations.")
    return [op for op in parsed if isinstance(op, dict)]


def apply_cross_section_operations(elements: list, operations: list):
    """Apply add/edit/delete ops to a cross-section element list; return
    (updated_elements, warnings). Mirrors dual_hitl_issues.py's
    apply_identified_issue_operations for identified issues.
    """
    current = {e["id"]: dict(e) for e in _ensure_cross_section_element_ids(elements)}
    warnings = []
    for n, op in enumerate(operations or [], start=1):
        kind = (op.get("op") or "").strip().lower()
        if kind not in ("add", "edit", "delete"):
            warnings.append(f"Op {n}: unknown op '{kind}' — skipped.")
            continue
        if kind == "add":
            fields = op.get("fields") or {}
            label = (fields.get("label") or "").strip()
            width_ft = fields.get("width_ft")
            if not label or width_ft is None:
                warnings.append(f"Op {n}: add missing label/width_ft — skipped.")
                continue
            try:
                width_ft = float(width_ft)
            except (TypeError, ValueError):
                warnings.append(f"Op {n}: add has non-numeric width_ft — skipped.")
                continue
            new_id = (op.get("id") or f"elem-{len(current) + 1}").strip()
            while new_id in current:
                new_id = f"{new_id}-new"
            current[new_id] = {"id": new_id, "label": label, "width_ft": width_ft, "source": "hitl"}
            continue
        target_id = (op.get("id") or "").strip()
        if not target_id or target_id not in current:
            warnings.append(f"Op {n}: {kind} references unknown id '{target_id}' — skipped.")
            continue
        if kind == "delete":
            del current[target_id]
            continue
        fields = op.get("fields") or {}
        if not fields:
            warnings.append(f"Op {n}: edit on '{target_id}' has no fields — skipped.")
            continue
        reason = (op.get("match_reason") or "").strip()
        if reason:
            print(f"  [CrossSectionHITL] edit '{target_id}' — matched because: {reason}")
        if "label" in fields and fields["label"] is not None:
            current[target_id]["label"] = str(fields["label"]).strip()
        if "width_ft" in fields and fields["width_ft"] is not None:
            try:
                current[target_id]["width_ft"] = float(fields["width_ft"])
            except (TypeError, ValueError):
                warnings.append(f"Op {n}: edit on '{target_id}' has non-numeric width_ft — field ignored.")
        current[target_id]["source"] = "hitl"
    ordered = list(current.values())
    renumbered = []
    for i, item in enumerate(ordered, start=1):
        row = dict(item)
        row["id"] = f"elem-{i}"
        renumbered.append(row)
    return renumbered, warnings


def hitl_confirm_cross_section(cross_section: dict, osm_data: dict) -> dict:
    """Block notebook execution until the user confirms or corrects the parsed
    cross-section.  Call this AFTER cross-section extraction and BEFORE any
    alternative or intervention generation.

    Parameters
    ----------
    cross_section : dict
        Must contain a list under the key ``"elements"``, where each element is
        a dict with at minimum ``{"label": str, "width_ft": float, "source": str}``.
    osm_data : dict
        The result of ``fetch_osm_data`` / ``parse_osm_elements``.  Used to
        surface authoritative lane count and oneway status alongside the table.

    Returns
    -------
    dict
        The (potentially corrected) cross_section dict, with
        ``cross_section["source"]`` set to ``"hitl_confirmed"`` or
        ``"hitl_corrected"``.
    """
    import os

    print("\n" + "=" * 72)
    print("  CROSS-SECTION REVIEW — CONFIRM BEFORE ALTERNATIVES ARE GENERATED")
    print("=" * 72)

    osm_lanes   = (osm_data or {}).get("lane_count", "unknown")
    osm_oneway  = (osm_data or {}).get("oneway", "unknown")
    osm_name    = (osm_data or {}).get("road_name", "unknown")
    state_dot   = get_state_dot(osm_data or {})

    print(f"\n  Road      : {osm_name}")
    print(f"  State DOT : {state_dot}")
    print(f"  OSM lanes : {osm_lanes}   |   One-way: {osm_oneway}")
    print()
    print(f"  {'Element':<28} {'Width (ft)':>10}  {'Source'}")
    print(f"  {'-'*28} {'-'*10}  {'-'*22}")
    for elem in cross_section.get("elements", []):
        if elem.get("width_ft") is None:
            print(f"  {elem['label']:<28} {'⚠ UNLABELED':>10}  {elem.get('source','?')}")
        else:
            print(f"  {elem['label']:<28} {elem['width_ft']:>10.1f}  {elem.get('source','?')}")
    _labeled_initial = [e for e in cross_section.get("elements", []) if e.get("width_ft") is not None]
    total_ft = sum(e["width_ft"] for e in _labeled_initial)
    print(f"\n  ROW total : {total_ft:.1f} ft" + (
        f"  ({len(cross_section.get('elements', [])) - len(_labeled_initial)} element(s) unlabeled, not counted)"
        if len(_labeled_initial) < len(cross_section.get("elements", [])) else ""
    ))
    print()

    if os.environ.get("HITL_NONINTERACTIVE") == "1":
        print("  ✓ Cross-section auto-confirmed (non-interactive mode).")
        print("=" * 72 + "\n")
        cross_section.setdefault("source", "hitl_confirmed")
        return cross_section

    # NOTE: directionality is now checked live against cross_section.get("oneway")
    # each iteration (see the `elif` below) rather than cached once before the
    # loop starts. The loop can now `continue` after a correction is applied
    # instead of always breaking (see the corrections-apply branch further
    # down), so a cached pre-loop snapshot would go stale the moment a
    # correction sets oneway and falsely keep showing the "NOT YET CONFIRMED"
    # warning on the next pass.

    while True:
        if cross_section.get("direction_conflict_unresolved"):
            print("  " + "!" * 68)
            print("  ⚠ DIRECTION CONFLICT — MUST BE RESOLVED BEFORE CONTINUING")
            print("  " + "!" * 68)
            print("  OSM says this road is ONE-WAY.")
            print("  The vision description contains two-way markings (e.g. double")
            print("  yellow centerline or opposing-direction language).")
            print()
            print("  You MUST include 'oneway=yes' or 'oneway=no' in your correction")
            print("  below to resolve this before the cross-section can be confirmed.")
            print()
        elif cross_section.get("oneway") is None:
            oneway_label = "ONE-WAY" if str((osm_data or {}).get("oneway", "")).lower() == "yes" else "TWO-WAY"
            print("  ⚠ ⚠ ⚠  DIRECTIONALITY NOT YET CONFIRMED  ⚠ ⚠ ⚠")
            print(f"  OSM says this road is: {oneway_label}")
            print("  You MUST confirm or override directionality before proceeding.")
            print("  Include  oneway=yes  or  oneway=no  in your corrections below.")
            print()

        print("  If CORRECT   → press Enter to continue.")
        print("  If WRONG     → type corrections as key=value pairs, then Enter.")
        print("  Supported keys:")
        print("    lanes=<int>          total through-lane count")
        print("    oneway=<yes|no>      road directionality")
        print("    lane_width=<float>   width in ft applied to ALL travel lanes")
        print("    sidewalk=<float>     sidewalk width ft (both sides)")
        print("    parking=<float>      parking lane width ft (0 to remove)")
        print("    median=<float>       median width ft (0 to remove)")
        print("  Example: lanes=4 oneway=yes lane_width=10.5 sidewalk=11 parking=8")
        print("  Or describe element-level changes in plain English, e.g.:")
        print("    'widen the bike lane to 6 ft', 'remove the left turn lane',")
        print("    'add a 5 ft buffer between parking and the bike lane'")
        print()

        try:
            user_input = _prompt_user_note("  Your input (or Enter to confirm): ").strip()
        except EOFError:
            user_input = ""

        # Parse corrections
        corrections = {}
        unrecognized_tokens = []
        full_geom = None
        _llm_ops_note = None
        if user_input:
            full_geom = parse_nl_cross_section_geometry(user_input)
            if not (full_geom and full_geom.get("elements")):
                _KNOWN_CORRECTION_KEYS = {
                    "lanes", "oneway", "lane_width", "sidewalk", "parking",
                    "median", "row_ft",
                }
                for token in user_input.split():
                    if "=" in token:
                        k, v = token.split("=", 1)
                        k = k.strip().lower()
                        if k in _KNOWN_CORRECTION_KEYS:
                            corrections[k] = v.strip().lower()
                        else:
                            unrecognized_tokens.append(f"{k}={v.strip()}")
                if unrecognized_tokens:
                    print(
                        "  ⚠ [CrossSectionHITL] Unrecognized key=value token(s), not silently "
                        "dropped — routing to LLM element-op parsing instead: "
                        + ", ".join(unrecognized_tokens)
                    )
                if not corrections and not unrecognized_tokens:
                    corrections = _parse_nl_corrections(user_input)
                if not corrections or unrecognized_tokens:
                    # Freeform prose, or key=value tokens outside the six scalar
                    # categories (e.g. bike lanes, turn lanes) — resolve via
                    # LLM-structured add/edit/delete ops against the actual
                    # element catalog instead of silently dropping the input.
                    _llm_ops_note = user_input

        # Enforce directionality check
        # Either the user provided oneway=yes/no in corrections, or full_geom had it,
        # or directionality was already confirmed, or the user pressed Enter
        # and we can accept the OSM default if available.
        _user_set_oneway = "oneway" in corrections or (full_geom and "oneway" in full_geom)

        # NOTE: gate is a live check against cross_section.get("oneway") rather
        # than the old cached _oneway_confirmed variable. That variable was only
        # ever set True inside the bare-Enter/OSM-default branch below -- if a
        # user instead set oneway explicitly via a typed correction, the cached
        # flag never got updated, so with the loop now able to `continue` (see
        # the corrections-apply restructure) the NEXT iteration would wrongly
        # re-trigger this "Directionality is REQUIRED" gate even though
        # cross_section already had oneway set from the prior pass.
        if cross_section.get("oneway") is None and not _user_set_oneway and not cross_section.get("direction_conflict_unresolved"):
            # Accept OSM default on bare Enter if it exists
            _osm_oneway_raw = str((osm_data or {}).get("oneway", "")).strip().lower()
            if not user_input and _osm_oneway_raw in ("yes", "no"):
                corrections["oneway"] = _osm_oneway_raw
                oneway_label = "ONE-WAY" if _osm_oneway_raw == "yes" else "TWO-WAY"
                print(f"\n  ✓ Directionality confirmed as {oneway_label} (accepted OSM default).")
            else:
                print("\n  ⚠ Directionality is REQUIRED. Please type oneway=yes or oneway=no.")
                print("=" * 72 + "\n")
                continue

        # If we have a direction conflict and it was not resolved, warn and continue
        if cross_section.get("direction_conflict_unresolved") and not _user_set_oneway:
            print("\n  ⚠ Direction conflict is STILL UNRESOLVED.")
            print("  Re-enter your correction and include oneway=yes or oneway=no.")
            print("=" * 72 + "\n")
            continue

        # Apply corrections/geometry
        if user_input:
            if full_geom and full_geom.get("elements"):
                cross_section = dict(cross_section)
                cross_section.update(full_geom)
                cross_section["source"] = "hitl_corrected"
                print(f"  [NL parse] Applied full geometry ({len(full_geom['elements'])} elements).")
            else:
                if corrections:
                    cross_section = apply_hitl_corrections(cross_section, osm_data or {}, corrections)
                    cross_section["source"] = "hitl_corrected"
                if _llm_ops_note:
                    try:
                        elements_with_ids = _ensure_cross_section_element_ids(cross_section.get("elements", []))
                        operations = _parse_cross_section_operations_llm(_llm_ops_note, elements_with_ids)
                        if operations:
                            new_elements, op_warnings = apply_cross_section_operations(elements_with_ids, operations)
                            for w in op_warnings:
                                print(f"  [CrossSectionHITL] ⚠ {w}")
                            cross_section = dict(cross_section)
                            cross_section["elements"] = new_elements
                            cross_section["source"] = "hitl_corrected"
                            print(f"  [CrossSectionHITL] ✓ Applied {len(operations)} element-level operation(s) from your note.")
                        else:
                            print("  [CrossSectionHITL] LLM found no element-level operations to apply.")
                    except Exception as exc:
                        print(f"  [CrossSectionHITL] ⚠ LLM-based element op parsing failed ({exc}).")
                if not corrections and not _llm_ops_note:
                    print("  [NL parse] Could not interpret input — no changes applied.")

            _labeled_elements = [e for e in cross_section.get("elements", []) if e.get("width_ft") is not None]
            _unlabeled_elements = [e for e in cross_section.get("elements", []) if e.get("width_ft") is None]
            new_total = sum(e["width_ft"] for e in _labeled_elements)
            cross_section["confirmed_row_ft"] = new_total
            print(f"\n  ✓ Corrections applied.")
            print(f"    New ROW total : {new_total:.1f} ft" + (
                f"  ({len(_unlabeled_elements)} element(s) still unlabeled, not counted)"
                if _unlabeled_elements else ""
            ))
            print(f"    New elements  :")
            for elem in cross_section.get("elements", []):
                if elem.get("width_ft") is None:
                    print(f"      {elem['label']:<28} ⚠ WIDTH NOT LABELED")
                else:
                    print(f"      {elem['label']:<28} {elem['width_ft']:>6.1f} ft")

            # Loop back instead of auto-confirming. A typed correction must not
            # silently finalize the cross-section -- the reviewer needs to see
            # the applied result (printed above) and explicitly press Enter (or
            # type a further correction) before it locks in. Previously this fell
            # straight through to the shared `break` below regardless of
            # user_input, so any correction -- even a garbled one the parser
            # could not interpret -- ended the review immediately with no chance
            # to confirm or retry.
            if cross_section.get("direction_conflict_unresolved"):
                if cross_section.get("oneway") is not None:
                    cross_section["direction_conflict_unresolved"] = False
                    print(f"  ✓ Direction conflict resolved: oneway={cross_section['oneway']}")
            print("\n  ↻ Review the updated cross-section above, then press Enter to")
            print("  confirm, or type another correction.")
            continue
        else:
            if not corrections:
                cross_section["source"] = "hitl_confirmed"
                _labeled_confirm = [e for e in cross_section.get("elements", []) if e.get("width_ft") is not None]
                _unlabeled_confirm = [e for e in cross_section.get("elements", []) if e.get("width_ft") is None]
                total_ft = sum(e["width_ft"] for e in _labeled_confirm)
                # Always set confirmed_row_ft (even 0), matching the sibling
                # "corrections applied" branch above — previously this only
                # set it when total_ft > 0, silently leaving confirmed_row_ft
                # unset (possibly stale from a prior state) whenever every
                # element was unlabeled, with no visible warning to the
                # reviewer.
                cross_section["confirmed_row_ft"] = total_ft
                print(f"\n  ✓ Cross-section confirmed. ROW total: {total_ft:.1f} ft" + (
                    f"  ⚠ {len(_unlabeled_confirm)} element(s) unlabeled, not counted"
                    if _unlabeled_confirm else ""
                ))
            else:
                # Apply the accepted OSM default corrections if any
                cross_section = apply_hitl_corrections(cross_section, osm_data or {}, corrections)
                cross_section["source"] = "hitl_confirmed"

        # Resolve conflict flag if resolved
        if cross_section.get("direction_conflict_unresolved"):
            if cross_section.get("oneway") is not None:
                cross_section["direction_conflict_unresolved"] = False
                print(f"  ✓ Direction conflict resolved: oneway={cross_section['oneway']}")

        break

    print("=" * 72 + "\n")
    return cross_section


def apply_hitl_corrections(cross_section: dict, osm_data: dict,
                            corrections: dict) -> dict:
    """Rebuild the six known-category elements from user-supplied corrections;
    preserve everything else untouched.

    Supported correction keys (all optional — unspecified keys fall back to the
    value already parsed from the diagram / OSM):
      lanes        — int: total through-lane count
      oneway       — "yes" | "no": updates osm_data in-place for downstream use
      lane_width   — float (ft): width applied to every travel lane
      sidewalk     — float (ft): both sidewalks set to this width
      parking      — float (ft): both parking lanes set to this width; 0 removes them
      median       — float (ft): centre median set to this width; 0 removes it

    Elements whose label does NOT match travel lane / sidewalk / parking /
    median (e.g. bike lanes, turn lanes, buffers, transit lanes, flex zones)
    are preserved as-is. Only the six known categories above are ever rebuilt
    or removed — this function never silently discards an element type it
    doesn't recognize.

    After rebuilding, ``osm_data["lanes"]`` and ``osm_data["oneway"]`` are
    updated so downstream pipeline steps see the corrected values.
    """
    def _first_width(label_substr):
        for e in cross_section.get("elements", []):
            if label_substr in e["label"].lower():
                return e["width_ft"]
        return None

    _KNOWN_CATEGORY_KEYWORDS = ("travel lane", "sidewalk", "parking", "median")

    def _is_known_category(label: str) -> bool:
        low = (label or "").lower()
        return any(kw in low for kw in _KNOWN_CATEGORY_KEYWORDS)

    existing_elements = cross_section.get("elements") or []
    preserved_elements = [
        e for e in existing_elements if not _is_known_category(e.get("label", ""))
    ]
    existing_lanes = sum(
        1 for e in existing_elements if "travel lane" in e["label"].lower()
    )

    if "lanes" in corrections:
        lane_count = int(corrections["lanes"])
    elif existing_lanes:
        lane_count = existing_lanes
    else:
        lane_count = int(osm_data.get("lane_count") or 2)

    # No fabricated fallbacks: an element with an unknown width stays
    # unknown (width_ft=None) rather than being replaced with a guessed
    # number (previously 10.5 / 11.0 ft here). Presence (does this element
    # exist at all) and measurement (what is its width) are tracked as two
    # separate questions via _has_element() / _first_width() below, since
    # "no parking lane exists" and "a parking lane exists but its width
    # was not labeled" are different facts and must not collapse to the
    # same value.
    def _has_element(label_substr):
        return any(
            label_substr in e["label"].lower()
            for e in cross_section.get("elements", [])
        )

    lane_width = (
        float(corrections["lane_width"]) if "lane_width" in corrections
        else _first_width("travel lane")
    )
    sw_width = (
        float(corrections["sidewalk"]) if "sidewalk" in corrections
        else _first_width("sidewalk")
    )
    if "parking" in corrections:
        pk_width = float(corrections["parking"])
        has_parking = pk_width > 0
    elif _has_element("parking"):
        pk_width = _first_width("parking")
        has_parking = True
    else:
        pk_width = None
        has_parking = False
    if "median" in corrections:
        median_width = float(corrections["median"])
        has_median = median_width > 0
    elif _has_element("median"):
        median_width = _first_width("median")
        has_median = True
    else:
        median_width = None
        has_median = False
    if "row_ft" in corrections and "lane_width" not in corrections and lane_count > 0:
        _missing_for_derivation = []
        if sw_width is None:
            _missing_for_derivation.append("sidewalk width")
        if has_parking and pk_width is None:
            _missing_for_derivation.append("parking width")
        if has_median and median_width is None:
            _missing_for_derivation.append("median width")
        if _missing_for_derivation:
            # Loud failure instead of a silent pass: previously any
            # TypeError from doing arithmetic on a None width here was
            # swallowed, so a row_ft correction could silently fail to
            # derive lane_width with zero explanation to the reviewer.
            print(
                f"  [NL parse] ⚠ Cannot derive lane_width from confirmed ROW "
                f"{corrections['row_ft']} ft — missing known value(s) for: "
                f"{', '.join(_missing_for_derivation)}. Provide these explicitly "
                f"(e.g. sidewalk=<ft>) or set lane_width directly."
            )
        else:
            try:
                target_row = float(corrections["row_ft"])
                preserved_total = sum(
                    e["width_ft"] for e in preserved_elements if e.get("width_ft") is not None
                )
                fixed_width = (
                    (2 * sw_width) + (2 * pk_width if has_parking else 0)
                    + (median_width if has_median else 0) + preserved_total
                )
                derived_lane_width = (target_row - fixed_width) / lane_count
                if derived_lane_width > 0:
                    lane_width = derived_lane_width
                    print(
                        f"  [NL parse] Derived lane_width={lane_width:.2f} ft from "
                        f"confirmed ROW {target_row:.1f} ft and surrounding elements "
                        f"(including {len(preserved_elements)} preserved element(s))."
                    )
                else:
                    print(
                        f"  [NL parse] ⚠ Derived lane_width would be non-positive "
                        f"({derived_lane_width:.2f} ft) — not applied."
                    )
            except (TypeError, ValueError) as exc:
                print(f"  [NL parse] ⚠ Could not derive lane_width from confirmed ROW ({exc}).")

    # Propagate directionality correction to osm_data for downstream use
    if "oneway" in corrections:
        osm_data["oneway"] = corrections["oneway"]
    if "lanes" in corrections:
        osm_data["lane_count"] = str(lane_count)

    # Rebuilt values are queued per category (in left-then-right / lane-order),
    # then re-inserted at each known-category element's ORIGINAL position in
    # existing_elements — this preserves true left-to-right physical layout
    # instead of grouping all sidewalks/parking/lanes together and dumping
    # preserved elements (bike lanes, turn lanes, buffers) at the end, which
    # is what this function did previously regardless of where they actually
    # sat in the cross-section.
    _rebuilt_queues = {
        "sidewalk": [
            {"label": "Left Sidewalk", "width_ft": sw_width, "source": "hitl"},
            {"label": "Right Sidewalk", "width_ft": sw_width, "source": "hitl"},
        ],
        "parking": (
            [
                {"label": "Left Parking", "width_ft": pk_width, "source": "hitl"},
                {"label": "Right Parking", "width_ft": pk_width, "source": "hitl"},
            ] if has_parking else []
        ),
        "travel lane": [
            {"label": f"Travel Lane {i+1}", "width_ft": lane_width, "source": "hitl"}
            for i in range(lane_count)
        ],
        "median": (
            [{"label": "Median", "width_ft": median_width, "source": "hitl"}] if has_median else []
        ),
    }

    def _category_key(label):
        low = (label or "").lower()
        if "travel lane" in low:
            return "travel lane"
        if "sidewalk" in low:
            return "sidewalk"
        if "parking" in low:
            return "parking"
        if "median" in low:
            return "median"
        return None

    elements = []
    _kept_in_place = []
    for e in existing_elements:
        key = _category_key(e.get("label", ""))
        if key is None:
            elements.append(e)  # preserved element — stays at its original position
            _kept_in_place.append(e.get("label", "?"))
        else:
            queue = _rebuilt_queues.get(key)
            if queue:
                elements.append(queue.pop(0))
            # else: this category now has zero elements (e.g. parking removed
            # via corrections) — original slot is dropped, not silently kept.

    if _kept_in_place:
        print(
            f"  [HITL] Kept {len(_kept_in_place)} element(s) outside known "
            f"correction categories at their original position: "
            + ", ".join(_kept_in_place)
        )

    # Any rebuilt items not consumed above (e.g. lane_count increased beyond
    # the original travel-lane count) have no original slot to reuse — append
    # them, loudly, rather than dropping them silently.
    for key, queue in _rebuilt_queues.items():
        if queue:
            print(
                f"  [HITL] ⚠ Added {len(queue)} new '{key}' element(s) with no "
                f"original position (e.g. lane count increased) — appended at end."
            )
            elements.extend(queue)

    cross_section = dict(cross_section)   # shallow copy — don't mutate caller's dict
    cross_section["elements"] = elements
    cross_section["source"]   = "hitl_corrected"
    _labeled_for_sum = [e for e in elements if e.get("width_ft") is not None]
    cross_section["confirmed_row_ft"] = round(sum(e["width_ft"] for e in _labeled_for_sum), 2)
    cross_section["lane_count"] = lane_count
    if "oneway" in corrections:
        cross_section["oneway"] = str(corrections["oneway"]).strip().lower() in ("yes", "true", "1")
        cross_section["oneway_source"] = "hitl_corrected"
    return cross_section


# ══════════════════════════════════════════════════════════════════════════════
#  UNIT VALIDATION UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

# Any single cross-section element wider than this is almost certainly a unit
# error (someone stored metres and labelled them as feet).
_MAX_SINGLE_ELEMENT_FT = 30.0


def validate_element_units(elements: list) -> list:
    """Check that all element widths are plausible feet values.

    Returns a list of warning strings (empty = OK).  Does NOT mutate elements.

    Detects:
    - Any element width > ``_MAX_SINGLE_ELEMENT_FT`` → likely a metre value that
      was not converted (10.5 m = 34.4 ft, which would exceed 30 ft threshold).
    - Any element width ≤ 0 → invalid.
    """
    warnings = []
    for e in elements:
        w = e.get("width_ft")
        label = e.get("label", "?")
        if w is None:
            continue  # unlabeled element (width_unlabeled=True) -- nothing to unit-check yet
        if w <= 0:
            warnings.append(
                f"Element '{label}' has width {w} ft — must be > 0. "
                f"Check diagram parser output."
            )
        elif w > _MAX_SINGLE_ELEMENT_FT:
            warnings.append(
                f"Element '{label}' width {w:.1f} ft exceeds {_MAX_SINGLE_ELEMENT_FT} ft.  "
                f"Likely a unit error — value may be in metres.  "
                f"Convert: {w:.1f} m → {w * 3.28084:.1f} ft."
            )
    return warnings


def metres_to_feet(value_m: float) -> float:
    """Convert metres to feet.  Use at diagram-parse time; store only feet."""
    return value_m * 3.28084


def feet_to_metres(value_ft: float) -> float:
    """Convert feet to metres.  Use only for display when metric is preferred."""
    return value_ft / 3.28084


def _normalize_vision_cross_section_line(line: str) -> str:
    """Convert vision-model markdown bullets to plain ``label width`` lines."""
    import re as _re

    s = (line or "").strip()
    if not s:
        return ""
    prev = None
    while s != prev:
        prev = s
        s = _re.sub(r"^[\*\-\•]\s+", "", s)
        s = _re.sub(r"^\d+\.\s+", "", s)
        s = s.strip()
    s = _re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = _re.sub(r"\*([^*]+)\*", r"\1", s).strip()
    if s.endswith(":") and not _re.search(r":\s*\d", s):
        return ""
    if ":" in s:
        label, rest = s.split(":", 1)
        label = label.strip()
        rest = rest.strip()
        if not _re.search(r"\d", rest):
            return ""
        dim = _re.search(
            r"(\d+(?:\.\d+)?)\s*(?:ft|feet|m|metres|meters|'|\u2019)?",
            rest,
            _re.I,
        )
        if not dim:
            return ""
        val = dim.group(1)
        tail = rest[dim.start():].lower()
        if any(u in tail for u in ("m", "metres", "meters")) and "ft" not in tail and "feet" not in tail:
            return f"{label} {val} m"
        if "ft" in tail or "feet" in tail or "'" in tail:
            return f"{label} {val}'"
        return f"{label} {val}'"
    return s


def _parse_row_parenthetical_elements(block: str) -> list[dict]:
    """Fallback: extract widths from ``80' (11' + 8' + ...)`` parenthetical sums."""
    import re as _re

    m = _re.search(
        r"total\s+right[- ]of[- ]way\s+width[^:\n]*:\s*"
        r"(\d+(?:\.\d+)?)\s*['']?\s*\(([^)]+)\)",
        block,
        _re.I | _re.DOTALL,
    )
    if not m:
        return []
    widths = [float(x) for x in _re.findall(r"(\d+(?:\.\d+)?)\s*['']?", m.group(2))]
    if len(widths) < 2:
        return []
    labels_by_count = {
        8: [
            "Left Sidewalk", "Left Parking",
            "Travel Lane 1", "Travel Lane 2", "Travel Lane 3", "Travel Lane 4",
            "Right Parking", "Right Sidewalk",
        ],
        6: [
            "Left Sidewalk", "Travel Lane 1", "Travel Lane 2",
            "Travel Lane 3", "Travel Lane 4", "Right Sidewalk",
        ],
    }
    labels = labels_by_count.get(len(widths))
    if not labels:
        labels = [f"Element {i + 1}" for i in range(len(widths))]
    return [
        {"label": labels[i], "width_ft": widths[i], "source": "vision_cross_section"}
        for i in range(len(widths))
    ]


def infer_vision_cross_section_hints(vision_desc: str) -> dict:
    """Surface lane/parking hints from vision text when OSM defaults would otherwise win."""
    import re as _re

    parsed = parse_cross_section_from_vision(vision_desc or "")
    elems = parsed.get("elements") or []
    if elems:
        return {
            "lane_count": parsed.get("lane_count") or sum(
                1 for e in elems if "travel lane" in e.get("label", "").lower()
            ),
            "has_parking": any("parking" in e.get("label", "").lower() for e in elems),
            "confirmed_row_ft": parsed.get("confirmed_row_ft"),
        }
    marker = "[CROSS-SECTION EXTRACTION"
    idx = (vision_desc or "").find(marker)
    block = ""
    if idx >= 0:
        tail = vision_desc[idx:]
        end = tail.find("\n[", len(marker))
        block = (tail[:end] if end > 0 else tail[:4000]).lower()
    lane_m = _re.search(r"(\d+)\s*(?:travel|through)?\s*lanes?", block)
    return {
        "lane_count": int(lane_m.group(1)) if lane_m else None,
        "has_parking": "parking" in block,
        "confirmed_row_ft": None,
    }


SUGGESTED_ELEMENT_TYPES = (
    "sidewalk", "bike_lane", "travel_lane", "parking", "median",
    "turn_lane", "buffer", "transit_lane", "shoulder",
)
# This is a SUGGESTED vocabulary, not a restriction. _infer_element_type()
# falls back to "other" (preserving the original label verbatim) for
# anything that doesn't match -- new element types the vision model names
# (loading_zone, flex_zone, planting_strip, etc.) are never dropped or
# forced into an existing bucket.


def _infer_element_type(label: str) -> str:
    l = (label or "").lower()
    if "sidewalk" in l:
        return "sidewalk"
    if "bike" in l or "cycle" in l:
        return "bike_lane"
    if "turn lane" in l:
        return "turn_lane"
    if "travel lane" in l or "through lane" in l:
        return "travel_lane"
    if "transit" in l or "bus lane" in l:
        return "transit_lane"
    if "parking" in l:
        return "parking"
    if "median" in l:
        return "median"
    if "buffer" in l or "furniture" in l:
        return "buffer"
    if "shoulder" in l:
        return "shoulder"
    return "other"


def _infer_element_side(label: str):
    l = (label or "").lower()
    if l.startswith("left"):
        return "left"
    if l.startswith("right"):
        return "right"
    return None


def tag_cross_section_elements(elements: list) -> list:
    """Add id/type/side to elements without altering label/width_ft.

    Purely additive -- existing consumers reading 'label'/'width_ft' are
    unaffected. New consumers should switch to 'type' for robust matching
    instead of ad-hoc substring checks on 'label'.
    """
    tagged = []
    for i, el in enumerate(elements or [], start=1):
        row = dict(el)
        row.setdefault("id", f"elem-{i}")
        if "type" not in row:
            row["type"] = _infer_element_type(row.get("label", ""))
        if "side" not in row:
            row["side"] = _infer_element_side(row.get("label", ""))
        tagged.append(row)
    return tagged


def parse_cross_section_from_vision(vision_desc: str) -> dict:
    """Parse the structured [CROSS-SECTION EXTRACTION] block from vision_desc.

    Returns a dict with ``{"elements": [...], "source": "vision_cross_section"}``
    where each element has ``{"label": str, "width_ft": float, "source": str}``.
    Returns ``{"elements": []}`` if no block is found or parsing fails.

    Accepts both compact prompt-style lines (``travel lane 10.5'``) and the
    markdown bullet format vision models often emit (``* Sidewalk/Buffer: 11'``).

    The block ends at the next "[" section header or end-of-string.  Blank lines
    and prose lines (no width value) are skipped, not treated as terminators.
    """
    import re as _re

    marker = "[CROSS-SECTION EXTRACTION"
    start = vision_desc.find(marker)
    if start == -1:
        return {"elements": []}

    # Advance past the header line
    header_end = vision_desc.find("\n", start)
    if header_end == -1:
        return {"elements": []}
    block = vision_desc[header_end + 1:]

    # Collect all lines up to the next bracketed section header or end-of-string.
    # Do NOT stop on blank lines — the block contains blank lines between the
    # prose intro and the actual element table.
    # The vision block often contains recap/detail sub-sections after the
    # real element table — "Median / central separator:" (restates the
    # center turn lane's width as a bare "Width: 10'" line), and "Sidewalk,
    # buffer, and cycling facility widths on each side:" -> "Left side:"/
    # "Right side:" (restates sidewalk/buffer/bike-lane widths per side).
    # These are attribute descriptions of elements already counted under
    # "Elements across the section (left-to-right):", not new physical
    # elements. Fed through unfiltered, they were previously parsed as
    # standalone elements (a fake "Width" element, duplicate
    # "Buffer"/"Sidewalk"/"Bike Lane" elements), inflating the element
    # count and corrupting id-based element-op matching downstream (a
    # stray "Width" element getting mis-matched to a real correction like
    # "right parking width").
    #
    # Only collect lines nested under a top-level (non-indented) heading
    # that names the actual element table; skip lines under any other
    # top-level heading. If no such heading is found at all (a
    # differently-phrased vision output), fall back to the old flat
    # behavior so other formats aren't broken.
    _ELEMENTS_HEADING_RE = _re.compile(
        r"elements?\s+(across|in|of)\s+the\s+(cross[- ]?)?section|left[- ]to[- ]right",
        _re.I,
    )

    def _collect_element_lines(lines):
        collected = []
        in_elements_section = True
        seen_any_heading = False
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                break
            indent = len(line) - len(line.lstrip(" "))
            is_top_level_heading = indent == 0 and _re.match(
                r"^[\*\-\•]\s+\*\*[^*]+\*\*", stripped
            )
            if is_top_level_heading:
                seen_any_heading = True
                in_elements_section = bool(_ELEMENTS_HEADING_RE.search(stripped))
                continue
            if seen_any_heading and not in_elements_section:
                continue
            collected.append(stripped)
        return collected

    element_lines = _collect_element_lines(block.splitlines())
    if not element_lines:
        # Heading-based filtering found nothing (no "Elements across the
        # section" heading present in this vision output) — don't silently
        # lose every element; fall back to the old flat, unfiltered scan.
        element_lines = []
        for line in block.splitlines():
            stripped = line.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                break
            element_lines.append(stripped)

    # Metadata / prose lines to skip (no dimensional data)
    _SKIP_PREFIXES = (
        "total right", "number of", "median /", "sidewalk,",
        "read from", "this overrides", "extract,",
        "here's the", "elements across", "left side", "right side",
        "cycling facility",
    )

    elements = []
    lane_counter = 0

    def _append_element(raw_label: str, width: float) -> None:
        nonlocal lane_counter
        raw_label = (raw_label or "").strip().lower()
        if "sidewalk" in raw_label:
            side = "Left" if not any(e["label"].startswith("Left Sidewalk") for e in elements) else "Right"
            label = f"{side} Sidewalk"
        elif "parking" in raw_label:
            side = "Left" if not any("Parking" in e["label"] for e in elements) else "Right"
            label = f"{side} Parking"
        elif "bike" in raw_label or "cycle" in raw_label:
            side = "Left" if not any("Bike" in e["label"] for e in elements) else "Right"
            label = f"{side} Bike Lane"
        elif (
            "travel lane" in raw_label
            or "through lane" in raw_label
            or "vehicle lane" in raw_label
            or raw_label in ("lane", "lanes")
        ):
            lane_counter += 1
            label = f"Travel Lane {lane_counter}"
        elif "turn lane" in raw_label or "turn-lane" in raw_label or "tsl" in raw_label:
            # Must be checked BEFORE the median/center check below -- "center
            # turn lane" contains "center" as a substring and was previously
            # silently falling into the Median branch, mislabeling a turn
            # lane as a median (same width, semantically wrong element type).
            label = "Center Turn Lane"
        elif "median" in raw_label or "centre" in raw_label or "center" in raw_label:
            label = "Median"
        elif "buffer" in raw_label:
            label = "Buffer"
        elif "shoulder" in raw_label:
            label = "Shoulder"
        else:
            label = raw_label.title()
        elements.append({"label": label, "width_ft": width, "source": "vision_cross_section"})

    def _raw_line_skip_key(raw_line: str) -> str:
        s = (raw_line or "").strip().lower()
        s = _re.sub(r"^[\*\-\•]\s+", "", s)
        s = _re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
        return s.strip()

    for raw_line in element_lines:
        raw_low = _raw_line_skip_key(raw_line)
        if any(raw_low.startswith(p) for p in _SKIP_PREFIXES):
            # Skip THIS line only -- previously a "number of ..." line set a
            # one-way latch (_past_primary_table) that silently dropped every
            # subsequent line for the rest of the block. Vision-model output
            # order across a summary line and the element table isn't
            # guaranteed, so that latch could silently discard real elements
            # (bike lanes, turn lanes, etc.) appearing after a stray summary
            # line. Skipping only the matched line removes that risk.
            continue
        # Detect "<label>: not labeled" / "unlabeled" / "n/a" / "unknown" /
        # "not visible" lines BEFORE normalization -- _normalize_vision_cross_
        # section_line() discards any colon-line with no digit after the colon,
        # which previously made these elements vanish entirely (not just their
        # width -- the whole element, including its existence, was lost). A
        # real element the vision model saw but couldn't read a width for
        # should survive with width_ft=None and a visible flag, so it (a)
        # still shows up in the element list/count, and (b) prompts HITL to
        # supply the missing width instead of the gap being silently invisible.
        if ":" in raw_low:
            _label_part, _rest_part = raw_low.split(":", 1)
            _rest_part = _rest_part.strip()
            if not _re.search(r"\d", _rest_part) and _re.search(
                r"not\s+labell?ed|unlabell?ed|n/a|unknown|not\s+visible|not\s+specified",
                _rest_part,
            ):
                _append_element(_label_part.strip(), None)
                if elements:
                    elements[-1]["width_unlabeled"] = True
                    elements[-1]["source"] = "vision_cross_section_unlabeled"
                continue
        line = _normalize_vision_cross_section_line(raw_line)
        if not line:
            continue
        low = line.lower()
        # Skip lines with a colon but no numeric value after it (prose metadata)
        if ":" in line:
            after_colon = line.split(":", 1)[1].strip()
            if not _re.search(r"\d", after_colon):
                continue

        # Match compact repeated elements:
        #   "4 x 10.5 ft travel lanes", "4 × 10.5' travel lanes"
        repeated = _re.match(
            r"^(?P<count>\d+)\s*[x×]\s*(?P<value>\d+(?:\.\d+)?)\s*"
            r"(?P<unit>ft|feet|m|metres|meters|')\s*"
            r"(?P<label>[a-zA-Z][a-zA-Z\s/]*)$",
            line,
            _re.IGNORECASE,
        )
        if repeated:
            raw_value = float(repeated.group("value"))
            unit_token = (repeated.group("unit") or "").strip().lower().rstrip("'")
            width = metres_to_feet(raw_value) if unit_token in ("m", "metres", "meters") else raw_value
            count = int(repeated.group("count"))
            for _ in range(max(0, count)):
                _append_element(repeated.group("label"), width)
            continue

        # Match: <label text> <number> <optional unit>
        # Unit group explicitly captured so metres can be converted to feet.
        # Handles: "travel lane 10.5'", "travel lane 10.5 ft",
        #          "travel lane 3.2 m", "travel lane 3.2m"
        m = _re.match(
            r"^([a-zA-Z][a-zA-Z\s/]*?)\s+(\d+(?:\.\d+)?)\s*(ft|feet|m|metres|meters|')\s*$",
            line,
            _re.IGNORECASE,
        )
        if not m:
            continue

        raw_label = m.group(1).strip().lower()
        raw_value = float(m.group(2))
        unit_token = (m.group(3) or "").strip().lower().rstrip("'")
        # Convert metres → feet at parse time; everything stored as ft
        if unit_token in ("m", "metres", "meters"):
            width = metres_to_feet(raw_value)
        else:
            width = raw_value  # already feet (or unmarked, assume feet)
        _append_element(raw_label, width)

    if not elements:
        elements = _parse_row_parenthetical_elements(block)
        if elements:
            lane_counter = sum(
                1 for e in elements if "travel lane" in e.get("label", "").lower()
            )

    if not elements:
        return {"elements": []}
    elements = tag_cross_section_elements(elements)
    _unlabeled_count = sum(1 for e in elements if e.get("width_unlabeled"))
    if _unlabeled_count:
        print(
            f"  [CrossSection] {_unlabeled_count} element(s) parsed with no width "
            f"given in the diagram (e.g. sidewalk marked 'not labeled') -- these "
            f"are preserved in the element list and should be filled in at HITL "
            f"review rather than treated as absent."
        )
    return {
        "elements": elements,
        "source": "vision_cross_section",
        "lane_count": lane_counter,
        "confirmed_row_ft": round(
            sum(e["width_ft"] for e in elements if e.get("width_ft") is not None), 2
        ),
    }