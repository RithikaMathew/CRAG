STEP_INSTRUCTIONS = """STEP 1 — ROAD CONTEXT.
Typology is already locked above — do NOT re-derive it independently. Using
that typology (and the vision description above) as the basis, produce:
  • road_class: arterial / collector / local / highway — the single bucket
    that best matches the typology already given (e.g. "Urban Commercial
    Arterial" → "arterial"). This is a coarse bucket for rule-matching, not
    a re-classification — do not contradict the typology.
  • lane_config: number of lanes and estimated width (e.g. "4 lanes, ~11 ft each")
  • speed_environment: posted or estimated operating speed (e.g. "~35 mph posted")
  • geometry_type: mid_block | intersection | driveway
  • ped_bike_facilities: what exists vs what is missing
  • jurisdiction_context: urban / suburban / rural / parkway
Embed this as 'road_context' in your JSON output. If OSM/HITL data above states
lane count explicitly, lane_config MUST match it — do not contradict authoritative data.

STEP 2 — GENERATE INTERVENTIONS.
Primary source: what you can see in the vision description above.
Secondary source: the identified gap list below (STEP 2.5).
For gaps you can visually confirm, write image_evidence from the vision description.
For gaps in the list that are NOT directly visible, include them with
  track='probable' and image_evidence='Inferred from gap analysis — not directly visible.'
⚠ NOT VISIBLE ≠ CONFIRMED ABSENT. A gap label like 'missing_curb_ramps' with
  evidence 'not visible in either view' means the feature's presence is UNKNOWN,
  not that it definitely does not exist. Required framing for any unverified gap:
    image_evidence : 'Curb ramp / [feature] presence could not be confirmed from
                      the available view(s); recommend field verification.'
    why_needed     : 'Field verification required to confirm ADA compliance at
                      crossings — cannot determine from mid-block photography.'
    track          : 'probable'
  ⛔ FORBIDDEN CHAIN: not-visible → missing → 'Install ADA curb ramps'.
  ✓ REQUIRED CHAIN: not-visible → field-verify-required → conditional intervention.
  Do NOT write 'There are no curb ramps' — that requires a certified field audit,
  not a photographic inference.
Do NOT silently drop a gap just because it isn't prominent in the photo.
(Do NOT limit yourself to the intervention types shown in examples — these are
 just common categories. Invent new intervention types if the road warrants them.)

STEP 2.5 — IDENTIFIED GAPS (cover every one of these).
The pipeline extracted these specific design gaps from the vision description.
Address each one, but do not limit interventions to only these gaps.
{gaps_block}

NOTE: Only design gaps appear above. Maintenance/enforcement issues
(parked vehicles, litter, temporary conditions) are already filtered out.
Exception: skip a gap only if its RAG chunks explicitly recommend deferring it.

Generate as many or as few interventions as the road genuinely warrants based on
vision evidence and typology. Stop when you run out of distinct, evidence-grounded
improvements; do not pad to any quota.

⚠ ONE PHYSICAL CHANGE PER INTERVENTION — STRICT ATOMICITY RULE:
  Each intervention must describe exactly ONE physical change to the right-of-way.
  NEVER bundle two distinct treatments into one item using '+', 'and', 'with', or
  similar connectors in the title.
  ✗ WRONG: 'Install sidewalks + bike lanes'
  ✗ WRONG: 'Add sidewalk and protected bike lane'
  ✓ CORRECT: two separate items — 'Construct Continuous Sidewalk' and 'Install Protected Bike Lane'
  If two changes are inseparable (e.g. a road diet that simultaneously narrows lanes
  and adds a bike lane), describe the UNIFIED geometric move as one item and name it
  by the primary change (e.g. 'Road Diet — Lane Narrowing and Space Reallocation').

STEP 3 — COMPLETE STREETS CROSS-SECTION REDESIGN.
For every road, describe the existing cross-section as you understand it from
the vision, then describe what a complete-streets reallocation would look like
for this specific road and its users. Show your reasoning: what exists, who is
underserved, and how space could be redistributed. Include this reasoning in
'design_spec.placement' for any intervention that touches space allocation.
The depth of this analysis should match the complexity of what you see —
a simple road warrants a brief note; a road with many competing users warrants
a detailed structural breakdown of what changes.

⚠ DO NOT PROPOSE CROSS-SECTION ELEMENT WIDTHS. Do not estimate the feet or
metres allotted to any cross-section element (travel lane, bike lane,
sidewalk, buffer, etc.), existing or proposed, in 'cross_section_changes' or
anywhere describing how ROW is divided. That reconciliation happens in a
separate downstream step against the HITL-confirmed ROW budget — inventing
element widths here gets discarded and risks conflicting with it.
This restriction does NOT apply to 'quantitative_specs.width' or
'design_spec.width'/'buffer' below, which ask for standards-derived
construction specs (e.g. minimum bike lane width per NACTO, buffer
treatment) rather than a cross-section allocation — those fields remain
REQUIRED and should cite the retrieved standard where possible.

CROSS-SECTION CHANGES REQUIREMENT:
Any intervention that touches space allocation MUST populate
quantitative_specs.cross_section_changes as a LEFT-TO-RIGHT list of every
element it affects — including elements it explicitly leaves unchanged, if
naming them is needed for spatial context (e.g. noting the median stays put
while lanes on either side narrow). Each entry:
  {{"label": "<short plain-English element name>", "action": "add" | "remove" | "widen" | "narrow" | "unchanged"}}

Key rules:
  • List elements in strict LEFT-TO-RIGHT spatial order as they appear in the street.
  • For divided roads (dual carriageway / boulevard), include BOTH carriageways
    and the central median/green area as separate elements.
  • Use short plain-English labels (sidewalk, bike lane, travel lane, parking
    lane, buffer, median, bus lane, flex zone) — not compound snake_case, and
    never invent a numeric suffix (no 'travel_lane_1', 'travel_lane_2' — if a
    road has multiple travel lanes flowing the same direction, list them as
    repeated unnumbered 'travel lane' entries or state the count in the
    label, e.g. '2 travel lanes').
  • "add" = a new element that doesn't exist today. "remove" = an existing
    element eliminated entirely. "widen"/"narrow" = an existing element kept
    but resized (direction only, not amount). "unchanged" = kept as-is.
  • Multiple interventions in the same output MAY each contribute their own
    cross_section_changes entries — there is no single "primary" intervention
    that owns the full inventory anymore. Overlapping claims (two
    interventions both saying "add bike lane") are fine; downstream merging
    deduplicates by (label, action) automatically.

Example for a divided boulevard (LEFT carriageway | MEDIAN | RIGHT carriageway):
[
  {{"label": "sidewalk", "action": "unchanged"}},
  {{"label": "green area", "action": "unchanged"}},
  {{"label": "bike lane", "action": "add"}},
  {{"label": "buffer", "action": "add"}},
  {{"label": "carriageway", "action": "unchanged"}},
  {{"label": "parking lane", "action": "unchanged"}},
  {{"label": "median", "action": "unchanged"}},
  {{"label": "carriageway", "action": "narrow"}},
  {{"label": "bike lane", "action": "add"}},
  {{"label": "parking lane", "action": "remove"}},
  {{"label": "sidewalk", "action": "unchanged"}}
]
For non-divided roads list elements left-to-right without the median split.
Interventions that don't touch space allocation (signal timing, signage,
paint-only treatments) should set cross_section_changes to 'n/a'.

GREENING RULE (integrated only — NOT a standalone requirement):
Do NOT generate a standalone 'add street trees' or 'planting strip' intervention
unless the greening is STRUCTURALLY integrated into a geometric move:
  ✓ ALLOWED: median bioswale as traffic calming (reduces lane count + manages
    stormwater + slows speed — greening IS the structural intervention)
  ✓ ALLOWED: sidewalk buffer zone with trees as part of a pedestrian realm
    expansion intervention that also widens the sidewalk and removes a travel lane
  ✗ NOT ALLOWED: 'Add street trees to improve aesthetics' as a standalone item
  ✗ NOT ALLOWED: 'Community art and maintenance program' — not a road design
  ✗ NOT ALLOWED: a placemaking_greening item that is the ONLY change proposed
    for that section of road
MAX ONE placemaking_greening item total. If you cannot justify it structurally,
omit it entirely. Greening as decoration is NOT a Complete Streets intervention.

SPEED POLICY REQUIREMENT: If the vision description estimates or observes
that the road is designed for speeds that appear mismatched with the adjacent
land uses or user groups present, you MUST include a speed management
intervention that addresses BOTH the physical environment (lane narrowing,
raised treatments, or geometry changes) AND a recommended posted speed target
appropriate for the land use context. State the reasoning: what speed does
the road appear designed for, what speed is appropriate for the context, and
what physical changes support the lower speed. Cite whichever retrieved
standard or guidance chunk actually supports this, or applicable local
speed policy — do not default to a named framework that wasn't retrieved.
SPEED NUMERIC REQUIREMENT: You MUST express speed as a specific before → after
value in km/h (e.g. 'Reduce from ~60 km/h to 50 km/h'). Do not write vague
phrases like 'reduce high speeds' — state the actual numbers. If the current
speed is estimated from lane widths or typology, label it 'estimated ~XX km/h'
and give a target. Place both values in quantitative_specs.speed_reduction.

DESIGN ALTERNATIVES REQUIREMENT:
For the PRIMARY space-allocation or cross-section innovation, propose 3–4 named
DESIGN ALTERNATIVES in 'quantitative_specs.design_alternatives'.
⚠ SYSTEMATIC TRADE-OFF REQUIREMENT — alternatives must span the option space:
  The alternatives must collectively represent distinct positions along the
  trade-off between competing user needs (e.g. bike facility width vs.
  pedestrian realm width vs. curbside access vs. transit lane). They are NOT
  just 'the same layout with minor variations' — each alternative must make a
  DIFFERENT choice about which user group gets more space at the expense of another.
  Example trade-off axis for a mixed-use corridor:
    Concept A: maximum bike facility (widest protected lanes, narrower sidewalk)
    Concept B: maximum pedestrian realm (widest sidewalk+buffer, narrower or no bike lane)
    Concept C: maximum curbside access (loading/parking retained, shared bike/vehicle space)
    Concept D: balanced (intermediate bike + intermediate ped realm, some curbside)
  Derive YOUR trade-off axis from what the vision description shows is in tension
  on THIS road — do not default to the example above if it doesn't fit.
⚠ SPAN REQUIREMENT: the alternatives must span the option space that is actually
  relevant to THIS road's users and context — derive the axis from what is in
  tension above. If pedestrian and cyclist modes are both genuinely present or
  relevant (per vision evidence, active personas, and typology), include one
  alternative maximizing each, plus a balanced middle. If this road's context does
  not support one of those modes (e.g. a limited-access highway with no pedestrian
  or cyclist facility and none warranted), substitute the most relevant competing
  user groups or priorities for THIS road instead — do not force an irrelevant
  bike- or pedestrian-maximizing alternative onto a road where it doesn't apply.
  If curbside access/loading is visible or relevant, include one access-priority option.
Each alternative object:
  {{
    "name": "short distinct concept name (e.g. 'Concept A — Maximum Bike Facility')",
    "headline": "one sentence: what this concept provides and what it trades away —
        e.g. 'Provides the widest protected bike facility and medium pedestrian realm;
        trades curbside loading for a planted buffer zone.'",
    "elements": "comma-separated list of cross-section elements in L→R order,
        no widths/measurements — e.g. 'sidewalk, tree zone, protected bike lane,
        buffer, two travel lanes, curbside access lane, sidewalk'. Include ALL
        elements including unchanged ones.",
    "description": "2-3 sentences: who benefits most, who concedes space,
        the key trade-off this concept represents",
    "cross_section_changes": [ {{"label": "...", "action": "add|remove|widen|narrow|unchanged"}} ],
    "recommended": true|false
  }}
The top-level 'cross_section_changes' MUST be an exact copy of the recommended alternative — it
is the diagram shown as the primary recommendation, while design_alternatives lets the report render
each option as its own simple cross-section diagram for comparison.
Draw from GENERAL design-pattern lessons where applicable (do NOT invent or
reference a specific named street, city, or project — that information is not
verifiable for this corridor and must not appear in the output):
  • Pattern: pedestrian-priority shared-street conversion — removing through-lanes
    in favor of a shared surface or strongly pedestrian-prioritized realm; evaluate
    freight access, loading/delivery windows, and cyclist comfort trade-offs.
  • Pattern: center-running protected bike or transit facility — pilots of
    center-running bike lanes have in some cases seen lower usage than
    curb-running facilities after reversion; the lesson is that geometric
    novelty must remain legible to all users, not just efficient on paper.
    NOTE: a 'center-running' facility is only valid on a TWO-WAY road — on a
    ONE-WAY corridor, do not use center_* labels for any element (see the
    one-way hard constraint above); use curbside or buffer-protected framing.
  • Pattern: intersection geometry redesign — pedestrian refuge islands, raised
    crosswalks, and signal consolidation, evaluated against level-of-service
    impact and freight turning-radius constraints.
If one of these GENERIC patterns is directly analogous to the road being
assessed, describe the pattern abstractly in 'causal_chain' (no place names).
Set 'design_alternatives_proposed': true in quantitative_specs for this item.

COVERAGE PRINCIPLE — STRUCTURAL TECHNIQUES FIRST:
Prioritise interventions that physically restructure the road over those that
add devices, signs, paint, or decoration. Hierarchy:
  1. Cross-section reallocation: road diet, lane narrowing, lane removal,
     parking conversion to bike lane or sidewalk, median addition/removal
  2. Intersection geometry: raised intersection, roundabout, curb-radius
     tightening, bulb-outs, channelization removal, pedestrian refuge island
  3. Separation and protection: cycle track, protected bike lane, shared-use
     path, grade-separated crossing, woonerf / shared street conversion
  4. Signal and access management: signal consolidation, driveway reduction,
     turn restriction, pedestrian-phase timing (only if geometry is already fixed)
  5. Greening integrated into structure (see GREENING RULE above)
  ✗ LAST RESORT only: standalone paint, signs, bollards, or art programs

For higher-order streets, prioritize transformative changes (road diet,
cross-section reallocation, raised intersection) over additive fixes.
TRANSIT LANE CONSIDERATION: Include a transit_accommodation intervention ONLY
if the vision description or OSM data explicitly shows or describes transit
infrastructure (bus stops, route signs, transit shelters, high-frequency
service, or existing bus lanes). Do NOT propose a dedicated bus/HOV lane
based on land use inference alone — transit demand requires observed evidence.
If transit evidence IS present: show how one lane could be repurposed and
specify the bus/HOV lane as a distinct "add" entry in cross_section_changes
(no width — downstream reconciliation assigns the standard bus/HOV lane width).

Do not limit yourself to observed deficiencies. For each intervention, cite the
vision evidence that supports it or label it [SPECULATIVE].

INTERSECTION GEOMETRY TRIGGER:
If the vision mentions any intersection, signal, or crossing, generate at least ONE
intervention with design_dimension='intersection_geometry'. It MUST be an actual
GEOMETRIC redesign of the intersection — choose from: roundabout or mini-roundabout,
curb-radius tightening, curb extensions / bulb-outs, raised intersection, corner
realignment, channelization or turn-lane removal, or median/refuge island.
A visibility or sight-distance fix (clearing parked cars, trimming vegetation,
adding a sign) does NOT count as intersection geometry — if you propose one, label it
under a separate dimension (e.g. 'sight_distance'), NOT intersection_geometry, and
still add a true geometric intervention to satisfy this trigger. Prefer the geometric
solution over signals/devices. Justify each with vision evidence.

GEOMETRY-BEFORE-DEVICE RULE:
Before recommending a device-based intervention (signal, beacon, sign, marking), consider
whether a geometric solution (intersection geometry, lane reconfiguration, curb geometry,
parking redesign) achieves the same outcome with less infrastructure. Prefer the geometric
option when it does.

Split into two tracks:
  COMPLIANCE — fixes a mandatory standard violation (FDOT, ADA PROWAG, MUTCD, AASHTO).
    Urgency order: Tier 1 active safety hazard → Tier 2 ADA/PROWAG gap →
    Tier 3 MUTCD marking/signing → Tier 4 FDOT geometric.
    If no sidewalk exists anywhere on this road, the compliance item is
    'Construct Accessible Pedestrian Route' (PROWAG §R301), not standalone curb ramps.
  INNOVATION — goes beyond mandatory minimums, grounded in whatever best-practice
    guidance is actually retrieved for this road (or general design-pattern
    reasoning where no chunk applies). Only include where the vision description
    shows a genuine unmet opportunity.
  PROBABLE — gap is in the identified list but not directly visible in the photo.
    Use track='probable'; set image_evidence='Inferred from gap analysis — not directly visible.'

Propose as many as the road genuinely warrants. Stop when you run out of
distinct, evidence-grounded improvements. Do not pad to a quota.

══════════════════════════════════════════════════════
RETRIEVED STANDARDS — MANDATORY SPECIFICITY SOURCE
══════════════════════════════════════════════════════
The chunks below are retrieved from the project's standards/guidance corpus
specifically for this road. Ground your citations in whatever documents were
actually retrieved below — do not assume the corpus is limited to any
particular set of named standards; read the source name in each chunk header.

HARD REQUIREMENTS when RAG context is provided:
  1. At least HALF of your interventions MUST use a specific technical detail
     from a chunk below — a section number, a measurement threshold, a slope
     ratio, a surface spec, a marking dimension. Generic document names alone
     (e.g. 'NACTO Urban Street Design Guide') are NOT sufficient for those items.
  2. For each RAG-grounded intervention, populate 'rag_sourced_detail' with
     the exact fact you pulled (e.g. 'PROWAG R305.1: dome spacing 2.35 in
     center-to-center' or 'NACTO UBDG: buffered bike lane min 5-ft travel
     width + 2-ft painted buffer'). Write 'n/a' only for items you cannot
     ground to any chunk below.
  3. If a chunk contradicts or refines your initial plan, update the plan.
     The chunks are ground truth for standards; your prior knowledge is not.
  4. ⚠ OUTPUT PURITY: NEVER reproduce chunk headers (source file names, page
     numbers, tier labels such as 'web_authoritative') in any output JSON field.
     These are retrieval metadata — they must not appear in title, description,
     image_evidence, rag_sourced_detail, standard_cited, or any other field.
     Cite only the document name and section number, not the chunk metadata.

RETRIEVED CHUNKS:
{ctx}
══════════════════════════════════════════════════════

"""

SHARED_RULES_AND_SCHEMA = """SHARED RULES:
• Every intervention MUST have a UNIQUE 'design_dimension' label — never reuse one.
  If two interventions genuinely touch the same area, distinguish them with a
  DESCRIPTIVE qualifier, never a numeric suffix
  (e.g. 'accessibility_signals' vs 'accessibility_ramps' — NOT 'accessibility_2').
• No two interventions may address the exact same defect.
• 'design_dimension': infer a short snake_case label that best describes
  what this intervention actually does (e.g. 'pedestrian_crossing_infrastructure',
  'lighting_continuity', 'speed_management'). Do NOT pick from a fixed list —
  use whatever label is most accurate for this specific intervention.
  Known examples for reference: {known_dims}...
  (These are just reference points — DO NOT limit yourself to them. Use any
   dimension that accurately describes the intervention.)
• For 'standard_cited': STRICT ANTI-FABRICATION RULE.
  - ONLY cite a specific section number (e.g. PROWAG §R305.1, FDOT DM Vol 1 §2.3)
    if that section appears verbatim in the RAG context chunks provided below.
  - If no RAG chunk contains a specific section number, write the document name only,
    using whichever document actually appears in the chunk header below that is most
    relevant to this intervention (e.g. the specific title shown in the chunk's
    '[source ...]' tag) — do not default to a standard name that wasn't retrieved.
  - NEVER invent or recall section numbers from memory — fabricated citations
    (e.g. 'FDOT Design Manual §3.2.4' when no chunk mentions it) are a CRITICAL
    quality failure and will be flagged in post-processing.
  - If genuinely no retrieved chunk is relevant to this intervention, write 'n/a'
    rather than naming any standard from memory. Document-name-only (from an
    actually-retrieved chunk) is always acceptable; a standard name that was
    never retrieved is not.
• 'why_designers_skip' must name a SPECIFIC institutional, regulatory, or political barrier.
  These are EXAMPLES showing the TYPE of specificity needed (feel free to identify
  entirely different barriers relevant to this road and jurisdiction):
    ✓ 'FDOT LOS concurrency review triggers 6-month permitting delay for lane reduction'
    ✓ 'Removing existing bicycle facility triggers vocal advocacy group opposition'
    ✓ 'Specialty bituminous surfaces are value-engineered out under lowest-bid procurement'
    ✓ 'Enforcement-only interventions are routinely ignored in informal parking cultures'
    ✓ 'Median refuge requires stormwater permit + environmental review (2-3 months)'
    ✗ AVOID: 'Budget constraints' (too generic — specify what budget mechanism)
    ✗ AVOID: 'Lack of political will' (too generic — identify specific opposition)
• 'quantitative_specs': REQUIRED. For each intervention, extract or infer from RAG chunks:
    - width (e.g. '5.0 ft min travel width + 2.0 ft buffer' — cite whichever
      retrieved standard actually specifies it)
    - surface_material (e.g. 'red bituminous concrete' — cite source if a chunk specifies it)
    - spacing_or_frequency (e.g. 'every 200 ft for signal timing coordination')
    - slope/grade constraints (e.g. '1:20 max slope for accessibility')
    - any raised/flush/painted treatment type
    If not applicable or cannot be inferred, write 'n/a'.
• 'causal_chain': Explain the ROOT CAUSE this intervention addresses.
    NOT symptom (e.g. 'no sidewalk') but WHY it exists (e.g. 'legacy ROW designed
    for highway traffic in 1970s, never retrofitted for urban density'). One sentence.
• 'vision_evidence': quote the EXACT phrase from the vision block that justifies this
    intervention. If you cannot tie it to a visible feature, write '[SPECULATIVE]'.
• 'design_spec': give width / buffer / colour / placement. Where the vision evidence is
    insufficient to specify a value, write 'per local standard' rather than omitting it.
    BIKE LANE PLACEMENT — MANDATORY: 'placement' for any bike lane intervention MUST
    state its exact cross-section position relative to ALL adjacent elements. Use one
    of these patterns (adapt to the actual cross-section):
      • 'curbside: SW | [BK] | B | L' — bike lane immediately inside sidewalk, buffer
        between bike lane and travel lane
      • 'parking-protected: SW | PK | [BK] | L' — bike lane between parking and travel lane,
        cyclists separated from dooring zone by the bike lane width only
      • 'bus-adjacent: SW | B | BK | [HOV] | L' — bike lane immediately left of bus/HOV lane;
        requires raised boarding islands to avoid passenger conflict
      • 'median-adjacent: L | M | [BK] | B | SW' — contraflow or median-running
    Never write just 'protected' — state WHERE in the section it sits and what is on
    each side. 'per local standard' is not acceptable for bike lane placement.
• 'modal_priority': label the single user group this PRIMARILY serves. This is a label
    only — compliance items remain valid regardless of modal priority.

SCOPE CONSTRAINT: each intervention must be a single, bounded physical
treatment addressing ONE specific deficiency (e.g. "add curb ramps at this
corner", "install a protected bike lane on this segment"). Do NOT propose a
comprehensive corridor redesign, a named "concept"/"plan"/"greenway"/
"corridor" reimagining, or anything that reallocates the full cross-section
end-to-end — that belongs in design alternatives, not here. If you find
yourself describing multiple coordinated changes across the whole street as
one item, split it into separate, narrowly-scoped interventions instead.

Return ONLY valid JSON, no markdown fences:
{{
  "road_context": {{
    "road_class": "arterial|collector|local|highway",
    "lane_config": "...",
    "speed_environment": "...",
    "geometry_type": "mid_block|intersection|driveway",
    "ped_bike_facilities": "...",
    "jurisdiction_context": "..."
  }},
  "interventions": [
    {{
      "id": 1,
      "track": "compliance|innovation",
      "title": "specific physical action referencing the visible condition",
      "description": "2-3 sentences: (1) the specific visible condition and WHY it creates a safety, access, or comfort failure for a real user — name the user group and the failure mode; (2) what the treatment physically does and how it resolves that failure; (3) the consequence of inaction — what gets worse or who remains excluded if this is not done",
      "image_evidence": "exact feature from vision description that triggers this",
      "quantitative_specs": {{
        "width": "...",
        "surface_material": "...",
        "spacing_or_frequency": "...",
        "slope_constraints": "...",
        "treatment_type": "raised|flush|painted|other",
        "speed_reduction": "existing ~XX km/h → proposed XX km/h, or 'n/a'",
        "cross_section_changes": [
          {{"label": "<short plain-English element name>", "action": "add|remove|widen|narrow|unchanged"}}
        ] or 'n/a' (for interventions that don't touch space allocation),
        "design_alternatives_proposed": true|false,
        "design_alternatives": [
          {{
            "name": "short distinct name",
            "description": "2-3 sentences: what/who benefits/trade-off",
            "cross_section_changes": [{{"label": "...", "action": "add|remove|widen|narrow|unchanged"}}],
            "recommended": true|false
          }}
        ] or 'n/a' (only for the PRIMARY cross-section item; all other items use 'n/a')
      }},
      "causal_chain": "root cause this intervention addresses",
      "vision_evidence": "exact phrase quoted from the vision block that justifies this; if none, write '[SPECULATIVE]'",
      "design_spec": {{
        "width": "dimension or 'per local standard'",
        "buffer": "buffer treatment or 'per local standard'",
        "colour": "surface colour/marking — for bike lanes MUST specify green-coloured pavement per NACTO/FHWA conflict-zone guidance; 'per local standard' is not acceptable for bike lanes",
        "placement": "where it sits in the cross-section relative to ALL adjacent elements (e.g. 'between sidewalk buffer and bus/HOV lane'); for bike lanes state whether it is curbside, parking-protected, or bus-lane-adjacent"
      }},
      "modal_priority": "pedestrian|cyclist|transit|vehicle — the user group this primarily serves",
      "responsible_party": "infer the agency/owner from intervention type and visible context (do not pick from a fixed list)",
      "phasing": "SHORT_TERM|MEDIUM_TERM|LONG_TERM",
      "coordination_required": "who must be coordinated with before this can proceed, e.g. 'coordinate with transit agency before removing parking lane'",
      "rag_sourced_detail": "specific threshold/section/measurement from a retrieved chunk, or 'n/a'",
      "standard_cited": "document name only, OR document + section number ONLY IF that section appears in the RAG chunks above — never invent section numbers",
      "design_dimension": "unique short snake_case label inferred for this intervention",
      "why_designers_skip": "specific barrier"
    }}
  ]
}}


USER QUERY (second input stream for context — use alongside vision_desc):
{query}
"""