#!/bin/bash
set -e

OUT_CORE=/tmp/row_files_core.txt
OUT_REPORT=/tmp/row_files_report.txt

> "$OUT_CORE"
> "$OUT_REPORT"

CORE_FILES=(
  "dual_agents/feasibility.py"
  "dual_agents/loop.py"
  "dual_agents/mediator.py"
  "dual_agents/__init__.py"
  "dual_agents/formatter.py"
  "dual_agents/expert.py"
  "dual_agents/recommendation_tracks.py"
  "dual_agents/design_space.py"
  "dual_personas/normalization.py"
  "dual_personas/generation.py"
  "dual_personas/__init__.py"
  "dual_pipeline/alternatives_nodes.py"
  "dual_pipeline/persona_nodes.py"
  "dual_pipeline/hitl_nodes.py"
  "dual_pipeline/vision_nodes.py"
  "dual_osm.py"
  "dual_hitl_issues.py"
)

for f in "${CORE_FILES[@]}"; do
  if [ -f "$f" ]; then
    echo "===FILE: $f===" >> "$OUT_CORE"
    cat "$f" >> "$OUT_CORE"
    echo "" >> "$OUT_CORE"
    echo "===SPLIT===" >> "$OUT_CORE"
  else
    echo "===FILE: $f === [NOT FOUND]" >> "$OUT_CORE"
    echo "===SPLIT===" >> "$OUT_CORE"
  fi
done

REPORT_FILES=(
  "dual_report/builder.py"
  "dual_report/schematic.py"
  "report_pdf/builder.py"
  "report_pdf/cross_section.py"
)

for f in "${REPORT_FILES[@]}"; do
  if [ -f "$f" ]; then
    echo "===FILE: $f===" >> "$OUT_REPORT"
    cat "$f" >> "$OUT_REPORT"
    echo "" >> "$OUT_REPORT"
    echo "===SPLIT===" >> "$OUT_REPORT"
  else
    echo "===FILE: $f === [NOT FOUND]" >> "$OUT_REPORT"
    echo "===SPLIT===" >> "$OUT_REPORT"
  fi
done

echo "Done."
echo "Core logic -> $OUT_CORE"
echo "Report/PDF -> $OUT_REPORT"
