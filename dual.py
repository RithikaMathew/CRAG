"""Compatibility shim for the refactored Dual pipeline.

This file is a minimal wrapper that re-exports the public API from the
split modules so existing notebooks and scripts that `import dual` keep
working without modification.
"""

from dual_core import (
    ROOT, DOCS_RAW_DIR, vectorstore, llm, embeddings,
    extract_pdf_hierarchical, describe_road_image, query_rewriter,
    full_crag_retrieve, hybrid_retrieve, _extract_json_payload,
)
from dual_personas import generate_interventions, PERSONAS, ROADWAY_ENGINEER
from dual_persona_eval import (
    run_parallel_persona_evaluation, evaluate_persona_holistic,
)
from dual_report import synthesize_report, save_report, extract_citations, score_report_faithfulness
from dual_hitl import (
    file_based_hitl, llm_as_judge, log_hitl_decision,
    configure_navigator_judge, get_judge_config,
    HitlPipelinePause,
    write_identified_issues_for_review,
    load_identified_issues_from_file,
    print_identified_issues_for_review,
    print_identified_issues_table,
    nl_identified_issues_hitl,
    apply_identified_issue_operations,
    identified_issues_hitl_path,
)
from dual_pipeline import run_full_pipeline, resume_pipeline, pipeline_graph, dump_rag_attachments

__all__ = [
    "ROOT", "DOCS_RAW_DIR", "vectorstore", "llm", "embeddings",
    "extract_pdf_hierarchical", "describe_road_image", "query_rewriter",
    "full_crag_retrieve", "hybrid_retrieve",
    "generate_interventions", "run_parallel_persona_evaluation",
    "evaluate_persona_holistic",
    "synthesize_report", "save_report", "extract_citations", "score_report_faithfulness",
    "file_based_hitl", "llm_as_judge", "log_hitl_decision",
    "configure_navigator_judge", "get_judge_config",
    "HitlPipelinePause",
    "write_identified_issues_for_review",
    "load_identified_issues_from_file",
    "print_identified_issues_for_review",
    "print_identified_issues_table",
    "nl_identified_issues_hitl",
    "apply_identified_issue_operations",
    "identified_issues_hitl_path",
    "run_full_pipeline", "resume_pipeline", "pipeline_graph", "dump_rag_attachments",
]

print("dual: compatibility shim loaded — core implementation in dual_*.py modules")
