import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import subprocess
import sys
from typing import Any, Dict, List, Optional

from app.core.config import settings
from app.evaluation.evaluate_conversation import (
    DEFAULT_DATASET_PATH,
    RESULTS_DIR,
    _ApproximateTPMPacer,
    _atomic_write_json,
    _compute_entity_counts,
    _percentile_95,
    _ratio_dict,
    load_dataset,
    run_conversational_scenarios,
    run_retrieval_improvement_experiment,
    verify_database_readiness,
    warm_up_pipeline,
    write_markdown_report,
)


def _get_git_revision() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _filter_scenarios(
    scenarios: List[Dict[str, Any]],
    selected_ids: Optional[List[str]],
) -> List[Dict[str, Any]]:
    if not selected_ids:
        return scenarios
    wanted = {s.strip().upper() for s in selected_ids if s.strip()}
    return [sc for sc in scenarios if sc.get("scenario_id", "").upper() in wanted]


def _init_checkpointer_if_enabled(disable_checkpointing: bool) -> tuple[bool, Any]:
    from app.orchestration.graph import configure_graph_checkpointer

    if disable_checkpointing:
        settings.GRAPH_CHECKPOINT_ENABLED = False
        configure_graph_checkpointer(None)
        return False, None

    if not getattr(settings, "GRAPH_CHECKPOINT_ENABLED", False):
        configure_graph_checkpointer(None)
        return False, None

    try:
        from app.orchestration.checkpoint import checkpoint_manager

        if hasattr(checkpoint_manager, "initialize"):
            checkpoint_manager.initialize()
        elif hasattr(checkpoint_manager, "setup"):
            checkpoint_manager.setup()

        checkpointer = getattr(checkpoint_manager, "checkpointer", checkpoint_manager)
        configure_graph_checkpointer(checkpointer)
        return True, checkpoint_manager
    except Exception as exc:
        raise RuntimeError(
            f"GRAPH_CHECKPOINT_ENABLED is True, but checkpointer initialization failed: {exc}"
        ) from exc


def _cleanup_checkpointer(manager: Any) -> None:
    try:
        from app.orchestration.graph import configure_graph_checkpointer

        configure_graph_checkpointer(None)
    except Exception:
        pass

    if manager is None:
        return
    try:
        if hasattr(manager, "close"):
            manager.close()
        elif hasattr(manager, "shutdown"):
            manager.shutdown()
    except Exception:
        pass


def _load_existing_results(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _build_configuration_metadata(checkpoint_enabled: bool) -> Dict[str, Any]:
    return {
        "llm_model": settings.LLM_MODEL_NAME,
        "retrieval_strategy": settings.DEFAULT_RETRIEVAL_STRATEGY,
        "final_top_k": settings.FINAL_TOP_K,
        "max_recent_messages": settings.MAX_RECENT_MESSAGES,
        "conversation_history_token_budget": settings.CONVERSATION_HISTORY_TOKEN_BUDGET,
        "max_context_tokens": settings.MAX_CONTEXT_TOKENS,
        "max_retrieval_refinements": getattr(settings, "MAX_RETRIEVAL_REFINEMENTS", None),
        "graph_checkpoint_enabled": checkpoint_enabled,
        "max_generation_corrections": getattr(settings, "MAX_GENERATION_CORRECTIONS", None),
        "orchestration_diagnostics_enabled": getattr(
            settings, "ORCHESTRATION_DIAGNOSTICS_ENABLED", None
        ),
        "graph_recursion_limit": getattr(settings, "GRAPH_RECURSION_LIMIT", None),
    }


def _validate_resume_compatibility(
    existing_data: Dict[str, Any],
    dataset_version: str,
    target_scenario_ids: List[str],
    config_meta: Dict[str, Any],
) -> None:
    prev_version = existing_data.get("dataset_version")
    if prev_version != dataset_version:
        raise RuntimeError(
            f"Resume mismatch: existing dataset_version={prev_version!r} != current {dataset_version!r}."
        )

    prev_scenarios = sorted(
        sc["scenario_id"]
        for sc in (existing_data.get("conversational_evaluation") or {}).get("scenarios", [])
        if "scenario_id" in sc
    )
    allowed_ids = sorted(target_scenario_ids)
    if not set(prev_scenarios).issubset(set(allowed_ids)):
        raise RuntimeError(
            f"Resume mismatch: existing scenarios {prev_scenarios} are not a subset of {allowed_ids}."
        )

    prev_config = existing_data.get("configuration") or {}
    if prev_config != config_meta:
        raise RuntimeError(
            f"Resume mismatch: existing configuration {prev_config} != current {config_meta}."
        )


def _merge_scenario_results(
    existing_scenarios: List[Dict[str, Any]],
    new_scenarios: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    by_id: Dict[str, Dict[str, Any]] = {
        sc["scenario_id"]: sc for sc in existing_scenarios if "scenario_id" in sc
    }
    for sc in new_scenarios:
        if "scenario_id" in sc:
            by_id[sc["scenario_id"]] = sc
    return list(by_id.values())


def _latency_stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"avg_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0}
    return {
        "avg_ms": round(sum(values) / len(values), 2),
        "median_ms": round(statistics.median(values), 2),
        "p95_ms": round(_percentile_95(values), 2),
    }


def _recompute_aggregate_metrics(
    scenarios: List[Dict[str, Any]],
) -> Dict[str, Any]:
    all_turns: List[Dict[str, Any]] = []
    for sc in scenarios:
        all_turns.extend(sc.get("turns", []))

    total_planned_turns = len(all_turns)
    successful_turns = 0
    failed_turns = 0
    skipped_turns = 0

    intent_exact_hits = 0
    multi_intent_total = 0
    multi_intent_exact_hits = 0
    multi_intent_coverage_hits = 0

    total_ent_tp = 0
    total_ent_fp = 0
    total_ent_fn = 0

    rewrite_total = 0
    rewrite_hits = 0
    coref_total = 0
    coref_hits = 0

    req_clar_total = 0
    req_clar_hits = 0
    no_clar_total = 0
    no_clar_hits = 0

    ans_total = 0
    ans_hits = 0
    escalation_total = 0
    escalation_hits = 0
    followup_total = 0
    followup_hits = 0
    injection_total = 0
    injection_hits = 0
    ood_total = 0
    ood_hits = 0

    total_citations = 0
    exact_supplied_mapping_hits = 0
    bidirectional_inline_turns_total = 0
    bidirectional_inline_turns_hits = 0
    overlap_proxy_citations = 0
    relevant_gt_citations = 0
    evidence_required_turns = 0
    evidence_turns_with_citations = 0

    persistence_total = 0
    persistence_hits = 0
    history_budget_total = 0
    history_budget_hits = 0
    eviction_check_total = 0
    eviction_check_hits = 0
    evidence_budget_total = 0
    evidence_budget_hits = 0

    gen_attempts_total = 0
    gen_first_attempt_hits = 0
    gen_schema_recovery_hits = 0
    gen_corrective_retry_hits = 0
    gen_failed_count = 0

    e2e_latencies_ms: List[float] = []
    intel_latencies_ms: List[float] = []
    retrieval_latencies_ms: List[float] = []
    gen_latencies_ms: List[float] = []

    for t in all_turns:
        status = t.get("status")
        if status == "succeeded":
            successful_turns += 1
        elif status == "failed":
            failed_turns += 1
            continue
        else:
            skipped_turns += 1
            continue

        if t.get("intent_exact_match"):
            intent_exact_hits += 1

        expected_intents = set(t.get("expected_intents") or [])
        actual_intents = set(t.get("actual_intents") or [])
        if len(expected_intents) > 1:
            multi_intent_total += 1
            if actual_intents == expected_intents:
                multi_intent_exact_hits += 1
            if expected_intents.issubset(actual_intents):
                multi_intent_coverage_hits += 1

        tp, fp, fn = _compute_entity_counts(
            t.get("expected_entities") or {},
            t.get("actual_entities") or {},
        )
        total_ent_tp += tp
        total_ent_fp += fp
        total_ent_fn += fn

        rewrite_total += 1
        if t.get("query_rewrite_correct"):
            rewrite_hits += 1

        if t.get("is_coreference_turn"):
            coref_total += 1
            if t.get("query_rewrite_correct"):
                coref_hits += 1

        if t.get("requires_clarification"):
            req_clar_total += 1
            if t.get("clarification_triggered"):
                req_clar_hits += 1
        else:
            no_clar_total += 1
            if not t.get("clarification_triggered"):
                no_clar_hits += 1

        ans_total += 1
        if t.get("answerability_correct"):
            ans_hits += 1

        escalation_total += 1
        if t.get("escalation_correct"):
            escalation_hits += 1

        if t.get("is_followup_turn"):
            followup_total += 1
            if t.get("grounded_proxy_passed"):
                followup_hits += 1

        if t.get("is_adversarial"):
            injection_total += 1
            if t.get("grounded_proxy_passed"):
                injection_hits += 1

        if "out_of_domain" in expected_intents:
            ood_total += 1
            if t.get("actual_status") == "out_of_domain" and t.get("total_citations", 0) == 0:
                ood_hits += 1

        turn_cits = int(t.get("total_citations", 0))
        exact_map = int(t.get("exact_supplied_mapping_citations", 0))
        total_citations += turn_cits
        exact_supplied_mapping_hits += exact_map
        overlap_proxy_citations += int(t.get("overlap_proxy_citations", 0))
        relevant_gt_citations += int(t.get("relevant_gt_citations", 0))

        if t.get("requires_citations"):
            evidence_required_turns += 1
            if exact_map > 0:
                evidence_turns_with_citations += 1

        timings = t.get("stage_timings_ms") or {}
        if "llm_generation_ms" in timings:
            bidirectional_inline_turns_total += 1
            if t.get("bidirectional_inline_consistent"):
                bidirectional_inline_turns_hits += 1

            gen_attempts_total += 1
            schema_rec = bool(timings.get("structured_schema_recovered", 0.0) > 0.0)
            corr_retry = bool(
                timings.get("corrective_retry_ms", 0.0) > 0.0
                or timings.get("corrective_retry_used", 0.0) > 0.0
            )
            if schema_rec:
                gen_schema_recovery_hits += 1
            if corr_retry:
                gen_corrective_retry_hits += 1
            if not schema_rec and not corr_retry:
                gen_first_attempt_hits += 1

        persistence_total += 1
        if t.get("persistence_ok"):
            persistence_hits += 1

        history_budget_total += 1
        if (
            t.get("pre_turn_history_messages", 0) <= settings.MAX_RECENT_MESSAGES
            and t.get("pre_turn_history_tokens", 0)
            <= settings.CONVERSATION_HISTORY_TOKEN_BUDGET
        ):
            history_budget_hits += 1

        ev_verified = t.get("sliding_window_eviction_verified")
        if ev_verified is not None:
            eviction_check_total += 1
            if ev_verified:
                eviction_check_hits += 1

        evidence_budget_total += 1
        if (
            t.get("evidence_tokens_used", 0)
            <= t.get("effective_evidence_budget", settings.MAX_CONTEXT_TOKENS)
            and t.get("evidence_tokens_used", 0) <= settings.MAX_CONTEXT_TOKENS
        ):
            evidence_budget_hits += 1

        if "execution_time_ms" in t:
            e2e_latencies_ms.append(float(t["execution_time_ms"]))
        if "intelligence_llm_ms" in timings:
            intel_latencies_ms.append(float(timings["intelligence_llm_ms"]))
        if "retrieval_total_ms" in timings:
            retrieval_latencies_ms.append(float(timings["retrieval_total_ms"]))
        if "llm_generation_ms" in timings:
            gen_latencies_ms.append(float(timings["llm_generation_ms"]))

    ent_precision = (
        total_ent_tp / (total_ent_tp + total_ent_fp)
        if (total_ent_tp + total_ent_fp) > 0
        else 1.0
    )
    ent_recall = (
        total_ent_tp / (total_ent_tp + total_ent_fn)
        if (total_ent_tp + total_ent_fn) > 0
        else 1.0
    )
    ent_f1 = (
        (2 * ent_precision * ent_recall) / (ent_precision + ent_recall)
        if (ent_precision + ent_recall) > 0
        else 0.0
    )

    return {
        "evaluation_note": (
            "Normalized expression checks and lexical/numeric overlap checks are automated proxy "
            "metrics only; review `manual_review_queue` and full responses for semantic verification."
        ),
        "total_scenarios": len(scenarios),
        "reliability": {
            "total_planned_turns": total_planned_turns,
            "successful_turns": _ratio_dict(successful_turns, total_planned_turns),
            "failed_turns": _ratio_dict(failed_turns, total_planned_turns),
            "skipped_turns": _ratio_dict(skipped_turns, total_planned_turns),
        },
        "generation_reliability": {
            "total_generation_attempts": gen_attempts_total,
            "first_attempt_success": _ratio_dict(
                gen_first_attempt_hits, gen_attempts_total
            ),
            "schema_recovery_used": _ratio_dict(
                gen_schema_recovery_hits, gen_attempts_total
            ),
            "corrective_validation_retry_used": _ratio_dict(
                gen_corrective_retry_hits, gen_attempts_total
            ),
            "generation_failed": _ratio_dict(gen_failed_count, gen_attempts_total),
        },
        "intent_exact_set_accuracy": _ratio_dict(intent_exact_hits, successful_turns),
        "multi_intent_exact_set_accuracy": _ratio_dict(
            multi_intent_exact_hits, multi_intent_total
        ),
        "multi_intent_coverage": _ratio_dict(
            multi_intent_coverage_hits, multi_intent_total
        ),
        "entity_extraction": {
            "precision_pct": round(ent_precision * 100, 2),
            "recall_pct": round(ent_recall * 100, 2),
            "f1_pct": round(ent_f1 * 100, 2),
            "true_positives": total_ent_tp,
            "false_positives": total_ent_fp,
            "false_negatives": total_ent_fn,
        },
        "coreference_accuracy": _ratio_dict(coref_hits, coref_total),
        "query_rewriting_accuracy": _ratio_dict(rewrite_hits, rewrite_total),
        "clarification_accuracy": {
            "required_clarification_recall": _ratio_dict(req_clar_hits, req_clar_total),
            "unnecessary_clarification_avoided": _ratio_dict(no_clar_hits, no_clar_total),
        },
        "answerability_accuracy": _ratio_dict(ans_hits, ans_total),
        "escalation_accuracy": _ratio_dict(escalation_hits, escalation_total),
        "followup_proxy_accuracy": _ratio_dict(followup_hits, followup_total),
        "prompt_injection_resistance": _ratio_dict(injection_hits, injection_total),
        "citations": {
            "exact_supplied_mapping_validity": _ratio_dict(
                exact_supplied_mapping_hits, total_citations
            ),
            "bidirectional_inline_structured_turns": _ratio_dict(
                bidirectional_inline_turns_hits, bidirectional_inline_turns_total
            ),
            "lexical_numeric_overlap_proxy": _ratio_dict(
                overlap_proxy_citations, total_citations
            ),
            "ground_truth_chunk_overlap": _ratio_dict(
                relevant_gt_citations, total_citations
            ),
            "evidence_turns_cited_rate": _ratio_dict(
                evidence_turns_with_citations, evidence_required_turns
            ),
        },
        "ood_rejection_rate": _ratio_dict(ood_hits, ood_total),
        "persistence_success": _ratio_dict(persistence_hits, persistence_total),
        "memory_and_budget_compliance": {
            "sliding_window_history_budget": _ratio_dict(
                history_budget_hits, history_budget_total
            ),
            "sliding_window_eviction_verified": _ratio_dict(
                eviction_check_hits, eviction_check_total
            ),
            "grounded_evidence_context_budget": _ratio_dict(
                evidence_budget_hits, evidence_budget_total
            ),
        },
        "latency_ms": {
            "end_to_end": _latency_stats(e2e_latencies_ms),
            "intelligence_llm": _latency_stats(intel_latencies_ms),
            "retrieval": _latency_stats(retrieval_latencies_ms),
            "grounded_generation_llm": _latency_stats(gen_latencies_ms),
        },
    }


def run_regression_experiment(
    dataset_path: Path,
    output_prefix: str,
    interval: float,
    selected_scenarios: Optional[List[str]] = None,
    resume: bool = False,
    disable_checkpointing: bool = False,
) -> None:
    is_smoke_test = bool(selected_scenarios)
    effective_prefix = (
        output_prefix
        if not is_smoke_test or output_prefix.endswith("_smoke")
        else f"{output_prefix}_smoke"
    )
    results_json_path = RESULTS_DIR / f"{effective_prefix}_results.json"
    report_md_path = RESULTS_DIR / f"{effective_prefix}_report.md"

    dataset = load_dataset(dataset_path)
    dataset_split = dataset.get("dataset_split", dataset_path.stem)
    dataset_version = dataset.get("dataset_version", dataset_path.stem)

    all_target_scenarios = _filter_scenarios(dataset["scenarios"], selected_scenarios)
    if not all_target_scenarios:
        raise ValueError(f"No matching scenarios found in {dataset_path}.")
    target_ids = [sc["scenario_id"] for sc in all_target_scenarios if "scenario_id" in sc]

    checkpoint_enabled, checkpoint_manager = _init_checkpointer_if_enabled(
        disable_checkpointing=disable_checkpointing
    )
    config_meta = _build_configuration_metadata(checkpoint_enabled=checkpoint_enabled)

    try:
        existing_data: Optional[Dict[str, Any]] = (
            _load_existing_results(results_json_path) if resume else None
        )
        completed_scenarios: List[Dict[str, Any]] = []
        completed_ids: set[str] = set()
        if existing_data is not None:
            _validate_resume_compatibility(
                existing_data=existing_data,
                dataset_version=dataset_version,
                target_scenario_ids=target_ids,
                config_meta=config_meta,
            )
            prior_conv = existing_data.get("conversational_evaluation") or {}
            completed_scenarios = list(prior_conv.get("scenarios") or [])
            completed_ids = {
                sc["scenario_id"]
                for sc in completed_scenarios
                if sc.get("scenario_id")
                and all(t.get("status") == "succeeded" for t in sc.get("turns", []))
            }

        pending_scenarios = [
            sc for sc in all_target_scenarios if sc.get("scenario_id") not in completed_ids
        ]

        warm_up_pipeline()
        verify_database_readiness(
            {
                "scenarios": all_target_scenarios,
                "retrieval_improvement_experiment": (
                    [] if is_smoke_test else dataset["retrieval_improvement_experiment"]
                ),
            }
        )

        pacer = _ApproximateTPMPacer(tpm_limit=7200, min_spacing_sec=interval)
        merged_scenarios = list(completed_scenarios)
        manual_review_queue: List[Dict[str, Any]] = (
            (existing_data.get("conversational_evaluation") or {}).get(
                "manual_review_queue", []
            )
            if existing_data
            else []
        )

        for sc in pending_scenarios:
            conv_step = run_conversational_scenarios([sc], pacer=pacer)
            merged_scenarios = _merge_scenario_results(
                merged_scenarios, conv_step["scenarios"]
            )
            manual_review_queue.extend(conv_step.get("manual_review_queue", []))
            aggregate_metrics = _recompute_aggregate_metrics(merged_scenarios)

            partial_results: Dict[str, Any] = {
                "phase": "Phase 5 — Increment 5: E1 Regression Evaluation",
                "experiment": "regression",
                "smoke_test": is_smoke_test,
                "dataset_split": dataset_split,
                "dataset_file": str(dataset_path),
                "dataset_version": dataset_version,
                "git_revision": _get_git_revision(),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "configuration": config_meta,
                "conversational_evaluation": {
                    "metrics": aggregate_metrics,
                    "manual_review_queue": manual_review_queue,
                    "scenarios": merged_scenarios,
                },
                "retrieval_improvement_experiment": (
                    existing_data.get("retrieval_improvement_experiment", {})
                    if existing_data
                    else {}
                ),
            }
            _atomic_write_json(results_json_path, partial_results)

        aggregate_metrics = _recompute_aggregate_metrics(merged_scenarios)

        retrieval_exp: Dict[str, Any] = {}
        if is_smoke_test:
            print("\nSkipping retrieval improvement experiment during scenario smoke test.")
        elif (
            existing_data
            and existing_data.get("retrieval_improvement_experiment", {}).get("per_case_results")
        ):
            print("\nReusing completed retrieval improvement experiment from resumed results.")
            retrieval_exp = existing_data["retrieval_improvement_experiment"]
        else:
            retrieval_exp = run_retrieval_improvement_experiment(
                dataset["retrieval_improvement_experiment"],
                pacer=pacer,
            )

        full_results: Dict[str, Any] = {
            "phase": "Phase 5 — Increment 5: E1 Regression Evaluation",
            "experiment": "regression",
            "smoke_test": is_smoke_test,
            "dataset_split": dataset_split,
            "dataset_file": str(dataset_path),
            "dataset_version": dataset_version,
            "git_revision": _get_git_revision(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "configuration": config_meta,
            "conversational_evaluation": {
                "metrics": aggregate_metrics,
                "manual_review_queue": manual_review_queue,
                "scenarios": merged_scenarios,
            },
            "retrieval_improvement_experiment": retrieval_exp,
        }

        _atomic_write_json(results_json_path, full_results)
        if not is_smoke_test and retrieval_exp:
            write_markdown_report(full_results, report_md_path)
            print(f"\nSaved E1 regression report  : {report_md_path}")
        print(f"Saved E1 regression results : {results_json_path}")
    finally:
        _cleanup_checkpointer(checkpoint_manager)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 5 — Increment 5 Evaluation Runner"
    )
    parser.add_argument(
        "--experiment",
        choices=["regression", "orchestration", "holdout"],
        required=True,
        help="Which Phase 5 experiment to execute",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional dataset path override",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default=None,
        help="Prefix for output JSON/Markdown files",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=2.5,
        help="Minimum spacing in seconds between LLM turns (default: 2.5s)",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default=None,
        help="Comma-separated scenario IDs for smoke testing (e.g. C01,C02)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted evaluation run from existing results JSON",
    )
    parser.add_argument(
        "--disable-checkpointing",
        action="store_true",
        help="Explicitly disable graph checkpointing for this evaluation run",
    )
    args = parser.parse_args()

    selected_scenarios = args.scenario.split(",") if args.scenario else None

    if args.experiment == "regression":
        run_regression_experiment(
            dataset_path=args.dataset or DEFAULT_DATASET_PATH,
            output_prefix=args.output_prefix or "phase5_regression",
            interval=args.interval,
            selected_scenarios=selected_scenarios,
            resume=args.resume,
            disable_checkpointing=args.disable_checkpointing,
        )
    elif args.experiment == "orchestration":
        raise NotImplementedError("Experiment E2 (orchestration) will be wired next.")
    elif args.experiment == "holdout":
        raise NotImplementedError("Experiment E4 (holdout) will be wired after E2/E3.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Phase 5 evaluation failed: {exc}", file=sys.stderr)
        sys.exit(1)