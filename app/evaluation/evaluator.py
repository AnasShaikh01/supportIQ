import json
import math
import sys
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional
from sqlalchemy import text

from app.core.config import settings
from app.db.session import SessionLocal
from app.ingestion.embeddings import embedding_service
from app.retrieval.post_processing import reranker_service
from app.retrieval.retriever import retrieve_chunks
from app.retrieval.schemas import RetrievalQuery, RetrievalStrategy

DATASET_PATH = Path(__file__).parent / "dataset.json"
HOLDOUT_DATASET_PATH = Path(__file__).parent / "holdout_dataset.json"
REPORT_OUTPUT_PATH = Path(__file__).parent / "phase2_final_evaluation_report.json"

TOP_K = settings.FINAL_TOP_K
RERANKER_CALIBRATION_THRESHOLDS = [-8.0, -7.5, -7.0, -6.5, -6.0]
FALLBACK_DENSE_CANDIDATES = [0.70, 0.72, 0.75]

TARGETS = {
    "recall_at_k": 0.90,
    "mrr": 0.85,
    "hit_rate": 0.95,
    "semantic_recall": 0.85,
    "ood_rejection_rate": 0.80,
}


def warm_up_models() -> None:
    embedding_service.generate_embeddings(["warm up query"])
    reranker_service.warm_up()


def load_and_validate_dataset(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found at {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list) or not data:
        raise ValueError(f"{path.name} must contain a non-empty list of test cases.")

    seen_ids = set()
    required_keys = {
        "test_id",
        "query",
        "category",
        "expected_chunk_ids",
        "expected_behaviour",
        "description",
    }

    for idx, tc in enumerate(data):
        missing = required_keys - set(tc.keys())
        if missing:
            raise ValueError(f"{path.name} index {idx} missing keys: {missing}")

        tid = tc["test_id"]
        if tid in seen_ids:
            raise ValueError(f"Duplicate test_id detected in {path.name}: {tid}")
        seen_ids.add(tid)

        if tc["expected_behaviour"] not in {"retrieve", "reject"}:
            raise ValueError(f"{tid}: expected_behaviour must be 'retrieve' or 'reject'.")

        if tc["expected_behaviour"] == "retrieve" and not tc["expected_chunk_ids"]:
            raise ValueError(f"{tid}: 'retrieve' test cases require at least one expected chunk ID.")

    return data


def verify_database_readiness(datasets: List[List[Dict[str, Any]]]) -> None:
    with SessionLocal() as db:
        col_exists = db.execute(
            text(
                """
                SELECT 1
                FROM information_schema.columns
                WHERE table_name = 'document_chunks' AND column_name = 'search_vector'
                """
            )
        ).scalar()

        if not col_exists:
            raise RuntimeError(
                "Column 'search_vector' not found on 'document_chunks'. "
                "Apply the TSVECTOR SQL migration before running evaluation."
            )

        expected_ids = {
            cid
            for ds in datasets
            for tc in ds
            for cid in tc["expected_chunk_ids"]
        }
        if not expected_ids:
            return

        rows = db.execute(
            text("SELECT id FROM document_chunks WHERE id = ANY(:ids)"),
            {"ids": list(expected_ids)},
        ).fetchall()
        found_ids = {row[0] for row in rows}
        missing = expected_ids - found_ids

        if missing:
            raise RuntimeError(
                f"Evaluation aborted: {len(missing)} ground-truth chunk ID(s) missing from DB: {sorted(missing)}"
            )


def _percentile_95(values: List[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = math.ceil(0.95 * len(ordered)) - 1
    return ordered[max(0, min(idx, len(ordered) - 1))]


def compute_case_metrics(
    retrieved_ids: List[str],
    expected_ids: List[str],
    expected_behaviour: str,
    top_k: int = TOP_K,
) -> Dict[str, Any]:
    if expected_behaviour == "reject":
        return {
            "is_ood": True,
            "rejected_correctly": len(retrieved_ids) == 0,
            "false_positive_count": len(retrieved_ids),
        }

    expected_set = set(expected_ids)
    retrieved_set = set(retrieved_ids)

    hits = [cid for cid in retrieved_ids if cid in expected_set]
    missing_chunks = [cid for cid in expected_ids if cid not in retrieved_set]
    irrelevant_chunks = [cid for cid in retrieved_ids if cid not in expected_set]

    precision_at_k = len(hits) / top_k
    recall_at_k = len(hits) / len(expected_set) if expected_set else 0.0
    hit_rate = 1.0 if hits else 0.0

    mrr = 0.0
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in expected_set:
            mrr = 1.0 / rank
            break

    return {
        "is_ood": False,
        "precision_at_k": precision_at_k,
        "recall_at_k": recall_at_k,
        "mrr": mrr,
        "hit_rate": hit_rate,
        "missing_chunks": missing_chunks,
        "irrelevant_chunks": irrelevant_chunks,
    }


def _aggregate_latency_breakdown(timing_records: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    stages = [
        "embedding_ms",
        "dense_search_ms",
        "keyword_search_ms",
        "rrf_fusion_ms",
        "reranking_ms",
        "filtering_ms",
        "total_ms",
    ]
    summary = {}
    for stage in stages:
        vals = [t[stage] for t in timing_records if stage in t]
        summary[stage] = {
            "avg_ms": round(sum(vals) / len(vals), 2) if vals else 0.0,
            "p95_ms": round(_percentile_95(vals), 2) if vals else 0.0,
        }
    return summary


def evaluate_live_strategy(
    dataset: List[Dict[str, Any]],
    strategy: RetrievalStrategy,
    similarity_threshold: Optional[float] = None,
    reranker_threshold: Optional[float] = None,
    fallback_dense_threshold: Optional[float] = None,
    disable_reranker_filter: bool = False,
    top_k: int = TOP_K,
) -> Dict[str, Any]:
    in_domain_metrics = []
    ood_metrics = []
    category_buckets = defaultdict(list)
    failed_cases = []
    execution_errors = []
    timing_records = []
    candidate_traces = []

    for tc in dataset:
        req_kwargs: Dict[str, Any] = {
            "query": tc["query"],
            "strategy": strategy,
            "top_k": top_k,
            "similarity_threshold": similarity_threshold,
        }
        if disable_reranker_filter:
            req_kwargs["reranker_threshold"] = None
        elif reranker_threshold is not None:
            req_kwargs["reranker_threshold"] = reranker_threshold

        req = RetrievalQuery(**req_kwargs)
        timings: Dict[str, float] = {}

        try:
            with SessionLocal() as db:
                response = retrieve_chunks(
                    db=db,
                    request=req,
                    timings_out=timings,
                    fallback_dense_threshold_override=(
                        None if disable_reranker_filter else fallback_dense_threshold
                    ),
                )

            timing_records.append(timings)
            retrieved_ids = [r.chunk_id for r in response.results]
            expected_set = set(tc["expected_chunk_ids"])

            scored_candidates = [
                {
                    "chunk_id": r.chunk_id,
                    "document_id": r.document_id,
                    "similarity_score": r.similarity_score,
                    "keyword_score": r.keyword_score,
                    "rrf_score": r.rrf_score,
                    "rerank_score": r.rerank_score,
                    "is_expected": r.chunk_id in expected_set,
                }
                for r in response.results
            ]
            candidate_traces.append(
                {
                    "test_id": tc["test_id"],
                    "category": tc["category"],
                    "query": tc["query"],
                    "expected_behaviour": tc["expected_behaviour"],
                    "expected_chunk_ids": tc["expected_chunk_ids"],
                    "candidates": scored_candidates,
                }
            )
        except Exception as exc:
            execution_errors.append(
                {
                    "test_id": tc["test_id"],
                    "category": tc["category"],
                    "query": tc["query"],
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                }
            )
            continue

        metrics = compute_case_metrics(
            retrieved_ids=retrieved_ids,
            expected_ids=tc["expected_chunk_ids"],
            expected_behaviour=tc["expected_behaviour"],
            top_k=top_k,
        )
        category_buckets[tc["category"]].append(metrics)

        if metrics["is_ood"]:
            ood_metrics.append(metrics)
            if not metrics["rejected_correctly"]:
                failed_cases.append(
                    {
                        "test_id": tc["test_id"],
                        "category": tc["category"],
                        "query": tc["query"],
                        "reason": "False positive on out-of-domain query",
                        "returned": scored_candidates,
                    }
                )
        else:
            in_domain_metrics.append(metrics)
            if metrics["recall_at_k"] < 1.0:
                failed_cases.append(
                    {
                        "test_id": tc["test_id"],
                        "category": tc["category"],
                        "query": tc["query"],
                        "recall_at_k": round(metrics["recall_at_k"], 3),
                        "mrr": round(metrics["mrr"], 3),
                        "missing_chunks": metrics["missing_chunks"],
                        "irrelevant_chunks": metrics["irrelevant_chunks"],
                    }
                )

    n_in = len(in_domain_metrics)
    n_ood = len(ood_metrics)
    lat_summary = _aggregate_latency_breakdown(timing_records)

    summary: Dict[str, Any] = {
        "strategy": strategy,
        "similarity_threshold": similarity_threshold,
        "reranker_threshold": None if disable_reranker_filter else reranker_threshold,
        "fallback_dense_threshold": None if disable_reranker_filter else fallback_dense_threshold,
        "top_k": top_k,
        "execution_error_count": len(execution_errors),
        "is_valid": len(execution_errors) == 0,
        "metrics": {
            "precision_at_k": round(sum(x["precision_at_k"] for x in in_domain_metrics) / n_in, 4) if n_in else 0.0,
            "recall_at_k": round(sum(x["recall_at_k"] for x in in_domain_metrics) / n_in, 4) if n_in else 0.0,
            "mrr": round(sum(x["mrr"] for x in in_domain_metrics) / n_in, 4) if n_in else 0.0,
            "hit_rate": round(sum(x["hit_rate"] for x in in_domain_metrics) / n_in, 4) if n_in else 0.0,
            "ood_rejection_rate": round(sum(1 for x in ood_metrics if x["rejected_correctly"]) / n_ood, 4) if n_ood else 0.0,
            "avg_latency_ms": lat_summary["total_ms"]["avg_ms"],
            "p95_latency_ms": lat_summary["total_ms"]["p95_ms"],
        },
        "latency_breakdown": lat_summary,
        "category_breakdown": {},
        "failed_cases": failed_cases,
        "execution_errors": execution_errors,
        "candidate_traces": candidate_traces,
    }

    for cat, items in category_buckets.items():
        if cat == "out_of_domain":
            summary["category_breakdown"][cat] = {
                "count": len(items),
                "ood_rejection_rate": round(sum(1 for x in items if x["rejected_correctly"]) / len(items), 4),
            }
        else:
            summary["category_breakdown"][cat] = {
                "count": len(items),
                "precision_at_k": round(sum(x["precision_at_k"] for x in items) / len(items), 4),
                "recall_at_k": round(sum(x["recall_at_k"] for x in items) / len(items), 4),
                "mrr": round(sum(x["mrr"] for x in items) / len(items), 4),
                "hit_rate": round(sum(x["hit_rate"] for x in items) / len(items), 4),
            }

    return summary


def simulate_threshold_from_traces(
    candidate_traces: List[Dict[str, Any]],
    reranker_threshold: float,
    fallback_dense_threshold: Optional[float] = None,
    top_k: int = TOP_K,
) -> Dict[str, Any]:
    in_domain_metrics = []
    ood_metrics = []
    category_buckets = defaultdict(list)
    failed_cases = []

    for trace in candidate_traces:
        filtered = reranker_service.filter_candidates(
            scored_candidates=trace["candidates"],
            top_k=top_k,
            relevance_threshold=reranker_threshold,
            fallback_dense_threshold=fallback_dense_threshold,
        )
        retrieved_ids = [c["chunk_id"] for c in filtered]

        metrics = compute_case_metrics(
            retrieved_ids=retrieved_ids,
            expected_ids=trace["expected_chunk_ids"],
            expected_behaviour=trace["expected_behaviour"],
            top_k=top_k,
        )
        category_buckets[trace["category"]].append(metrics)

        if metrics["is_ood"]:
            ood_metrics.append(metrics)
            if not metrics["rejected_correctly"]:
                failed_cases.append(
                    {
                        "test_id": trace["test_id"],
                        "category": trace["category"],
                        "query": trace["query"],
                        "reason": "False positive on out-of-domain query",
                        "returned": filtered,
                    }
                )
        else:
            in_domain_metrics.append(metrics)
            if metrics["recall_at_k"] < 1.0:
                failed_cases.append(
                    {
                        "test_id": trace["test_id"],
                        "category": trace["category"],
                        "query": trace["query"],
                        "recall_at_k": round(metrics["recall_at_k"], 3),
                        "mrr": round(metrics["mrr"], 3),
                        "missing_chunks": metrics["missing_chunks"],
                        "irrelevant_chunks": metrics["irrelevant_chunks"],
                    }
                )

    n_in = len(in_domain_metrics)
    n_ood = len(ood_metrics)

    summary: Dict[str, Any] = {
        "reranker_threshold": reranker_threshold,
        "fallback_dense_threshold": fallback_dense_threshold,
        "metrics": {
            "precision_at_k": round(sum(x["precision_at_k"] for x in in_domain_metrics) / n_in, 4) if n_in else 0.0,
            "recall_at_k": round(sum(x["recall_at_k"] for x in in_domain_metrics) / n_in, 4) if n_in else 0.0,
            "mrr": round(sum(x["mrr"] for x in in_domain_metrics) / n_in, 4) if n_in else 0.0,
            "hit_rate": round(sum(x["hit_rate"] for x in in_domain_metrics) / n_in, 4) if n_in else 0.0,
            "ood_rejection_rate": round(sum(1 for x in ood_metrics if x["rejected_correctly"]) / n_ood, 4) if n_ood else 0.0,
        },
        "category_breakdown": {},
        "failed_cases": failed_cases,
    }

    for cat, items in category_buckets.items():
        if cat == "out_of_domain":
            summary["category_breakdown"][cat] = {
                "count": len(items),
                "ood_rejection_rate": round(sum(1 for x in items if x["rejected_correctly"]) / len(items), 4),
            }
        else:
            summary["category_breakdown"][cat] = {
                "count": len(items),
                "precision_at_k": round(sum(x["precision_at_k"] for x in items) / len(items), 4),
                "recall_at_k": round(sum(x["recall_at_k"] for x in items) / len(items), 4),
                "mrr": round(sum(x["mrr"] for x in items) / len(items), 4),
                "hit_rate": round(sum(x["hit_rate"] for x in items) / len(items), 4),
            }

    sem_rec = summary["category_breakdown"].get("semantic", {}).get("recall_at_k", 0.0)
    summary["metrics"]["semantic_recall"] = sem_rec
    m = summary["metrics"]
    summary["meets_all_targets"] = (
        m["recall_at_k"] >= TARGETS["recall_at_k"]
        and m["mrr"] >= TARGETS["mrr"]
        and m["hit_rate"] >= TARGETS["hit_rate"]
        and m["semantic_recall"] >= TARGETS["semantic_recall"]
        and m["ood_rejection_rate"] >= TARGETS["ood_rejection_rate"]
    )
    return summary


def select_best_filtering_configuration(
    candidates: List[Dict[str, Any]],
) -> Dict[str, Any]:
    def _rank_key(cfg: Dict[str, Any]):
        m = cfg["metrics"]
        composite = (
            m["recall_at_k"]
            + m["semantic_recall"]
            + m["hit_rate"]
            + m["mrr"]
            + m["ood_rejection_rate"]
        )
        # Prefer configurations meeting all targets, then highest composite score, then simpler pure filter
        is_pure = 1 if cfg["fallback_dense_threshold"] is None else 0
        return (1 if cfg["meets_all_targets"] else 0, round(composite, 6), is_pure)

    return max(candidates, key=_rank_key)


def print_diagnostics_and_report(
    unfiltered_run: Dict[str, Any],
    all_simulated_runs: List[Dict[str, Any]],
    selected_config: Dict[str, Any],
    holdout_run: Dict[str, Any],
) -> None:
    width = 112
    print("=" * width)
    print("1. COMPONENT-LEVEL LATENCY BREAKDOWN (HYBRID + RERANK ON 40 QUERIES)")
    print("=" * width)
    print(f"{'Pipeline Stage':<28} | {'Avg (ms)':<12} | {'P95 (ms)':<12} | {'Share of Total':<15}")
    print("-" * width)
    total_avg = unfiltered_run["latency_breakdown"]["total_ms"]["avg_ms"] or 1.0
    for stage, vals in unfiltered_run["latency_breakdown"].items():
        pct = (vals["avg_ms"] / total_avg) * 100
        print(f"{stage:<28} | {vals['avg_ms']:<12.2f} | {vals['p95_ms']:<12.2f} | {pct:>13.1f}%")

    print("\n" + "=" * width)
    print("2. PRE-FILTER SCORE EVIDENCE — SEMANTIC & OUT-OF-DOMAIN QUERIES (TOP CANDIDATE PER QUERY)")
    print("=" * width)
    print(f"{'ID':<7} | {'Category':<14} | {'Expected?':<10} | {'Rerank':<9} | {'DenseSim':<9} | {'RRF':<8} | {'Query'}")
    print("-" * width)
    for trace in unfiltered_run["candidate_traces"]:
        if trace["category"] not in {"semantic", "out_of_domain"}:
            continue
        top = trace["candidates"][0] if trace["candidates"] else None
        if top:
            sim_str = f"{top['similarity_score']:.4f}" if top["similarity_score"] is not None else "None"
            print(
                f"{trace['test_id']:<7} | {trace['category']:<14} | {str(top['is_expected']):<10} | "
                f"{top['rerank_score']:<9.4f} | {sim_str:<9} | {top['rrf_score']:<8.4f} | {trace['query'][:46]}"
            )
        else:
            print(f"{trace['test_id']:<7} | {trace['category']:<14} | {'N/A':<10} | {'NONE':<9} | {'NONE':<9} | {'NONE':<8} | {trace['query'][:46]}")

    print("\n" + "=" * width)
    print("3. FAST IN-MEMORY THRESHOLD CALIBRATION (PURE & COMBINED CONFIGURATIONS)")
    print("=" * width)
    print(
        f"{'Filter Configuration':<38} | {'Prec@5':<7} | {'Rec@5':<7} | {'MRR':<7} | "
        f"{'HitRate':<7} | {'SemRec':<7} | {'OOD_Rej':<7} | {'Targets?'}"
    )
    print("-" * width)

    for run in all_simulated_runs:
        m = run["metrics"]
        if run["fallback_dense_threshold"] is None:
            label = f"rerank >= {run['reranker_threshold']:+.1f}"
        else:
            label = f"rr>={run['reranker_threshold']:+.1f} OR sim>={run['fallback_dense_threshold']:.2f}"
        target_flag = "PASS" if run["meets_all_targets"] else "NO"
        print(
            f"{label:<38} | {m['precision_at_k']:<7.4f} | {m['recall_at_k']:<7.4f} | "
            f"{m['mrr']:<7.4f} | {m['hit_rate']:<7.4f} | {m['semantic_recall']:<7.4f} | "
            f"{m['ood_rejection_rate']:<7.4f} | {target_flag}"
        )

    print("\n" + "=" * width)
    print("4. SELECTED CONFIGURATION & UNSEEN HOLDOUT VALIDATION")
    print("=" * width)
    fb_desc = (
        f"disabled"
        if selected_config["fallback_dense_threshold"] is None
        else f"sim >= {selected_config['fallback_dense_threshold']:.2f}"
    )
    print(
        f"Selected Config  : reranker_threshold = {selected_config['reranker_threshold']:+.1f}, "
        f"fallback_dense_threshold = {fb_desc}"
    )
    if selected_config["meets_all_targets"]:
        print("Target Status    : ALL PHASE 2 TARGETS MET ON CALIBRATION SET.")
    else:
        print("Target Status    : WARNING — NO CONFIGURATION MET ALL PHASE 2 TARGETS (BEST COMPROMISE SELECTED).")

    hm = holdout_run["metrics"]
    holdout_status = "VALID" if holdout_run["is_valid"] else f"INVALID ({holdout_run['execution_error_count']} execution errors)"
    print(f"Holdout Status   : {holdout_status} (n={len(holdout_run['candidate_traces'])} completed)")
    print(
        f"Holdout Metrics  : Prec@5={hm['precision_at_k']:.4f} | Rec@5={hm['recall_at_k']:.4f} | "
        f"MRR={hm['mrr']:.4f} | HitRate={hm['hit_rate']:.4f} | OOD_Rej={hm['ood_rejection_rate']:.4f} | "
        f"Avg={hm['avg_latency_ms']:.2f}ms | P95={hm['p95_latency_ms']:.2f}ms"
    )


def run_evaluation() -> None:
    main_dataset = load_and_validate_dataset(DATASET_PATH)
    holdout_dataset = load_and_validate_dataset(HOLDOUT_DATASET_PATH)

    warm_up_models()
    verify_database_readiness([main_dataset, holdout_dataset])

    # 1. Single live pass retrieving top-15 fused & reranked candidates unfiltered (fallback explicitly disabled)
    unfiltered_run = evaluate_live_strategy(
        dataset=main_dataset,
        strategy="hybrid_rerank",
        similarity_threshold=settings.DENSE_CANDIDATE_THRESHOLD,
        fallback_dense_threshold=None,
        disable_reranker_filter=True,
        top_k=settings.FUSION_CANDIDATE_LIMIT,
    )

    if unfiltered_run["execution_error_count"] > 0:
        abort_payload = {
            "status": "ABORTED_DUE_TO_EXECUTION_ERRORS",
            "execution_error_count": unfiltered_run["execution_error_count"],
            "execution_errors": unfiltered_run["execution_errors"],
            "partial_traces": unfiltered_run["candidate_traces"],
        }
        with open(REPORT_OUTPUT_PATH, "w", encoding="utf-8") as f:
            json.dump(abort_payload, f, indent=2)
        raise RuntimeError(
            f"Calibration aborted: {unfiltered_run['execution_error_count']} execution error(s) occurred during "
            f"unfiltered retrieval. Diagnostic report saved to {REPORT_OUTPUT_PATH}."
        )

    # 2. Simulate both pure and combined filtering configurations in memory
    pure_runs = [
        simulate_threshold_from_traces(
            candidate_traces=unfiltered_run["candidate_traces"],
            reranker_threshold=rt,
            fallback_dense_threshold=None,
            top_k=TOP_K,
        )
        for rt in RERANKER_CALIBRATION_THRESHOLDS
    ]

    combined_runs = [
        simulate_threshold_from_traces(
            candidate_traces=unfiltered_run["candidate_traces"],
            reranker_threshold=rt,
            fallback_dense_threshold=fb,
            top_k=TOP_K,
        )
        for rt in [-7.0, -6.5, -6.0]
        for fb in FALLBACK_DENSE_CANDIDATES
    ]

    all_simulated_runs = pure_runs + combined_runs
    selected_config = select_best_filtering_configuration(all_simulated_runs)

    chosen_rerank_threshold = selected_config["reranker_threshold"]
    chosen_fallback_threshold = selected_config["fallback_dense_threshold"]

    # 3. End-to-end validation on unseen holdout dataset using the exact selected configuration
    holdout_run = evaluate_live_strategy(
        dataset=holdout_dataset,
        strategy="hybrid_rerank",
        similarity_threshold=settings.DENSE_CANDIDATE_THRESHOLD,
        reranker_threshold=chosen_rerank_threshold,
        fallback_dense_threshold=chosen_fallback_threshold,
        disable_reranker_filter=False,
        top_k=TOP_K,
    )

    report_payload = {
        "targets": TARGETS,
        "component_latency_breakdown": unfiltered_run["latency_breakdown"],
        "pure_calibration_sweep": pure_runs,
        "combined_calibration_sweep": combined_runs,
        "selected_configuration": {
            "selected_reranker_threshold": chosen_rerank_threshold,
            "selected_fallback_dense_threshold": chosen_fallback_threshold,
            "meets_all_targets": selected_config["meets_all_targets"],
            "calibration_metrics": selected_config["metrics"],
        },
        "holdout_validation": holdout_run,
        "unfiltered_candidate_traces": unfiltered_run["candidate_traces"],
    }
    with open(REPORT_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)
    print(f"Saved complete calibration & latency diagnostics to: {REPORT_OUTPUT_PATH}\n")

    print_diagnostics_and_report(
        unfiltered_run=unfiltered_run,
        all_simulated_runs=all_simulated_runs,
        selected_config=selected_config,
        holdout_run=holdout_run,
    )


if __name__ == "__main__":
    try:
        run_evaluation()
    except Exception as exc:
        print(f"Evaluation aborted: {exc}", file=sys.stderr)
        sys.exit(1)