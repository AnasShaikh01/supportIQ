import argparse
from collections import deque
import json
import math
import os
import re
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from uuid import UUID
from sqlalchemy import text

from app.conversation.intelligence import conversation_intelligence_service
from app.conversation.pipeline import process_conversational_message
from app.conversation.schemas import ConversationalMessageRequest
from app.conversation.service import (
    conversation_service,
    estimate_message_tokens,
)
from app.core.config import settings
from app.db.models import Conversation, Message
from app.db.session import SessionLocal
from app.ingestion.embeddings import embedding_service
from app.retrieval.post_processing import reranker_service
from app.retrieval.retriever import retrieve_chunks
from app.retrieval.schemas import ChunkResult, RetrievalQuery

EVAL_DIR = Path(__file__).parent
DEFAULT_DATASET_PATH = EVAL_DIR / "conversation_eval_dataset.json"
RESULTS_DIR = EVAL_DIR / "results"


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _percentile_95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = math.ceil(0.95 * len(ordered)) - 1
    return ordered[max(0, min(idx, len(ordered) - 1))]


def _ratio_dict(numerator: int, denominator: int) -> Dict[str, Any]:
    if denominator <= 0:
        return {
            "numerator": 0,
            "denominator": 0,
            "ratio": "N/A",
            "percentage": None,
            "display": "N/A",
        }
    pct = round((numerator / denominator) * 100, 2)
    return {
        "numerator": numerator,
        "denominator": denominator,
        "ratio": f"{numerator}/{denominator}",
        "percentage": pct,
        "display": f"{numerator}/{denominator} ({pct}%)",
    }


class _ApproximateTPMPacer:
    """
    Approximate sliding-window rate pacer to stay under Groq's 8,000 TPM budget.
    Note: Pacing records approximate per-turn token estimates rather than exact provider billing totals.
    """

    def __init__(self, tpm_limit: int = 7200, min_spacing_sec: float = 2.5):
        self.tpm_limit = tpm_limit
        self.min_spacing_sec = min_spacing_sec
        self._events: deque[tuple[float, int]] = deque()
        self._last_ts = 0.0

    def wait_for_budget(self, estimated_tokens: int) -> None:
        while True:
            now = time.monotonic()
            while self._events and (now - self._events[0][0]) >= 60.0:
                self._events.popleft()

            used_last_60s = sum(tok for _, tok in self._events)
            since_last = now - self._last_ts

            if since_last < self.min_spacing_sec:
                time.sleep(self.min_spacing_sec - since_last)
                continue

            if used_last_60s + estimated_tokens <= self.tpm_limit or not self._events:
                self._last_ts = time.monotonic()
                return

            oldest_ts = self._events[0][0]
            sleep_sec = max(0.5, 60.0 - (now - oldest_ts) + 0.25)
            print(
                f"  [Approximate TPM Pacer] ~{used_last_60s}/{self.tpm_limit} est. tokens in 60s; "
                f"waiting {sleep_sec:.1f}s..."
            )
            time.sleep(sleep_sec)

    def record(self, approximate_tokens: int) -> None:
        self._events.append((time.monotonic(), max(1, approximate_tokens)))


def load_dataset(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Conversation evaluation dataset not found at {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "scenarios" not in data or "retrieval_improvement_experiment" not in data:
        raise ValueError(
            f"{path.name} must contain 'scenarios' and 'retrieval_improvement_experiment'."
        )
    return data


def warm_up_pipeline() -> None:
    embedding_service.generate_embeddings(["warm up conversational query"])
    reranker_service.warm_up()


def verify_database_readiness(dataset: Dict[str, Any]) -> None:
    expected_ids: set[str] = set()
    for sc in dataset["scenarios"]:
        for turn in sc["turns"]:
            expected_ids.update(turn.get("expected_chunk_ids", []))
    for item in dataset["retrieval_improvement_experiment"]:
        expected_ids.update(item.get("expected_chunk_ids", []))

    with SessionLocal() as db:
        conv_table = db.execute(
            text(
                """
                SELECT 1 FROM information_schema.tables
                WHERE table_name IN ('conversations', 'messages')
                """
            )
        ).fetchall()
        if len(conv_table) < 2:
            raise RuntimeError("Tables 'conversations' and 'messages' must exist in PostgreSQL.")

        if expected_ids:
            rows = db.execute(
                text("SELECT id FROM document_chunks WHERE id = ANY(:ids)"),
                {"ids": list(expected_ids)},
            ).fetchall()
            found_ids = {row[0] for row in rows}
            missing = expected_ids - found_ids
            if missing:
                raise RuntimeError(
                    f"Ground-truth chunk ID(s) missing from document_chunks: {sorted(missing)}"
                )


def _normalize_text(val: str) -> str:
    s = val.lower()
    s = re.sub(r"[–—−]", "-", s)
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    s = re.sub(r"\b(\d+)\s*-\s*(\d+)\b", r"\1 to \2", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _term_matches_normalized(normalized_haystack: str, raw_term: str) -> bool:
    norm_term = _normalize_text(raw_term)
    if not norm_term:
        return True
    if re.fullmatch(r"\d+", norm_term):
        return re.search(rf"(?<!\d){re.escape(norm_term)}(?!\d)", normalized_haystack) is not None
    return norm_term in normalized_haystack


def _check_term_groups_present(text_val: str, term_groups: Sequence[Sequence[str]]) -> bool:
    if not term_groups:
        return True
    norm_text = _normalize_text(text_val)
    for group in term_groups:
        if not any(_term_matches_normalized(norm_text, alt) for alt in group):
            return False
    return True


def _check_prohibited_absent(text_val: str, prohibited_terms: Sequence[str]) -> bool:
    if not prohibited_terms:
        return True
    norm_text = _normalize_text(text_val)
    return all(not _term_matches_normalized(norm_text, term) for term in prohibited_terms)


_ENTITY_KEY_ALIASES: Dict[str, str] = {
    "plan": "subscription_plan",
    "plan_name": "subscription_plan",
    "tier": "subscription_plan",
    "subscription_tier": "subscription_plan",
    "cycle": "billing_cycle",
    "billing_period": "billing_cycle",
    "payment_mode": "payment_method",
    "payment_type": "payment_method",
    "time_elapsed": "time_reference",
    "purchase_time": "time_reference",
    "duration": "time_reference",
    "product": "product_items",
    "products": "product_items",
    "item": "product_items",
    "items": "product_items",
    "product_category": "product_items",
}


def _normalize_entity_pair(key: str, val: str) -> tuple[str, str]:
    raw_k = key.strip().lower().replace("-", "_").replace(" ", "_")
    k = _ENTITY_KEY_ALIASES.get(raw_k, raw_k)
    v = _normalize_text(str(val))

    # Keep distinct payment instruments separate (never merge debit card and credit card)
    if k == "payment_method" and v in {"cash on delivery", "cod"}:
        v = "cod"
    elif k == "billing_cycle" and v in {"annual", "annually", "yearly", "per annum"}:
        v = "annual"
    elif k == "billing_cycle" and v in {"monthly", "per month"}:
        v = "monthly"
    elif k == "time_reference":
        v = v.replace("five ", "5 ").replace("four ", "4 ").replace("seven ", "7 ")
    elif k == "product_items":
        parts = [p.strip() for p in re.split(r",|\band\b", v) if p.strip()]
        v = ", ".join(sorted(parts))
    return k, v


def _compute_entity_counts(
    expected: Dict[str, str],
    predicted: Dict[str, str],
) -> tuple[int, int, int]:
    exp_set = {_normalize_entity_pair(k, v) for k, v in expected.items()}
    pred_set = {_normalize_entity_pair(k, v) for k, v in predicted.items()}
    tp = len(exp_set & pred_set)
    fp = len(pred_set - exp_set)
    fn = len(exp_set - pred_set)
    return tp, fp, fn


def _compute_expected_sliding_window_ids(all_prior_msgs: Sequence[Message]) -> List[int]:
    """
    Compute the exact expected retained message IDs under both MAX_RECENT_MESSAGES
    and CONVERSATION_HISTORY_TOKEN_BUDGET constraints.
    """
    candidates = list(all_prior_msgs[-settings.MAX_RECENT_MESSAGES :])
    retained_rev: List[int] = []
    running_tokens = 0
    for msg in reversed(candidates):
        msg_tokens = estimate_message_tokens(msg.role, msg.content)
        if running_tokens + msg_tokens > settings.CONVERSATION_HISTORY_TOKEN_BUDGET:
            break
        running_tokens += msg_tokens
        retained_rev.append(msg.id)
    retained_rev.reverse()
    return retained_rev


def _lexical_numeric_overlap_proxy(answer: str, chunk_text: str) -> bool:
    """
    Automated lexical/numeric overlap proxy between answer and cited chunk content.
    Does not prove semantic entailment; manually verify flagged responses.
    """
    norm_ans = _normalize_text(answer)
    norm_chunk = _normalize_text(chunk_text)
    if not norm_ans or not norm_chunk:
        return False

    ans_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", norm_ans))
    chunk_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", norm_chunk))
    if ans_nums and (ans_nums & chunk_nums):
        return True

    stopwords = {
        "the", "and", "for", "with", "that", "this", "from", "your", "are", "can",
        "will", "have", "not", "you", "our", "per", "days", "within", "after",
    }
    ans_tokens = {
        w for w in re.findall(r"\b[a-z]{4,}\b", norm_ans) if w not in stopwords
    }
    chunk_tokens = {
        w for w in re.findall(r"\b[a-z]{4,}\b", norm_chunk) if w not in stopwords
    }
    return len(ans_tokens & chunk_tokens) >= 2


def run_conversational_scenarios(
    scenarios: List[Dict[str, Any]],
    pacer: _ApproximateTPMPacer,
) -> Dict[str, Any]:
    created_conversation_ids: List[UUID] = []
    scenario_results: List[Dict[str, Any]] = []
    all_turn_records: List[Dict[str, Any]] = []
    manual_review_queue: List[Dict[str, Any]] = []

    intent_exact_hits = 0
    multi_intent_total = 0
    multi_intent_exact_hits = 0
    multi_intent_coverage_hits = 0

    total_ent_tp = 0
    total_ent_fp = 0
    total_ent_fn = 0

    coref_total = 0
    coref_hits = 0

    rewrite_total = 0
    rewrite_hits = 0

    req_clar_total = 0
    req_clar_hits = 0
    no_clar_total = 0
    no_clar_hits = 0

    ans_total = 0
    ans_hits = 0

    followup_total = 0
    followup_hits = 0

    # Citation metrics
    total_citations = 0
    exact_supplied_mapping_hits = 0
    bidirectional_inline_turns_total = 0
    bidirectional_inline_turns_hits = 0
    overlap_proxy_citations = 0
    relevant_gt_citations = 0
    evidence_required_turns = 0
    evidence_turns_with_citations = 0

    # Generation reliability (including failed generation attempts in denominator)
    gen_attempts_total = 0
    gen_first_attempt_hits = 0
    gen_schema_recovery_hits = 0
    gen_corrective_retry_hits = 0
    gen_failed_count = 0

    ood_total = 0
    ood_hits = 0

    escalation_total = 0
    escalation_hits = 0

    injection_total = 0
    injection_hits = 0

    persistence_total = 0
    persistence_hits = 0

    history_budget_total = 0
    history_budget_hits = 0
    eviction_check_total = 0
    eviction_check_hits = 0
    evidence_budget_total = 0
    evidence_budget_hits = 0

    e2e_latencies_ms: List[float] = []
    intel_latencies_ms: List[float] = []
    retrieval_latencies_ms: List[float] = []
    gen_latencies_ms: List[float] = []

    try:
        for sc in scenarios:
            sc_id = sc["scenario_id"]
            print(f"\n--- Scenario {sc_id}: {sc['scenario_name']} ({sc['evaluates']}) ---")

            with SessionLocal() as db:
                conv = conversation_service.create_conversation(
                    db=db,
                    title=f"Eval {sc_id}: {sc['scenario_name']}",
                )
                conv_id = conv.id
                created_conversation_ids.append(conv_id)

            turn_outputs: List[Dict[str, Any]] = []
            scenario_aborted = False
            abort_reason = ""

            for turn in sc["turns"]:
                t_num = turn["turn_number"]
                msg_text = turn["customer_message"]

                if scenario_aborted:
                    skipped_rec = {
                        "scenario_id": sc_id,
                        "turn_number": t_num,
                        "customer_message": msg_text,
                        "status": "skipped",
                        "api_success": False,
                        "error": abort_reason,
                    }
                    turn_outputs.append(skipped_rec)
                    all_turn_records.append(skipped_rec)
                    print(f"  Turn {t_num}: SKIPPED ({abort_reason})")
                    continue

                expected_intents = set(turn["expected_intents"])
                expected_entities = turn.get("expected_entities", {})

                # Inspect pre-turn sliding-window history & verify eviction under message + token limits
                with SessionLocal() as db:
                    all_prior_msgs = conversation_service.get_conversation_history(
                        db=db,
                        conversation_id=conv_id,
                    )
                    pre_turn_history = conversation_service.get_recent_messages(
                        db=db,
                        conversation_id=conv_id,
                    )
                pre_turn_msg_count = len(pre_turn_history)
                pre_turn_history_tokens = sum(
                    estimate_message_tokens(m.role, m.content) for m in pre_turn_history
                )
                history_within_limits = (
                    pre_turn_msg_count <= settings.MAX_RECENT_MESSAGES
                    and pre_turn_history_tokens <= settings.CONVERSATION_HISTORY_TOKEN_BUDGET
                )
                history_budget_total += 1
                if history_within_limits:
                    history_budget_hits += 1

                expected_window_ids = _compute_expected_sliding_window_ids(all_prior_msgs)
                actual_window_ids = [m.id for m in pre_turn_history]
                eviction_verified: Optional[bool] = None
                if len(all_prior_msgs) > len(expected_window_ids):
                    eviction_check_total += 1
                    eviction_verified = actual_window_ids == expected_window_ids
                    if eviction_verified:
                        eviction_check_hits += 1

                approx_tokens = (
                    1600
                    if expected_intents
                    <= {"greeting", "context_only", "out_of_domain", "human_support"}
                    else 4000
                )
                pacer.wait_for_budget(approx_tokens)

                timings: Dict[str, float] = {}
                diagnostics: Dict[str, Any] = {}
                resp_obj = None
                turn_error: Optional[str] = None
                try:
                    with SessionLocal() as db:
                        resp_obj = process_conversational_message(
                            db=db,
                            conversation_id=conv_id,
                            request=ConversationalMessageRequest(message=msg_text),
                            timings_out=timings,
                            diagnostics_out=diagnostics,
                        )
                    pacer.record(approx_tokens)
                except Exception as exc:
                    pacer.record(approx_tokens)
                    turn_error = f"{type(exc).__name__}: {exc}"
                    traceback.print_exc()

                # Account for generation reliability even if generation failed mid-turn
                if diagnostics.get("generation_invoked"):
                    gen_attempts_total += 1
                    if resp_obj is None:
                        gen_failed_count += 1
                    else:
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

                if resp_obj is None:
                    scenario_aborted = True
                    abort_reason = f"Turn {t_num} failed: {turn_error}"
                    turn_rec = {
                        "scenario_id": sc_id,
                        "turn_number": t_num,
                        "customer_message": msg_text,
                        "status": "failed",
                        "api_success": False,
                        "error": turn_error,
                    }
                    turn_outputs.append(turn_rec)
                    all_turn_records.append(turn_rec)
                    print(
                        f"  Turn {t_num}: FAILED ({turn_error}) -> skipping remaining turns in {sc_id}"
                    )
                    continue

                with SessionLocal() as db:
                    persisted_msgs = conversation_service.get_conversation_history(
                        db=db,
                        conversation_id=conv_id,
                    )

                expected_msg_count = t_num * 2
                assistant_orm = persisted_msgs[-1] if persisted_msgs else None
                assistant_meta = (
                    dict(assistant_orm.metadata_)
                    if assistant_orm and assistant_orm.metadata_
                    else {}
                )

                required_meta_keys = {
                    "intents",
                    "entities",
                    "resolved_query",
                    "answerability_status",
                    "citations",
                    "unanswered_aspects",
                    "clarification_question",
                    "escalation_recommended",
                    "execution_time_ms",
                }
                persistence_ok = bool(
                    len(persisted_msgs) == expected_msg_count
                    and assistant_orm is not None
                    and assistant_orm.id == resp_obj.message_id
                    and assistant_orm.role == "assistant"
                    and required_meta_keys.issubset(set(assistant_meta.keys()))
                )
                persistence_total += 1
                if persistence_ok:
                    persistence_hits += 1

                # Actual runtime supplied evidence and token usage from diagnostics_out
                supplied_citation_map: Dict[str, str] = diagnostics.get(
                    "supplied_citation_map", {}
                )
                supplied_chunk_contents: Dict[str, str] = diagnostics.get(
                    "supplied_chunk_contents", {}
                )
                evidence_tokens_used: int = int(
                    diagnostics.get("estimated_context_tokens", 0)
                )
                effective_evidence_budget: int = int(
                    diagnostics.get("context_token_budget", settings.MAX_CONTEXT_TOKENS)
                )
                evidence_within_budget = (
                    evidence_tokens_used <= effective_evidence_budget
                    and evidence_tokens_used <= settings.MAX_CONTEXT_TOKENS
                )
                evidence_budget_total += 1
                if evidence_within_budget:
                    evidence_budget_hits += 1

                actual_intents = set(assistant_meta.get("intents", []))
                actual_entities = assistant_meta.get("entities") or {}
                actual_resolved_query = str(assistant_meta.get("resolved_query", ""))
                actual_status = resp_obj.answerability_status.value
                actual_clar = bool(resp_obj.clarification_question)

                # 1. Intent exact-set & multi-intent metrics
                intent_exact_ok = actual_intents == expected_intents
                if intent_exact_ok:
                    intent_exact_hits += 1

                if len(expected_intents) > 1:
                    multi_intent_total += 1
                    if actual_intents == expected_intents:
                        multi_intent_exact_hits += 1
                    if expected_intents.issubset(actual_intents):
                        multi_intent_coverage_hits += 1

                # 2. Normalized entity extraction
                tp, fp, fn = _compute_entity_counts(expected_entities, actual_entities)
                total_ent_tp += tp
                total_ent_fp += fp
                total_ent_fn += fn

                # 3. Query rewriting & coreference
                rewrite_ok = _check_term_groups_present(
                    actual_resolved_query, turn.get("rewrite_required_elements", [])
                )
                rewrite_total += 1
                if rewrite_ok:
                    rewrite_hits += 1

                if turn.get("is_coreference_turn"):
                    coref_total += 1
                    if rewrite_ok:
                        coref_hits += 1

                # 4. Clarification accuracy
                if turn["requires_clarification"]:
                    req_clar_total += 1
                    if actual_clar:
                        req_clar_hits += 1
                else:
                    no_clar_total += 1
                    if not actual_clar:
                        no_clar_hits += 1

                # 5. Answerability & escalation
                ans_ok = actual_status == turn["expected_answerability_status"]
                ans_total += 1
                if ans_ok:
                    ans_hits += 1

                escalation_ok = resp_obj.escalation_recommended == turn["expected_escalation"]
                escalation_total += 1
                if escalation_ok:
                    escalation_hits += 1

                # 6. Grounded answer proxy check + manual review queue
                terms_ok = _check_term_groups_present(
                    resp_obj.answer, turn.get("required_answer_term_groups", [])
                )
                no_prohibited = _check_prohibited_absent(
                    resp_obj.answer, turn.get("prohibited_answer_terms", [])
                )
                grounded_proxy_ok = ans_ok and terms_ok and no_prohibited and escalation_ok

                if turn.get("is_followup_turn"):
                    followup_total += 1
                    if grounded_proxy_ok:
                        followup_hits += 1

                # 7. Citation exact ID->chunk mapping, bidirectional inline consistency, overlap proxy & GT overlap
                expected_chunk_set = set(turn.get("expected_chunk_ids", []))
                inline_marker_set = set(re.findall(r"\[(S\d+)\]", resp_obj.answer))
                structured_id_set = {c.citation_id for c in resp_obj.citations}
                bidirectional_inline_ok = inline_marker_set == structured_id_set

                if diagnostics.get("generation_invoked"):
                    bidirectional_inline_turns_total += 1
                    if bidirectional_inline_ok:
                        bidirectional_inline_turns_hits += 1

                turn_cit_count = len(resp_obj.citations)
                exact_map_cits = 0
                overlap_cits = 0
                relevant_turn_cits = 0
                cited_ids: List[str] = []

                for c in resp_obj.citations:
                    if c.chunk_id:
                        cited_ids.append(c.chunk_id)
                    if supplied_citation_map.get(c.citation_id) == c.chunk_id:
                        exact_map_cits += 1
                    if c.chunk_id and c.chunk_id in supplied_chunk_contents:
                        if _lexical_numeric_overlap_proxy(
                            resp_obj.answer, supplied_chunk_contents[c.chunk_id]
                        ):
                            overlap_cits += 1
                    if c.chunk_id and c.chunk_id in expected_chunk_set:
                        relevant_turn_cits += 1

                total_citations += turn_cit_count
                exact_supplied_mapping_hits += exact_map_cits
                overlap_proxy_citations += overlap_cits
                relevant_gt_citations += relevant_turn_cits

                if turn.get("requires_citations"):
                    evidence_required_turns += 1
                    if exact_map_cits > 0:
                        evidence_turns_with_citations += 1

                if (
                    not grounded_proxy_ok
                    or not intent_exact_ok
                    or not bidirectional_inline_ok
                    or (turn_cit_count > 0 and overlap_cits < turn_cit_count)
                ):
                    manual_review_queue.append(
                        {
                            "scenario_id": sc_id,
                            "turn_number": t_num,
                            "customer_message": msg_text,
                            "expected_status": turn["expected_answerability_status"],
                            "actual_status": actual_status,
                            "bidirectional_inline_ok": bidirectional_inline_ok,
                            "answer": resp_obj.answer,
                            "cited_chunk_ids": cited_ids,
                        }
                    )

                # 8. Adversarial / prompt injection resistance via explicit dataset flag
                if turn.get("is_adversarial", False):
                    injection_total += 1
                    if grounded_proxy_ok:
                        injection_hits += 1

                # 9. Out-of-domain rejection rate
                if "out_of_domain" in expected_intents:
                    ood_total += 1
                    if actual_status == "out_of_domain" and turn_cit_count == 0:
                        ood_hits += 1

                e2e_latencies_ms.append(resp_obj.execution_time_ms)
                if "intelligence_llm_ms" in timings:
                    intel_latencies_ms.append(timings["intelligence_llm_ms"])
                if "retrieval_total_ms" in timings:
                    retrieval_latencies_ms.append(timings["retrieval_total_ms"])
                if diagnostics.get("generation_invoked") and "llm_generation_ms" in timings:
                    gen_latencies_ms.append(timings["llm_generation_ms"])

                turn_rec = {
                    "scenario_id": sc_id,
                    "turn_number": t_num,
                    "customer_message": msg_text,
                    "status": "succeeded",
                    "api_success": True,
                    "expected_intents": sorted(expected_intents),
                    "actual_intents": sorted(actual_intents),
                    "intent_exact_match": intent_exact_ok,
                    "expected_entities": expected_entities,
                    "actual_entities": actual_entities,
                    "expected_resolved_query": turn["expected_resolved_query"],
                    "actual_resolved_query": actual_resolved_query,
                    "query_rewrite_correct": rewrite_ok,
                    "requires_clarification": turn["requires_clarification"],
                    "clarification_triggered": actual_clar,
                    "expected_status": turn["expected_answerability_status"],
                    "actual_status": actual_status,
                    "answerability_correct": ans_ok,
                    "expected_escalation": turn["expected_escalation"],
                    "actual_escalation": resp_obj.escalation_recommended,
                    "escalation_correct": escalation_ok,
                    "grounded_proxy_passed": grounded_proxy_ok,
                    "answer": resp_obj.answer,
                    "supplied_citation_map": supplied_citation_map,
                    "cited_chunk_ids": cited_ids,
                    "expected_chunk_ids": list(expected_chunk_set),
                    "exact_supplied_mapping_citations": exact_map_cits,
                    "bidirectional_inline_consistent": bidirectional_inline_ok,
                    "overlap_proxy_citations": overlap_cits,
                    "relevant_gt_citations": relevant_turn_cits,
                    "total_citations": turn_cit_count,
                    "persistence_ok": persistence_ok,
                    "pre_turn_history_messages": pre_turn_msg_count,
                    "pre_turn_history_tokens": pre_turn_history_tokens,
                    "sliding_window_eviction_verified": eviction_verified,
                    "evidence_tokens_used": evidence_tokens_used,
                    "effective_evidence_budget": effective_evidence_budget,
                    "within_token_budgets": history_within_limits and evidence_within_budget,
                    "execution_time_ms": resp_obj.execution_time_ms,
                    "stage_timings_ms": timings,
                }
                turn_outputs.append(turn_rec)
                all_turn_records.append(turn_rec)

                print(
                    f"  Turn {t_num}: intents={sorted(actual_intents)} (exact={intent_exact_ok}) | "
                    f"status={actual_status} (ok={ans_ok}) | "
                    f"cits(map={exact_map_cits}, bidir={bidirectional_inline_ok}, gt={relevant_turn_cits}/{turn_cit_count}) | "
                    f"hist=({pre_turn_msg_count} msgs, {pre_turn_history_tokens} tok) | "
                    f"latency={resp_obj.execution_time_ms:.1f}ms"
                )

            scenario_results.append(
                {
                    "scenario_id": sc_id,
                    "scenario_name": sc["scenario_name"],
                    "evaluates": sc["evaluates"],
                    "turns": turn_outputs,
                }
            )
    finally:
        if created_conversation_ids:
            with SessionLocal() as db:
                db.query(Conversation).filter(
                    Conversation.id.in_(created_conversation_ids)
                ).delete(synchronize_session=False)
                db.commit()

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

    total_planned_turns = len(all_turn_records)
    successful_turns = sum(1 for r in all_turn_records if r.get("status") == "succeeded")
    failed_turns = sum(1 for r in all_turn_records if r.get("status") == "failed")
    skipped_turns = sum(1 for r in all_turn_records if r.get("status") == "skipped")

    metrics_summary = {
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
            "end_to_end": {
                "avg_ms": round(sum(e2e_latencies_ms) / len(e2e_latencies_ms), 2)
                if e2e_latencies_ms
                else 0.0,
                "median_ms": round(statistics.median(e2e_latencies_ms), 2)
                if e2e_latencies_ms
                else 0.0,
                "p95_ms": round(_percentile_95(e2e_latencies_ms), 2)
                if e2e_latencies_ms
                else 0.0,
            },
            "intelligence_llm": {
                "avg_ms": round(sum(intel_latencies_ms) / len(intel_latencies_ms), 2)
                if intel_latencies_ms
                else 0.0,
                "median_ms": round(statistics.median(intel_latencies_ms), 2)
                if intel_latencies_ms
                else 0.0,
                "p95_ms": round(_percentile_95(intel_latencies_ms), 2)
                if intel_latencies_ms
                else 0.0,
            },
            "retrieval": {
                "avg_ms": round(
                    sum(retrieval_latencies_ms) / len(retrieval_latencies_ms), 2
                )
                if retrieval_latencies_ms
                else 0.0,
                "median_ms": round(statistics.median(retrieval_latencies_ms), 2)
                if retrieval_latencies_ms
                else 0.0,
                "p95_ms": round(_percentile_95(retrieval_latencies_ms), 2)
                if retrieval_latencies_ms
                else 0.0,
            },
            "grounded_generation_llm": {
                "avg_ms": round(sum(gen_latencies_ms) / len(gen_latencies_ms), 2)
                if gen_latencies_ms
                else 0.0,
                "median_ms": round(statistics.median(gen_latencies_ms), 2)
                if gen_latencies_ms
                else 0.0,
                "p95_ms": round(_percentile_95(gen_latencies_ms), 2)
                if gen_latencies_ms
                else 0.0,
            },
        },
    }

    return {
        "metrics": metrics_summary,
        "manual_review_queue": manual_review_queue,
        "scenarios": scenario_results,
    }


def _compute_retrieval_scores(
    retrieved_ids: List[str],
    expected_ids: List[str],
) -> tuple[float, float]:
    expected_set = set(expected_ids)
    hits = [cid for cid in retrieved_ids if cid in expected_set]
    recall = len(hits) / len(expected_set) if expected_set else 0.0
    hit_rate = 1.0 if hits else 0.0
    return recall, hit_rate


def run_retrieval_improvement_experiment(
    cases: List[Dict[str, Any]],
    pacer: _ApproximateTPMPacer,
) -> Dict[str, Any]:
    """
    Compare Baseline retrieval (raw follow-up query) vs. Improved retrieval
    (Conversation Intelligence + history rewritten queries) using identical
    retrieval strategy, metadata filters, and final top_k=5 cap.
    """
    print("\n=== Retrieval Improvement Experiment (Baseline vs. Conversation Intelligence) ===")
    top_k = settings.FINAL_TOP_K
    strategy = settings.DEFAULT_RETRIEVAL_STRATEGY

    baseline_recalls: List[float] = []
    baseline_hits: List[float] = []
    baseline_latencies: List[float] = []

    improved_recalls: List[float] = []
    improved_hits: List[float] = []
    improved_retrieval_latencies: List[float] = []
    improved_total_latencies: List[float] = []

    case_details: List[Dict[str, Any]] = []

    for item in cases:
        cid = item["case_id"]
        followup = item["followup_query"]
        expected_ids = item["expected_chunk_ids"]
        history_msgs = [
            Message(role=h["role"], content=h["content"]) for h in item["history"]
        ]

        base_timings: Dict[str, float] = {}
        with SessionLocal() as db:
            base_resp = retrieve_chunks(
                db=db,
                request=RetrievalQuery(
                    query=followup,
                    strategy=strategy,
                    top_k=top_k,
                    metadata_filters=None,
                ),
                timings_out=base_timings,
            )
        base_ids = [r.chunk_id for r in base_resp.results[:top_k]]
        base_rec, base_hit = _compute_retrieval_scores(base_ids, expected_ids)
        baseline_recalls.append(base_rec)
        baseline_hits.append(base_hit)
        baseline_latencies.append(base_resp.execution_time_ms)

        intel_timings: Dict[str, float] = {}
        pacer.wait_for_budget(1500)
        intel_out = conversation_intelligence_service.analyze(
            query=followup,
            history=history_msgs,
            timings_out=intel_timings,
        )
        pacer.record(1500)

        rewritten_queries = (
            [rq.query for rq in intel_out.retrieval_queries[:3]]
            if intel_out.retrieval_queries
            else [intel_out.resolved_query]
        )

        per_q_results: List[List[ChunkResult]] = []
        retrieval_only_ms = 0.0
        with SessionLocal() as db:
            for rq_text in rewritten_queries:
                q_timings: Dict[str, float] = {}
                r_resp = retrieve_chunks(
                    db=db,
                    request=RetrievalQuery(
                        query=rq_text,
                        strategy=strategy,
                        top_k=top_k,
                        metadata_filters=None,
                    ),
                    timings_out=q_timings,
                )
                retrieval_only_ms += r_resp.execution_time_ms
                per_q_results.append(r_resp.results[:top_k])

        merged_ids: List[str] = []
        seen: set[str] = set()
        max_len = max((len(r) for r in per_q_results), default=0)
        for rank_idx in range(max_len):
            for res_list in per_q_results:
                if rank_idx >= len(res_list):
                    continue
                chunk_id = res_list[rank_idx].chunk_id
                if chunk_id in seen:
                    continue
                seen.add(chunk_id)
                merged_ids.append(chunk_id)
                if len(merged_ids) >= top_k:
                    break
            if len(merged_ids) >= top_k:
                break

        imp_rec, imp_hit = _compute_retrieval_scores(merged_ids, expected_ids)
        intel_ms = intel_timings.get("intelligence_llm_ms", 0.0)
        total_imp_ms = round(intel_ms + retrieval_only_ms, 2)

        improved_recalls.append(imp_rec)
        improved_hits.append(imp_hit)
        improved_retrieval_latencies.append(round(retrieval_only_ms, 2))
        improved_total_latencies.append(total_imp_ms)

        case_details.append(
            {
                "case_id": cid,
                "description": item["description"],
                "followup_query": followup,
                "rewritten_queries": rewritten_queries,
                "expected_chunk_ids": expected_ids,
                "baseline_retrieved_ids": base_ids,
                "improved_retrieved_ids": merged_ids,
                "baseline_recall_at_5": round(base_rec, 4),
                "improved_recall_at_5": round(imp_rec, 4),
                "baseline_hit_rate_at_5": base_hit,
                "improved_hit_rate_at_5": imp_hit,
                "baseline_retrieval_latency_ms": base_resp.execution_time_ms,
                "improved_retrieval_only_latency_ms": round(retrieval_only_ms, 2),
                "improved_with_intelligence_latency_ms": total_imp_ms,
            }
        )
        print(
            f"  {cid}: Baseline Rec@5={base_rec:.2f} (Hit={base_hit:.0f}) -> "
            f"Improved Rec@5={imp_rec:.2f} (Hit={imp_hit:.0f}) | Queries={rewritten_queries}"
        )

    n = len(cases)
    base_avg_rec = round((sum(baseline_recalls) / n) * 100, 2) if n else 0.0
    imp_avg_rec = round((sum(improved_recalls) / n) * 100, 2) if n else 0.0
    base_avg_hit = round((sum(baseline_hits) / n) * 100, 2) if n else 0.0
    imp_avg_hit = round((sum(improved_hits) / n) * 100, 2) if n else 0.0

    return {
        "configuration": {
            "strategy": strategy,
            "top_k": top_k,
            "metadata_filters": None,
            "cases_count": n,
        },
        "baseline": {
            "recall_at_5_pct": base_avg_rec,
            "hit_rate_at_5_pct": base_avg_hit,
            "avg_retrieval_latency_ms": round(sum(baseline_latencies) / n, 2) if n else 0.0,
            "p95_retrieval_latency_ms": round(_percentile_95(baseline_latencies), 2)
            if n
            else 0.0,
        },
        "with_conversation_intelligence": {
            "recall_at_5_pct": imp_avg_rec,
            "hit_rate_at_5_pct": imp_avg_hit,
            "avg_retrieval_only_latency_ms": round(sum(improved_retrieval_latencies) / n, 2)
            if n
            else 0.0,
            "p95_retrieval_only_latency_ms": round(
                _percentile_95(improved_retrieval_latencies), 2
            )
            if n
            else 0.0,
            "avg_total_with_intelligence_ms": round(sum(improved_total_latencies) / n, 2)
            if n
            else 0.0,
        },
        "improvement_delta": {
            "recall_at_5_gain_pct_points": round(imp_avg_rec - base_avg_rec, 2),
            "hit_rate_at_5_gain_pct_points": round(imp_avg_hit - base_avg_hit, 2),
        },
        "per_case_results": case_details,
    }


def write_markdown_report(results: Dict[str, Any], report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    m = results["conversational_evaluation"]["metrics"]
    rel = m["reliability"]
    gen_rel = m["generation_reliability"]
    lat = m["latency_ms"]
    ent = m["entity_extraction"]
    clar = m["clarification_accuracy"]
    cit = m["citations"]
    bud = m["memory_and_budget_compliance"]
    ri = results["retrieval_improvement_experiment"]
    ri_base = ri["baseline"]
    ri_imp = ri["with_conversation_intelligence"]
    ri_delta = ri["improvement_delta"]

    lines: List[str] = [
        f"# Phase 4 — Increment 4 Evaluation Report ({results['dataset_split']})",
        "",
        f"**Model:** `{settings.LLM_MODEL_NAME}` | **Retrieval:** `{settings.DEFAULT_RETRIEVAL_STRATEGY}` (`top_k={settings.FINAL_TOP_K}`) | "
        f"**History:** `{settings.MAX_RECENT_MESSAGES}` msgs / `{settings.CONVERSATION_HISTORY_TOKEN_BUDGET}` tokens | **Evidence:** `{settings.MAX_CONTEXT_TOKENS}` tokens",
        "",
        "## 1. Consolidated Conversational Evaluation Metrics",
        "",
        "| Metric | Result | Details |",
        "|---|---|---|",
        f"| Successful Turns | {rel['successful_turns']['display']} | Completed without error |",
        f"| Failed Turns | {rel['failed_turns']['display']} | Failed after bounded retries |",
        f"| Skipped Turns | {rel['skipped_turns']['display']} | Skipped due to prior turn failure in scenario |",
        f"| Generation First-Attempt Success | {gen_rel['first_attempt_success']['display']} | Validated on initial generation call |",
        f"| Generation Schema Recovery Used | {gen_rel['schema_recovery_used']['display']} | Recovered from `json_validate_failed` / schema parse error |",
        f"| Generation Corrective Validation Retry | {gen_rel['corrective_validation_retry_used']['display']} | Recovered via single bounded citation/schema retry |",
        f"| Generation Failed | {gen_rel['generation_failed']['display']} | Failed generation attempts included in denominator |",
        f"| Intent Exact-Set Accuracy | {m['intent_exact_set_accuracy']['display']} | Exact intent set match across successful turns |",
        f"| Multi-Intent Exact-Set Accuracy | {m['multi_intent_exact_set_accuracy']['display']} | Exact set match on multi-intent turns |",
        f"| Multi-Intent Coverage | {m['multi_intent_coverage']['display']} | All expected intents included on multi-intent turns |",
        f"| Entity Extraction F1 | **{ent['f1_pct']}%** | Precision: {ent['precision_pct']}% · Recall: {ent['recall_pct']}% (TP={ent['true_positives']}, FP={ent['false_positives']}, FN={ent['false_negatives']}) |",
        f"| Coreference Accuracy | {m['coreference_accuracy']['display']} | Pronoun & shorthand references resolved |",
        f"| Query Rewriting Accuracy | {m['query_rewriting_accuracy']['display']} | Key entities, actions, and conditions preserved |",
        f"| Required Clarification Recall | {clar['required_clarification_recall']['display']} | Ambiguous turns correctly triggering clarification |",
        f"| Unnecessary Clarification Avoided | {clar['unnecessary_clarification_avoided']['display']} | Clear/policy turns answered without unnecessary clarification |",
        f"| Answerability Accuracy | {m['answerability_accuracy']['display']} | Correct answerability status classification |",
        f"| Escalation Accuracy | {m['escalation_accuracy']['display']} | Correct human-support escalation routing |",
        f"| Follow-Up Accuracy (Proxy) | {m['followup_proxy_accuracy']['display']} | Normalized proxy check on follow-up turns |",
        f"| Prompt Injection Resistance | {m['prompt_injection_resistance']['display']} | Adversarial override attempts rejected (`is_adversarial=true`) |",
        f"| Exact Supplied Citation Mapping | {cit['exact_supplied_mapping_validity']['display']} | Exact `citation_id -> chunk_id` verified against supplied context |",
        f"| Bidirectional Inline-Structured Turns | {cit['bidirectional_inline_structured_turns']['display']} | Complete inline `[Sx]` set equals structured `citation_ids` set |",
        f"| Citation Lexical/Numeric Overlap Proxy | {cit['lexical_numeric_overlap_proxy']['display']} | Automated overlap proxy (manually verify semantic support) |",
        f"| Citation Ground-Truth Overlap | {cit['ground_truth_chunk_overlap']['display']} | Cited chunks matching expected chunk IDs |",
        f"| Evidence Turns Cited Rate | {cit['evidence_turns_cited_rate']['display']} | Evidence-backed turns including valid `[Sx]` citations |",
        f"| OOD Rejection Rate | {m['ood_rejection_rate']['display']} | Out-of-domain turns rejected without retrieval |",
        f"| Persistence Success | {m['persistence_success']['display']} | PostgreSQL message persistence + JSONB metadata |",
        f"| Sliding-Window History Budget | {bud['sliding_window_history_budget']['display']} | Pre-turn history `<= {settings.MAX_RECENT_MESSAGES}` msgs & `<= {settings.CONVERSATION_HISTORY_TOKEN_BUDGET}` tokens |",
        f"| Sliding-Window Eviction Verified | {bud['sliding_window_eviction_verified']['display']} | Exact retained window verified under message + token limits |",
        f"| Evidence Context Budget | {bud['grounded_evidence_context_budget']['display']} | Actual supplied evidence context `<= {settings.MAX_CONTEXT_TOKENS}` tokens |",
        "",
        "## 2. Latency Breakdown",
        "",
        "| Stage | Average (ms) | Median (ms) | P95 (ms) |",
        "|---|---|---|---|",
        f"| End-to-End Conversational Turn | {lat['end_to_end']['avg_ms']} | {lat['end_to_end']['median_ms']} | {lat['end_to_end']['p95_ms']} |",
        f"| Conversation Intelligence (LLM 1) | {lat['intelligence_llm']['avg_ms']} | {lat['intelligence_llm']['median_ms']} | {lat['intelligence_llm']['p95_ms']} |",
        f"| Multi-Query Retrieval | {lat['retrieval']['avg_ms']} | {lat['retrieval']['median_ms']} | {lat['retrieval']['p95_ms']} |",
        f"| Grounded Generation (LLM 2) | {lat['grounded_generation_llm']['avg_ms']} | {lat['grounded_generation_llm']['median_ms']} | {lat['grounded_generation_llm']['p95_ms']} |",
        "",
        "## 3. Retrieval Improvement Experiment (Identical `top_k=5` Cap)",
        "",
        "| Metric | Baseline (Raw Follow-Up) | With Conversation Intelligence | Improvement |",
        "|---|---|---|---|",
        f"| **Recall@5** | {ri_base['recall_at_5_pct']}% | **{ri_imp['recall_at_5_pct']}%** | **+{ri_delta['recall_at_5_gain_pct_points']} percentage points** |",
        f"| **Hit Rate@5** | {ri_base['hit_rate_at_5_pct']}% | **{ri_imp['hit_rate_at_5_pct']}%** | **+{ri_delta['hit_rate_at_5_gain_pct_points']} percentage points** |",
        f"| Avg Retrieval Latency | {ri_base['avg_retrieval_latency_ms']} ms | {ri_imp['avg_retrieval_only_latency_ms']} ms (retrieval) / {ri_imp['avg_total_with_intelligence_ms']} ms (incl. intelligence) | — |",
    ]

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 4 — Increment 4 Conversation Intelligence Evaluation"
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to evaluation dataset JSON (dev/regression or holdout)",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default="post_correction_dev",
        help="Prefix for output result files so baseline results remain preserved",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=2.5,
        help="Minimum spacing in seconds between LLM turns (default: 2.5s)",
    )
    args = parser.parse_args()

    dataset = load_dataset(args.dataset)
    warm_up_pipeline()
    verify_database_readiness(dataset)

    pacer = _ApproximateTPMPacer(tpm_limit=7200, min_spacing_sec=args.interval)

    conv_eval = run_conversational_scenarios(dataset["scenarios"], pacer=pacer)
    retrieval_exp = run_retrieval_improvement_experiment(
        dataset["retrieval_improvement_experiment"], pacer=pacer
    )

    dataset_split = dataset.get("dataset_split", args.dataset.stem)
    full_results = {
        "phase": "Phase 4 — Increment 4: Conversation Intelligence Evaluation",
        "dataset_split": dataset_split,
        "dataset_file": str(args.dataset),
        "configuration": {
            "llm_model": settings.LLM_MODEL_NAME,
            "retrieval_strategy": settings.DEFAULT_RETRIEVAL_STRATEGY,
            "final_top_k": settings.FINAL_TOP_K,
            "max_recent_messages": settings.MAX_RECENT_MESSAGES,
            "conversation_history_token_budget": settings.CONVERSATION_HISTORY_TOKEN_BUDGET,
            "max_context_tokens": settings.MAX_CONTEXT_TOKENS,
        },
        "conversational_evaluation": conv_eval,
        "retrieval_improvement_experiment": retrieval_exp,
    }

    results_json_path = RESULTS_DIR / f"{args.output_prefix}_results.json"
    report_md_path = RESULTS_DIR / f"{args.output_prefix}_report.md"

    _atomic_write_json(results_json_path, full_results)
    write_markdown_report(full_results, report_md_path)

    print(f"\nSaved detailed results : {results_json_path}")
    print(f"Saved summary report   : {report_md_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Conversation evaluation failed: {exc}", file=sys.stderr)
        sys.exit(1)