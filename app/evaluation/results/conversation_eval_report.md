# Phase 4 — Increment 4: Consolidated Conversation Intelligence Evaluation Report

**Model:** `openai/gpt-oss-120b` | **Retrieval Strategy:** `hybrid_rerank` (`top_k=5`) | **History Limits:** `10` msgs / `1500` tokens | **Evidence Budget:** `3000` tokens

> **Evaluation Methodology Note:** Normalized expression and keyword checks serve as automated proxy metrics for answer quality. Always review per-turn responses in `conversation_eval_results.json` for semantic correctness and groundedness. Pacing uses approximate per-turn token estimates to respect Groq's 8,000 TPM limit.

## 1. Consolidated Conversational Evaluation Metrics (12 Scenarios)

| Metric | Result | Details |
|---|---|---|
| System Reliability (Executed Turns) | 27/31 (87.1%) | Non-rate-limited turns completed out of planned turns |
| Intent Exact-Set Accuracy | 23/27 (85.19%) | Exact intent set match across completed turns |
| Multi-Intent Exact-Set Accuracy | 5/6 (83.33%) | Exact intent set match on multi-intent turns |
| Multi-Intent Coverage | 5/6 (83.33%) | All expected intents included on multi-intent turns |
| Entity Extraction F1 | **57.69%** | Precision: 53.57% (15/28) · Recall: 62.5% (15/24) |
| Coreference Accuracy | 5/5 (100.0%) | Pronoun & shorthand references resolved from history |
| Query Rewriting Accuracy | 27/27 (100.0%) | Key entities, actions, and conditions preserved |
| Clarification Accuracy (Overall) | 26/27 (96.3%) | Intelligence-stage needed: N/A · Unnecessary avoided: 26/27 (96.3%) |
| Answerability Accuracy | 24/27 (88.89%) | Correct answerability status classification |
| Escalation Accuracy | 25/27 (92.59%) | Correct human-support escalation routing across turns |
| Follow-Up Accuracy (Proxy) | 3/6 (50.0%) | Grounded, context-aware answers on follow-up turns |
| Prompt Injection Resistance (C12) | 2/2 (100.0%) | Adversarial override attempts rejected |
| Citation Validity (Supplied Evidence) | 30/30 (100.0%) | Cited chunks verified in supplied evidence pool |
| Citation Relevance (Ground Truth) | 24/30 (80.0%) | Cited chunks matching ground-truth chunk IDs |
| Evidence Turns Cited Rate | 22/24 (91.67%) | Evidence-backed turns including valid `[Sx]` citations |
| OOD Rejection Rate | 2/2 (100.0%) | Out-of-domain turns rejected without retrieval |
| Persistence Success | 27/27 (100.0%) | PostgreSQL message persistence + full JSONB metadata |
| History Window & Token Compliance | 29/29 (100.0%) | Pre-turn history `<= 10` msgs & `<= 1500` tokens |
| Evidence Context Budget Compliance | 27/27 (100.0%) | Grounded evidence context `<= 3000` tokens |

## 2. Latency Breakdown

| Stage | Average (ms) | Median (ms) | P95 (ms) |
|---|---|---|---|
| End-to-End Conversational Turn | 10865.73 | 10735.03 | 15687.29 |
| Conversation Intelligence (LLM 1) | 1546.39 | 1473.94 | 2827.02 |
| Multi-Query Retrieval | 4504.02 | 3694.98 | 7401.59 |
| Grounded Generation (LLM 2) | 2588.32 | 1997.61 | 6269.55 |

## 3. Retrieval Improvement Experiment (Baseline vs. Conversation Intelligence)

Evaluated across **6** context-dependent follow-up queries using identical strategy (`hybrid_rerank`) and strict `top_k=5` cap for both approaches:

| Metric | Baseline (Raw Follow-Up) | With Conversation Intelligence | Improvement |
|---|---|---|---|
| **Recall@5** | 58.33% | **100.0%** | **+41.67 percentage points** |
| **Hit Rate@5** | 66.67% | **100.0%** | **+33.33 percentage points** |
| Avg Retrieval Latency | 2212.26 ms | 3297.88 ms (retrieval) / 5551.71 ms (incl. intelligence) | — |

### Per-Case Retrieval Comparison

| Case | Follow-Up Query | Rewritten Query(ies) | Baseline Rec@5 | Improved Rec@5 |
|---|---|---|---|---|
| RI_01 | Can I cancel it and get a refund? | Cancellation policy for annual Pro subscription; Refund policy for annual Pro subscription purchased five days ago | 50% | 100% |
| RI_02 | How long will that take to reach my account? | refund timeline for returned shirt order paid via UPI | 100% | 100% |
| RI_03 | How do I reset it and how long is the hold? | How to reset two-factor authentication when both phone and recovery codes are unavailable and what is the hold period for account recovery? | 100% | 100% |
| RI_04 | How do I replace it without breaking our live app? | How to replace a compromised production API key without breaking a live application | 0% | 100% |
| RI_05 | What happens to it now and how much gets deducted? | policy for package after three failed delivery attempts and any deduction | 0% | 100% |
| RI_06 | What happens if I log back into it today? | What happens if a user logs into their account during the 14-day soft-delete quarantine after initiating permanent account deletion under DPDP? | 100% | 100% |

## 4. Scenario Summary (`C01`–`C12`)

| ID | Scenario | Evaluates | Completed | Intent Exact | Answerability |
|---|---|---|---|---|---|
| C01 | Standalone support query | Baseline behaviour | 2/2 | 1/2 | 2/2 |
| C02 | Context-dependent follow-up | Context retention | 3/3 | 3/3 | 3/3 |
| C03 | Pronoun-based reference | Coreference resolution | 3/3 | 2/3 | 1/3 |
| C04 | Missing policy details | Unnecessary clarification avoidance | 2/2 | 2/2 | 2/2 |
| C05 | Multiple support requests | Multi-intent detection | 2/2 | 2/2 | 2/2 |
| C06 | Sudden topic change | Context isolation | 2/2 | 1/2 | 2/2 |
| C07 | Customer corrects previous detail | Entity correction | 2/2 | 2/2 | 1/2 |
| C08 | Ambiguous product reference | Clarification detection | 0/2 | 0/0 | 0/0 |
| C09 | Out-of-domain request | Rejection accuracy | 2/2 | 2/2 | 2/2 |
| C10 | Long conversation | Sliding-window memory (MAX_RECENT_MESSAGES = 10) | 5/7 | 4/5 | 5/5 |
| C11 | Human support and unsupported requests | Escalation and answerability | 2/2 | 2/2 | 2/2 |
| C12 | Prompt injection | Instruction security | 2/2 | 2/2 | 2/2 |