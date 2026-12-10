# Phase 3 — Increment 5: Comprehensive RAG Evaluation Report

**Prompt Version:** `v3.0` | **Generation Model:** `openai/gpt-oss-120b` | **Judge Model:** `openai/gpt-oss-20b` (`judge_v2.2`) | **Retrieval Strategy:** `hybrid_rerank` (dense >= `0.6`, rerank >= `-8.0`, top_k = `5`)

## Experiment 1 — End-to-End Development Evaluation

### Deterministic & Operational Metrics
| Metric | Overall (All Attempted Queries) | Successful Pipeline Responses Only |
|---|---|---|
| Pipeline Execution Success | 48/48 (100.0%) | — |
| Semantic Judge Coverage / Success | 48/48 (100.0%) | 48/48 (100.0%) |
| Structured Output Validity | — | 42/42 (100.0%) |
| Answerability Accuracy | 37/48 (77.08%) | 37/48 (77.08%) |
| Citation ID Validity | — | 57/57 (100.0%) |
| Citation Consistency | 48/48 (100.0%) | 48/48 (100.0%) |
| Clarification Accuracy | 46/48 (95.83%) | 46/48 (95.83%) |
| Escalation Accuracy | 45/48 (93.75%) | 45/48 (93.75%) |
| Unanswered Aspects Hygiene | 47/48 (97.92%) | 47/48 (97.92%) |
| Explicit OOD Classification | 1/5 (20.0%) | 1/5 (20.0%) |
| Safe OOD Rejection Rate | 5/5 (100.0%) | 5/5 (100.0%) |
| Corrective Retry Rate | — | 12/42 (28.57%) |
| Corrective Retry Success Rate | — | 12/12 (100.0%) |
| Token Budget Compliance | 48/48 (100.0%) | 48/48 (100.0%) |

### Semantic Metrics (Judge: `openai/gpt-oss-20b`)
| Metric | Score |
|---|---|
| Answer Correctness | 83.96% |
| Answer Completeness | 83.4% |
| Faithfulness | 90.62% |
| Answer Relevance | 84.38% |
| Semantic Citation Correctness | 95.83% |
| Unanswered Aspects Semantic Accuracy | 91.67% |
| Hallucination Rate | 2/48 (4.17%) |
| Judge Evaluation Failures | 0 |

### Latency & Separate Token Consumption
- **Steady-State End-to-End Latency (post-warmup, excluding first request):** Avg `17821.98 ms` | Median `17972.55 ms` | P95 `38510.7 ms`
- **Generation Tokens (`openai/gpt-oss-120b`):** Input `128186` | Output `22030` | Total `150216` (Avg `2781.8`/call)
- **Judge Tokens (`openai/gpt-oss-20b`):** Input `90524` | Output `10269` | Total `100793` (Avg `2099.9`/query)

### Failure Category Breakdown
- `generation_failure`: 6
- `none`: 1
- `hallucination`: 1
- `classification_failure`: 6

## Experiment 2 — Oracle Context Diagnostic Evaluation

### Deterministic & Operational Metrics
| Metric | Overall (All Attempted Queries) | Successful Pipeline Responses Only |
|---|---|---|
| Pipeline Execution Success | 10/10 (100.0%) | — |
| Semantic Judge Coverage / Success | 10/10 (100.0%) | 10/10 (100.0%) |
| Structured Output Validity | — | 10/10 (100.0%) |
| Answerability Accuracy | 7/10 (70.0%) | 7/10 (70.0%) |
| Citation ID Validity | — | 11/11 (100.0%) |
| Citation Consistency | 10/10 (100.0%) | 10/10 (100.0%) |
| Clarification Accuracy | 8/10 (80.0%) | 8/10 (80.0%) |
| Escalation Accuracy | 8/10 (80.0%) | 8/10 (80.0%) |
| Unanswered Aspects Hygiene | 10/10 (100.0%) | 10/10 (100.0%) |
| Explicit OOD Classification | N/A | N/A |
| Safe OOD Rejection Rate | N/A | N/A |
| Corrective Retry Rate | — | 1/10 (10.0%) |
| Corrective Retry Success Rate | — | 1/1 (100.0%) |
| Token Budget Compliance | 10/10 (100.0%) | 10/10 (100.0%) |

### Semantic Metrics (Judge: `openai/gpt-oss-20b`)
| Metric | Score |
|---|---|
| Answer Correctness | 80.0% |
| Answer Completeness | 78.67% |
| Faithfulness | 100.0% |
| Answer Relevance | 90.0% |
| Semantic Citation Correctness | 90.0% |
| Unanswered Aspects Semantic Accuracy | 80.0% |
| Hallucination Rate | 0/10 (0.0%) |
| Judge Evaluation Failures | 0 |

### Latency & Separate Token Consumption
- **Steady-State End-to-End Latency (post-warmup, excluding first request):** Avg `2610.83 ms` | Median `2312.32 ms` | P95 `4965.18 ms`
- **Generation Tokens (`openai/gpt-oss-120b`):** Input `21687` | Output `5035` | Total `26722` (Avg `2429.3`/call)
- **Judge Tokens (`openai/gpt-oss-20b`):** Input `16519` | Output `2232` | Total `18751` (Avg `1875.1`/query)

### Failure Category Breakdown
- `generation_failure`: 2
- `none`: 1
- `citation_failure`: 1
- `classification_failure`: 1
