# Dalal Street Phase 1.5 Evaluation

- Architecture reference: `schema/MODULE_ARCHITECTURE.md`
- Tier framework reference: `schema/Three-Tier.yaml`
- Execution mode: direct module invocation, no subprocess wrapping

## YC Summary

- Factual accuracy: **72.7%** (8/11)
- Tier classification accuracy: **100.0%** (11/11)
- Citation rate: **100.0%** (8/8)
- Peer comparison quality: **100.0%** (5/5)
- LLM synthesis rate: **100.0%**
- Grounding layer average latency: **0.2s**
- Reasoning layer average latency: **141.2s**

## Suite Breakdown

| Suite | Result |
|---|---:|
| Factual accuracy | 72.7% |
| Tier classification | 100.0% |
| Citation rate | 100.0% |
| Peer comparison quality | 100.0% |
| LLM synthesis rate | 100.0% |

## Response Time

- Grounding layer average: 0.169s
- Reasoning layer average: 141.163s

## Notes

- Factual and tier suites call the grounding / deterministic modules directly.
- Citation and peer suites call the reasoning modules directly.
- This report is designed to be citeable in an interview: it measures grounded retrieval, tier correctness, citation behavior, peer-comparison usefulness, and latency in one pass.
