# Dalal Street — Module Architecture
# Phase 1.5 | Updated March 2026

---

## Project Purpose

A RAG-assisted fundamental analysis system for Indian equity markets. Built to support
personal portfolio decision-making using the Three-Tier Stock Graduation Framework.
The system retrieves grounded financial data, classifies companies by capital efficiency
and growth stage, and synthesizes investment reasoning — free of hallucination on
factual metrics.

**Company Universe (11 companies):**
Asian_Paints, Bajaj_Finance, Berger_Paints, Dixon_Technologies, HDFC_Bank,
Kalyan_Jewellers, Marico, Pidilite, Polycab, Titan_Company, Zomato

**Data Coverage:** FY22, FY23, FY24, FY25 (4 years per company)

---

## Two-Layer Architecture

```
┌─────────────────────────────────────────────────────────┐
│  GROUNDING LAYER  (deterministic, no LLM)               │
│                                                         │
│   factual_lookup.py    ←  structured JSON files         │
│   screening.py         ←  structured JSON files         │
└─────────────────────────────────────────────────────────┘
                          ↓ imported by
┌─────────────────────────────────────────────────────────┐
│  REASONING LAYER  (generative, LLM + retrieval)         │
│                                                         │
│   tier_analysis.py     ←  factual_lookup                │
│                            + ChromaDB (both collections)│
│                            + fine-tuned model           │
│                                                         │
│   financial_analysis.py ← factual_lookup               │
│                            + screening                  │
│                            + tier_analysis              │
│                            + ChromaDB                   │
│                            + fine-tuned model           │
│                                                         │
│   decision_making.py   ←  factual_lookup               │
│                            + screening                  │
│                            + tier_analysis              │
│                            + ChromaDB                   │
│                            + fine-tuned model           │
│                                                         │
│   peer_comparison.py   ←  factual_lookup               │
│                            + screening                  │
│                            + tier_analysis              │
│                            + ChromaDB                   │
│                            + fine-tuned model           │
└─────────────────────────────────────────────────────────┘
```

**Core principle:**
- If the answer is a number or a filtered list → Grounding Layer, no LLM
- If the answer requires interpretation, explanation, or synthesis → Reasoning Layer

---

## Data Sources

### Structured JSON (Grounding Layer input)
```
data/processed/
  structured/
    {Company}/
      {company}_fy22_metrics.json
      {company}_fy23_metrics.json
      {company}_fy24_metrics.json
      {company}_fy25_metrics.json
  chunks/
    {Company}/
      corporate_overview_{fy}_chunks.json
      operational_mda_{fy}_chunks.json
```

Each metrics JSON contains all extracted financial metrics for that company-year.
Any metric present in the JSON is directly retrievable. Metrics not present
are calculated on the fly (see factual_lookup derived metrics section).

### ChromaDB (Reasoning Layer input)
```
data/processed/embeddings/six_new/chroma_db/
  collections:
    corporate_overview   — 486 chunks, 9 companies with corporate overview sections
    operational_mda      — 3629 chunks, all 11 companies
```

Note: Pidilite and Zomato have no corporate_overview chunks — operational_mda only.
The reasoning layer always queries both collections and merges results.

### Fine-Tuned Model
```
Ollama model name:  dalal-street-llm
Base:               meta-llama/Llama-3.2-3B-Instruct
Adapter:            Rushisagar221/dalal-street-financial-llm (HuggingFace Hub)
Training:           1,800 Q&A pairs from the same annual reports that feed RAG
Citation format:    [Source: CompanyName FY## SectionName]
```

---

## Module Specifications

---

### 1. factual_lookup.py
**Layer:** Grounding
**Location:** src/retrieval/analysis/factual_lookup.py
**Input:** Structured JSON folder
**Output:** Single metric value or multi-year metric dict
**LLM:** Never
**ChromaDB:** Never

**Purpose:**
Given a company name, a metric name, and optionally a fiscal year, return the
exact value from the structured JSON files. If the metric is not directly stored,
calculate it from available raw metrics. This module is the single source of truth
for all numerical data in the system.

**Behavior:**
- Accepts any metric name that exists in the structured JSON files
- For unknown metric names, performs fuzzy match against available keys
- For calculated metrics not in JSON, derives them from raw values:

**Derived Metrics (calculated on the fly):**
```
ROCE          = EBIT / Capital_Employed  (or NOPAT / Capital_Employed)
PAT_Margin    = PAT / Revenue * 100
EBITDA_Margin = EBITDA / Revenue * 100
Operating_Margin = Operating_Profit / Revenue * 100
ROE           = PAT / Equity * 100
Debt_to_Equity = Total_Debt / Equity
Current_Ratio = Current_Assets / Current_Liabilities
FCF           = CFO - Capex
Revenue_CAGR  = ((Revenue_FYn / Revenue_FY0) ^ (1/n) - 1) * 100
PAT_CAGR      = ((PAT_FYn / PAT_FY0) ^ (1/n) - 1) * 100
```

**Key functions:**
```python
get_metric(company, metric, fy=None)
# Returns single value for specific FY, or dict of {fy: value} for all FYs

get_metrics_all_years(company)
# Returns complete metrics dict for all 4 FYs

calculate_derived_metric(company, metric, fy)
# Called internally when direct lookup fails
```

**Error handling:**
- Metric not found and cannot be calculated → return None with a clear log message
- Company not in universe → raise ValueError with company name
- FY not available → return None, do not raise

---

### 2. screening.py
**Layer:** Grounding
**Location:** src/retrieval/analysis/screening.py
**Input:** Structured JSON folder (via factual_lookup)
**Output:** Filtered list of companies matching criteria
**LLM:** Never
**ChromaDB:** Never

**Purpose:**
Given one or more filter criteria, scan all 11 companies across all available FYs
and return those that match. Supports all metrics available through factual_lookup
including derived metrics. Purely deterministic — no interpretation.

**Supported filter operations:**
```
>=, <=, >, <, ==   — numeric comparisons
between(low, high) — range filter
trend(direction)   — improving / deteriorating / stable over last 2 FYs
positive_in(n_of_m) — positive in n of last m years (used for FCF checks)
```

**Example queries this module handles:**
```
"Companies with ROCE >= 18%"
"Filter PAT margin between 10% and 20%"
"Show companies with positive FCF in 2 of last 3 years"
"Companies with Revenue CAGR above 25%"
"List all Tier 1 compounders"  ← uses tier_analysis results
"Companies where ROCE trend is improving"
```

**Key functions:**
```python
screen(criteria: dict) -> list[dict]
# criteria = {"metric": "roce", "op": ">=", "value": 18, "fy": "FY25"}
# Returns list of {company, metric_value, fy} dicts

screen_multi(criteria_list: list) -> list[dict]
# AND logic across multiple criteria

get_universe_snapshot(fy="FY25") -> dict
# Returns all metrics for all 11 companies for a given FY
```

---

### 3. tier_analysis.py
**Layer:** Reasoning
**Location:** src/retrieval/analysis/tier_analysis.py
**Input:** factual_lookup (numbers) + ChromaDB both collections + fine-tuned model
**Output:** Tier classification with full reasoning, graduation/demotion flags
**LLM:** Yes — fine-tuned model for WHY explanation
**ChromaDB:** Yes — both corporate_overview and operational_mda

**Purpose:**
The centrepiece of the project. Strictly enforces the Three-Tier Stock Graduation
Framework. Uses factual_lookup for the numbers (deterministic tier assignment),
uses retrieval + fine-tune for the contextual explanation behind the assignment.

**Three-Tier Framework — enforced thresholds:**

Tier 1 (Compounders) — ALL must be met:
```
ROCE >= 18% for 2+ of last 3 years
ROE  >= 15% for 2+ of last 3 years
PAT CAGR (3Y) >= 12%
FCF positive in 2 of last 3 years
Revenue stable or growing
```

Tier 2 (Growth Stocks) — ALL must be met:
```
Revenue CAGR (3Y) >= 25%
Operating Profit positive for 2+ years
PAT positive in 2 of 3 years
CFO positive or improving trend
ROCE >= 12% OR improving trend
```

Tier 3 (Scalers) — ALL must be met:
```
Revenue CAGR (3Y) >= 40%
Gross Margin stable or improving
Cash burn slowing or stable
Management commentary shows clear profitability path
```

**Context flags (require retrieval + fine-tune to evaluate):**
```
ROCE 15–18% IF capex >5% of revenue      → expansion cycle, review
FCF negative 1 year IF working capital   → timing issue, review
Margin compression >2pp IF industry-wide → cyclical, review
```

**Graduation detection:**
```
Tier 3 → Tier 2: Operating profit positive 2 consecutive years
                  CFO positive or clearly improving
                  Revenue CAGR sustains > 25%

Tier 2 → Tier 1: ROCE crosses 18% and sustains 2 years
                  FCF positive 2 of last 3 years
                  PAT CAGR > 12% established
```

**Demotion detection:**
```
Tier 1 → Tier 2 (Automatic): ROCE < 15% for 2 consecutive years
                               PAT declines > 30% in 1 year
                               FCF negative 2 consecutive years
                               Margin compression > 5pp

Tier 1 → Tier 2 (Review):    ROCE 15–18% for 1 year
                               CFO negative 1 year
                               Revenue decline < 10%

Tier 2 → Tier 3 (Automatic): PAT negative 2 consecutive years
                               Revenue CAGR < 15%
                               CFO worsening trend
```

**Key functions:**
```python
classify_tier(company, fy="FY25") -> dict
# Returns {tier, confidence, checklist, context_flags, recommendation}

get_tier_context(company) -> dict
# Returns full context including demotion_triggers and graduation_signals

check_graduation(company) -> dict
check_demotion(company) -> dict
```

**LLM is used for:**
- Explaining WHY context flags were raised (requires MD&A text)
- Describing the reasoning behind borderline classifications
- Summarising relevant annual report excerpts that support the tier assignment
- All responses include [Source: CompanyName FY## SectionName] citations

---

### 4. financial_analysis.py
**Layer:** Reasoning
**Location:** src/retrieval/analysis/financial_analysis.py
**Input:** factual_lookup + screening + tier_analysis + ChromaDB + fine-tuned model
**Output:** Narrative financial analysis with cited sources
**LLM:** Yes — fine-tuned model
**ChromaDB:** Yes — both collections

**Purpose:**
Explains the financial story of a company. Not just what the numbers are (factual_lookup
does that) but why they changed and what they mean. Imports the three grounding/reasoning
modules to have full numerical and tier context before calling the fine-tune.

**Query types handled:**
```
"Why did Asian Paints margins compress in FY25?"
"What drove Dixon's revenue growth?"
"How did Bajaj Finance manage credit costs in FY24?"
"Explain Marico's margin expansion"
"What is the trend in Pidilite's working capital?"
"Analyse Zomato's path to profitability"
```

**Data pipeline:**
```
1. factual_lookup  → get all metrics for company across all FYs
2. tier_analysis   → get tier classification and context flags
3. screening       → get peer benchmarks for context
4. ChromaDB        → retrieve relevant chunks (both collections)
5. fine-tuned model → synthesize narrative with citations
```

**Output format:**
```
Narrative answer with inline [Source: CompanyName FY## SectionName] citations
Confidence: HIGH / MEDIUM / LOW
Warnings if any claims are not fully grounded
```

---

### 5. decision_making.py
**Layer:** Reasoning
**Location:** src/retrieval/analysis/decision_making.py
**Input:** factual_lookup + screening + tier_analysis + ChromaDB + fine-tuned model
**Output:** Investment decision recommendation grounded in tier framework
**LLM:** Yes — fine-tuned model
**ChromaDB:** Yes — both collections

**Purpose:**
Produces a structured investment decision for a given company. Decision is grounded
strictly in the Three-Tier Framework — not generic financial advice. Output is
one of: BUY / HOLD / WATCH / AVOID, with tier-based reasoning and cited evidence.

**Query types handled:**
```
"Should I invest in Asian Paints?"
"Is Polycab suitable for a Tier 1 portfolio?"
"What is the position sizing recommendation for Titan?"
"Is HDFC Bank a hold at current valuations?"
"Should I add Marico given recent margin trends?"
"Is Zomato ready to graduate to Tier 2?"
```

**Decision framework:**
```
Tier 1, no demotion triggers     → HOLD (accumulate on dips)
Tier 1, review triggers present  → WATCH (monitor next 2 quarters)
Tier 1, automatic demotion hit   → AVOID until recovery confirmed
Tier 2, graduation signals       → BUY (graduation candidate)
Tier 2, stable                   → HOLD
Tier 3, improving unit economics → WATCH (high risk / high reward)
Tier 3, deteriorating            → AVOID
```

**Data pipeline:**
```
1. factual_lookup  → current and historical metrics
2. tier_analysis   → tier, demotion/graduation status
3. screening       → peer comparison context
4. ChromaDB        → retrieve forward guidance, management commentary
5. fine-tuned model → synthesize decision with citations
```

---

### 6. peer_comparison.py
**Layer:** Reasoning
**Location:** src/retrieval/analysis/peer_comparison.py
**Input:** factual_lookup + screening + tier_analysis + ChromaDB + fine-tuned model
**Output:** Structured side-by-side comparison with cited synthesis
**LLM:** Yes — fine-tuned model
**ChromaDB:** Yes — both collections
**Fallback:** Structured comparison if LLM synthesis fails (no silent failure)

**Purpose:**
Mandatory for equity research. Compares two companies across all relevant metrics,
tier classifications, and qualitative factors. The fine-tune was specifically trained
on peer comparison pairs (AP vs Berger, Titan vs Kalyan, Bajaj vs HDFC etc.) so
this module directly exercises the Phase 1.5 improvement.

**Query types handled:**
```
"Compare Asian Paints vs Berger Paints ROCE"
"Titan vs Kalyan Jewellers revenue growth"
"Pidilite vs Marico capital efficiency"
"Dixon vs Polycab PAT margins"
"Bajaj Finance vs HDFC Bank asset quality"
```

**Comparison structure (always produced):**
```
TIER CLASSIFICATION     — tier for each company
KEY METRICS (FY25)      — side by side for ROCE, ROE, PAT margin, Revenue CAGR, FCF
TREND ANALYSIS          — improving / deteriorating per metric
RISK FLAGS              — demotion triggers for each
INVESTMENT GUIDANCE     — recommendation for each
BOTTOM LINE             — which to prefer and why
```

**Data pipeline:**
```
1. factual_lookup  → all metrics for both companies
2. tier_analysis   → tier + demotion/graduation for both
3. screening       → sector benchmarks for context
4. ChromaDB        → retrieve chunks for both companies
5. fine-tuned model → synthesize narrative comparison with citations
6. fallback        → structured comparison if LLM fails (always logged)
```

**Citation requirement:**
Every factual claim in the LLM synthesis must have a [Source: CompanyName FY## SectionName] citation.
The _synthesis_succeeded check must verify [Source: is present before accepting LLM output.

---

## Citation Format

All LLM outputs use this exact format:
```
[Source: Asian_Paints FY25 Operational_MDA]
[Source: Berger_Paints FY24 Corporate_Overview]
```

Pattern: `[Source: {CompanyName} {FY##} {SectionName}]`

The response_validator.py regex must match this pattern:
```python
r'\[Source:\s*\w[\w_]*\s+FY\d{2}\s+\w[\w_]*\]'
```

---

## Query Routing

`analysis_router.py` classifies incoming queries and routes to the correct module:

```
factual_lookup   → metric name + company + FY detected, no "why" or "compare"
screening        → filter/screen/list/find + criterion detected
tier_analysis    → tier/classify/which tier/graduate/demote detected
financial_analysis → why/explain/analyse/what drove/how did detected
decision_making  → should I/invest/buy/hold/position/suitable detected
peer_comparison  → vs/compare/versus/against + two companies detected
```

---

## File Structure

```
dalal_street/rag/
  src/
    generation/
      config.py           — model name, chroma path, company universe (all 11)
      llm_client.py       — Ollama interface, call_qwen(), parse_json_response()
      prompts.py          — system prompts with [Source: Company FY Section] format
      response_validator.py — validates citations match new format
      analysis_router.py  — query classification and routing
      query_system.py     — main entry point
      output_formatter.py — formats terminal output
    retrieval/
      synthesis.py        — orchestrates ChromaDB + LLM call
      analysis/
        factual_lookup.py     — GROUNDING: JSON lookup + derived metrics
        screening.py          — GROUNDING: filter companies by criteria
        tier_analysis.py      — REASONING: tier classification + framework
        financial_analysis.py — REASONING: narrative financial analysis
        decision_making.py    — REASONING: investment decision
        peer_comparison.py    — REASONING: side-by-side comparison
  finetune/
    data/
      train_pairs.jsonl   — 1620 training pairs
      val_pairs.jsonl     — 180 validation pairs
    models/
      lora_adapter/       — LoRA adapter weights (also on HuggingFace Hub)
      merged_model/       — merged float16 weights
      gguf/
        dalal-street-llm-q4_k_m.gguf  — quantized model (Ollama)
    scripts/
      generate_training_data.py
      fine_tune.py
      convert_to_gguf.py
      evaluate_model.py
  tests/
    conftest.py
    test_factual_lookup.py
    test_screening.py
    test_tier_analysis.py
    test_financial_analysis.py
    test_decision_making.py
    test_peer_comparison.py
    run_all_tests.py       — 122/122 passing as of Phase 1.5
  data/
    processed/
      structured/         — metrics JSON files (11 companies × 4 FYs)
      chunks/             — chunk JSON files (80 files)
      embeddings/
        six_new/
          chroma_db/      — all 11 companies, 4115 chunks total
```

---

## Phase 1.5 Changes vs Phase 1

| Area | Phase 1 | Phase 1.5 |
|------|---------|-----------|
| Companies | 5 | 11 |
| Fine-tuned model | No (qwen2.5:3b base) | Yes (dalal-street-llm) |
| Training data | None | 1800 domain-specific Q&A pairs |
| Citation format | [SOURCE X] | [Source: Company FY## Section] |
| ChromaDB | Split (original 5 + six_new) | Unified (all 11 in six_new) |
| Peer comparison | LOW confidence | Fine-tune trained on peer pairs |
| Test coverage | None | 122 unit tests, 100% passing |
| Module architecture | Ad hoc | Two-layer (Grounding + Reasoning) |

---

## Phase 2 Roadmap (out of scope for Phase 1.5)

- Extend data to 5 years (FY21–FY25)
- Sector-specific tier thresholds (manufacturing vs retail vs fintech)
- tier_analysis.py becomes the central orchestrator importing all other modules
- Expand to 30 companies across 8–10 sectors
- Peer cluster awareness (paint sector, jewellery sector, NBFC sector)
- Cyclical adjustment logic (3-year rolling averages)
- Incremental ROIC tracking to validate capex quality

---

**Version:** Phase 1.5
**Last Updated:** March 2026
**Test Status:** 122/122 passing
**Model:** dalal-street-llm (Llama-3.2-3B-Instruct + QLoRA, pushed to HuggingFace)
