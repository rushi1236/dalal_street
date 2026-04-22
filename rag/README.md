# Dalal Street RAG — Financial Analysis & Investment Research

<div align="center">

[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Python](https://img.shields.io/badge/Python_3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain.com)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-FF6B35?style=for-the-badge)](https://trychroma.com)
[![Ollama](https://img.shields.io/badge/Ollama-000000?style=for-the-badge)](https://ollama.com)
[![Model Published](https://img.shields.io/badge/🤗_Model-Published-brightgreen?style=for-the-badge)](https://huggingface.co/Rushisagar221/dalal-street-financial-llm)
[![Quant Track](https://img.shields.io/badge/←_Quant_Track-grey?style=for-the-badge)](../quant/README.md)

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/rushi-sagar-873b4b251/)
[![X](https://img.shields.io/badge/X-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/Rushi_Sagar221)
[![HuggingFace](https://img.shields.io/badge/🤗_HuggingFace-FFD21E?style=for-the-badge)](https://huggingface.co/Rushisagar221)
[![Reddit](https://img.shields.io/badge/Reddit-FF4500?style=for-the-badge&logo=reddit&logoColor=white)](https://reddit.com/user/wolf_sage_221)

</div>

---

> **[← Master README](../README.md) · [← Quant Track](../quant/README.md)**
>
> Five-stage RAG pipeline for fundamental analysis of Indian equities —
> from raw annual report PDFs to cited, grounded investment analysis.
>
> **Phase 1 → Phase 1.5:** Citation rate ~0% → **100%** after domain fine-tuning.
> Published model: [`Rushisagar221/dalal-street-financial-llm`](https://huggingface.co/Rushisagar221/dalal-street-financial-llm)

---

## Quick Numbers

| Metric | Value |
|---|---|
| Companies | **11** across 4 sectors (Paints · Finance · Tech · Consumer) |
| Years of data | **4** (FY22 · FY23 · FY24 · FY25) |
| Metrics per company | **80+** (P&L · Balance Sheet · Cash Flow · Ratios) |
| Total chunks | **4,118** across 3 ChromaDB collections |
| Collections | 3 — corporate_overview · operational_mda · notes_to_financials |
| Query modules | **6** — factual · financial · peer · tier · screening · decision |
| Query types classified | **8** |
| Unit tests | **122 / 122 passing** |
| Training pairs (fine-tune) | **1,800** (5 types, all citation-validated) |
| Base model | Llama-3.2-3B-Instruct |
| LoRA rank | 16 · alpha 32 |
| Training time | 90–120 min on Colab T4 |
| Train loss | 0.007 · Eval loss 0.014 |
| Citation rate (Phase 1) | ~0% on peer comparison |
| Citation rate (Phase 1.5) | **100%** across all modules |
| Tier accuracy | **100%** (11/11) |
| Grounding latency | **0.17s** average |
| Reasoning latency | **141s** average (dual-core laptop) |
| Monthly cost | **₹0** — fully local via Ollama |

---

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                  RAW DATA                                           │
│  data/raw/annual_reports/   → 11 company PDFs · FY22–FY25         │
│  data/raw/screener_data/    → financial metrics from screener.in   │
│  data/raw/macro/            → macro context                        │
└──────────────────────────┬──────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────────────┐
│  STAGE 1 — STRUCTURING                                              │
│  src/structuring/                                                   │
│  ├─ text_sections_extractor.py  → extracts 3 text sections         │
│  │   Corporate Overview (HIGH priority)                            │
│  │   Operational MDA (MEDIUM priority)                             │
│  │   Notes to Financials (MEDIUM priority)                         │
│  ├─ excel_to_json.py            → financial statements extractor   │
│  │   PDF → manual Excel → json (100% reliable vs PDF regex 60-70%) │
│  ├─ tier_analysis_four.py       → computes 80+ metrics per company │
│  ├─ screener_processor.py       → validates extracted financials    │
│  └─ validation_checkpoint.py    → must pass before Stage 2         │
│  → data/processed/structured/  data/processed/text_sections/       │
│     data/processed/tier_classifications/                           │
└──────────────────────────┬──────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────────────┐
│  STAGE 2 — CHUNKING                                                 │
│  src/chunking/                                                      │
│  ├─ chunking_pipeline.py   → hybrid chunking strategy              │
│  │   Corporate Overview:  2,000 chars · 400 overlap (large — causal)│
│  │   Operational MDA:     1,000 chars · 200 overlap (standard)     │
│  │   Financial Metrics:   NOT embedded → stored as metadata only   │
│  └─ validation_chunks.py  → validates chunk sizes and IDs          │
│  → data/processed/chunks/  (4,118 chunks total)                    │
└──────────────────────────┬──────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────────────┐
│  STAGE 3 — EMBEDDING                                                │
│  src/embedding/                                                     │
│  ├─ embedding_pipeline.py  → nomic-embed-text via Ollama           │
│  │   768 dimensions · 8,192 token context · batch size 50         │
│  │   3 separate ChromaDB collections (priority-ordered)            │
│  └─ validate_embeddings.py → cosine similarity spot-checks         │
│  → ChromaDB: corporate_overview · operational_mda ·                │
│              notes_to_financials                                    │
└──────────────────────────┬──────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────────────┐
│  STAGE 4 — RETRIEVAL                                                │
│  src/retrieval/                                                     │
│  ├─ synthesis.py        → query routing · 8 query type classes      │
│  │   Metric queries:    direct metadata lookup (no vector search)  │
│  │   Semantic queries:  vector search + metadata filter            │
│  │   Hybrid queries:    metadata filter + semantic search combined  │
│  └─ analysis/           → per-module analysis components           │
│  → 5–10 relevant chunks per query with source attribution          │
└──────────────────────────┬──────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────────────┐
│  STAGE 5 — GENERATION                                               │
│  src/generation/                                                    │
│  ├─ query_system.py      → main entry point · 6 module router      │
│  ├─ analysis_router.py   → routes to correct module                │
│  ├─ llm_client.py        → Ollama client · model management        │
│  ├─ prompts.py           → module-specific prompts                 │
│  ├─ response_validator.py→ citation validator · confidence scorer  │
│  └─ output_formatter.py  → structured output formatting            │
│  → grounding layer (0.17s) + reasoning layer (141s)                │
└─────────────────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────────────┐
│  PHASE 1.5 — FINE-TUNING CORRECTION LAYER                          │
│  Problem found in Phase 1: ~0% citation rate on peer comparison    │
│  Root cause: pretraining prior override                             │
│  finetune/scripts/                                                  │
│  ├─ generate_training_data.py → 1,800 Q&A pairs from same corpus   │
│  ├─ fine_tune.py              → QLoRA · rank 16 · 3 epochs · T4    │
│  ├─ convert_to_gguf.py        → GGUF quantization for Ollama       │
│  └─ evaluate_model.py         → citation rate + accuracy eval      │
│  → Rushisagar221/dalal-street-financial-llm (HuggingFace Hub)      │
│  → Citation rate: ~0% → 100%                                        │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
dalal_street/rag/
│
├── README.md
│
├── data/
│   ├── raw/
│   │   ├── annual_reports/        ← 11 company PDFs · FY22–FY25
│   │   ├── screener_data/         ← Financial metrics
│   │   └── macro/                 ← Macro context data
│   ├── processed/
│   │   ├── structured/            ← Extracted financial JSON
│   │   ├── text_sections/         ← Extracted text per company/year
│   │   ├── chunks/                ← 4,118 chunks
│   │   ├── embeddings/            ← ChromaDB collections
│   │   ├── excel_extractions/     ← Manual Excel → JSON
│   │   ├── tier_classifications/  ← Tier analysis per company
│   │   └── validation/            ← Stage validation outputs
│   └── outputs/
│       └── query_results/         ← Query system outputs
│
├── finetune/
│   ├── data/
│   │   ├── train_pairs.jsonl      ← 1,620 training pairs
│   │   ├── val_pairs.jsonl        ← 180 validation pairs
│   │   └── dataset_stats.json
│   ├── models/
│   │   ├── lora_adapter/          ← Trained LoRA weights (~120MB)
│   │   ├── merged_model/          ← Merged base + adapter
│   │   ├── gguf/                  ← Quantized for Ollama (1.9GB)
│   │   ├── checkpoints/
│   │   └── sanity_checkpoints/
│   ├── reports/
│   │   ├── training_run_summary.md
│   │   ├── evaluate_model.md
│   │   └── evaluation_report.json
│   └── scripts/
│       ├── generate_training_data.py
│       ├── fine_tune.py
│       ├── convert_to_gguf.py
│       └── evaluate_model.py
│
├── notebooks/
│   ├── structuring.ipynb
│   ├── chunking.ipynb
│   ├── embedding.ipynb
│   ├── retrival.ipynb
│   └── generation.ipynb
│
├── schema/                        ← 22 technical specification files
│   ├── dalal_street_rag.yaml      ← Master spec
│   ├── structuring.yaml
│   ├── chunking.yaml
│   ├── embedding.yaml
│   ├── retrieval.yaml
│   ├── Generation.yaml
│   ├── phase_1.5.yaml
│   ├── Three-Tier.yaml
│   ├── MODULE_ARCHITECTURE.md
│   ├── PRODUCT_SHOWCASE.md
│   └── ...
│
├── src/
│   ├── structuring/               ← Stage 1 scripts
│   ├── chunking/                  ← Stage 2 scripts
│   ├── embedding/                 ← Stage 3 scripts
│   ├── retrieval/                 ← Stage 4 scripts
│   ├── generation/                ← Stage 5 scripts
│   └── utils/                     ← Shared utilities
│
└── tests/
    ├── run_all_tests.py
    ├── test_factual_lookup.py
    ├── test_financial_analysis.py
    ├── test_peer_comparison.py
    ├── test_screening.py
    ├── test_tier_analysis.py
    └── test_decision_making.py
```

---

## Five Stages

### Stage 1 — Structuring

Three-section extraction from annual report PDFs:

| Section | Priority | Content | Chunk Strategy |
|---|---|---|---|
| Corporate Overview | HIGH | Chairman's message · strategy · forward guidance | Large chunks (2,000 chars) |
| Operational MDA | MEDIUM | Revenue analysis · expense breakdown · operational facts | Standard chunks (1,000 chars) |
| Notes to Financials | MEDIUM | Segment data · exceptional items · related parties | Standard chunks (1,000 chars) |

**Sections explicitly rejected:** ESG · Corporate Governance · Board of Directors ·
Auditor's Report · Annexures — none required by any query type in the system.

**Financial statements extraction:**
PDF direct extraction is 60-70% reliable for Indian annual reports due to merged
cells and non-standard layouts. Solution: print financial statement pages → manual
Excel QC → `excel_to_json.py`. 100% reliable across all 11 companies.

---

### Stage 2 — Chunking

**Hybrid strategy — the key design decision:**

Financial metrics (`revenue`, `PAT`, `ROCE`, `ROE`, etc.) are stored as
**metadata on every chunk**, not embedded as vectors. Reason: the number `35000`
has no semantic vector meaning. `revenue > 30000` is a metadata filter, not a
similarity search. This enables hybrid queries — metadata filter for structured
criteria + vector search for semantic criteria — without conflating the two.

```python
# Metadata on every chunk from that company-year
{
    "company": "Asian Paints",
    "year": "FY25",
    "section": "corporate_overview",
    "revenue": 35000.0,
    "pat": 4500.0,
    "roce": 28.4,
    "expected_tier": 1,
    ...
}
```

---

### Stage 3 — Embedding

**Three separate collections, not one with metadata filters.**

Priority is deterministic in three-collection architecture:
search `corporate_overview` first, then `operational_mda`, then `notes_to_financials`.
With a single collection and metadata filters, similarity scores can override
priority — low-priority MDA content can rank above high-priority corporate overview
content when the similarity difference is small.

Embedding model: `nomic-embed-text` via Ollama.
768 dimensions · 8,192 token context window · runs locally · free.

---

### Stage 4 — Retrieval

Eight query types classified by `synthesis.py`:

| Type | Strategy | Example |
|---|---|---|
| Metric lookup | Metadata direct | "What was Asian Paints revenue in FY25?" |
| Trend analysis | Metadata + semantic | "How has ROCE trended over 3 years?" |
| Semantic | Vector search | "Why did margins compress in FY25?" |
| Peer comparison | Multi-company semantic | "Compare Titan and Kalyan on capital efficiency" |
| Tier analysis | Metadata threshold + semantic | "Is HDFC Bank a Tier 1 compounder?" |
| Screening | Metadata filter | "High ROCE companies with margin compression" |
| Decision | Full synthesis | "Should I hold or exit Asian Paints?" |
| Contextual | Hybrid | "High-revenue companies with guidance concerns" |

---

### Stage 5 — Generation

Two-layer architecture:

**Grounding layer (0.17s average):**
Direct metadata lookup for factual queries. No LLM call.
Fast, 100% accurate for metric retrieval.

**Reasoning layer (141s average):**
`query_system.py` → `analysis_router.py` → module → `llm_client.py` →
`response_validator.py` → `output_formatter.py`

`response_validator.py` enforces citation format:
Every numerical claim must have `[Source: Company FYxx Section]`.
Claims failing validation trigger a confidence flag (LOW/MEDIUM/HIGH).

---

## Phase 1.5 — Domain Fine-Tuning

### The Problem

Phase 1 product showcase: 16 queries across 6 modules. 2 failures — both on peer
comparison with LOW confidence flags. Root cause: **pretraining prior override.**

The base model had learned approximate financial figures for major Indian companies
during pretraining. When generating peer comparisons, it output figures from memory
rather than from the retrieved chunks — even when the correct figures were present.
Prompting could not fix this: prompting adjusts the instruction, not the weights.

### The Fix

```
generate_training_data.py
  └─ 1,800 Q&A pairs from the SAME annual reports that feed RAG
     5 types: metric extraction · trend analysis · peer comparison ·
              tier reasoning · demotion trigger explanations
     Citation validation on EVERY pair:
     any number without [Source: ...] → pair rejected before training
```

**Why from the same corpus:**
Every answer is verifiable against source documents.
Training data quality ceiling = retrieval quality ceiling.
No external sources that might be wrong or differently formatted.

```
fine_tune.py
  └─ Base: meta-llama/Llama-3.2-3B-Instruct
     Method: QLoRA — 4-bit NF4 base · bfloat16 adapters
     Rank: 16 (domain adaptation = pattern learning, not capability learning)
     Alpha: 32 · LR: 2e-4 · Epochs: 3 · Batch: 4 · Grad accum: 8
     Hardware: Google Colab T4 (15GB VRAM)
     Time: 90–120 minutes
```

**Why LoRA rank 16:**
Domain adaptation teaches citation format — a behavioral pattern.
Rank 16-32 is sufficient for pattern learning.
Rank 64+ is for novel capability development (not needed here).

```
convert_to_gguf.py → Q4_K_M quantization → 1.9GB model
                   → Published to HuggingFace Hub
                   → Deployed locally via Ollama
```

**Results:**
- Train loss: 0.007 · Eval loss: 0.014 (healthy, no overfitting)
- Citation rate: ~0% → **100%**
- Unit tests: 122/122 passing

---

## Load the Published Model

### Via HuggingFace (transformers)

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_id = "Rushisagar221/dalal-street-financial-llm"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

prompt = "What was Asian Paints ROCE in FY25 and is it a Tier 1 compounder?"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=256)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

### Via Ollama (how the system runs locally)

```bash
# Pull and run the quantized model (1.9GB)
ollama pull rushisagar221/dalal-street-financial-llm

# Use in the query system
python src/generation/query_system.py \
  --query "Compare Titan and Kalyan Jewellers on capital efficiency in FY25"
```

---

## Key Results & Honest Failures

### Phase 1 → Phase 1.5: The Citation Problem

```
Phase 1 (5 companies, base Qwen2.5:3B):
  Factual lookup:      ✅ working
  Financial analysis:  ✅ working
  Tier analysis:       ✅ working
  Peer comparison:     ❌ ~0% citation rate — LOW confidence on all queries

Root cause: pretraining prior override
  Model outputted figures from pretraining memory
  even when retrieved chunks contained the correct answer.
  Prompting could not fix this.

Phase 1.5 (11 companies, fine-tuned Llama-3.2-3B):
  All 6 modules:       ✅ HIGH or MEDIUM confidence
  Citation rate:       100% across 122 unit tests
```

---

### The Spec vs Reality Failures — Four Engineering Lessons

**Failure 1 — PDF extraction was too fragile**
Spec called for automated PDF parsing of financial statements.
Reality: Indian annual reports have merged cells, non-standard layouts,
and cash flow tables that misclassify as P&L due to shared vocabulary.
Fix: manual Excel extraction with `excel_to_json.py`. 100% reliable.
Lesson: reliability over elegance when every downstream stage depends on the output.

**Failure 2 — Regex section detection at 60-70% reliability**
Spec used regex patterns for section header detection.
Reality: Indian annual reports use inconsistent section headers across companies.
Fix: config-driven page range tracking per company. 100% reliable, upfront effort.
Lesson: manual effort upfront beats runtime failures at scale.

**Failure 3 — Pretraining prior override (citation hallucination)**
Spec assumed prompting could enforce citation behavior.
Reality: base model's financial pretraining knowledge overrode in-context retrieved data.
Fix: 1,800-pair domain fine-tuning. Citation rate 0% → 100%.
Lesson: prompting adjusts instruction. Fine-tuning adjusts behavior.
When the problem is at the weight level, the fix must be at the weight level.

**Failure 4 — NBFC metrics require separate extractor**
Spec assumed all companies could share one financial metrics extractor.
Reality: HDFC Bank's financial structure (NII, NIM, GNPA, NNPA, CAR) is
fundamentally different from manufacturing companies.
Fix: `banking_metrics_extractor.py` as a separate pipeline for NBFC/banking companies.
Lesson: domain-specific data requires domain-specific engineering.

---

## How to Run

```bash
# Navigate to rag directory
cd dalal_street/rag

# Install dependencies
pip install langchain chromadb ollama transformers peft trl unsloth
pip install pymupdf pdfplumber openpyxl pandas numpy

# Pull required models via Ollama
ollama pull rushisagar221/dalal-street-financial-llm  # generation
ollama pull nomic-embed-text                           # embeddings
ollama pull qwen2.5:4b                                 # query classification

# Run pipeline stages in order
python src/structuring/text_sections_extractor.py
python src/structuring/excel_to_json.py
python src/structuring/tier_analysis_four.py
python src/chunking/chunking_pipeline.py
python src/embedding/embedding_pipeline.py

# Query the system
python src/generation/query_system.py \
  --query "Why did Asian Paints margins compress in FY25?"

# Run fine-tuning (Phase 1.5) — requires Colab T4 or GPU
python finetune/scripts/generate_training_data.py
python finetune/scripts/fine_tune.py
python finetune/scripts/convert_to_gguf.py
python finetune/scripts/evaluate_model.py

# Run test suite
python tests/run_all_tests.py
python -m pytest tests/ -v --tb=short
```

---

## Schema & Documentation

**Technical specifications:**

| File | Description |
|---|---|
| [`schema/dalal_street_rag.yaml`](schema/dalal_street_rag.yaml) | Master spec |
| [`schema/structuring.yaml`](schema/structuring.yaml) | Structuring stage spec |
| [`schema/chunking.yaml`](schema/chunking.yaml) | Chunking strategy spec |
| [`schema/embedding.yaml`](schema/embedding.yaml) | Embedding + collection design |
| [`schema/retrieval.yaml`](schema/retrieval.yaml) | Query routing spec |
| [`schema/Generation.yaml`](schema/Generation.yaml) | Generation pipeline spec |
| [`schema/phase_1.5.yaml`](schema/phase_1.5.yaml) | Fine-tuning spec |
| [`schema/Three-Tier.yaml`](schema/Three-Tier.yaml) | Three-tier graduation framework |
| [`schema/MODULE_ARCHITECTURE.md`](schema/MODULE_ARCHITECTURE.md) | Full module map |
| [`schema/PRODUCT_SHOWCASE.md`](schema/PRODUCT_SHOWCASE.md) | Phase 1.5 evaluation results |
| [`schema/ONE_PAGE_SUMMARY.md`](schema/ONE_PAGE_SUMMARY.md) | One-page system summary |

**Fine-tuning reports:**

| File | Description |
|---|---|
| [`finetune/reports/training_run_summary.md`](finetune/reports/training_run_summary.md) | Training metrics and convergence |
| [`finetune/reports/evaluate_model.md`](finetune/reports/evaluate_model.md) | Citation rate evaluation |
| [`finetune/reports/evaluation_report.json`](finetune/reports/evaluation_report.json) | Full evaluation JSON |

---

## About

Final-year CS student in Pune building toward ML engineering roles at
YC-backed startups. The Dalal Street RAG system is the fundamental analysis
layer of a longer-term investment framework — a system where RAG answers
"what is the quality of this business" and the quant track answers "what
is the right time to allocate capital."

**Other work:**
- **[Dalal Street Quant](../quant/README.md)** — Volatility forecasting · GARCH · HAR-V · LightGBM · Indian equities
- **Crypto Quant** — LSTM + GNN + PPO meta-model · live paper trading on Binance
- **Poker PPO Bot** — Deployed RL agent · FastAPI backend · React frontend

<div align="center">

[![LinkedIn](https://img.shields.io/badge/Connect-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/rushi-sagar-873b4b251/)
[![X](https://img.shields.io/badge/Follow-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/Rushi_Sagar221)
[![HuggingFace](https://img.shields.io/badge/🤗_Models-FFD21E?style=for-the-badge)](https://huggingface.co/Rushisagar221)
[![Reddit](https://img.shields.io/badge/wolf__sage__221-FF4500?style=for-the-badge&logo=reddit&logoColor=white)](https://reddit.com/user/wolf_sage_221)

</div>

---

*Dalal Street RAG · Phase 1.5 complete · Model published · Phase 2 designing · Pune, India*
