# Dalal Street

<div align="center">

[![Python](https://img.shields.io/badge/Python_3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Yahoo Finance](https://img.shields.io/badge/Yahoo_Finance-6001D2?style=for-the-badge&logo=yahoo&logoColor=white)](https://finance.yahoo.com)
[![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain.com)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-FF6B35?style=for-the-badge)](https://trychroma.com)
[![Model Published](https://img.shields.io/badge/🤗_Model-Published-brightgreen?style=for-the-badge)](https://huggingface.co/Rushisagar221/dalal-street-financial-llm)

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/rushi-sagar-873b4b251/)
[![X](https://img.shields.io/badge/X-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/Rushi_Sagar221)
[![HuggingFace](https://img.shields.io/badge/🤗_HuggingFace-FFD21E?style=for-the-badge)](https://huggingface.co/Rushisagar221)
[![Reddit](https://img.shields.io/badge/Reddit-FF4500?style=for-the-badge&logo=reddit&logoColor=white)](https://reddit.com/user/wolf_sage_221)

</div>

---

> **Two-track system for Indian equity markets**
>
> Quantitative analysis + fundamental analysis — both serving one goal:
> a systematic framework for Indian equity investment decisions.

---

## The Central Goal

Indian equity markets need two kinds of analysis working together.

**Quantitative track:** What do the price and volatility signals say?
Which regime is the market in? Which stocks have momentum? When should
capital be deployed or pulled back?

**Fundamental track:** What does the annual report say about this company?
Is it a Tier 1 compounder or a Tier 2 growth stock? Is the management
guidance credible? Is ROCE above 18% for three consecutive years?

Neither track alone is sufficient. A quant signal tells you when to act.
A fundamental signal tells you what to act on. Both eventually feed the
three-tier graduation framework — a rule-based system for classifying
Indian equities into Tier 1 (compounders), Tier 2 (growth), and Tier 3
(early stage) based on specific financial thresholds.

---

## Two Tracks at a Glance

| | Quant Track | RAG Track |
|---|---|---|
| **Goal** | Volatility regimes + portfolio signals | Fundamental analysis + tier classification |
| **Data** | Daily OHLCV · 16 Nifty 50 assets · 2015–2025 | Annual reports · 11 companies · FY22–FY25 |
| **Models** | GARCH · HAR-V · LightGBM | HMM labels + 5-stage RAG + fine-tuned LLM |
| **Phase 1** | ✅ Complete | ✅ Complete |
| **Phase 1.5** | — | ✅ Complete — model published on HuggingFace |
| **Phase 2** | 🔧 Designing | 🔧 Designing |
| **Headline** | Signal exists — cost drag consumed it | Citation rate 0% → 100% |
| **README** | [→ Quant](quant/README.md) | [→ RAG](rag/README.md) |

---

## System Vision

```
┌─────────────────────────────────────────────────────────────────────┐
│                      DALAL STREET SYSTEM                            │
│                                                                     │
│  RAG TRACK                                                          │
│  ┌────────────────────────────────────────────────┐                 │
│  │ Annual Reports (11 companies · FY22–FY25)      │                 │
│  │         ↓                                      │                 │
│  │ 5-Stage RAG Pipeline                           │                 │
│  │ Structuring → Chunking → Embedding →           │                 │
│  │ Retrieval → Generation                         │                 │
│  │         ↓                                      │                 │
│  │ Fine-tuned LLM (100% citation rate)            │→─────────┐     │
│  │ Three-Tier Classification                      │          │     │
│  └────────────────────────────────────────────────┘          ↓     │
│                                                     ┌──────────────┐│
│  QUANT TRACK                                        │  THREE-TIER  ││
│  ┌────────────────────────────────────────────────┐ │  GRADUATION  ││
│  │ OHLCV · 16 Nifty 50 Assets · 2015–2025        │ │  FRAMEWORK   ││
│  │         ↓                                      │ │              ││
│  │ Feature Engineering (30+ signals)             │ │  Tier 1:     ││
│  │         ↓                                      │ │  Compounders ││
│  │ GARCH · HAR-V · LightGBM                       │ │  Tier 2:     ││
│  │         ↓                                      │ │  Growth      ││
│  │ Portfolio Signals + Regime Detection           │→ │  Tier 3:     ││
│  │ [Phase 2 — designing]                          │ │  Scalers     ││
│  └────────────────────────────────────────────────┘ └──────────────┘│
└─────────────────────────────────────────────────────────────────────┘
```

---

## Current Status

| Track | Phase | Status | Headline |
|---|---|---|---|
| Quant | Phase 1 | ✅ Complete | RMSE 0.0076 · signal exists · cost drag killed it |
| RAG | Phase 1 | ✅ Complete | 5 companies · 6 modules · citation issue found |
| RAG | Phase 1.5 | ✅ Complete | 11 companies · citation 0% → 100% · model published |
| Quant | Phase 2 | 🔧 Designing | Regime detection · conditional allocation |
| RAG | Phase 2 | 🔧 Designing | Concalls · quarterly reports · agentic retrieval |

---

## Navigate

| | |
|---|---|
| 📊 [Quant Track](quant/README.md) | Volatility forecasting · GARCH · HAR-V · LightGBM · backtesting |
| 📄 [RAG Track](rag/README.md) | Document AI · RAG pipeline · fine-tuned LLM · tier classification |
| 🤗 [Published Model](https://huggingface.co/Rushisagar221/dalal-street-financial-llm) | Rushisagar221/dalal-street-financial-llm |

---

## About

Final-year CS student in Pune building toward ML engineering roles at
YC-backed startups. This two-track system is the fundamental analysis
component of a longer-term goal: a systematic framework for Indian equity
investment — both quantitative signals and fundamental quality filters
informing one allocation decision.

**Other projects:**
- **Crypto Quant** — Two-phase quantitative system · LSTM + GNN + PPO · Paper trading live on Binance
- **Poker PPO Bot** — Deployed RL agent · FastAPI backend · React frontend · three difficulty levels

<div align="center">

[![LinkedIn](https://img.shields.io/badge/Connect-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/rushi-sagar-873b4b251/)
[![X](https://img.shields.io/badge/Follow-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/Rushi_Sagar221)
[![HuggingFace](https://img.shields.io/badge/🤗_Models-FFD21E?style=for-the-badge)](https://huggingface.co/Rushisagar221)
[![Reddit](https://img.shields.io/badge/wolf__sage__221-FF4500?style=for-the-badge&logo=reddit&logoColor=white)](https://reddit.com/user/wolf_sage_221)

</div>

---

*Dalal Street · Quant + RAG · Indian equity markets · Pune, India*
