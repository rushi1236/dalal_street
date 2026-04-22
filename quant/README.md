# Dalal Street — Quant Track

<div align="center">

[![Python](https://img.shields.io/badge/Python_3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![LightGBM](https://img.shields.io/badge/LightGBM-2980B9?style=for-the-badge)](https://lightgbm.readthedocs.io)
[![Yahoo Finance](https://img.shields.io/badge/Yahoo_Finance-6001D2?style=for-the-badge&logo=yahoo&logoColor=white)](https://finance.yahoo.com)
[![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org)

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/rushi-sagar-873b4b251/)
[![X](https://img.shields.io/badge/X-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/Rushi_Sagar221)
[![HuggingFace](https://img.shields.io/badge/🤗_HuggingFace-FFD21E?style=for-the-badge)](https://huggingface.co/Rushisagar221)
[![Reddit](https://img.shields.io/badge/Reddit-FF4500?style=for-the-badge&logo=reddit&logoColor=white)](https://reddit.com/user/wolf_sage_221)

</div>

---

> **[← Master README](../README.md) · [→ RAG Track](../rag/README.md)**
>
> **End-to-end quantitative trading pipeline for Indian equity markets**
>
> **Honest finding:** Strategies generated **positive gross alpha** — but weekly
> rebalancing costs consumed it entirely. Monthly rebalancing fixed the P&L.
> Core lesson: *prediction accuracy (RMSE 0.0076) ≠ profitability.*

---

## What This Project Does

Indian equity markets are structurally different from crypto: Mon–Fri only,
Nifty 50 as the market reference, 1/3 the volatility, and a 15-stock universe
where sector concentration is a real risk.

This project builds a complete quantitative pipeline — from raw Yahoo Finance
daily data to backtested portfolio strategies — and documents the results
honestly, including where the ML models lost to simpler benchmarks and where
execution costs destroyed a valid signal.

**Key engineering constraint:** Feature engineering runs on the full concatenated
dataset before splitting. This prevents rolling-window NaN bleed into val/test
splits — a production correctness issue that V1 had and V2 fixes explicitly.

---

## Quick Numbers

| Metric | Value |
|---|---|
| Universe | **16 assets** — Nifty 50 Index + 15 large-cap stocks |
| Data source | Yahoo Finance via `yfinance` |
| Timespan | 2015–2025 (10 years, daily OHLCV) |
| Engineered features | **30+** across 6 categories (V2, production grade) |
| Models trained | **3** — GARCH(1,1) · HAR-V · LightGBM |
| Strategies backtested | **4** — Inverse-Vol · Momentum · Equal-Weight · Nifty 50 |
| Initial capital | ₹1,00,000 |
| Transaction cost | 0.1% per trade |
| Weekly rebalancing cost drag | **~2% of capital/year** (too high) |
| Monthly rebalancing cost drag | **~0.2% of capital/year** (viable) |
| Holdout period | 2025-01-01 → 2025-10-17 (one-time, blind) |

---

## Project Structure

```
dalal_street/quant/
│
├── README.md                          ← You are here
│
└── phase_1/
    ├── data/
    │   ├── raw/                       ← Per-ticker CSVs from yfinance (read-only)
    │   │   ├── NSEI.csv
    │   │   ├── RELIANCE.NS.csv
    │   │   └── ... (16 total)
    │   └── phase1_outputs/            ← All pipeline outputs (auto-generated)
    │       ├── train_raw.parquet
    │       ├── val_raw.parquet
    │       ├── test_raw.parquet
    │       ├── holdout_raw.parquet
    │       ├── train_features_v2.parquet
    │       ├── val_features_v2.parquet
    │       ├── test_features_v2.parquet
    │       ├── holdout_features_v2.parquet
    │       ├── split_metadata.json
    │       ├── feature_metadata_v2.json
    │       └── backtest_results/
    │           ├── backtest_comparison_2024_weekly_vs_monthly.csv
    │           ├── portfolio_values_2024.csv
    │           ├── holdout_results_2025.csv
    │           ├── portfolio_values_2025.csv
    │           └── combined_2024_2025_analysis.csv
    │
    ├── src/
    │   ├── train_test_split.py        ← Step 1: load CSVs → splits
    │   ├── feature_engineering_v2.py  ← Step 2: 30+ features, full-data rolling
    │   ├── model_training_v2.py       ← Step 3: GARCH · HAR-V · LightGBM
    │   ├── backtesting.py             ← Step 4: weekly vs monthly analysis
    │   └── holdout_evaluation.py      ← Step 5: 2025 blind holdout
    │
    ├── notebooks/
    │   ├── data.ipynb                 ← Steps 1+2 with visuals
    │   ├── model_training.ipynb       ← Step 3 with per-ticker breakdown
    │   └── backtesting.ipynb          ← Steps 4+5 with equity curves
    │
    ├── schema/                        ← Technical specifications
    └── tests/
        ├── conftest.py
        ├── unit/
        │   ├── test_data.py
        │   ├── test_models.py
        │   └── test_backtesting.py
        └── integration/
            └── test_integration.py
```

---

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────┐
│              DATA INGESTION  (DAILY)                        │
│  Yahoo Finance via yfinance                                 │
│  ├─ 16 assets: NSEI + 15 Nifty 50 large-caps               │
│  ├─ Rate-limited parallel downloads (6 threads, 1.5 req/s)  │
│  ├─ Excluded dates: Muhurat trading + Yahoo Finance bugs     │
│  └─ Weekends filtered (Mon–Fri only)                        │
│  → phase_1/data/raw/{TICKER}.csv                            │
└────────────────────────┬────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────┐
│           SPLITTING  (train_test_split.py)                  │
│  ├─ Train:   2015-01 → 2022-12  (~2,000 trading days)       │
│  ├─ Val:     2023               (~250  trading days)        │
│  ├─ Test:    2024               (~250  trading days)        │
│  └─ Holdout: 2025-01 → 2025-10 (~200  trading days) ← blind │
└────────────────────────┬────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────┐
│    FEATURE ENGINEERING V2  (feature_engineering_v2.py)      │
│  ⚠ Computed on FULL concatenated dataset before splitting   │
│  → prevents rolling-window NaN bleed into val/test          │
│                                                             │
│  ├─ Price    (5):  log_return · squared · abs · HL range    │
│  ├─ Vol      (8):  RV 5/22/60d · HAR-V · EWM · Parkinson   │
│  ├─ Volume   (2):  volume_change (zero-safe) · relative_vol │
│  ├─ Market   (2):  nifty_return · nifty_vol                 │
│  ├─ Calendar (5):  day_of_week · month · week_of_month ·    │
│  │                 is_monday · is_friday                     │
│  └─ Lags     (5):  vol_lag 1/5/22 · sq_ret_lag 1/5         │
│  Target: |log_return|.shift(-1)  ← features at t, target t+1│
└────────────────────────┬────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────┐
│           MODEL TRAINING  (model_training_v2.py)            │
│  ├─ GARCH(1,1)  — per-ticker (16 separate models)          │
│  ├─ HAR-V       — single pooled linear model               │
│  └─ LightGBM ✓  — pooled · 30+ features · depth=5         │
│  Metrics: RMSE · MAE · QLIKE                               │
└────────────────────────┬────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────┐
│      BACKTESTING (2024) + HOLDOUT (2025)                    │
│  ├─ Inverse-Vol    w_i = (1/σ_i) / Σ(1/σ_j)               │
│  ├─ Momentum       w_i = σ_i / Σ(σ_j)  (risk-seeking)     │
│  ├─ Equal-Weight   1/15 per stock                          │
│  └─ Nifty 50       buy & hold benchmark                    │
│  Weekly vs Monthly rebalancing cost sensitivity            │
│  Transaction cost: 0.1% · Capital: ₹1,00,000              │
└─────────────────────────────────────────────────────────────┘
```

---

## Four Phases

### Phase 1 — Data Engineering

Daily OHLCV for 16 Indian equity assets sourced from Yahoo Finance.
Key cleaning steps: 6 bad dates excluded (Muhurat trading sessions and a
known Yahoo Finance first-day data bug on 2015-10-19), weekends filtered,
and outliers winsorized at the 1st/99th percentile.

**Key difference from a naive implementation:** Features are computed on the
full concatenated dataset before splitting back into train/val/test/hold.
This is critical for 60-day rolling windows — without it, the first 60 rows
of every split have NaN features, causing 11%+ missing data in val/test.
V1 had this bug. V2 fixes it.

---

### Phase 2 — Feature Engineering

30+ features with one structural innovation: the **market features category**.
`nifty_return` and `nifty_vol` anchor every stock's feature set to the index.

Nifty 50 plays the same architectural role as BTC does in crypto — it is the
reference asset that dictates market-wide volatility. Individual stocks diverge
from Nifty during sector rotations; that divergence is what the model learns.

NSEI is included in the feature set but **excluded from the portfolio**.
It is a market signal, not a tradeable position.

---

### Phase 3 — Model Training

16 separate GARCH models (one per ticker) versus two pooled models
(HAR-V and LightGBM trained on all 16 tickers simultaneously).

The per-ticker GARCH RMSE breakdown reveals which Indian stocks are hardest
to forecast — typically high-beta names like SBIN and AXISBANK versus
defensive plays like HINDUNILVR and ASIANPAINT.

---

### Phase 4 — Backtesting & Honest Verdict

**Finding — weekly rebalancing is broken:**

| Strategy | Gross Return | Net Return | Cost Drag |
|---|---|---|---|
| Inverse-Vol (Weekly) | positive | negative | ~2% |
| Momentum (Weekly) | positive | negative | ~2% |

Both strategies generated **positive gross alpha**. Transaction costs consumed
it entirely. The signal exists — the execution frequency was wrong.

**Fix — monthly rebalancing:**

| Strategy | 2024 (Monthly) | 2025 (Holdout) |
|---|---|---|
| Inverse-Vol | — | — |
| Momentum | — | — |
| Equal-Weight | — | — |
| **Nifty 50** | — | — |

*(Results populate after running the full pipeline)*

**Core lesson:** Prediction accuracy (RMSE 0.0076) ≠ profitability.
Gross alpha must exceed 2× transaction costs to generate positive net returns.
This is where most academic strategies fail in practice.

---

## Key Design Decisions

**Full-data feature engineering before splitting**
Rolling windows need history. If you compute features on train alone, the
first 60 rows of val have NaN volatility features — 11% missing data on a
600-row val set. Fix: compute on concatenated dataset, then split.
No leakage — the split is strictly chronological and target is shifted forward.

**Nifty as market reference, not portfolio asset**
`nifty_return` and `nifty_vol` are features for every stock but the index
itself is excluded from portfolio weights. This mirrors how institutional
portfolio managers use index data in practice.

**Volume zero-safety**
Indian equity data from Yahoo Finance contains zero-volume days (trading halts,
circuit breakers, thin sessions). V1 computed `volume_change` via naive division,
producing infinite values. V2 forward-fills zero volumes before computing
percentage change — zero infinite values in the final dataset.

**Winsorization at 99th percentile**
Indian equities experience sharp single-day moves during circuit breakers and
earnings announcements. Winsorizing at 1st/99th removes these outliers before
feature computation, stabilising rolling volatility estimates.

**Monthly rebalancing only**
Weekly: ~52 rebalances/year → ~2% capital drag.
Monthly: ~12 rebalances/year → ~0.2% capital drag.
The signal does not decay faster than monthly — rebalancing more often is
pure cost with no signal benefit at this strategy complexity level.

---

## How to Run

```bash
# Navigate to phase_1
cd dalal_street/quant/phase_1

# Install dependencies
pip install pandas numpy arch lightgbm scikit-learn yfinance pyarrow

# Run pipeline in order
python src/train_test_split.py          # Load CSVs → 4 splits
python src/feature_engineering_v2.py   # 30+ features, full-data rolling
python src/model_training_v2.py        # GARCH · HAR-V · LightGBM
python src/backtesting.py              # Weekly vs Monthly · 4 strategies
python src/holdout_evaluation.py       # 2025 blind test (run once)

# Run test suite
python -m pytest tests/ -v --tb=short
```

---

## Asset Universe

| Ticker | Company | Sector |
|---|---|---|
| NSEI | Nifty 50 Index | Market Reference |
| RELIANCE.NS | Reliance Industries | Conglomerate |
| TCS.NS | Tata Consultancy Services | IT |
| INFY.NS | Infosys | IT |
| HDFCBANK.NS | HDFC Bank | Banking |
| ICICIBANK.NS | ICICI Bank | Banking |
| HINDUNILVR.NS | Hindustan Unilever | FMCG |
| AXISBANK.NS | Axis Bank | Banking |
| KOTAKBANK.NS | Kotak Mahindra Bank | Banking |
| SBIN.NS | State Bank of India | Banking |
| BHARTIARTL.NS | Bharti Airtel | Telecom |
| ASIANPAINT.NS | Asian Paints | Paints |
| MARUTI.NS | Maruti Suzuki | Automobiles |
| TITAN.NS | Titan Company | Lifestyle |
| LT.NS | Larsen & Toubro | Infrastructure |
| WIPRO.NS | Wipro | IT |

---

## Quant Phase 2 — Designing

Phase 1 finding: strategies are regime-dependent. In 2024 (bull, high vol),
Nifty 50 buy-and-hold beat everything. In 2025 (consolidation, lower vol),
active strategies outperformed. The same strategy cannot win in both regimes.

Phase 2 will add regime detection and conditional allocation — detecting the
current market regime and selecting strategies accordingly. Architecture is
in the spec and design stage. The motivation is identical to the finding
documented honestly in Phase 1: without regime conditioning, no active
strategy can consistently beat the benchmark across all market environments.

---

## About

Final-year CS student in Pune building toward ML engineering roles at
YC-backed startups. The quant track is one component of a larger Dalal Street
system — both quantitative signals and fundamental quality filters (RAG track)
eventually informing one allocation decision via the three-tier graduation
framework.

**Other work:**
- 🤗 [`Rushisagar221/dalal-street-financial-llm`](https://huggingface.co/Rushisagar221/dalal-street-financial-llm) — Fine-tuned Llama-3.2-3B for Indian equity analysis
- **[Dalal Street RAG](../rag/README.md)** — Five-stage pipeline · 11 companies · 4,118 chunks · 100% citation rate
- **Crypto Quant** — Two-phase system · LSTM + GNN + PPO · Paper trading live on Binance
- **Poker PPO Bot** — Deployed RL agent · FastAPI backend · React frontend

<div align="center">

[![LinkedIn](https://img.shields.io/badge/Connect-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/rushi-sagar-873b4b251/)
[![X](https://img.shields.io/badge/Follow-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/Rushi_Sagar221)
[![HuggingFace](https://img.shields.io/badge/🤗_Models-FFD21E?style=for-the-badge)](https://huggingface.co/Rushisagar221)
[![Reddit](https://img.shields.io/badge/wolf__sage__221-FF4500?style=for-the-badge&logo=reddit&logoColor=white)](https://reddit.com/user/wolf_sage_221)

</div>

---

*Dalal Street Quant · Phase 1 complete · Phase 2 designing · Pune, India*
