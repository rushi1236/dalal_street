from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
GENERATION_DIR = SRC / "generation"
RETRIEVAL_DIR = SRC / "retrieval"
ANALYSIS_DIR = RETRIEVAL_DIR / "analysis"
STRUCTURING_DIR = SRC / "structuring"

for path in (ROOT, SRC, GENERATION_DIR, RETRIEVAL_DIR, ANALYSIS_DIR, STRUCTURING_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


ALL_COMPANIES = [
    "Asian_Paints", "Bajaj_Finance", "Berger_Paints", "Dixon_Technologies",
    "HDFC_Bank", "Kalyan_Jewellers", "Marico", "Pidilite", "Polycab",
    "Titan_Company", "Zomato"
]

TIER1_COMPANIES = ["Asian_Paints", "Berger_Paints", "Marico", "Pidilite", "Polycab", "Titan_Company"]
TIER2_COMPANIES = ["Bajaj_Finance", "HDFC_Bank", "Kalyan_Jewellers"]
TIER3_COMPANIES = ["Dixon_Technologies", "Zomato"]

SAMPLE_CHUNKS = [
    {
        "chunk_id": "asian_paints_fy25_operational_mda_001",
        "text": "Asian Paints reported ROCE of 32.38% in FY25, up from 28.1% in FY24.",
        "metadata": {
            "company": "Asian_Paints", "year": "FY25",
            "section": "operational_mda", "suggested_tier": "Tier 1",
            "roce": 32.38, "roe": 28.5, "pat_margin": 12.1
        }
    },
    {
        "chunk_id": "berger_paints_fy25_operational_mda_001",
        "text": "Berger Paints achieved ROCE of 24.5% in FY25 with revenue of Rs.9,500 Cr.",
        "metadata": {
            "company": "Berger_Paints", "year": "FY25",
            "section": "operational_mda", "suggested_tier": "Tier 1",
            "roce": 24.5, "roe": 21.2, "pat_margin": 8.4
        }
    },
    {
        "chunk_id": "zomato_fy25_operational_mda_001",
        "text": "Zomato GOV grew 68% YoY to Rs.2,10,000 Cr in FY25, crossing adjusted EBITDA profitability.",
        "metadata": {
            "company": "Zomato", "year": "FY25",
            "section": "operational_mda", "suggested_tier": "Tier 3",
            "revenue_cagr": 68.0, "pat_margin": -1.2
        }
    },
    {
        "chunk_id": "pidilite_fy25_operational_mda_001",
        "text": "Pidilite Industries posted revenue of Rs.12,800 Cr in FY25 with ROCE of 28.9%.",
        "metadata": {
            "company": "Pidilite", "year": "FY25",
            "section": "operational_mda", "suggested_tier": "Tier 1",
            "roce": 28.9, "roe": 22.1, "pat_margin": 14.2
        }
    }
]


def ollama_available() -> bool:
    import requests

    try:
        requests.get("http://localhost:11434", timeout=2)
        return True
    except Exception:
        return False


def tier_for_company(company: str) -> int:
    if company in TIER1_COMPANIES:
        return 1
    if company in TIER2_COMPANIES:
        return 2
    return 3


def _company_profile(company: str) -> dict:
    profiles = {
        "Asian_Paints": {"revenue": 35000.0, "pat": 4235.0, "roce": 32.38, "roe": 28.5, "pat_margin": 12.1},
        "Bajaj_Finance": {"revenue": 16500.0, "pat": 4100.0, "roce": None, "roe": 18.6, "pat_margin": 24.8},
        "Berger_Paints": {"revenue": 9500.0, "pat": 798.0, "roce": 24.5, "roe": 21.2, "pat_margin": 8.4},
        "Dixon_Technologies": {"revenue": 38860.0, "pat": 1095.0, "roce": 9.5, "roe": 12.5, "pat_margin": 2.8},
        "HDFC_Bank": {"revenue": 132000.0, "pat": 64000.0, "roce": None, "roe": 16.1, "pat_margin": 48.5},
        "Kalyan_Jewellers": {"revenue": 23000.0, "pat": 720.0, "roce": 16.4, "roe": 18.2, "pat_margin": 3.1},
        "Marico": {"revenue": 10100.0, "pat": 1560.0, "roce": 29.4, "roe": 24.6, "pat_margin": 15.4},
        "Pidilite": {"revenue": 12800.0, "pat": 1818.0, "roce": 28.9, "roe": 22.1, "pat_margin": 14.2},
        "Polycab": {"revenue": 22400.0, "pat": 1820.0, "roce": 20.8, "roe": 18.7, "pat_margin": 8.1},
        "Titan_Company": {"revenue": 52000.0, "pat": 3500.0, "roce": 28.2, "roe": 24.0, "pat_margin": 6.7},
        "Zomato": {"revenue": 12000.0, "pat": -150.0, "roce": 2.8, "roe": 1.5, "pat_margin": -1.2},
    }
    return profiles[company]


def make_fake_metrics_bundle(company: str) -> dict:
    profile = _company_profile(company)
    tier = tier_for_company(company)

    fy25 = {
        "revenue": profile["revenue"],
        "pat": profile["pat"],
        "roce": profile["roce"],
        "roe": profile["roe"],
        "pat_margin": profile["pat_margin"],
        "operating_margin": 18.0 if tier == 1 else 12.0 if tier == 2 else 5.0,
        "ebitda_margin": 20.0 if tier == 1 else 14.0 if tier == 2 else 7.0,
        "cfo": 2500.0 if tier == 1 else 900.0 if tier == 2 else 150.0,
        "capex": 700.0 if tier == 1 else 500.0 if tier == 2 else 600.0,
        "fcf": 1800.0 if tier == 1 else 400.0 if tier == 2 else -450.0,
        "debt_to_equity": 0.2 if tier == 1 else 0.6 if tier == 2 else 0.8,
        "is_nbfc": company == "Bajaj_Finance",
        "is_banking": company == "HDFC_Bank",
    }
    fy24 = dict(fy25)
    fy23 = dict(fy25)

    fy24.update({
        "revenue": round(fy25["revenue"] * 0.92, 2),
        "pat": round(fy25["pat"] * 0.88, 2),
        "roce": None if fy25["roce"] is None else round(fy25["roce"] - 1.5, 2),
        "roe": round(fy25["roe"] - 1.0, 2),
        "cfo": round(fy25["cfo"] * 0.90, 2),
        "fcf": round(fy25["fcf"] * 0.85, 2),
    })
    fy23.update({
        "revenue": round(fy25["revenue"] * 0.85, 2),
        "pat": round(fy25["pat"] * 0.80, 2),
        "roce": None if fy25["roce"] is None else round(fy25["roce"] - 3.0, 2),
        "roe": round(fy25["roe"] - 2.0, 2),
        "cfo": round(fy25["cfo"] * 0.82, 2),
        "fcf": round(fy25["fcf"] * 0.75, 2),
    })

    revenue_cagr = 14.0 if tier == 1 else 30.0 if tier == 2 else 45.0
    pat_cagr = 15.0 if tier == 1 else 10.0 if tier == 2 else None

    multi_year = {
        "roce_by_year": {
            "FY23": fy23["roce"], "FY24": fy24["roce"], "FY25": fy25["roce"]
        },
        "roe_by_year": {
            "FY23": fy23["roe"], "FY24": fy24["roe"], "FY25": fy25["roe"]
        },
        "pat_by_year": {
            "FY23": fy23["pat"], "FY24": fy24["pat"], "FY25": fy25["pat"]
        },
        "cfo_by_year": {
            "FY23": fy23["cfo"], "FY24": fy24["cfo"], "FY25": fy25["cfo"]
        },
        "fcf_by_year": {
            "FY23": fy23["fcf"], "FY24": fy24["fcf"], "FY25": fy25["fcf"]
        },
        "revenue_by_year": {
            "FY23": fy23["revenue"], "FY24": fy24["revenue"], "FY25": fy25["revenue"]
        },
        "revenue_cagr_3y": revenue_cagr,
        "pat_cagr_3y": pat_cagr,
        "pat_cagr_note": None if pat_cagr is not None else "PAT CAGR unavailable",
        "roce_trend": "improving",
        "roe_trend": "improving",
        "cfo_trend": "improving",
        "fcf_positive_years": 3 if tier == 1 else 2 if tier == 2 else 0,
        "roce_years_above_18": 3 if tier == 1 else 0,
        "roe_years_above_15": 3 if tier in (1, 2) else 0,
        "context_flags": [],
    }

    return {"fy23": fy23, "fy24": fy24, "fy25": fy25, "multi_year": multi_year}


def make_fake_tier_context(company: str) -> dict:
    tier = tier_for_company(company)
    metrics = make_fake_metrics_bundle(company)

    return {
        "suggested_tier": tier,
        "expected_tier": tier,
        "confidence": "HIGH",
        "is_nbfc": company == "Bajaj_Finance",
        "tier1_checklist": {
            "roce_check": {"threshold": 18.0, "result": "PASS" if tier == 1 else "FAIL"},
            "roe_check": {"threshold": 15.0, "result": "PASS" if tier in (1, 2) else "FAIL"},
            "pat_cagr_check": {"threshold": 12.0, "result": "PASS" if tier == 1 else "FAIL"},
            "fcf_check": {"threshold": 2, "result": "PASS" if tier == 1 else "FAIL"},
        },
        "tier2_checklist": {
            "revenue_cagr_check": {"threshold": 25.0, "result": "PASS" if tier in (2, 3) else "FAIL"},
        },
        "tier3_checklist": {
            "revenue_cagr_check": {"threshold": 40.0, "result": "PASS" if tier == 3 else "FAIL"},
        },
        "active_checklist": {
            "overall": {"summary": f"Tier {tier} checklist summary"}
        },
        "demotion_triggers": [],
        "graduation_triggers": [],
        "context_flags": [],
        "recommendation": {
            "action": "HOLD" if tier in (1, 2) else "WATCH",
            "reasoning": f"{company} mapped to Tier {tier} for mocked tests."
        },
        "metrics_summary": {
            "roce": {"FY23": "20.0", "FY24": "22.0", "FY25": "24.0", "trend": "improving"},
            "roe": {"FY23": "16.0", "FY24": "17.0", "FY25": "18.0", "trend": "improving"},
            "revenue_cagr_3y": metrics["multi_year"]["revenue_cagr_3y"],
            "pat_cagr_3y": metrics["multi_year"]["pat_cagr_3y"],
        },
    }


def make_company_chunks(company_a: str, company_b: str | None = None) -> list[dict]:
    chunks = []
    wanted = {company_a}
    if company_b:
        wanted.add(company_b)

    for chunk in SAMPLE_CHUNKS:
        if chunk["metadata"]["company"] in wanted:
            chunks.append({
                "company": chunk["metadata"]["company"],
                "year": chunk["metadata"]["year"],
                "section": chunk["metadata"]["section"],
                "score": 0.95,
                "text": chunk["text"],
                "metadata": deepcopy(chunk["metadata"]),
            })

    for company in wanted:
        if not any(c["company"] == company for c in chunks):
            chunks.append({
                "company": company,
                "year": "FY25",
                "section": "operational_mda",
                "score": 0.90,
                "text": f"{company.replace('_', ' ')} FY25 context with ROCE and revenue commentary.",
                "metadata": {
                    "company": company,
                    "year": "FY25",
                    "section": "operational_mda",
                    "suggested_tier": f"Tier {tier_for_company(company)}",
                },
            })

    return chunks


@pytest.fixture
def sample_chunks():
    return deepcopy(SAMPLE_CHUNKS)


@pytest.fixture
def fake_metrics_map():
    return {company: make_fake_metrics_bundle(company) for company in ALL_COMPANIES}


@pytest.fixture
def fake_tier_context_map():
    return {company: make_fake_tier_context(company) for company in ALL_COMPANIES}
