import pytest

from tests.conftest import ALL_COMPANIES, SAMPLE_CHUNKS, ollama_available

import tier_analysis
import tier_classifier
from prompts import PromptBuilder


def test_module_imports():
    assert tier_analysis is not None
    assert hasattr(tier_analysis, "TierAnalysisModule")


def test_class_instantiates():
    module = tier_analysis.TierAnalysisModule()
    assert module is not None


@pytest.mark.parametrize("company", ALL_COMPANIES)
def test_accepts_all_11_companies(company):
    result = tier_analysis.TierAnalysisModule().get_tier_context(company)
    assert isinstance(result, dict)
    assert "suggested_tier" in result


def test_no_hardcoded_5_company_limit():
    module = tier_analysis.TierAnalysisModule()
    assert module.get_tier_context("Pidilite")["suggested_tier"] in (1, 2, 3)
    assert module.get_tier_context("Zomato")["suggested_tier"] in (1, 2, 3)


def test_query_routing_logic():
    result = tier_analysis.TierAnalysisModule().run({
        "query": "Which tier is Asian Paints?",
        "companies": ["Asian_Paints"],
    })
    assert result["query_type"] == "tier_analysis"
    assert "tier_context" in result


def test_citation_format_in_prompts():
    prompt = PromptBuilder.build_user_prompt(
        [{
            "company": chunk["metadata"]["company"],
            "year": chunk["metadata"]["year"],
            "section": chunk["metadata"]["section"],
            "score": 0.95,
            "text": chunk["text"],
        } for chunk in SAMPLE_CHUNKS],
        "Which tier is Asian Paints?",
        PromptBuilder.get_output_schema("tier_analysis"),
        "tier_analysis",
    )
    assert "[Source:" in prompt
    assert "[SOURCE" not in prompt


def test_chunk_context_passed_to_llm():
    prompt = PromptBuilder.build_user_prompt(
        [{
            "company": "Pidilite",
            "year": "FY25",
            "section": "operational_mda",
            "score": 0.95,
            "text": SAMPLE_CHUNKS[-1]["text"],
        }],
        "Why is Pidilite classified Tier 1?",
        PromptBuilder.get_output_schema("tier_analysis"),
        "tier_analysis",
    )
    assert SAMPLE_CHUNKS[-1]["text"] in prompt


def test_tier1_thresholds():
    assert tier_analysis.T1["roce_min"] == 18.0
    assert tier_analysis.T1["roe_min"] == 15.0
    assert tier_analysis.T1["pat_cagr_min"] == 12.0
    assert tier_analysis.T1["fcf_positive_yrs"] == 2


def test_tier2_threshold():
    assert tier_analysis.T2["revenue_cagr_min"] == 25.0


def test_tier3_threshold():
    assert tier_analysis.T3["revenue_cagr_min"] == 40.0


def test_tier_classifier_thresholds_match_tier_analysis():
    assert tier_analysis.T1 == tier_classifier.T1
    assert tier_analysis.T2 == tier_classifier.T2
    assert tier_analysis.T3 == tier_classifier.T3


@pytest.mark.skipif(not ollama_available(), reason="Ollama not running")
def test_live_query_returns_response():
    result = tier_analysis.TierAnalysisModule().run({
        "query": "Which tier is Asian Paints?",
        "companies": ["Asian_Paints"],
    })
    assert result.get("message")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
