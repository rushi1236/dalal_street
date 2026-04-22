from unittest.mock import patch

import pytest

from tests.conftest import (
    ALL_COMPANIES,
    make_company_chunks,
    make_fake_metrics_bundle,
    make_fake_tier_context,
    ollama_available,
)

import peer_comparison
from prompts import PromptBuilder


def test_module_imports():
    assert peer_comparison is not None
    assert hasattr(peer_comparison, "PeerComparisonModule")


def test_class_instantiates():
    module = peer_comparison.PeerComparisonModule()
    assert module is not None


@pytest.mark.parametrize("company", ALL_COMPANIES)
def test_accepts_all_11_companies(company):
    other = "Asian_Paints" if company != "Asian_Paints" else "Berger_Paints"
    with patch.object(peer_comparison, "get_metrics_all_years", side_effect=lambda c: make_fake_metrics_bundle(c)), \
         patch.object(peer_comparison.PeerComparisonModule, "_query_chromadb", new=lambda self, companies, q: make_company_chunks(companies[0], companies[1])), \
         patch.object(peer_comparison.PeerComparisonModule, "_build_comparison_context", return_value={}), \
         patch.object(peer_comparison.TierAnalysisModule, "get_tier_context", side_effect=lambda c: make_fake_tier_context(c)), \
         patch.object(peer_comparison, "synthesize", return_value={"answer": f"{company} vs {other} [Source: {company} FY25 Operational_MDA] [Source: {other} FY25 Operational_MDA]", "confidence": "HIGH", "metadata": {}}):
        result = peer_comparison.PeerComparisonModule().run({"query": "Compare these two companies", "companies": [company, other]})

    assert set(result["companies"]) == {company, other}


def test_no_hardcoded_5_company_limit():
    with patch.object(peer_comparison, "get_metrics_all_years", side_effect=lambda c: make_fake_metrics_bundle(c)), \
         patch.object(peer_comparison.PeerComparisonModule, "_query_chromadb", new=lambda self, companies, q: make_company_chunks(companies[0], companies[1])), \
         patch.object(peer_comparison.PeerComparisonModule, "_build_comparison_context", return_value={}), \
         patch.object(peer_comparison.TierAnalysisModule, "get_tier_context", side_effect=lambda c: make_fake_tier_context(c)), \
         patch.object(peer_comparison, "synthesize", return_value={"answer": "Comparison [Source: Pidilite FY25 Operational_MDA] [Source: Zomato FY25 Operational_MDA]", "confidence": "HIGH", "metadata": {}}):
        result = peer_comparison.PeerComparisonModule().run({"query": "Compare Pidilite vs Zomato", "companies": ["Pidilite", "Zomato"]})

    assert set(result["companies"]) == {"Pidilite", "Zomato"}


@pytest.mark.parametrize(
    "companies",
    [
        ("Asian_Paints", "Berger_Paints"),
        ("Titan_Company", "Kalyan_Jewellers"),
        ("Bajaj_Finance", "HDFC_Bank"),
    ],
)
def test_query_routing_logic(companies):
    with patch.object(peer_comparison, "get_metrics_all_years", side_effect=lambda c: make_fake_metrics_bundle(c)), \
         patch.object(peer_comparison.PeerComparisonModule, "_query_chromadb", new=lambda self, comps, q: make_company_chunks(comps[0], comps[1])), \
         patch.object(peer_comparison.PeerComparisonModule, "_build_comparison_context", return_value={}), \
         patch.object(peer_comparison.TierAnalysisModule, "get_tier_context", side_effect=lambda c: make_fake_tier_context(c)), \
         patch.object(peer_comparison, "synthesize", return_value={"answer": f"Comparison [Source: {companies[0]} FY25 Operational_MDA] [Source: {companies[1]} FY25 Operational_MDA]", "confidence": "HIGH", "metadata": {}}):
        result = peer_comparison.PeerComparisonModule().run({"query": "Compare these two companies", "companies": list(companies)})

    assert result["query_type"] == "peer_comparison"


def test_citation_format_in_prompts():
    capture = {}

    def fake_synthesize(**kwargs):
        capture["prompt"] = PromptBuilder.build_user_prompt(
            kwargs["chunks"],
            kwargs["query"],
            PromptBuilder.get_output_schema(kwargs["query_type"]),
            kwargs["query_type"],
        )
        return {"answer": "Comparison [Source: Asian_Paints FY25 Operational_MDA] [Source: Berger_Paints FY25 Operational_MDA]", "confidence": "HIGH", "metadata": {}}

    with patch.object(peer_comparison, "get_metrics_all_years", side_effect=lambda c: make_fake_metrics_bundle(c)), \
         patch.object(peer_comparison.PeerComparisonModule, "_query_chromadb", new=lambda self, companies, q: make_company_chunks(companies[0], companies[1])), \
         patch.object(peer_comparison.PeerComparisonModule, "_build_comparison_context", return_value={}), \
         patch.object(peer_comparison.TierAnalysisModule, "get_tier_context", side_effect=lambda c: make_fake_tier_context(c)), \
         patch.object(peer_comparison, "synthesize", side_effect=fake_synthesize):
        peer_comparison.PeerComparisonModule().run({"query": "Compare Asian Paints vs Berger Paints", "companies": ["Asian_Paints", "Berger_Paints"]})

    assert "[Source:" in capture["prompt"]
    assert "[SOURCE" not in capture["prompt"]


def test_chunk_context_passed_to_llm():
    capture = {}

    def fake_synthesize(**kwargs):
        capture["prompt"] = PromptBuilder.build_user_prompt(
            kwargs["chunks"],
            kwargs["query"],
            PromptBuilder.get_output_schema(kwargs["query_type"]),
            kwargs["query_type"],
        )
        return {"answer": "Comparison [Source: Asian_Paints FY25 Operational_MDA] [Source: Berger_Paints FY25 Operational_MDA]", "confidence": "HIGH", "metadata": {}}

    with patch.object(peer_comparison, "get_metrics_all_years", side_effect=lambda c: make_fake_metrics_bundle(c)), \
         patch.object(peer_comparison.PeerComparisonModule, "_query_chromadb", new=lambda self, companies, q: make_company_chunks(companies[0], companies[1])), \
         patch.object(peer_comparison.PeerComparisonModule, "_build_comparison_context", return_value={}), \
         patch.object(peer_comparison.TierAnalysisModule, "get_tier_context", side_effect=lambda c: make_fake_tier_context(c)), \
         patch.object(peer_comparison, "synthesize", side_effect=fake_synthesize):
        peer_comparison.PeerComparisonModule().run({"query": "Compare Asian Paints vs Berger Paints", "companies": ["Asian_Paints", "Berger_Paints"]})

    assert "Asian Paints reported ROCE of 32.38% in FY25" in capture["prompt"]
    assert "Berger Paints achieved ROCE of 24.5% in FY25" in capture["prompt"]


def test_both_company_names_appear_in_generated_prompt():
    capture = {}

    def fake_synthesize(**kwargs):
        capture["prompt"] = PromptBuilder.build_user_prompt(
            kwargs["chunks"],
            kwargs["query"],
            PromptBuilder.get_output_schema(kwargs["query_type"]),
            kwargs["query_type"],
        )
        return {"answer": "Comparison [Source: Titan_Company FY25 Operational_MDA] [Source: Kalyan_Jewellers FY25 Operational_MDA]", "confidence": "HIGH", "metadata": {}}

    with patch.object(peer_comparison, "get_metrics_all_years", side_effect=lambda c: make_fake_metrics_bundle(c)), \
         patch.object(peer_comparison.PeerComparisonModule, "_query_chromadb", new=lambda self, companies, q: make_company_chunks(companies[0], companies[1])), \
         patch.object(peer_comparison.PeerComparisonModule, "_build_comparison_context", return_value={}), \
         patch.object(peer_comparison.TierAnalysisModule, "get_tier_context", side_effect=lambda c: make_fake_tier_context(c)), \
         patch.object(peer_comparison, "synthesize", side_effect=fake_synthesize):
        peer_comparison.PeerComparisonModule().run({"query": "Compare Titan vs Kalyan Jewellers", "companies": ["Titan_Company", "Kalyan_Jewellers"]})

    assert "Titan_Company" in capture["prompt"]
    assert "Kalyan_Jewellers" in capture["prompt"]


@pytest.mark.skipif(not ollama_available(), reason="Ollama not running")
def test_live_query_returns_response():
    result = peer_comparison.PeerComparisonModule().run({
        "query": "Compare Asian Paints vs Berger Paints ROCE",
        "companies": ["Asian_Paints", "Berger_Paints"],
    })
    assert result.get("answer")
    assert "[Source:" in result["answer"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
