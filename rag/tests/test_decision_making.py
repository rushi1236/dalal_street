from unittest.mock import patch

import pytest

from tests.conftest import (
    ALL_COMPANIES,
    make_company_chunks,
    make_fake_metrics_bundle,
    make_fake_tier_context,
    ollama_available,
)

import decision_making
from prompts import PromptBuilder


def test_module_imports():
    assert decision_making is not None
    assert hasattr(decision_making, "DecisionMakingModule")


def test_class_instantiates():
    module = decision_making.DecisionMakingModule()
    assert module is not None


@pytest.mark.parametrize("company", ALL_COMPANIES)
def test_accepts_all_11_companies(company):
    with patch.object(decision_making, "get_metrics_all_years", side_effect=lambda c: make_fake_metrics_bundle(c)), \
         patch.object(decision_making, "get_tier_context", side_effect=lambda c: make_fake_tier_context(c)), \
         patch.object(decision_making.DecisionMakingModule, "_query_chromadb", new=lambda self, c, q: make_company_chunks(c)), \
         patch.object(decision_making, "synthesize", return_value={"answer": f"Decision for {company} [Source: {company} FY25 Operational_MDA]", "confidence": "HIGH", "metadata": {}}):
        result = decision_making.DecisionMakingModule().run({"query": f"Should I invest in {company}?", "companies": [company]})

    assert result["company"] == company


def test_no_hardcoded_5_company_limit():
    with patch.object(decision_making, "get_metrics_all_years", side_effect=lambda c: make_fake_metrics_bundle(c)), \
         patch.object(decision_making, "get_tier_context", side_effect=lambda c: make_fake_tier_context(c)), \
         patch.object(decision_making.DecisionMakingModule, "_query_chromadb", new=lambda self, c, q: make_company_chunks(c)), \
         patch.object(decision_making, "synthesize", side_effect=lambda **kwargs: {"answer": "ok [Source: Zomato FY25 Operational_MDA]", "confidence": "HIGH", "metadata": {}}):
        pidilite = decision_making.DecisionMakingModule().run({"query": "Should I invest in Pidilite?", "companies": ["Pidilite"]})
        zomato = decision_making.DecisionMakingModule().run({"query": "Should I invest in Zomato?", "companies": ["Zomato"]})

    assert pidilite["company"] == "Pidilite"
    assert zomato["company"] == "Zomato"


def test_query_routing_logic():
    with patch.object(decision_making, "get_metrics_all_years", side_effect=lambda c: make_fake_metrics_bundle(c)), \
         patch.object(decision_making, "get_tier_context", side_effect=lambda c: make_fake_tier_context(c)), \
         patch.object(decision_making.DecisionMakingModule, "_query_chromadb", new=lambda self, c, q: make_company_chunks(c)), \
         patch.object(decision_making, "synthesize", return_value={"answer": "Tier 1 compounder [Source: Asian_Paints FY25 Operational_MDA]", "confidence": "HIGH", "metadata": {}}):
        result = decision_making.DecisionMakingModule().run({"query": "Should I invest in Asian Paints as a long-term compounder?", "companies": ["Asian_Paints"]})

    assert result["query_type"] == "decision_making"
    assert result["user_tier"] == 1


def test_citation_format_in_prompts():
    capture = {}

    def fake_synthesize(**kwargs):
        capture["prompt"] = PromptBuilder.build_user_prompt(
            kwargs["chunks"],
            kwargs["query"],
            PromptBuilder.get_output_schema(kwargs["query_type"]),
            kwargs["query_type"],
        )
        return {"answer": "Decision [Source: Asian_Paints FY25 Operational_MDA]", "confidence": "HIGH", "metadata": {}}

    with patch.object(decision_making, "get_metrics_all_years", side_effect=lambda c: make_fake_metrics_bundle(c)), \
         patch.object(decision_making, "get_tier_context", side_effect=lambda c: make_fake_tier_context(c)), \
         patch.object(decision_making.DecisionMakingModule, "_query_chromadb", new=lambda self, c, q: make_company_chunks(c)), \
         patch.object(decision_making, "synthesize", side_effect=fake_synthesize):
        decision_making.DecisionMakingModule().run({"query": "Should I invest in Asian Paints?", "companies": ["Asian_Paints"]})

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
        return {"answer": "Decision [Source: Asian_Paints FY25 Operational_MDA]", "confidence": "HIGH", "metadata": {}}

    with patch.object(decision_making, "get_metrics_all_years", side_effect=lambda c: make_fake_metrics_bundle(c)), \
         patch.object(decision_making, "get_tier_context", side_effect=lambda c: make_fake_tier_context(c)), \
         patch.object(decision_making.DecisionMakingModule, "_query_chromadb", new=lambda self, c, q: make_company_chunks(c)), \
         patch.object(decision_making, "synthesize", side_effect=fake_synthesize):
        decision_making.DecisionMakingModule().run({"query": "Should I invest in Asian Paints?", "companies": ["Asian_Paints"]})

    assert "Asian Paints reported ROCE of 32.38% in FY25" in capture["prompt"]


def test_response_includes_tier_classification_reference():
    with patch.object(decision_making, "get_metrics_all_years", side_effect=lambda c: make_fake_metrics_bundle(c)), \
         patch.object(decision_making, "get_tier_context", side_effect=lambda c: make_fake_tier_context(c)), \
         patch.object(decision_making.DecisionMakingModule, "_query_chromadb", new=lambda self, c, q: make_company_chunks(c)), \
         patch.object(decision_making, "synthesize", return_value={"answer": "Asian Paints is a Tier 1 compounder [Source: Asian_Paints FY25 Operational_MDA]", "confidence": "HIGH", "metadata": {}}):
        result = decision_making.DecisionMakingModule().run({"query": "Should I invest in Asian Paints?", "companies": ["Asian_Paints"]})

    assert "Tier 1" in result["answer"]


@pytest.mark.skipif(not ollama_available(), reason="Ollama not running")
def test_live_query_returns_response():
    result = decision_making.DecisionMakingModule().run({
        "query": "Should I invest in Asian Paints?",
        "companies": ["Asian_Paints"],
    })
    assert result.get("answer")
    assert "[Source:" in result["answer"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
