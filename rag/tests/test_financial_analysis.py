from unittest.mock import patch

import pytest

from tests.conftest import (
    ALL_COMPANIES,
    make_company_chunks,
    make_fake_metrics_bundle,
    make_fake_tier_context,
    ollama_available,
)

import financial_analysis
from prompts import PromptBuilder


def test_module_imports():
    assert financial_analysis is not None
    assert hasattr(financial_analysis, "FinancialAnalysisModule")


def test_class_instantiates():
    module = financial_analysis.FinancialAnalysisModule()
    assert module is not None


@pytest.mark.parametrize("company", ALL_COMPANIES)
def test_accepts_all_11_companies(company):
    capture = {}

    def fake_synthesize(**kwargs):
        capture["chunks"] = kwargs["chunks"]
        capture["prompt"] = PromptBuilder.build_user_prompt(
            kwargs["chunks"],
            kwargs["query"],
            PromptBuilder.get_output_schema(kwargs["query_type"]),
            kwargs["query_type"],
        )
        return {"answer": f"Analysis for {company} [Source: {company} FY25 Operational_MDA]", "confidence": "HIGH", "metadata": {}}

    with patch.object(financial_analysis, "get_metrics_all_years", side_effect=lambda c: make_fake_metrics_bundle(c)), \
         patch.object(financial_analysis, "get_tier_context", side_effect=lambda c: make_fake_tier_context(c)), \
         patch.object(financial_analysis.FinancialAnalysisModule, "_query_chromadb", new=lambda self, c, q: make_company_chunks(c)), \
         patch.object(financial_analysis, "synthesize", side_effect=fake_synthesize):
        result = financial_analysis.FinancialAnalysisModule().run({"query": f"Why did {company} margins change?", "companies": [company]})

    assert result["company"] == company
    assert "unknown company" not in str(result).lower()


def test_no_hardcoded_5_company_limit():
    with patch.object(financial_analysis, "get_metrics_all_years", side_effect=lambda c: make_fake_metrics_bundle(c)), \
         patch.object(financial_analysis, "get_tier_context", side_effect=lambda c: make_fake_tier_context(c)), \
         patch.object(financial_analysis.FinancialAnalysisModule, "_query_chromadb", new=lambda self, c, q: make_company_chunks(c)), \
         patch.object(financial_analysis, "synthesize", side_effect=lambda **kwargs: {"answer": "ok [Source: Pidilite FY25 Operational_MDA]", "confidence": "HIGH", "metadata": {}}):
        pidilite = financial_analysis.FinancialAnalysisModule().run({"query": "Why did Pidilite margins change?", "companies": ["Pidilite"]})
        zomato = financial_analysis.FinancialAnalysisModule().run({"query": "Why did Zomato margins change?", "companies": ["Zomato"]})

    assert pidilite["company"] == "Pidilite"
    assert zomato["company"] == "Zomato"


def test_query_routing_logic():
    with patch.object(financial_analysis, "get_metrics_all_years", side_effect=lambda c: make_fake_metrics_bundle(c)), \
         patch.object(financial_analysis, "get_tier_context", side_effect=lambda c: make_fake_tier_context(c)), \
         patch.object(financial_analysis.FinancialAnalysisModule, "_query_chromadb", new=lambda self, c, q: make_company_chunks(c)), \
         patch.object(financial_analysis, "synthesize", return_value={"answer": "Margins compressed due to costs [Source: Asian_Paints FY25 Operational_MDA]", "confidence": "HIGH", "metadata": {}}):
        result = financial_analysis.FinancialAnalysisModule().run({"query": "Why did Asian Paints margins compress in FY25?", "companies": ["Asian_Paints"]})

    assert result["query_type"] == "financial_analysis"
    assert result["tier"] is not None


def test_citation_format_in_prompts():
    capture = {}

    def fake_synthesize(**kwargs):
        capture["prompt"] = PromptBuilder.build_user_prompt(
            kwargs["chunks"],
            kwargs["query"],
            PromptBuilder.get_output_schema(kwargs["query_type"]),
            kwargs["query_type"],
        )
        return {"answer": "Prompt ok [Source: Asian_Paints FY25 Operational_MDA]", "confidence": "HIGH", "metadata": {}}

    with patch.object(financial_analysis, "get_metrics_all_years", side_effect=lambda c: make_fake_metrics_bundle(c)), \
         patch.object(financial_analysis, "get_tier_context", side_effect=lambda c: make_fake_tier_context(c)), \
         patch.object(financial_analysis.FinancialAnalysisModule, "_query_chromadb", new=lambda self, c, q: make_company_chunks(c)), \
         patch.object(financial_analysis, "synthesize", side_effect=fake_synthesize):
        financial_analysis.FinancialAnalysisModule().run({"query": "Why did Asian Paints margins compress in FY25?", "companies": ["Asian_Paints"]})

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
        return {"answer": "Prompt ok [Source: Asian_Paints FY25 Operational_MDA]", "confidence": "HIGH", "metadata": {}}

    with patch.object(financial_analysis, "get_metrics_all_years", side_effect=lambda c: make_fake_metrics_bundle(c)), \
         patch.object(financial_analysis, "get_tier_context", side_effect=lambda c: make_fake_tier_context(c)), \
         patch.object(financial_analysis.FinancialAnalysisModule, "_query_chromadb", new=lambda self, c, q: make_company_chunks(c)), \
         patch.object(financial_analysis, "synthesize", side_effect=fake_synthesize):
        financial_analysis.FinancialAnalysisModule().run({"query": "Why did Asian Paints margins compress in FY25?", "companies": ["Asian_Paints"]})

    assert "Asian Paints reported ROCE of 32.38% in FY25" in capture["prompt"]


def test_margin_compression_query_returns_non_empty_analysis():
    with patch.object(financial_analysis, "get_metrics_all_years", side_effect=lambda c: make_fake_metrics_bundle(c)), \
         patch.object(financial_analysis, "get_tier_context", side_effect=lambda c: make_fake_tier_context(c)), \
         patch.object(financial_analysis.FinancialAnalysisModule, "_query_chromadb", new=lambda self, c, q: make_company_chunks(c)), \
         patch.object(financial_analysis, "synthesize", return_value={"answer": "Asian Paints margins compressed due to raw material inflation [Source: Asian_Paints FY25 Operational_MDA]", "confidence": "HIGH", "metadata": {}}):
        result = financial_analysis.FinancialAnalysisModule().run({"query": "Why did Asian Paints margins compress in FY25?", "companies": ["Asian_Paints"]})

    assert result["answer"]


@pytest.mark.skipif(not ollama_available(), reason="Ollama not running")
def test_live_query_returns_response():
    result = financial_analysis.FinancialAnalysisModule().run({
        "query": "Why did Asian Paints margins compress in FY25?",
        "companies": ["Asian_Paints"],
    })
    assert result.get("answer")
    assert "[Source:" in result["answer"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
