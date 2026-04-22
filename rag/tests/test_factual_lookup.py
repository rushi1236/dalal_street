from unittest.mock import patch

import pytest

from tests.conftest import ALL_COMPANIES, SAMPLE_CHUNKS, ollama_available

import factual_lookup
from prompts import PromptBuilder


def test_module_imports():
    assert factual_lookup is not None
    assert hasattr(factual_lookup, "FactualLookupModule")


def test_class_instantiates():
    module = factual_lookup.FactualLookupModule()
    assert module is not None


@pytest.mark.parametrize("company", ALL_COMPANIES)
def test_accepts_all_11_companies(company):
    module = factual_lookup.FactualLookupModule()
    result = module.get_metrics_all_years(company)
    assert isinstance(result, dict)


def test_no_hardcoded_5_company_limit():
    module = factual_lookup.FactualLookupModule()
    for company in ("Pidilite", "Zomato"):
        result = module.get_metrics_all_years(company)
        assert isinstance(result, dict)


def test_query_routing_logic():
    module = factual_lookup.FactualLookupModule()
    result = module.run({
        "query": "What is Asian Paints ROCE in FY25?",
        "companies": ["Asian_Paints"],
    })
    assert result["query_type"] == "factual_lookup"
    assert result["year"] == "fy25"
    assert "metrics" in result


def test_citation_format_in_prompts():
    prompt = PromptBuilder.build_user_prompt(
        [
            {
                "company": chunk["metadata"]["company"],
                "year": chunk["metadata"]["year"],
                "section": chunk["metadata"]["section"],
                "score": 0.95,
                "text": chunk["text"],
            }
            for chunk in SAMPLE_CHUNKS
        ],
        "What is Asian Paints ROCE in FY25?",
        PromptBuilder.get_output_schema("factual_lookup"),
        "factual_lookup",
    )
    assert "[Source:" in prompt
    assert "[SOURCE" not in prompt


def test_chunk_context_passed_to_llm():
    prompt = PromptBuilder.build_user_prompt(
        [{
            "company": "Asian_Paints",
            "year": "FY25",
            "section": "operational_mda",
            "score": 0.95,
            "text": SAMPLE_CHUNKS[0]["text"],
        }],
        "What is Asian Paints ROCE in FY25?",
        PromptBuilder.get_output_schema("factual_lookup"),
        "factual_lookup",
    )
    assert SAMPLE_CHUNKS[0]["text"] in prompt


def test_asian_paints_roce_fy25_value():
    with patch.object(factual_lookup.FactualLookupModule, "get_all_metrics", return_value={"roce": 32.38}):
        value = factual_lookup.FactualLookupModule().get_metric("Asian_Paints", "ROCE", "fy25")
    assert value is not None
    assert "32" in f"{value:.2f}"


def test_pidilite_query_does_not_crash():
    module = factual_lookup.FactualLookupModule()
    result = module.run({
        "query": "What was Pidilite PAT margin in FY25?",
        "companies": ["Pidilite"],
    })
    assert result["company"] == "Pidilite"
    assert "metrics" in result


def test_zomato_query_routes_correctly_without_corporate_overview():
    module = factual_lookup.FactualLookupModule()
    result = module.run({
        "query": "What was Zomato revenue in FY25?",
        "companies": ["Zomato"],
    })
    assert result["company"] == "Zomato"
    assert result["query_type"] == "factual_lookup"


@pytest.mark.skipif(not ollama_available(), reason="Ollama not running")
def test_live_query_returns_response():
    module = factual_lookup.FactualLookupModule()
    result = module.run({
        "query": "What is Asian Paints ROCE in FY25?",
        "companies": ["Asian_Paints"],
    })
    assert result["metrics"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
