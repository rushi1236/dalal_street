import pytest

from tests.conftest import ALL_COMPANIES, SAMPLE_CHUNKS, ollama_available

import screening
from prompts import PromptBuilder


def test_module_imports():
    assert screening is not None
    assert hasattr(screening, "ScreeningModule")


def test_class_instantiates():
    module = screening.ScreeningModule()
    assert module is not None


@pytest.mark.parametrize("company", ALL_COMPANIES)
def test_accepts_all_11_companies(company):
    module = screening.ScreeningModule()
    assert company in module.config.valid_companies


def test_no_hardcoded_5_company_limit():
    module = screening.ScreeningModule()
    assert "Pidilite" in module.config.valid_companies
    assert "Zomato" in module.config.valid_companies


def test_query_routing_logic():
    result = screening.ScreeningModule().run({"query": "Companies with ROCE > 18%"})
    assert result["query_type"] == "screening"
    assert "matches" in result


def test_citation_format_in_prompts():
    prompt = PromptBuilder.build_user_prompt(
        [{
            "company": chunk["metadata"]["company"],
            "year": chunk["metadata"]["year"],
            "section": chunk["metadata"]["section"],
            "score": 0.95,
            "text": chunk["text"],
        } for chunk in SAMPLE_CHUNKS],
        "Companies with ROCE > 18%",
        PromptBuilder.get_output_schema("screening"),
        "screening",
    )
    assert "[Source:" in prompt
    assert "[SOURCE" not in prompt


def test_chunk_context_passed_to_llm():
    prompt = PromptBuilder.build_user_prompt(
        [{
            "company": "Berger_Paints",
            "year": "FY25",
            "section": "operational_mda",
            "score": 0.95,
            "text": SAMPLE_CHUNKS[1]["text"],
        }],
        "Companies with ROCE > 18%",
        PromptBuilder.get_output_schema("screening"),
        "screening",
    )
    assert SAMPLE_CHUNKS[1]["text"] in prompt


def test_roce_filter_returns_only_companies_above_18():
    module = screening.ScreeningModule()
    matches = module.filter_companies({"roce": {"op": ">", "value": 18.0}})
    assert matches
    for match in matches:
        assert match["fy25_metrics"]["roce"] > 18.0


def test_pidilite_and_zomato_included_in_screening_universe():
    module = screening.ScreeningModule()
    universe = set(module.config.valid_companies)
    assert {"Pidilite", "Zomato"} <= universe


@pytest.mark.skipif(not ollama_available(), reason="Ollama not running")
def test_live_query_returns_response():
    result = screening.ScreeningModule().run({"query": "Show Tier 1 compounders"})
    assert result.get("matches") is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
