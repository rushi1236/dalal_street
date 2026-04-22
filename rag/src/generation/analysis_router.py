"""
Analysis Router - Routes classified queries to the 6 analysis modules

Modules live in: retrieval/analysis/
"""

import sys
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "retrieval" / "analysis"))

from config import get_config


class AnalysisRouter:

    def __init__(self):
        self.config = get_config()

    def route(self, query: str, classification: Dict) -> Dict:
        """
        Route a classified query to the correct analysis module.

        Args:
            query:          Original user query string
            classification: Dict with query_type, confidence, companies

        Returns:
            Result dict from the analysis module
        """
        query_type = classification.get("query_type", "financial_analysis")
        companies  = classification.get("companies", [])

        query_context = {
            "query":      query,
            "companies":  companies,
            "query_type": query_type,
        }

        try:
            if query_type == "factual_lookup":
                from factual_lookup import FactualLookupModule
                return FactualLookupModule().run(query_context)

            elif query_type == "financial_analysis":
                from financial_analysis import FinancialAnalysisModule
                return FinancialAnalysisModule().run(query_context)

            elif query_type == "tier_analysis":
                from tier_analysis import TierAnalysisModule
                return TierAnalysisModule().run(query_context)

            elif query_type == "decision_making":
                from decision_making import DecisionMakingModule
                return DecisionMakingModule().run(query_context)

            elif query_type == "screening":
                from screening import ScreeningModule
                return ScreeningModule().run(query_context)

            elif query_type == "peer_comparison":
                from peer_comparison import PeerComparisonModule
                return PeerComparisonModule().run(query_context)

            else:
                # Unknown — safe fallback to financial_analysis
                print(f"  ⚠️  Unknown type '{query_type}' — falling back to financial_analysis")
                from financial_analysis import FinancialAnalysisModule
                query_context["query_type"] = "financial_analysis"
                return FinancialAnalysisModule().run(query_context)

        except ImportError as e:
            return {
                "error":      "module_not_found",
                "message":    f"{query_type} module not implemented yet: {e}",
                "query_type": query_type
            }
        except Exception as e:
            return {
                "error":      "routing_failed",
                "message":    f"Routing error: {e}",
                "query_type": query_type
            }


def route_query(query: str, classification: Dict) -> Dict:
    return AnalysisRouter().route(query, classification)


if __name__ == "__main__":
    print("=" * 70)
    print("ANALYSIS ROUTER — 6 modules")
    print("=" * 70)
    print()

    router = AnalysisRouter()
    test_cases = [
        {"query": "What is Asian Paints' ROE?",        "query_type": "factual_lookup",    "companies": ["Asian_Paints"]},
        {"query": "What is Berger Paints' ROCE?",       "query_type": "factual_lookup",    "companies": ["Berger_Paints"]},
        {"query": "Why did margins compress?",          "query_type": "financial_analysis","companies": ["Marico"]},
        {"query": "Which tier is HDFC Bank?",           "query_type": "tier_analysis",     "companies": ["HDFC_Bank"]},
        {"query": "Should I buy Bajaj Finance?",        "query_type": "decision_making",   "companies": ["Bajaj_Finance"]},
        {"query": "Should I invest in Pidilite?",       "query_type": "decision_making",   "companies": ["Pidilite"]},
        {"query": "Companies with ROE > 20%",           "query_type": "screening",         "companies": []},
        {"query": "Compare Asian Paints vs Berger",     "query_type": "peer_comparison",   "companies": ["Asian_Paints", "Berger_Paints"]},
        {"query": "Compare Titan vs Kalyan",            "query_type": "peer_comparison",   "companies": ["Titan_Company", "Kalyan_Jewellers"]},
        {"query": "Compare Dixon vs Polycab",           "query_type": "peer_comparison",   "companies": ["Dixon_Technologies", "Polycab"]},
        {"query": "How is Zomato trending?",            "query_type": "financial_analysis","companies": ["Zomato"]},
    ]

    for tc in test_cases:
        result = router.route(tc["query"], tc)
        status = "✅ routed" if "error" not in result else f"⚠️  {result['error']}"
        print(f"  {tc['query_type']:25s} {status}")

    print()
    print("Done.")
