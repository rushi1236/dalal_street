"""
Query System - Main CLI Interface

IMPROVED CLASSIFIER v3:
1. Handles "Why X did Y compress" patterns (flexible word order)
2. Fixed "suitable for" to trigger decision_making (was "suitable for my")
3. Added special check for queries starting with "why "
"""

import json
import re
import sys
from pathlib import Path
from typing import Dict

from config import get_config
from analysis_router import route_query
from system_utils import print_welcome, print_separator, format_response, print_help
from prompts import get_all_examples


def _extract_canonical_companies(query: str) -> list:
    """Return list of UNIQUE canonical company names found in query."""
    config = get_config()
    found = set()
    q = query.lower()
    for alias, canonical in config.company_aliases.items():
        if alias.lower() in q:
            found.add(canonical)
    return list(found)


def _keyword_classify(query: str) -> str:
    """
    Keyword classifier with IMPROVED patterns.
    
    Fixes:
    1. "Why X did Y compress" now matches (flexible word order)
    2. "suitable for Tier 1" now triggers decision_making
    3. Special handling for queries starting with "why "
    """
    q = query.lower()
    q = q.replace("≥", ">=").replace("≤", "<=")
    q = q.replace("≧", ">=").replace("≦", "<=")
    q = q.replace("negitive", "negative")
    unique_companies = _extract_canonical_companies(query)

    # 1. Peer comparison
    compare_words = ["vs ", " vs", "versus", " compare ", "comparison between", "vs."]
    if len(unique_companies) >= 2 or any(w in q for w in compare_words):
        return "peer_comparison"

    # 2. Screening
    screening_words = [
        ">", "<", ">=",
        "above", "below", "between", "filter", "screen",
        "show me companies", "find companies", "list companies", "which companies",
        "find stocks", "show stocks", "list stocks", "which stocks",
        "find tier", "show tier", "list tier",
        "compounder", "compounders", "growth stock", "growth stocks",
        "scaler", "scalers", "positive", "negative",
        "trend", "improving", "deteriorating", "stable",
        "cagr", "years)",
    ]
    screening_metric_words = [
        "roce", "roe", "revenue", "pat", "fcf", "cfo",
        "margin", "debt", "nim", "gnpa", "nnpa", "car",
    ]
    if (not unique_companies and any(w in q for w in screening_words) and any(m in q for m in screening_metric_words)) \
        or any(phrase in q for phrase in ["show tier 1", "show tier 2", "show tier 3", "find tier 1", "find tier 2", "find tier 3"]):
        return "screening"
    if any(w in q for w in ["companies with", "stocks with", "find companies", "find stocks", "list companies", "list stocks", "which companies", "which stocks"]):
        return "screening"

    # 3. Financial analysis -- IMPROVED patterns
    # Check if query starts with "why " (flexible word order handling)
    if q.startswith("why "):
        return "financial_analysis"
    
    financial_words = [
        "why did", "why has", "why is", "why are", "why was",
        "what drove", "what caused", "what led", "what happened",
        "explain", "how did", "how has", "what is the reason",
        "what factors", "what impact", "how come",
    ]
    if any(w in q for w in financial_words):
        return "financial_analysis"

    # 4. Decision making -- IMPROVED: "suitable for" without "my"
    decision_words = [
        "should i", "should i invest", "should i buy",
        "position size", "hold or sell", "worth buying",
        "suitable for", "appropriate for",  # Changed from "suitable for my"
        "right for", "good investment", "good for",
        "long-term hold", "long term hold",
        "10-year", "10 year", "decade hold",
        "invest in", "buy now",
    ]
    if any(w in q for w in decision_words):
        return "decision_making"

    # 5. Tier analysis
    tier_words = [
        "which tier", "what tier", "tier is", "tier for",
        "tier 1", "tier 2", "tier 3", "compounder", "scaler",
        "graduation", "graduate", "promote", "demote", "demotion",
        "at risk of demotion", "risk of demotion", "qualify as",
    ]
    if any(w in q for w in tier_words):
        return "tier_analysis"

    # 6. Factual lookup
    metric_words = [
        "roe", "roce", "revenue", "pat", "cfo", "fcf",
        "margin", "debt", "capex", "profit", "loss", "ebitda",
        "nim", "npa", "gnpa", "nnpa", "car", "credit cost",
        "equity", "liabilities", "assets", "total equity", "total liabilities",
    ]
    year_words   = ["fy22", "fy23", "fy24", "fy25", "last year", "this year",
                    "in 20", "2022", "2023", "2024", "2025"]
    if any(m in q for m in metric_words) and any(y in q for y in year_words):
        return "factual_lookup"
    direct_lookup_starters = [
        "what is", "what was", "what are", "what were",
        "how much", "show", "give me", "tell me",
    ]
    if len(unique_companies) == 1 and any(y in q for y in year_words):
        return "factual_lookup"
    if len(unique_companies) == 1 and any(q.startswith(starter) for starter in direct_lookup_starters):
        return "factual_lookup"
    if len(unique_companies) == 1 and " of " in q and not any(w in q for w in financial_words):
        return "factual_lookup"

    # 7. Default
    return "financial_analysis"


def classify_query(query: str) -> Dict:
    """Classify query using improved keyword matching."""
    return {
        "query_type": _keyword_classify(query),
        "confidence":  0.9,
        "companies":   _extract_canonical_companies(query),
    }


class QuerySystem:

    def __init__(self):
        self.config = get_config()
        print_welcome()

    def process_query(self, query: str) -> Dict:
        print("🔍 Classifying...")
        classification = classify_query(query)
        print(f"   Type:       {classification['query_type']}")
        print(f"   Confidence: {classification['confidence']:.2f}")
        if classification.get("companies"):
            print(f"   Companies:  {', '.join(classification['companies'])}")
        print()

        print(f"📤 Routing to {classification['query_type']}...")
        result = route_query(query, classification)
        print()
        return result

    def run_interactive(self):
        print("Interactive mode. Type 'help' for commands, 'exit' to quit.")
        print_separator()
        print()

        while True:
            try:
                query = input("💬 Your query: ").strip()
                if not query:
                    continue
                if query.lower() in ["exit", "quit", "q"]:
                    print("\n👋 Goodbye!")
                    break
                if query.lower() in ["help", "h", "?"]:
                    print_help()
                    continue
                if query.lower() in ["examples", "ex"]:
                    self._show_examples()
                    continue
                if query.lower() == "config":
                    self.config.print_config()
                    print()
                    continue

                print()
                print_separator()
                result = self.process_query(query)
                print_separator()
                print()
                print(format_response(result, query=query))
                print()
                print_separator()
                print()

            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}\n")

    def _show_examples(self):
        print()
        print("=" * 70)
        print("EXAMPLE QUERIES")
        print("=" * 70)
        print()
        for query_type, info in get_all_examples().items():
            print(f"📋 {query_type.upper()}")
            print(f"   {info['description']}")
            for ex in info["examples"][:3]:
                print(f"   • {ex}")
            print()
        print("=" * 70)
        print()


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Dalal Street RAG Query System")
    parser.add_argument("query", nargs="*")
    parser.add_argument("--examples", action="store_true")
    parser.add_argument("--config",   action="store_true")
    args = parser.parse_args()

    system = QuerySystem()

    if args.examples:
        system._show_examples()
        return
    if args.config:
        system.config.print_config()
        return
    if args.query:
        result = system.process_query(" ".join(args.query))
        print(format_response(result, query=" ".join(args.query)))
    else:
        system.run_interactive()


if __name__ == "__main__":
    main()
