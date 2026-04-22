import sys as _sys
import os as _os

_ROOT_HINT = _os.path.join(_os.path.dirname(__file__), "..", "..")
_sys.path.insert(0, _os.path.join(_ROOT_HINT, "src", "retrieval", "analysis"))
_sys.path.insert(0, _os.path.join(_ROOT_HINT, "src", "generation"))

import json
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent.parent

ARCHITECTURE_DOC = ROOT / "schema" / "MODULE_ARCHITECTURE.md"
TIER_FRAMEWORK_DOC = ROOT / "schema" / "Three-Tier.yaml"

from factual_lookup import get_metric
from screening import ScreeningModule
from tier_analysis import classify_tier
from financial_analysis import FinancialAnalysisModule
from decision_making import DecisionMakingModule
from peer_comparison import PeerComparisonModule
from query_system import classify_query


TIER_GROUND_TRUTH = {
    "Asian_Paints": 1,
    "Berger_Paints": 1,
    "Marico": 1,
    "Pidilite": 1,
    "Polycab": 1,
    "Titan_Company": 1,
    "Bajaj_Finance": 1,
    "HDFC_Bank": 1,
    "Kalyan_Jewellers": 2,
    "Dixon_Technologies": 2,
    "Zomato": 3,
}

FACTUAL_GROUND_TRUTH = [
    {"company": "Asian_Paints", "metric": "roce", "fy": "fy25", "expected": 24.0, "tolerance": 2.0},
    {"company": "Pidilite", "metric": "pat_margin", "fy": "fy25", "expected": 15.8, "tolerance": 1.0},
    {"company": "Zomato", "metric": "revenue_cagr_3y", "fy": "fy25", "expected": 69.0, "tolerance": 5.0},
    {"company": "Dixon_Technologies", "metric": "roce", "fy": "fy25", "expected": 47.0, "tolerance": 5.0},
    {"company": "Titan_Company", "metric": "roce", "fy": "fy25", "expected": 36.9, "tolerance": 2.0},
    {"company": "Berger_Paints", "metric": "roce", "fy": "fy25", "expected": 24.2, "tolerance": 2.0},
    {"company": "Marico", "metric": "roe", "fy": "fy25", "expected": 38.2, "tolerance": 2.0},
    {"company": "Kalyan_Jewellers", "metric": "revenue_cagr_3y", "fy": "fy25", "expected": 32.3, "tolerance": 3.0},
    {"company": "HDFC_Bank", "metric": "pat_margin", "fy": "fy25", "expected": 26.0, "tolerance": 3.0},
    {"company": "Bajaj_Finance", "metric": "pat_margin", "fy": "fy25", "expected": 29.9, "tolerance": 2.0},
    {"company": "Polycab", "metric": "roce", "fy": "fy25", "expected": 28.6, "tolerance": 2.0},
]

PEER_COMPARISON_QUERIES = [
    {"query": "Compare Asian Paints vs Berger Paints ROCE", "companies": ["Asian_Paints", "Berger_Paints"]},
    {"query": "Titan vs Kalyan Jewellers revenue growth", "companies": ["Titan_Company", "Kalyan_Jewellers"]},
    {"query": "Pidilite vs Marico capital efficiency", "companies": ["Pidilite", "Marico"]},
    {"query": "Dixon vs Polycab PAT margins", "companies": ["Dixon_Technologies", "Polycab"]},
    {"query": "Bajaj Finance vs HDFC Bank asset quality", "companies": ["Bajaj_Finance", "HDFC_Bank"]},
]

CITATION_SUITE_QUERIES = [
    ("financial_analysis", "Why did Asian Paints margins compress in FY25?"),
    ("financial_analysis", "What drove Kalyan Jewellers revenue growth?"),
    ("tier_analysis", "Which tier is Asian Paints?"),
    ("tier_analysis", "Is Zomato a Tier 3 scaler?"),
    ("decision_making", "Should I invest in Polycab?"),
    ("decision_making", "Is Titan Company a hold or watch?"),
    ("peer_comparison", "Compare Asian Paints vs Berger Paints ROCE"),
    ("peer_comparison", "Pidilite vs Marico capital efficiency"),
]

RESPONSE_TIME_QUERIES = [
    ("factual_lookup", "What is Asian Paints ROCE in FY25?"),
    ("screening", "Companies with ROCE above 18%"),
    ("tier_analysis", "Which tier is Pidilite?"),
    ("financial_analysis", "Why did Marico margins change in FY25?"),
    ("decision_making", "Should I invest in Berger Paints?"),
    ("peer_comparison", "Compare Polycab vs Dixon Technologies"),
]


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _pct(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return round((numerator / denominator) * 100.0, 1)


def _snippet(answer: str, limit: int = 150) -> str:
    clean = " ".join((answer or "").split())
    return clean[:limit]


def _suite_error(name: str, exc: Exception) -> Dict[str, Any]:
    return {
        "error": f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc(),
        "suite": name,
    }


def _ensure_inputs_exist() -> None:
    missing = [path for path in (ARCHITECTURE_DOC, TIER_FRAMEWORK_DOC) if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required reference files: {missing}")


class PipelineInvoker:
    def __init__(self) -> None:
        self.screening = ScreeningModule()
        self.financial = FinancialAnalysisModule()
        self.decision = DecisionMakingModule()
        self.peer = PeerComparisonModule()

    def invoke(self, query: str, forced_module: Optional[str] = None, companies: Optional[List[str]] = None) -> Tuple[str, Dict[str, Any]]:
        classification = classify_query(query)
        module_name = forced_module or classification.get("query_type", "financial_analysis")
        resolved_companies = companies if companies is not None else classification.get("companies", [])
        query_context = {
            "query": query,
            "companies": resolved_companies,
            "query_type": module_name,
        }

        if module_name == "factual_lookup":
            from factual_lookup import FactualLookupModule
            return module_name, FactualLookupModule().run(query_context)
        if module_name == "screening":
            return module_name, self.screening.run(query_context)
        if module_name == "tier_analysis":
            from tier_analysis import TierAnalysisModule
            return module_name, TierAnalysisModule().run(query_context)
        if module_name == "financial_analysis":
            return module_name, self.financial.run(query_context)
        if module_name == "decision_making":
            return module_name, self.decision.run(query_context)
        if module_name == "peer_comparison":
            return module_name, self.peer.run(query_context)

        raise ValueError(f"Unsupported module: {module_name}")


def evaluate_factual_accuracy() -> dict:
    results = []
    passed = 0

    for item in FACTUAL_GROUND_TRUTH:
        actual = None
        error = None
        try:
            actual = get_metric(item["company"], item["metric"], item["fy"])
            actual_float = _safe_float(actual)
            passed_case = (
                actual_float is not None and
                abs(actual_float - item["expected"]) <= item["tolerance"]
            )
        except Exception as exc:
            actual_float = None
            passed_case = False
            error = f"{type(exc).__name__}: {exc}"

        passed += int(passed_case)
        results.append({
            "company": item["company"],
            "metric": item["metric"],
            "fy": item["fy"],
            "expected": item["expected"],
            "actual": actual_float,
            "raw_actual": actual,
            "tolerance": item["tolerance"],
            "pass": passed_case,
            "error": error,
        })

    total = len(results)
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "accuracy_pct": _pct(passed, total),
        "results": results,
    }


def evaluate_tier_accuracy() -> dict:
    results = []
    correct = 0

    for company, expected in TIER_GROUND_TRUTH.items():
        try:
            result = classify_tier(company, "fy25")
            predicted = result.get("tier")
            passed_case = predicted == expected
            error = None
        except Exception as exc:
            predicted = None
            passed_case = False
            error = f"{type(exc).__name__}: {exc}"

        correct += int(passed_case)
        results.append({
            "company": company,
            "expected": expected,
            "predicted": predicted,
            "pass": passed_case,
            "error": error,
        })

    total = len(results)
    return {
        "total": total,
        "correct": correct,
        "accuracy_pct": _pct(correct, total),
        "results": results,
    }


def evaluate_citation_rate() -> dict:
    invoker = PipelineInvoker()
    results = []
    cited = 0
    confidence_distribution = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
    total_time = 0.0

    for module_name, query in CITATION_SUITE_QUERIES:
        start = time.perf_counter()
        try:
            resolved_module, result = invoker.invoke(query, forced_module=module_name)
            answer = result.get("answer", "")
            cited_case = "[Source:" in answer
            confidence = str(result.get("confidence", "LOW")).upper()
            if confidence not in confidence_distribution:
                confidence_distribution[confidence] = 0
            confidence_distribution[confidence] += 1
            error = result.get("error")
        except Exception as exc:
            resolved_module = module_name
            answer = ""
            cited_case = False
            confidence = "LOW"
            confidence_distribution["LOW"] += 1
            error = f"{type(exc).__name__}: {exc}"
            result = {"error": error}
        elapsed = time.perf_counter() - start
        total_time += elapsed
        cited += int(cited_case)

        results.append({
            "query": query,
            "module": resolved_module,
            "cited": cited_case,
            "confidence": confidence,
            "response_time_s": round(elapsed, 3),
            "answer_snippet": _snippet(answer),
            "error": error,
        })

    total = len(results)
    return {
        "total_queries": total,
        "cited": cited,
        "citation_rate_pct": _pct(cited, total),
        "confidence_distribution": confidence_distribution,
        "avg_response_time_seconds": round(total_time / total, 3) if total else 0.0,
        "results": results,
    }


def evaluate_peer_comparison() -> dict:
    invoker = PipelineInvoker()
    results = []
    passed = 0
    llm_succeeded_count = 0

    for item in PEER_COMPARISON_QUERIES:
        query = item["query"]
        companies = item["companies"]
        try:
            _, result = invoker.invoke(query, forced_module="peer_comparison", companies=companies)
            answer = result.get("answer", "")
            warnings = result.get("warnings", []) or []
            metadata = result.get("metadata", {}) or {}
            both_companies_mentioned = all(company.replace("_", " ") in answer for company in companies)
            cited = "[Source:" in answer
            has_metric = bool(__import__("re").search(r"\d+(?:\.\d+)?%", answer))
            llm_succeeded = metadata.get("comparison_method") != "structured_fallback" and "Structured fallback used for peer comparison" not in warnings
            length = len(answer)
            pass_case = all([both_companies_mentioned, cited, has_metric, llm_succeeded, length > 100])
            error = result.get("error")
        except Exception as exc:
            answer = ""
            both_companies_mentioned = False
            cited = False
            has_metric = False
            llm_succeeded = False
            length = 0
            pass_case = False
            error = f"{type(exc).__name__}: {exc}"

        passed += int(pass_case)
        llm_succeeded_count += int(llm_succeeded)
        results.append({
            "query": query,
            "both_companies_mentioned": both_companies_mentioned,
            "cited": cited,
            "has_metric": has_metric,
            "llm_succeeded": llm_succeeded,
            "length": length,
            "answer_snippet": _snippet(answer),
            "pass": pass_case,
            "error": error,
        })

    total = len(results)
    return {
        "total": total,
        "passed": passed,
        "pass_rate_pct": _pct(passed, total),
        "llm_synthesis_rate_pct": _pct(llm_succeeded_count, total),
        "results": results,
    }


def evaluate_response_times() -> dict:
    invoker = PipelineInvoker()
    results = []

    for module_name, query in RESPONSE_TIME_QUERIES:
        start = time.perf_counter()
        try:
            resolved_module, result = invoker.invoke(query, forced_module=module_name)
            error = result.get("error")
        except Exception as exc:
            resolved_module = module_name
            error = f"{type(exc).__name__}: {exc}"
        elapsed = time.perf_counter() - start
        results.append({
            "module": resolved_module,
            "query": query,
            "time_seconds": round(elapsed, 3),
            "error": error,
        })

    grounding = [row["time_seconds"] for row in results if row["module"] in {"factual_lookup", "screening"}]
    reasoning = [row["time_seconds"] for row in results if row["module"] not in {"factual_lookup", "screening"}]

    return {
        "results": results,
        "grounding_layer_avg_s": round(sum(grounding) / len(grounding), 3) if grounding else 0.0,
        "reasoning_layer_avg_s": round(sum(reasoning) / len(reasoning), 3) if reasoning else 0.0,
    }


def _format_markdown_report(results: Dict[str, Any]) -> str:
    factual = results.get("factual", {})
    tier = results.get("tier", {})
    citation = results.get("citation", {})
    peer = results.get("peer", {})
    timing = results.get("timing", {})

    lines = [
        "# Dalal Street Phase 1.5 Evaluation",
        "",
        f"- Architecture reference: `{ARCHITECTURE_DOC.relative_to(ROOT)}`",
        f"- Tier framework reference: `{TIER_FRAMEWORK_DOC.relative_to(ROOT)}`",
        "- Execution mode: direct module invocation, no subprocess wrapping",
        "",
        "## YC Summary",
        "",
        f"- Factual accuracy: **{factual.get('accuracy_pct', 0.0):.1f}%** ({factual.get('passed', 0)}/{factual.get('total', 0)})",
        f"- Tier classification accuracy: **{tier.get('accuracy_pct', 0.0):.1f}%** ({tier.get('correct', 0)}/{tier.get('total', 0)})",
        f"- Citation rate: **{citation.get('citation_rate_pct', 0.0):.1f}%** ({citation.get('cited', 0)}/{citation.get('total_queries', 0)})",
        f"- Peer comparison quality: **{peer.get('pass_rate_pct', 0.0):.1f}%** ({peer.get('passed', 0)}/{peer.get('total', 0)})",
        f"- LLM synthesis rate: **{peer.get('llm_synthesis_rate_pct', 0.0):.1f}%**",
        f"- Grounding layer average latency: **{timing.get('grounding_layer_avg_s', 0.0):.1f}s**",
        f"- Reasoning layer average latency: **{timing.get('reasoning_layer_avg_s', 0.0):.1f}s**",
        "",
        "## Suite Breakdown",
        "",
        "| Suite | Result |",
        "|---|---:|",
        f"| Factual accuracy | {factual.get('accuracy_pct', 0.0):.1f}% |",
        f"| Tier classification | {tier.get('accuracy_pct', 0.0):.1f}% |",
        f"| Citation rate | {citation.get('citation_rate_pct', 0.0):.1f}% |",
        f"| Peer comparison quality | {peer.get('pass_rate_pct', 0.0):.1f}% |",
        f"| LLM synthesis rate | {peer.get('llm_synthesis_rate_pct', 0.0):.1f}% |",
        "",
        "## Response Time",
        "",
        f"- Grounding layer average: {timing.get('grounding_layer_avg_s', 0.0):.3f}s",
        f"- Reasoning layer average: {timing.get('reasoning_layer_avg_s', 0.0):.3f}s",
        "",
        "## Notes",
        "",
        "- Factual and tier suites call the grounding / deterministic modules directly.",
        "- Citation and peer suites call the reasoning modules directly.",
        "- This report is designed to be citeable in an interview: it measures grounded retrieval, tier correctness, citation behavior, peer-comparison usefulness, and latency in one pass.",
        "",
    ]

    return "\n".join(lines)


def _run_suite(name: str, fn) -> Dict[str, Any]:
    try:
        return fn()
    except Exception as exc:
        return _suite_error(name, exc)


def main():
    _ensure_inputs_exist()

    print("=" * 70)
    print("DALAL STREET — PHASE 1.5 EVALUATION")
    print("=" * 70)
    print()

    results: Dict[str, Any] = {}

    print("Suite 1: Factual Accuracy...")
    results["factual"] = _run_suite("factual", evaluate_factual_accuracy)
    if "error" in results["factual"]:
        print(f"  Failed: {results['factual']['error']}")
    else:
        print(
            f"  Result: {results['factual']['passed']}/{results['factual']['total']} "
            f"({results['factual']['accuracy_pct']:.1f}%)"
        )

    print("Suite 2: Tier Classification...")
    results["tier"] = _run_suite("tier", evaluate_tier_accuracy)
    if "error" in results["tier"]:
        print(f"  Failed: {results['tier']['error']}")
    else:
        print(
            f"  Result: {results['tier']['correct']}/{results['tier']['total']} "
            f"({results['tier']['accuracy_pct']:.1f}%)"
        )

    print("Suite 3: Citation Rate...")
    results["citation"] = _run_suite("citation", evaluate_citation_rate)
    if "error" in results["citation"]:
        print(f"  Failed: {results['citation']['error']}")
    else:
        print(
            f"  Result: {results['citation']['cited']}/{results['citation']['total_queries']} "
            f"({results['citation']['citation_rate_pct']:.1f}%)"
        )

    print("Suite 4: Peer Comparison Quality...")
    results["peer"] = _run_suite("peer", evaluate_peer_comparison)
    if "error" in results["peer"]:
        print(f"  Failed: {results['peer']['error']}")
    else:
        print(
            f"  Result: {results['peer']['passed']}/{results['peer']['total']} "
            f"({results['peer']['pass_rate_pct']:.1f}%)"
        )

    print("Suite 5: Response Times...")
    results["timing"] = _run_suite("timing", evaluate_response_times)
    if "error" in results["timing"]:
        print(f"  Failed: {results['timing']['error']}")
    else:
        print(f"  Grounding layer avg: {results['timing']['grounding_layer_avg_s']:.1f}s")
        print(f"  Reasoning layer avg: {results['timing']['reasoning_layer_avg_s']:.1f}s")

    report_path = ROOT / "finetune" / "reports" / "evaluation_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    md_path = ROOT / "finetune" / "reports" / "evaluate_model.md"
    md_path.write_text(_format_markdown_report(results), encoding="utf-8")

    print()
    print("=" * 70)
    print("PHASE 1.5 SUMMARY — YC INTERVIEW READY")
    print("=" * 70)

    factual = results.get("factual", {})
    tier = results.get("tier", {})
    citation = results.get("citation", {})
    peer = results.get("peer", {})
    timing = results.get("timing", {})

    print(
        f"  Factual accuracy:        "
        f"{factual.get('accuracy_pct', 0.0):.1f}%  (target: >=90%)"
    )
    print(
        f"  Tier classification:     "
        f"{tier.get('accuracy_pct', 0.0):.1f}%  (target: >=80%)"
    )
    print(
        f"  Citation rate:           "
        f"{citation.get('citation_rate_pct', 0.0):.1f}%  (target: >=80%)"
    )
    print(
        f"  Peer comparison quality: "
        f"{peer.get('pass_rate_pct', 0.0):.1f}%  (target: >=80%)"
    )
    print(
        f"  LLM synthesis rate:      "
        f"{peer.get('llm_synthesis_rate_pct', 0.0):.1f}%  (target: >=60%)"
    )
    print()
    print(f"  Grounding layer avg:     {timing.get('grounding_layer_avg_s', 0.0):.1f}s")
    print(f"  Reasoning layer avg:     {timing.get('reasoning_layer_avg_s', 0.0):.1f}s")
    print()
    print(f"  Full report saved to: {report_path.relative_to(ROOT)}")
    print(f"  Markdown report saved to: {md_path.relative_to(ROOT)}")
    print("=" * 70)


if __name__ == "__main__":
    main()
