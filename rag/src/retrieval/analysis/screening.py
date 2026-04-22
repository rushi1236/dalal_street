import sys as _sys
import os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__)))
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "..", "generation"))

"""
Screening for the grounding layer.

This module filters the 11-company universe using only deterministic metrics
provided by `factual_lookup`. It never calls an LLM and never touches ChromaDB.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from factual_lookup import (
    VALID_COMPANIES,
    VALID_FYS,
    FactualLookupModule,
    get_metric,
    get_metrics_all_years,
    list_available_metrics,
)


ROOT = Path(__file__).resolve().parent.parent.parent.parent
TIER_DIR = ROOT / "data" / "processed" / "tier_classifications"

METRIC_ALIASES = {
    "roce": "roce",
    "return on capital employed": "roce",
    "roe": "roe",
    "return on equity": "roe",
    "pat margin": "pat_margin",
    "net margin": "pat_margin",
    "profit margin": "pat_margin",
    "operating margin": "operating_margin",
    "ebitda margin": "ebitda_margin",
    "gross margin": "gross_margin",
    "revenue": "revenue",
    "sales": "revenue",
    "revenue cagr": "revenue_cagr_3y",
    "revenue growth": "revenue_cagr_3y",
    "pat cagr": "pat_cagr_3y",
    "profit cagr": "pat_cagr_3y",
    "pat": "pat",
    "profit before tax": "pbt",
    "profit after tax": "pat",
    "operating profit": "operating_profit",
    "fcf": "fcf",
    "free cash flow": "fcf",
    "cfo": "cfo",
    "cash flow from operations": "cfo",
    "nim": "nim",
    "gnpa": "gnpa_ratio",
    "gross npa": "gnpa_ratio",
    "nnpa": "nnpa_ratio",
    "net npa": "nnpa_ratio",
    "car": "car",
    "credit cost": "credit_cost",
    "debt to equity": "debt_to_equity",
    "d/e": "debt_to_equity",
    "current ratio": "current_ratio",
    "asset turnover": "asset_turnover",
    "working capital": "working_capital",
}


def _normalize_query(text: str) -> str:
    normalized = text.lower()
    normalized = normalized.replace("≥", ">=").replace("≤", "<=")
    normalized = normalized.replace("≧", ">=").replace("≦", "<=")
    normalized = normalized.replace("negitive", "negative")
    normalized = normalized.replace("%", "")
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


@dataclass
class LocalConfig:
    valid_companies: List[str] = field(default_factory=lambda: list(VALID_COMPANIES))
    valid_fys: List[str] = field(default_factory=lambda: list(VALID_FYS))


def _normalize_fy(fy: str) -> str:
    normalized = fy.lower()
    if normalized.startswith("fy"):
        return normalized
    match = re.search(r"fy\s*([0-9]{2})", fy, re.IGNORECASE)
    if match:
        return f"fy{match.group(1)}"
    return "fy25"


def _normalize_metric(metric: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", metric.lower()).strip("_")


def _numeric_compare(value: Optional[float], op: str, target: float) -> bool:
    if value is None:
        return False
    if op == ">=":
        return value >= target
    if op == "<=":
        return value <= target
    if op == ">":
        return value > target
    if op == "<":
        return value < target
    if op == "==":
        return value == target
    if op == "!=":
        return value != target
    return False


def _fy_window(end_fy: str, size: int) -> List[str]:
    normalized = _normalize_fy(end_fy)
    if normalized not in VALID_FYS:
        normalized = "fy25"
    end_index = VALID_FYS.index(normalized)
    start_index = max(0, end_index - size + 1)
    return VALID_FYS[start_index:end_index + 1]


def _trend_from_values(values: List[Optional[float]]) -> Optional[str]:
    usable = [float(value) for value in values if value is not None]
    if len(usable) < 3:
        return None
    prior_average = sum(usable[:2]) / 2.0
    latest = usable[2]
    if prior_average == 0:
        return None
    if abs(latest - prior_average) <= abs(prior_average) * 0.10:
        return "stable"
    if latest > prior_average:
        return "improving"
    return "deteriorating"


def _extract_year_count(query: str) -> Optional[int]:
    plus_match = re.search(r"(\d+)\s*\+\s*years?", query)
    if plus_match:
        return int(plus_match.group(1))
    count_match = re.search(r"(\d+)\s*(?:\+|or more)?\s*years?", query)
    if count_match:
        return int(count_match.group(1))
    return None


def _evaluate_criterion(company: str, criterion: Dict[str, Any], fy: str) -> Dict[str, Any]:
    metric = _normalize_metric(criterion["metric"])
    op = criterion["op"]

    if op in {">=", "<=", ">", "<", "==", "!="}:
        value = get_metric(company, metric, fy)
        passes = _numeric_compare(value, op, criterion["value"])
        return {"metric": metric, "value": value, "passes": passes}

    if op == "between":
        value = get_metric(company, metric, fy)
        low = criterion["low"]
        high = criterion["high"]
        passes = value is not None and low <= value <= high
        return {"metric": metric, "value": value, "passes": passes}

    if op == "positive_in":
        years = list(reversed(_fy_window(fy, criterion["of"])))
        values = [get_metric(company, metric, year) for year in years]
        positive_count = sum(1 for value in values if value is not None and value > 0)
        passes = positive_count >= criterion["n"]
        return {
            "metric": metric,
            "value": positive_count,
            "values_by_year": dict(zip(years, values)),
            "passes": passes,
        }

    if op == "negative_in":
        years = list(reversed(_fy_window(fy, criterion["of"])))
        values = [get_metric(company, metric, year) for year in years]
        negative_count = sum(1 for value in values if value is not None and value < 0)
        passes = negative_count >= criterion["n"]
        return {
            "metric": metric,
            "value": negative_count,
            "values_by_year": dict(zip(years, values)),
            "passes": passes,
        }

    if op in {"years_above", "years_below"}:
        years = list(reversed(_fy_window(fy, criterion.get("of", len(VALID_FYS)))))
        values = [get_metric(company, metric, year) for year in years]
        threshold = criterion["value"]
        if op == "years_above":
            count = sum(1 for value in values if value is not None and value >= threshold)
        else:
            count = sum(1 for value in values if value is not None and value <= threshold)
        passes = count >= criterion["n"]
        return {
            "metric": metric,
            "value": count,
            "values_by_year": dict(zip(years, values)),
            "passes": passes,
        }

    if op == "trend":
        years = _fy_window(fy, 3)
        values = [get_metric(company, metric, year) for year in years]
        trend = _trend_from_values(values)
        passes = trend == criterion["direction"]
        return {
            "metric": metric,
            "value": trend,
            "values_by_year": dict(zip(years, values)),
            "passes": passes,
        }

    return {"metric": metric, "value": None, "passes": False}


def screen(criteria: Dict[str, Any], fy: str = "fy25") -> List[Dict[str, Any]]:
    normalized_fy = _normalize_fy(fy)
    results: List[Dict[str, Any]] = []

    for company in VALID_COMPANIES:
        evaluation = _evaluate_criterion(company, criteria, normalized_fy)
        if not evaluation["passes"]:
            continue
        results.append({
            "company": company,
            "metric_value": evaluation["value"],
            "fy": normalized_fy,
            "passes": True,
        })

    return results


def screen_multi(criteria_list: List[Dict[str, Any]], fy: str = "fy25", logic: str = "AND") -> List[Dict[str, Any]]:
    normalized_fy = _normalize_fy(fy)
    logic = logic.upper()
    results: List[Dict[str, Any]] = []

    for company in VALID_COMPANIES:
        evaluations = [_evaluate_criterion(company, criterion, normalized_fy) for criterion in criteria_list]
        passes = all(item["passes"] for item in evaluations) if logic == "AND" else any(item["passes"] for item in evaluations)
        if not passes:
            continue
        results.append({
            "company": company,
            "results": {item["metric"]: item["value"] for item in evaluations},
            "passes_all": passes,
        })

    return results


def get_universe_snapshot(fy: str = "fy25") -> Dict[str, Dict[str, Any]]:
    normalized_fy = _normalize_fy(fy)
    snapshot: Dict[str, Dict[str, Any]] = {}

    for company in VALID_COMPANIES:
        yearly = get_metrics_all_years(company)
        metrics = dict(yearly.get(normalized_fy, {}))
        multi_year = yearly.get("multi_year", {})
        metrics["revenue_cagr_3y"] = multi_year.get("revenue_cagr_3y")
        metrics["pat_cagr_3y"] = multi_year.get("pat_cagr_3y")
        metrics["roce_trend"] = multi_year.get("roce_trend")
        snapshot[company] = metrics

    return snapshot


def rank_companies(metric: str, fy: str = "fy25", ascending: bool = False) -> List[Dict[str, Any]]:
    normalized_fy = _normalize_fy(fy)
    metric_key = _normalize_metric(metric)
    ranked: List[Dict[str, Any]] = []

    for company in VALID_COMPANIES:
        value = get_metric(company, metric_key, normalized_fy)
        if value is None:
            continue
        ranked.append({"company": company, "value": value})

    ranked.sort(key=lambda item: item["value"], reverse=not ascending)
    for index, item in enumerate(ranked, start=1):
        item["rank"] = index
    return ranked


def _load_tier_snapshot() -> Dict[str, Dict[str, Any]]:
    snapshot: Dict[str, Dict[str, Any]] = {}
    for company in VALID_COMPANIES:
        path = TIER_DIR / f"{company}_tier_analysis.json"
        if not path.exists():
            continue
        try:
            with open(path, "r", encoding="utf-8") as handle:
                snapshot[company] = json.load(handle)
        except Exception:
            continue
    return snapshot


class ScreeningModule:

    def __init__(self) -> None:
        self.config = LocalConfig()
        self.lookup = FactualLookupModule()
        self.tier_snapshot = _load_tier_snapshot()

    def filter_companies(self, criteria: Dict[str, Dict[str, Any]], multi_year_criteria: Dict[str, Dict[str, Any]] = None, year: str = "fy25") -> List[Dict[str, Any]]:
        normalized_fy = _normalize_fy(year)
        matches: List[Dict[str, Any]] = []

        for company in self.config.valid_companies:
            yearly_bundle = self.lookup.get_metrics_all_years(company)
            fy_metrics = yearly_bundle.get(normalized_fy, {})
            multi_year = yearly_bundle.get("multi_year", {})

            single_year_results = {}
            passes = True

            for metric, rule in (criteria or {}).items():
                evaluation = _evaluate_criterion(
                    company,
                    {"metric": metric, "op": rule["op"], "value": rule.get("value"), "low": rule.get("low"), "high": rule.get("high"), "n": rule.get("n"), "of": rule.get("of"), "direction": rule.get("direction")},
                    normalized_fy,
                )
                if not evaluation["passes"]:
                    passes = False
                    break
                single_year_results[metric] = evaluation["value"]

            if not passes:
                continue

            for metric, rule in (multi_year_criteria or {}).items():
                value = multi_year.get(metric)
                if value is None or not _numeric_compare(value, rule["op"], rule["value"]):
                    passes = False
                    break
                single_year_results[metric] = value

            if not passes:
                continue

            matches.append({
                "company": company,
                "matched_criteria": single_year_results,
                "fy25_metrics": yearly_bundle.get("fy25", {}),
                "fy_metrics": fy_metrics,
                "multi_year": multi_year,
            })

        return matches

    def get_all_companies_metrics(self, year: str = "fy25") -> Dict[str, Dict[str, Any]]:
        return get_universe_snapshot(year)

    def get_all_companies_ranked(self, sort_by: str = "roce", year: str = "fy25") -> List[Dict[str, Any]]:
        ranked = rank_companies(sort_by, year)
        for item in ranked:
            item["metrics"] = self.lookup.get_all_metrics_for_fy(item["company"], _normalize_fy(year))
        return ranked

    def run(self, query_context: Dict[str, Any]) -> Dict[str, Any]:
        query = query_context.get("query", "")
        normalized_query = _normalize_query(query)
        fy = self._extract_fy(normalized_query) or "fy25"

        request = self._parse_screening_request(normalized_query)
        if request is None:
            matches = self.get_all_companies_ranked("roce", fy)
            return {
                "query_type": "screening",
                "criteria": {},
                "matches": matches,
                "message": "No explicit screening rule found. Returning ROCE ranking.",
            }

        if request["type"] == "tier_bucket":
            return {
                "query_type": "screening",
                "criteria": {"tier": request["tier"]},
                "matches": self._screen_by_tier(request["tier"], fy),
            }

        if request["type"] == "single":
            criterion = request["criterion"]
            matches = screen(criterion, fy=fy)
            return {
                "query_type": "screening",
                "criteria": criterion,
                "matches": matches,
            }

        if request["type"] == "multi":
            criteria_list = request["criteria"]
            matches = screen_multi(criteria_list, fy=fy, logic=request.get("logic", "AND"))
            return {
                "query_type": "screening",
                "criteria": criteria_list,
                "logic": request.get("logic", "AND"),
                "matches": matches,
            }

        matches = self.get_all_companies_ranked("roce", fy)
        return {
            "query_type": "screening",
            "criteria": {},
            "matches": matches,
            "message": "No explicit screening rule found. Returning ROCE ranking.",
        }

    def _extract_fy(self, query: str) -> Optional[str]:
        match = re.search(r"\bfy\s*([0-9]{2})\b", query, re.IGNORECASE)
        if match:
            return f"fy{match.group(1)}"
        return None

    def _detect_metric(self, query: str) -> Optional[str]:
        for phrase, metric in sorted(METRIC_ALIASES.items(), key=lambda item: len(item[0]), reverse=True):
            if phrase in query:
                return metric
        return None

    def _parse_single_criterion(self, query: str, fallback_metric: Optional[str] = None) -> Optional[Dict[str, Any]]:
        metric = self._detect_metric(query) or fallback_metric
        if not metric:
            return None

        trend_match = re.search(r"(improving|deteriorating|stable)\s+trend|trend\s+(improving|deteriorating|stable)|\b(improving|deteriorating|stable)\b", query)
        if trend_match:
            direction = trend_match.group(1) or trend_match.group(2) or trend_match.group(3)
            return {"metric": metric, "op": "trend", "direction": direction}

        between_match = re.search(r"between\s+(-?\d+(?:\.\d+)?)\s+and\s+(-?\d+(?:\.\d+)?)", query)
        if between_match:
            return {
                "metric": metric,
                "op": "between",
                "low": float(between_match.group(1)),
                "high": float(between_match.group(2)),
            }

        positive_negative = re.search(r"\b(positive|negative)\b", query)
        of_match = re.search(r"(\d+)\s*of\s*(\d+)\s*years?", query)
        count = _extract_year_count(query)
        if positive_negative:
            sign = positive_negative.group(1)
            if of_match:
                return {
                    "metric": metric,
                    "op": "positive_in" if sign == "positive" else "negative_in",
                    "n": int(of_match.group(1)),
                    "of": int(of_match.group(2)),
                }
            if count:
                return {
                    "metric": metric,
                    "op": "positive_in" if sign == "positive" else "negative_in",
                    "n": count,
                    "of": len(VALID_FYS),
                }
            return {
                "metric": metric,
                "op": ">" if sign == "positive" else "<",
                "value": 0.0,
            }

        comparison_match = re.search(r"(>=|<=|==|!=|>|<)\s*(-?\d+(?:\.\d+)?)", query)
        if comparison_match:
            op = comparison_match.group(1)
            value = float(comparison_match.group(2))
            if metric not in {"revenue_cagr_3y", "pat_cagr_3y"} and count:
                return {
                    "metric": metric,
                    "op": "years_above" if op in {">", ">="} else "years_below",
                    "value": value,
                    "n": count,
                    "of": len(VALID_FYS),
                }
            return {"metric": metric, "op": op, "value": value}

        return None

    def _screen_by_tier(self, tier: int, fy: str) -> List[Dict[str, Any]]:
        matches: List[Dict[str, Any]] = []
        for company in self.config.valid_companies:
            tier_context = self.tier_snapshot.get(company, {})
            if tier_context.get("suggested_tier") != tier:
                continue
            metrics = self.lookup.get_all_metrics_for_fy(company, fy)
            multi_year = self.lookup.get_metrics_all_years(company).get("multi_year", {})
            matches.append({
                "company": company,
                "tier": tier,
                "matched_criteria": {
                    "revenue_cagr_3y": multi_year.get("revenue_cagr_3y"),
                    "pat_cagr_3y": multi_year.get("pat_cagr_3y"),
                    "roce": metrics.get("roce"),
                    "roe": metrics.get("roe"),
                },
                "fy25_metrics": self.lookup.get_all_metrics_for_fy(company, "fy25"),
                "fy_metrics": metrics,
                "multi_year": multi_year,
            })
        return matches

    def _parse_screening_request(self, query: str) -> Optional[Dict[str, Any]]:
        tier_match = re.search(r"\btier\s*([123])\b", query)
        if tier_match and any(word in query for word in ["compounder", "growth stock", "growth stocks", "scaler", "scalers", "show", "find", "list"]):
            return {"type": "tier_bucket", "tier": int(tier_match.group(1))}
        if "compounder" in query or "compounders" in query:
            return {"type": "tier_bucket", "tier": 1}
        if "growth stock" in query or "growth stocks" in query:
            return {"type": "tier_bucket", "tier": 2}
        if "scaler" in query or "scalers" in query:
            return {"type": "tier_bucket", "tier": 3}

        if "between" not in query:
            logic_match = re.search(r"\s(or|and)\s", query)
            if logic_match:
                logic = logic_match.group(1).upper()
                parts = re.split(r"\s+(?:or|and)\s+", query)
                criteria = []
                last_metric: Optional[str] = None
                for part in parts:
                    criterion = self._parse_single_criterion(part, fallback_metric=last_metric)
                    if criterion is None:
                        continue
                    criteria.append(criterion)
                    last_metric = criterion["metric"]
                if len(criteria) >= 2:
                    return {"type": "multi", "criteria": criteria, "logic": logic}
                if len(criteria) == 1:
                    return {"type": "single", "criterion": criteria[0]}

        criterion = self._parse_single_criterion(query)
        if criterion is not None:
            return {"type": "single", "criterion": criterion}

        return None


if __name__ == "__main__":
    module = ScreeningModule()
    print(module.run({"query": "Companies with ROCE > 18%"}))
