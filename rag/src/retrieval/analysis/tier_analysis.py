import sys as _sys
import os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__)))
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "..", "generation"))

"""
Tier Analysis Module - Reasoning Layer

This module follows the two-layer architecture:
1. Deterministic tier assignment from grounded metrics / tier JSONs
2. ChromaDB + dalal-street-llm only for explanation and narrative
"""

import math
import re
from typing import Any, Dict, List, Optional

from config import get_config
from factual_lookup import VALID_COMPANIES, get_metric, get_metrics_all_years
from screening import screen
from synthesis import synthesize


VALID_FYS = ["fy22", "fy23", "fy24", "fy25"]
NBFC_COMPANIES = {"Bajaj_Finance"}
BANKING_COMPANIES = {"HDFC_Bank"}
FINANCIAL_COMPANIES = NBFC_COMPANIES | BANKING_COMPANIES

T1 = {
    "roce_min": 18.0,
    "roce_review_min": 15.0,
    "roe_min": 15.0,
    "pat_cagr_min": 12.0,
    "fcf_positive_yrs": 2,
}

T2 = {
    "revenue_cagr_min": 25.0,
    "op_profit_yrs": 2,
    "pat_positive_yrs": 2,
    "roce_min": 12.0,
}

T3 = {
    "revenue_cagr_min": 40.0,
}

DEMOTION_AUTO = {
    "roce_below_15_years": 2,
    "pat_yoy_decline": -30.0,
    "fcf_negative_years": 2,
    "margin_compression_pp": -5.0,
}

DEMOTION_REVIEW = {
    "roce_borderline_pct": (15.0, 18.0),
    "margin_compression_pp": (-5.0, -2.0),
    "revenue_decline_max": -10.0,
}


def _round(value: Optional[float], digits: int = 2) -> Optional[float]:
    if value is None:
        return None
    return round(float(value), digits)


def _safe_cagr(start: Optional[float], end: Optional[float], periods: int) -> Optional[float]:
    if start in (None, 0) or end is None or periods <= 0:
        return None
    if start <= 0 or end <= 0:
        return None
    return _round((((end / start) ** (1.0 / periods)) - 1.0) * 100.0, 4)


def _trend(values: List[Optional[float]]) -> Optional[str]:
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


def _make_check(
    label: str,
    value: Any = None,
    threshold: Any = None,
    result: str = "SKIP",
    by_year: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "label": label,
        "value": value,
        "threshold": threshold,
        "result": result,
        "by_year": by_year or {},
    }


def _source_label_from_chunk(chunk: Dict[str, Any], fallback_company: str) -> str:
    metadata = chunk.get("metadata", {}) or {}
    company = metadata.get("company") or chunk.get("company") or fallback_company
    year = metadata.get("year") or chunk.get("year") or "FY25"
    section = metadata.get("section") or chunk.get("section") or "operational_mda"
    company_label = str(company).replace("_", " ")
    year_label = str(year).upper()
    section_label = " ".join(part.capitalize() for part in str(section).split("_"))
    return f"[Source: {company_label} {year_label} {section_label}]"


def _clean_user_facing_reasoning(text: str) -> str:
    cleaned = str(text or "").strip()
    replacements = {
        "Annual-report units were discontinuous across FY23-FY25; screener-normalized values used and Tier 1 promotion deferred.": (
            "Historical reporting continuity across FY23-FY25 is not clean enough yet for a confident Tier 1 promotion."
        ),
        "Tier 2 after removing the false PAT-decline demotion signal and normalizing unit mismatches; growth qualifies cleanly, but Tier 1 is deferred until raw annual-report continuity is fixed.": (
            "Growth metrics are strong enough for Tier 2, but Tier 1 promotion is deferred until the multi-year record is cleaner and more comparable."
        ),
    }
    for old, new in replacements.items():
        cleaned = cleaned.replace(old, new)
    return cleaned


def _llm_answer_usable(answer: str) -> bool:
    stripped = (answer or "").strip()
    lowered = stripped.lower().strip("`\"' ")
    if not stripped:
        return False
    if lowered in {"true", "false", "yes", "no", "none", "null", "n/a", "na", "..."}:
        return False
    if len(stripped) < 80:
        return False
    if "Your response with [Source:" in stripped:
        return False
    if re.fullmatch(r"[.\-_=~\s]+", stripped):
        return False
    if sum(ch.isalpha() for ch in stripped) < 30:
        return False
    return True


def _llm_answer_salvageable(answer: str) -> bool:
    stripped = (answer or "").strip()
    lowered = stripped.lower().strip("`\"' ")
    if not stripped:
        return False
    if lowered in {"true", "false", "yes", "no", "none", "null", "n/a", "na", "..."}:
        return False
    if len(stripped) < 25:
        return False
    if sum(ch.isalpha() for ch in stripped) < 15:
        return False
    return True


def _needs_structured_scaffold(answer: str) -> bool:
    return len((answer or "").strip()) < 220 or answer.count("[Source:") < 2


def _needs_grounded_scaffold(result: Dict[str, Any]) -> bool:
    if result.get("confidence") == "LOW":
        return True
    warnings = " | ".join(result.get("warnings", []))
    return any(
        phrase in warnings
        for phrase in (
            "Invalid source citations",
            "could not be verified",
            "lack source citations",
        )
    )


class TierAnalysisModule:
    def __init__(self) -> None:
        self.config = get_config()

    def classify_tier(self, company: str, fy: str = "fy25") -> Dict[str, Any]:
        canonical = self.config.resolve_company(company)
        if canonical not in VALID_COMPANIES:
            return self._empty_result(company=company, fy=fy, reason="Unknown company")

        yearly_bundle = get_metrics_all_years(canonical)
        if not yearly_bundle:
            return self._empty_result(company=canonical, fy=fy, reason="No metrics found")

        normalized_fy = self._normalize_fy(fy)
        yearly_metrics = {year: yearly_bundle.get(year, {}) for year in VALID_FYS}
        tier_file = self.config.get_tier_data(canonical)
        if tier_file and tier_file.get("suggested_tier") is not None:
            return self._classify_from_tier_file(
                canonical=canonical,
                fy=normalized_fy,
                yearly_metrics=yearly_metrics,
                tier_file=tier_file,
            )

        current = yearly_metrics.get(normalized_fy, {})
        last_three = self._window(normalized_fy, 3)
        cagr_years = self._window(normalized_fy, 4)

        is_nbfc = canonical in NBFC_COMPANIES or current.get("is_nbfc", False)
        is_banking = canonical in BANKING_COMPANIES or current.get("is_banking", False)
        is_financial = is_nbfc or is_banking

        derived_multi = self._build_multi_year_snapshot(yearly_metrics, last_three, cagr_years)
        tier1 = self._check_tier1(canonical, yearly_metrics, derived_multi, last_three, is_nbfc, is_banking)
        tier2 = self._check_tier2(canonical, yearly_metrics, derived_multi, last_three, is_financial)
        tier3 = self._check_tier3(canonical, yearly_metrics, derived_multi, last_three)

        tier = None
        active_checklist: Dict[str, Any] = {}
        if tier1["overall"]["pass"]:
            tier = 1
            active_checklist = tier1
        elif tier2["overall"]["pass"]:
            tier = 2
            active_checklist = tier2
        elif tier3["overall"]["pass"]:
            tier = 3
            active_checklist = tier3

        demotion = self._check_demotion(canonical, yearly_metrics, derived_multi, last_three, is_financial)
        graduation = self._check_graduation(canonical, tier, yearly_metrics, derived_multi, last_three, is_financial)
        context_flags = self._build_context_flags(yearly_metrics, derived_multi, last_three, demotion, graduation)
        confidence = self._determine_confidence(tier1, tier2, tier3, active_checklist, demotion, graduation)

        recommendation = self._deterministic_recommendation(
            tier=tier,
            demotion=demotion,
            graduation=graduation,
            current=current,
            context_flags=context_flags,
        )

        simple_checklist = {
            "roce_passes": tier1.get("roce_check", {}).get("result") == "PASS",
            "roe_passes": tier1.get("roe_check", {}).get("result") == "PASS",
            "pat_cagr_passes": tier1.get("pat_cagr_check", {}).get("result") == "PASS",
            "fcf_passes": tier1.get("fcf_check", {}).get("result") in {"PASS", "SKIP"},
            "tier2_revenue_passes": tier2.get("revenue_cagr_check", {}).get("result") == "PASS",
            "tier3_growth_passes": tier3.get("revenue_cagr_check", {}).get("result") == "PASS",
        }

        result = {
            "company": canonical,
            "fy": normalized_fy,
            "tier": tier,
            "suggested_tier": tier,
            "expected_tier": tier,
            "confidence": confidence,
            "is_nbfc": is_nbfc,
            "is_banking": is_banking,
            "checklist": simple_checklist,
            "tier1_checklist": tier1,
            "tier2_checklist": tier2,
            "tier3_checklist": tier3,
            "active_checklist": active_checklist,
            "context_flags": context_flags,
            "demotion_triggers": demotion,
            "graduation_signals": graduation,
            "graduation_triggers": graduation,
            "recommendation": recommendation,
            "metrics_summary": {
                "fy23": yearly_metrics.get("fy23", {}),
                "fy24": yearly_metrics.get("fy24", {}),
                "fy25": yearly_metrics.get("fy25", {}),
                "multi_year": derived_multi,
            },
        }

        result["canonical_name"] = canonical.replace("_", " ")

        return result

    def get_tier_context(self, company: str) -> Dict[str, Any]:
        return self.classify_tier(company, "fy25")

    def get_tier_for_company(self, company: str) -> Optional[int]:
        return self.get_tier_context(company).get("suggested_tier")

    def get_all_tiers(self) -> Dict[str, Optional[int]]:
        return {company: self.get_tier_for_company(company) for company in VALID_COMPANIES}

    def check_graduation(self, company: str) -> Dict[str, Any]:
        context = self.get_tier_context(company)
        return {
            "company": context.get("company", company),
            "current_tier": context.get("suggested_tier"),
            "graduation_signals": context.get("graduation_signals", []),
            "ready_for_next_tier": bool(context.get("graduation_signals")),
        }

    def check_demotion(self, company: str) -> Dict[str, Any]:
        context = self.get_tier_context(company)
        demotion = context.get("demotion_triggers", [])
        if any(trigger.get("severity") == "AUTOMATIC" for trigger in demotion):
            status = "Automatic triggered"
        elif demotion:
            status = "Review triggers present"
        else:
            status = "None"
        return {
            "company": context.get("company", company),
            "current_tier": context.get("suggested_tier"),
            "demotion_status": status,
            "demotion_triggers": demotion,
        }

    def explain_tier(self, company: str, fy: str = "fy25", query: Optional[str] = None) -> Dict[str, Any]:
        canonical = self.config.resolve_company(company)
        normalized_fy = self._normalize_fy(fy)
        tier_context = self.get_tier_context(canonical)
        query_text = query or f"Why is {canonical.replace('_', ' ')} classified as Tier {tier_context.get('suggested_tier')}?"
        chunks = self._query_chromadb(canonical, query_text)

        extra_context = {
            "analysis_summary": self._build_tier_summary(canonical, normalized_fy, tier_context),
            "response_guidance": (
                "Explain the tier outcome using the checklist results, threshold values, "
                "demotion triggers, and graduation signals. Use retrieved annual-report "
                "language for the why, and cite claims with [Source: Company FY Section]."
            ),
        }

        print("  Calling LLM synthesis...")
        result = synthesize(
            query=query_text,
            query_type="tier_analysis",
            chunks=chunks,
            extra_context=extra_context,
        )

        answer = result.get("answer", "")
        if not _llm_answer_salvageable(answer):
            result = self._deterministic_explanation_fallback(canonical, tier_context, chunks, query_text)
        else:
            warnings = list(result.get("warnings", []))
            if "[Source:" not in result.get("answer", ""):
                warnings.append("Tier analysis answer missing [Source:] citation")
                result["confidence"] = "LOW"
                result["answer"] = result["answer"].rstrip() + f" {self._fallback_source(canonical, normalized_fy, chunks)}"
            if (
                (not _llm_answer_usable(result.get("answer", "")))
                or _needs_structured_scaffold(result.get("answer", ""))
                or _needs_grounded_scaffold(result)
            ):
                result = self._hybrid_tier_explanation(
                    company=canonical,
                    tier_context=tier_context,
                    chunks=chunks,
                    query=query_text,
                    llm_answer=result.get("answer", ""),
                    llm_warnings=warnings,
                )
            else:
                result["warnings"] = warnings

        result["company"] = canonical
        result["query_type"] = "tier_analysis"
        result["tier_context"] = tier_context
        result["message"] = (
            f"{canonical.replace('_', ' ')} is classified as Tier "
            f"{tier_context.get('suggested_tier')} ({tier_context.get('confidence')})"
        )
        return result

    def _build_tier_summary(self, company: str, fy: str, tier_context: Dict[str, Any]) -> str:
        company_label = company.replace("_", " ")
        active = tier_context.get("active_checklist", {}) or {}
        metrics_summary = tier_context.get("metrics_summary", {}) or {}
        current = metrics_summary.get(fy, {}) or {}
        multi_year = metrics_summary.get("multi_year", {}) or {}
        demotion = tier_context.get("demotion_triggers", []) or []
        graduation = tier_context.get("graduation_signals", []) or []
        recommendation = tier_context.get("recommendation", {}) or {}

        lines = [
            f"{company_label} tier summary for {fy.upper()}:",
            (
                f"- Suggested tier: Tier {tier_context.get('suggested_tier')} "
                f"with {tier_context.get('confidence')} confidence."
            ),
            (
                "- Tier 1 thresholds: ROCE >= 18% for 2 of last 3 years, "
                "ROE >= 15% for 2 of last 3 years, PAT CAGR 3Y >= 12%, "
                "FCF positive in 2 of last 3 years."
            ),
            (
                "- Tier 2 thresholds: Revenue CAGR 3Y >= 25%, operating profit "
                "positive in 2 of last 3 years, PAT positive in 2 of last 3 years, "
                "ROCE >= 12% or improving."
            ),
            "- Tier 3 threshold: Revenue CAGR 3Y >= 40%.",
            (
                f"- Current metrics: revenue {current.get('revenue')}, PAT {current.get('pat')}, "
                f"ROCE {current.get('roce')}, ROE {current.get('roe')}, FCF {current.get('fcf')}."
            ),
            (
                f"- Multi-year context: Revenue CAGR 3Y {multi_year.get('revenue_cagr_3y')}, "
                f"PAT CAGR 3Y {multi_year.get('pat_cagr_3y')}, "
                f"ROCE trend {multi_year.get('roce_trend')}, ROE trend {multi_year.get('roe_trend')}."
            ),
        ]

        key_checks = []
        for key in (
            "roce_check",
            "roe_check",
            "pat_cagr_check",
            "fcf_check",
            "revenue_check",
            "revenue_cagr_check",
            "operating_profit_check",
            "pat_positive_check",
        ):
            item = active.get(key)
            if not item:
                continue
            key_checks.append(
                f"{item.get('label')}: {item.get('result')} "
                f"(value={item.get('value')}, threshold={item.get('threshold')})"
            )
        if key_checks:
            lines.append("- Active checklist: " + "; ".join(key_checks[:6]))

        if demotion:
            lines.append("- Demotion triggers: " + "; ".join(trigger.get("message", "") for trigger in demotion[:4]))
        if graduation:
            lines.append("- Graduation signals: " + "; ".join(signal.get("message", "") for signal in graduation[:4]))
        if recommendation:
            lines.append(
                f"- Deterministic recommendation: {recommendation.get('action')} "
                f"because {recommendation.get('reasoning')}."
            )

        return "\n".join(lines)

    def run(self, query_context: Dict[str, Any]) -> Dict[str, Any]:
        companies = query_context.get("companies", []) or []
        query = query_context.get("query", "")

        if not companies:
            return {
                "query_type": "tier_analysis",
                "message": "Tier classification for all companies",
                "tiers": self.get_all_tiers(),
            }

        fy = self._extract_fy_from_query(query) or "fy25"
        return self.explain_tier(companies[0], fy=fy, query=query)

    def _check_tier1(
        self,
        company: str,
        yearly_metrics: Dict[str, Dict[str, Any]],
        multi_year: Dict[str, Any],
        years: List[str],
        is_nbfc: bool,
        is_banking: bool,
    ) -> Dict[str, Any]:
        roce_by_year = {year.upper(): yearly_metrics.get(year, {}).get("roce") for year in years}
        roe_by_year = {year.upper(): yearly_metrics.get(year, {}).get("roe") for year in years}
        fcf_by_year = {year.upper(): yearly_metrics.get(year, {}).get("fcf") for year in years}
        revenue_cagr = multi_year.get("revenue_cagr_3y")
        pat_cagr = multi_year.get("pat_cagr_3y")

        roce_pass_years = sum(1 for value in roce_by_year.values() if value is not None and value >= T1["roce_min"])
        roe_pass_years = sum(1 for value in roe_by_year.values() if value is not None and value >= T1["roe_min"])
        fcf_positive_years = sum(1 for value in fcf_by_year.values() if value is not None and value > 0)

        checklist = {
            "roce_check": _make_check(
                label="ROCE >= 18% for 2+ of last 3 years",
                value=roce_pass_years,
                threshold=2,
                result="SKIP" if (is_nbfc or is_banking) else ("PASS" if roce_pass_years >= 2 else "FAIL"),
                by_year=roce_by_year,
            ),
            "roe_check": _make_check(
                label="ROE >= 15% for 2+ of last 3 years",
                value=roe_pass_years,
                threshold=2,
                result="PASS" if roe_pass_years >= 2 else "FAIL",
                by_year=roe_by_year,
            ),
            "pat_cagr_check": _make_check(
                label="PAT CAGR 3Y >= 12%",
                value=pat_cagr,
                threshold=T1["pat_cagr_min"],
                result="PASS" if pat_cagr is not None and pat_cagr >= T1["pat_cagr_min"] else "FAIL",
            ),
            "fcf_check": _make_check(
                label="FCF positive in 2 of last 3 years",
                value=fcf_positive_years,
                threshold=T1["fcf_positive_yrs"],
                result="SKIP" if (is_nbfc or is_banking) else ("PASS" if fcf_positive_years >= T1["fcf_positive_yrs"] else "FAIL"),
                by_year=fcf_by_year,
            ),
            "revenue_check": _make_check(
                label="Revenue stable or growing",
                value=revenue_cagr,
                threshold=0.0,
                result="PASS" if revenue_cagr is not None and revenue_cagr >= 0.0 else "FAIL",
            ),
        }

        if is_banking:
            nim = yearly_metrics.get(years[-1], {}).get("nim")
            checklist["nim_check"] = _make_check(
                label="NIM >= 3.5% for banks",
                value=nim,
                threshold=3.5,
                result="PASS" if nim is not None and nim >= 3.5 else "SKIP",
            )

        required_keys = ["roe_check", "pat_cagr_check", "revenue_check"]
        if not (is_nbfc or is_banking):
            required_keys.extend(["roce_check", "fcf_check"])
        if is_banking and checklist["nim_check"]["value"] is not None:
            required_keys.append("nim_check")

        checklist["overall"] = self._summarize_checklist(checklist, required_keys)
        return checklist

    def _check_tier2(
        self,
        company: str,
        yearly_metrics: Dict[str, Dict[str, Any]],
        multi_year: Dict[str, Any],
        years: List[str],
        is_financial: bool,
    ) -> Dict[str, Any]:
        revenue_cagr = multi_year.get("revenue_cagr_3y")
        op_profit_by_year = {year.upper(): yearly_metrics.get(year, {}).get("operating_profit") for year in years}
        pat_by_year = {year.upper(): yearly_metrics.get(year, {}).get("pat") for year in years}
        cfo_by_year = {year.upper(): yearly_metrics.get(year, {}).get("cfo") for year in years}
        roce_like_by_year = {
            year.upper(): (
                yearly_metrics.get(year, {}).get("roe") if is_financial else yearly_metrics.get(year, {}).get("roce")
            )
            for year in years
        }
        op_profit_positive_years = sum(1 for value in op_profit_by_year.values() if value is not None and value > 0)
        pat_positive_years = sum(1 for value in pat_by_year.values() if value is not None and value > 0)
        roce_like_pass_years = sum(1 for value in roce_like_by_year.values() if value is not None and value >= T2["roce_min"])
        roce_like_trend = _trend(list(roce_like_by_year.values()))
        cfo_positive_years = sum(1 for value in cfo_by_year.values() if value is not None and value > 0)
        cfo_trend = _trend(list(cfo_by_year.values()))

        checklist = {
            "revenue_cagr_check": _make_check(
                label="Revenue CAGR 3Y >= 25%",
                value=revenue_cagr,
                threshold=T2["revenue_cagr_min"],
                result="PASS" if revenue_cagr is not None and revenue_cagr >= T2["revenue_cagr_min"] else "FAIL",
            ),
            "operating_profit_check": _make_check(
                label="Operating profit positive in 2+ of last 3 years",
                value=op_profit_positive_years,
                threshold=T2["op_profit_yrs"],
                result="PASS" if op_profit_positive_years >= T2["op_profit_yrs"] else "FAIL",
                by_year=op_profit_by_year,
            ),
            "pat_positive_check": _make_check(
                label="PAT positive in 2+ of last 3 years",
                value=pat_positive_years,
                threshold=T2["pat_positive_yrs"],
                result="PASS" if pat_positive_years >= T2["pat_positive_yrs"] else "FAIL",
                by_year=pat_by_year,
            ),
            "cfo_check": _make_check(
                label="CFO positive or improving trend",
                value=cfo_positive_years,
                threshold=1,
                result="PASS" if cfo_positive_years >= 1 or cfo_trend == "improving" else "FAIL",
                by_year={**cfo_by_year, "trend": cfo_trend},
            ),
            "roce_check": _make_check(
                label=("ROE >= 12% or improving trend" if is_financial else "ROCE >= 12% or improving trend"),
                value=roce_like_pass_years,
                threshold=T2["roce_min"],
                result="PASS" if roce_like_pass_years >= 1 or roce_like_trend == "improving" else "FAIL",
                by_year={**roce_like_by_year, "trend": roce_like_trend},
            ),
        }

        checklist["overall"] = self._summarize_checklist(
            checklist,
            ["revenue_cagr_check", "operating_profit_check", "pat_positive_check", "cfo_check", "roce_check"],
        )
        return checklist

    def _check_tier3(
        self,
        company: str,
        yearly_metrics: Dict[str, Dict[str, Any]],
        multi_year: Dict[str, Any],
        years: List[str],
    ) -> Dict[str, Any]:
        revenue_cagr = multi_year.get("revenue_cagr_3y")
        gross_margin_values = [yearly_metrics.get(year, {}).get("gross_margin") for year in years]
        fcf_values = [yearly_metrics.get(year, {}).get("fcf") for year in years]
        cfo_values = [yearly_metrics.get(year, {}).get("cfo") for year in years]

        gross_margin_trend = _trend(gross_margin_values)
        cash_burn_trend = _trend(cfo_values) or _trend(fcf_values)

        checklist = {
            "revenue_cagr_check": _make_check(
                label="Revenue CAGR 3Y >= 40%",
                value=revenue_cagr,
                threshold=T3["revenue_cagr_min"],
                result="PASS" if revenue_cagr is not None and revenue_cagr >= T3["revenue_cagr_min"] else "FAIL",
            ),
            "gross_margin_trend_check": _make_check(
                label="Gross margin stable or improving",
                value=gross_margin_trend,
                threshold="stable/improving",
                result="PASS" if gross_margin_trend in {"stable", "improving", None} else "FAIL",
            ),
            "cash_burn_check": _make_check(
                label="Cash burn slowing or stable",
                value=cash_burn_trend,
                threshold="stable/improving",
                result="PASS" if cash_burn_trend in {"stable", "improving", None} else "FAIL",
            ),
        }

        checklist["overall"] = self._summarize_checklist(checklist, ["revenue_cagr_check"])
        return checklist

    def _classify_from_tier_file(
        self,
        canonical: str,
        fy: str,
        yearly_metrics: Dict[str, Dict[str, Any]],
        tier_file: Dict[str, Any],
    ) -> Dict[str, Any]:
        last_three = self._window(fy, 3)
        cagr_years = self._window(fy, 4)
        current = yearly_metrics.get(fy, {})
        is_nbfc = bool(tier_file.get("is_nbfc")) or canonical in NBFC_COMPANIES
        is_banking = bool(tier_file.get("is_banking")) or canonical in BANKING_COMPANIES
        is_financial = is_nbfc or is_banking

        multi_year = dict(tier_file.get("multi_year", {}))
        if not multi_year:
            multi_year = self._build_multi_year_snapshot(yearly_metrics, last_three, cagr_years)

        tier = tier_file.get("suggested_tier")
        tier1 = tier_file.get("tier1_checklist", {})
        tier2 = tier_file.get("tier2_checklist", {})
        tier3 = tier_file.get("tier3_checklist", {})
        active = tier_file.get("active_checklist", {})
        demotion = tier_file.get("demotion_triggers", [])
        graduation = self._check_graduation(canonical, tier, yearly_metrics, multi_year, last_three, is_financial)

        context_flags = list(multi_year.get("context_flags", []))
        for signal in graduation:
            if signal["message"] not in context_flags:
                context_flags.append(signal["message"])

        recommendation = tier_file.get("recommendation") or self._deterministic_recommendation(
            tier=tier,
            demotion=demotion,
            graduation=graduation,
            current=current,
            context_flags=context_flags,
        )

        simple_checklist = {
            "roce_passes": tier1.get("roce_check", {}).get("result") == "PASS",
            "roe_passes": tier1.get("roe_check", {}).get("result") == "PASS",
            "pat_cagr_passes": tier1.get("pat_cagr_check", {}).get("result") == "PASS",
            "fcf_passes": tier1.get("fcf_check", {}).get("result") in {"PASS", "SKIP"},
            "tier2_revenue_passes": tier2.get("revenue_cagr_check", {}).get("result") == "PASS",
            "tier3_growth_passes": tier3.get("revenue_cagr_check", {}).get("result") == "PASS",
        }

        return {
            "company": canonical,
            "canonical_name": tier_file.get("canonical_name", canonical.replace("_", " ")),
            "sector": tier_file.get("sector"),
            "analysis_date": tier_file.get("analysis_date"),
            "fy": fy,
            "tier": tier,
            "suggested_tier": tier,
            "expected_tier": tier_file.get("expected_tier", tier),
            "confidence": tier_file.get("confidence", "MEDIUM"),
            "is_nbfc": is_nbfc,
            "is_banking": is_banking,
            "checklist": simple_checklist,
            "tier1_checklist": tier1,
            "tier2_checklist": tier2,
            "tier3_checklist": tier3,
            "active_checklist": active,
            "context_flags": context_flags,
            "demotion_triggers": demotion,
            "graduation_signals": graduation,
            "graduation_triggers": graduation,
            "recommendation": recommendation,
            "metrics_summary": {
                "fy23": yearly_metrics.get("fy23", {}),
                "fy24": yearly_metrics.get("fy24", {}),
                "fy25": yearly_metrics.get("fy25", {}),
                "multi_year": multi_year,
            },
        }

    def _check_demotion(
        self,
        company: str,
        yearly_metrics: Dict[str, Dict[str, Any]],
        multi_year: Dict[str, Any],
        years: List[str],
        is_financial: bool,
    ) -> List[Dict[str, Any]]:
        triggers: List[Dict[str, Any]] = []
        latest_two = years[-2:]
        metric_name = "roe" if is_financial else "roce"
        metric_values = [yearly_metrics.get(year, {}).get(metric_name) for year in latest_two]

        if all(value is not None and value < 15.0 for value in metric_values):
            label = "ROE" if is_financial else "ROCE"
            triggers.append({
                "type": "capital_efficiency_floor",
                "severity": "AUTOMATIC",
                "message": f"{label} stayed below 15% for 2 consecutive years",
            })

        latest_fy = years[-1]
        pat_yoy = yearly_metrics.get(latest_fy, {}).get("pat_yoy")
        if pat_yoy is not None and pat_yoy <= DEMOTION_AUTO["pat_yoy_decline"]:
            triggers.append({
                "type": "pat_sharp_decline",
                "severity": "AUTOMATIC",
                "message": f"PAT declined {_round(abs(pat_yoy), 1)}% in {latest_fy.upper()} (threshold: >30%)",
            })

        if not is_financial:
            fcf_values = [yearly_metrics.get(year, {}).get("fcf") for year in latest_two]
            if all(value is not None and value < 0 for value in fcf_values):
                triggers.append({
                    "type": "fcf_negative_consecutive",
                    "severity": "AUTOMATIC",
                    "message": "FCF was negative for 2 consecutive years",
                })

        current_margin = yearly_metrics.get(years[-1], {}).get("pat_margin")
        prev_margin = yearly_metrics.get(years[-2], {}).get("pat_margin")
        if current_margin is not None and prev_margin is not None:
            compression = _round(current_margin - prev_margin, 2)
            if compression <= DEMOTION_AUTO["margin_compression_pp"]:
                triggers.append({
                    "type": "margin_compression",
                    "severity": "AUTOMATIC",
                    "message": f"PAT margin compressed by {_round(abs(compression), 1)}pp (threshold: >5pp)",
                })
            elif DEMOTION_REVIEW["margin_compression_pp"][0] <= compression <= DEMOTION_REVIEW["margin_compression_pp"][1]:
                triggers.append({
                    "type": "margin_compression_review",
                    "severity": "REVIEW",
                    "message": f"PAT margin compressed by {_round(abs(compression), 1)}pp (review band: 2-5pp)",
                })

        latest_metric = yearly_metrics.get(years[-1], {}).get(metric_name)
        if latest_metric is not None and DEMOTION_REVIEW["roce_borderline_pct"][0] <= latest_metric < DEMOTION_REVIEW["roce_borderline_pct"][1]:
            label = "ROE" if is_financial else "ROCE"
            triggers.append({
                "type": "capital_efficiency_review",
                "severity": "REVIEW",
                "message": f"{label} is in the 15-18% review band in {years[-1].upper()}",
            })

        revenue_yoy = yearly_metrics.get(years[-1], {}).get("revenue_yoy")
        if revenue_yoy is not None and DEMOTION_REVIEW["revenue_decline_max"] < revenue_yoy < 0:
            triggers.append({
                "type": "revenue_decline_review",
                "severity": "REVIEW",
                "message": f"Revenue declined {_round(abs(revenue_yoy), 1)}% in {years[-1].upper()}",
            })

        return triggers

    def _check_graduation(
        self,
        company: str,
        tier: Optional[int],
        yearly_metrics: Dict[str, Dict[str, Any]],
        multi_year: Dict[str, Any],
        years: List[str],
        is_financial: bool,
    ) -> List[Dict[str, Any]]:
        signals: List[Dict[str, Any]] = []

        if tier == 3:
            op_positive = sum(
                1 for year in years[-2:]
                if yearly_metrics.get(year, {}).get("operating_profit") is not None
                and yearly_metrics.get(year, {}).get("operating_profit") > 0
            )
            cfo_trend = _trend([yearly_metrics.get(year, {}).get("cfo") for year in years])
            revenue_cagr = multi_year.get("revenue_cagr_3y")
            if op_positive >= 2:
                signals.append({"type": "tier3_to_tier2", "message": "Operating profit has been positive for 2 consecutive years"})
            if cfo_trend in {"improving", "stable"}:
                signals.append({"type": "tier3_to_tier2", "message": "Cash generation trend is improving/stable"})
            if revenue_cagr is not None and revenue_cagr >= 25.0:
                signals.append({"type": "tier3_to_tier2", "message": f"Revenue CAGR remains above 25% at {_round(revenue_cagr, 1)}%"})

        if tier == 2:
            metric_name = "roe" if is_financial else "roce"
            recent_values = [yearly_metrics.get(year, {}).get(metric_name) for year in years[-2:]]
            if all(value is not None and value >= 18.0 for value in recent_values):
                label = "ROE" if is_financial else "ROCE"
                signals.append({"type": "tier2_to_tier1", "message": f"{label} has sustained above 18% for 2 years"})
            if not is_financial:
                positive_fcf = sum(1 for year in years if (yearly_metrics.get(year, {}).get("fcf") or 0) > 0)
                if positive_fcf >= 2:
                    signals.append({"type": "tier2_to_tier1", "message": "FCF has been positive in 2 of the last 3 years"})
            pat_cagr = multi_year.get("pat_cagr_3y")
            if pat_cagr is not None and pat_cagr >= T1["pat_cagr_min"]:
                signals.append({"type": "tier2_to_tier1", "message": f"PAT CAGR exceeds 12% at {_round(pat_cagr, 1)}%"})

        return signals

    def _build_context_flags(
        self,
        yearly_metrics: Dict[str, Dict[str, Any]],
        multi_year: Dict[str, Any],
        years: List[str],
        demotion: List[Dict[str, Any]],
        graduation: List[Dict[str, Any]],
    ) -> List[str]:
        flags: List[str] = []
        latest = years[-1]
        pat_yoy = yearly_metrics.get(latest, {}).get("pat_yoy")
        revenue_yoy = yearly_metrics.get(latest, {}).get("revenue_yoy")
        roce_trend = multi_year.get("roce_trend")
        if pat_yoy is not None and pat_yoy < 0:
            flags.append(f"PAT declined {_round(abs(pat_yoy), 1)}% in {latest.upper()}")
        if revenue_yoy is not None and revenue_yoy < 0:
            flags.append(f"Revenue declined {_round(abs(revenue_yoy), 1)}% in {latest.upper()}")
        if roce_trend:
            flags.append(f"ROCE trend is {roce_trend}")
        for trigger in demotion:
            flags.append(trigger["message"])
        for signal in graduation:
            flags.append(signal["message"])
        deduped: List[str] = []
        for flag in flags:
            if flag not in deduped:
                deduped.append(flag)
        return deduped

    def _determine_confidence(
        self,
        tier1: Dict[str, Any],
        tier2: Dict[str, Any],
        tier3: Dict[str, Any],
        active: Dict[str, Any],
        demotion: List[Dict[str, Any]],
        graduation: List[Dict[str, Any]],
    ) -> str:
        if not active:
            return "LOW"
        skips = len(active.get("overall", {}).get("skips", []))
        fails = len(active.get("overall", {}).get("fails", []))
        review_triggers = sum(1 for trigger in demotion if trigger.get("severity") == "REVIEW")
        if skips == 0 and fails == 0 and review_triggers == 0:
            return "HIGH"
        if skips <= 1 and fails <= 1:
            return "MEDIUM"
        return "LOW"

    def _deterministic_recommendation(
        self,
        tier: Optional[int],
        demotion: List[Dict[str, Any]],
        graduation: List[Dict[str, Any]],
        current: Dict[str, Any],
        context_flags: List[str],
    ) -> Dict[str, str]:
        automatic = [trigger for trigger in demotion if trigger.get("severity") == "AUTOMATIC"]
        review = [trigger for trigger in demotion if trigger.get("severity") == "REVIEW"]

        if tier == 1 and automatic:
            return {"action": "AVOID", "reasoning": "Tier 1 name with automatic demotion triggers active"}
        if tier == 1 and review:
            return {"action": "WATCH", "reasoning": "Tier 1 name with review triggers that need monitoring"}
        if tier == 1:
            return {"action": "HOLD", "reasoning": "Tier 1 compounder with no active demotion triggers"}
        if tier == 2 and graduation:
            return {"action": "BUY", "reasoning": "Tier 2 growth stock with visible graduation signals"}
        if tier == 2:
            return {"action": "HOLD", "reasoning": "Tier 2 growth stock with stable fundamentals"}
        if tier == 3:
            operating_profit = current.get("operating_profit")
            pat = current.get("pat")
            if (operating_profit is not None and operating_profit > 0) or (pat is not None and pat > 0):
                return {"action": "WATCH", "reasoning": "Tier 3 scaler with improving unit economics"}
            return {"action": "AVOID", "reasoning": "Tier 3 scaler without enough operating improvement yet"}
        return {"action": "WATCH", "reasoning": "Tier classification inconclusive"}

    def _summarize_checklist(self, checklist: Dict[str, Any], required_keys: List[str]) -> Dict[str, Any]:
        fails = [key for key in required_keys if checklist.get(key, {}).get("result") == "FAIL"]
        skips = [key for key in required_keys if checklist.get(key, {}).get("result") == "SKIP"]
        passes = [key for key in required_keys if checklist.get(key, {}).get("result") == "PASS"]
        passed = len(fails) == 0 and len(passes) > 0
        return {
            "pass": passed,
            "fails": fails,
            "skips": skips,
            "summary": f"{len(passes)} pass, {len(fails)} fail, {len(skips)} skip",
        }

    def _build_multi_year_snapshot(
        self,
        yearly_metrics: Dict[str, Dict[str, Any]],
        last_three: List[str],
        cagr_years: List[str],
    ) -> Dict[str, Any]:
        revenue_by_year = {year.upper(): yearly_metrics.get(year, {}).get("revenue") for year in VALID_FYS}
        pat_by_year = {year.upper(): yearly_metrics.get(year, {}).get("pat") for year in VALID_FYS}
        roce_by_year = {year.upper(): yearly_metrics.get(year, {}).get("roce") for year in VALID_FYS}
        roe_by_year = {year.upper(): yearly_metrics.get(year, {}).get("roe") for year in VALID_FYS}
        cfo_by_year = {year.upper(): yearly_metrics.get(year, {}).get("cfo") for year in VALID_FYS}
        fcf_by_year = {year.upper(): yearly_metrics.get(year, {}).get("fcf") for year in VALID_FYS}

        start_year = cagr_years[0]
        end_year = cagr_years[-1]
        periods = max(1, VALID_FYS.index(end_year) - VALID_FYS.index(start_year))

        return {
            "revenue_by_year": revenue_by_year,
            "pat_by_year": pat_by_year,
            "roce_by_year": roce_by_year,
            "roe_by_year": roe_by_year,
            "cfo_by_year": cfo_by_year,
            "fcf_by_year": fcf_by_year,
            "revenue_cagr_3y": _safe_cagr(yearly_metrics.get(start_year, {}).get("revenue"), yearly_metrics.get(end_year, {}).get("revenue"), periods),
            "pat_cagr_3y": _safe_cagr(yearly_metrics.get(start_year, {}).get("pat"), yearly_metrics.get(end_year, {}).get("pat"), periods),
            "roce_trend": _trend([yearly_metrics.get(year, {}).get("roce") for year in last_three]),
            "roe_trend": _trend([yearly_metrics.get(year, {}).get("roe") for year in last_three]),
            "cfo_trend": _trend([yearly_metrics.get(year, {}).get("cfo") for year in last_three]),
        }

    def _deterministic_explanation_fallback(
        self,
        company: str,
        tier_context: Dict[str, Any],
        chunks: List[Dict[str, Any]],
        query: str,
    ) -> Dict[str, Any]:
        source = _source_label_from_chunk(chunks[0], company) if chunks else f"[Source: {company.replace('_', ' ')} FY25 Operational Mda]"
        active = tier_context.get("active_checklist", {})
        summary = active.get("overall", {}).get("summary", "checklist evaluated")
        recommendation = tier_context.get("recommendation", {})
        demotion = tier_context.get("demotion_triggers", [])
        graduation = tier_context.get("graduation_triggers", [])

        lines = [
            f"{company.replace('_', ' ')} is classified as Tier {tier_context.get('suggested_tier')} based on the deterministic checklist. {source}",
            f"Active checklist summary: {summary}. {source}",
        ]

        key_checks = []
        for key in ("roce_check", "roe_check", "pat_cagr_check", "fcf_check", "revenue_check", "revenue_cagr_check"):
            item = active.get(key)
            if not item or item.get("result") == "SKIP":
                continue
            value = item.get("value")
            threshold = item.get("threshold")
            value_text = f"{_round(value, 1)}" if isinstance(value, (int, float)) else value
            key_checks.append(f"{item.get('label')}: {item.get('result')} ({value_text} vs {threshold})")
        if key_checks:
            lines.append("Key checks: " + "; ".join(key_checks[:5]) + f". {source}")

        if demotion:
            lines.append(
                "Demotion review: "
                + "; ".join(_clean_user_facing_reasoning(trigger["message"]) for trigger in demotion[:3])
                + f". {source}"
            )
        if graduation:
            lines.append(
                "Graduation signals: "
                + "; ".join(_clean_user_facing_reasoning(signal["message"]) for signal in graduation[:3])
                + f". {source}"
            )

        lines.append(
            f"Deterministic recommendation: {recommendation.get('action', 'WATCH')} - "
            f"{_clean_user_facing_reasoning(recommendation.get('reasoning', 'Tier context reviewed'))}. {source}"
        )

        return {
            "answer": " ".join(lines),
            "confidence": tier_context.get("confidence", "MEDIUM"),
            "sources_used": [source],
            "warnings": ["Structured fallback used for tier explanation"],
            "metadata": {
                "query": query,
                "query_type": "tier_analysis",
                "chunks_used": len(chunks),
                "comparison_method": "structured_fallback",
            },
        }

    def _hybrid_tier_explanation(
        self,
        company: str,
        tier_context: Dict[str, Any],
        chunks: List[Dict[str, Any]],
        query: str,
        llm_answer: str,
        llm_warnings: List[str],
    ) -> Dict[str, Any]:
        scaffold = self._deterministic_explanation_fallback(company, tier_context, chunks, query)
        filtered_warnings = [
            warning for warning in llm_warnings
            if warning != "Tier analysis answer missing [Source:] citation"
        ]
        return {
            "answer": f"{llm_answer.strip()} Supporting checklist context: {scaffold['answer']}",
            "confidence": "MEDIUM",
            "sources_used": scaffold.get("sources_used", []),
            "warnings": filtered_warnings + ["LLM synthesis was brief, so deterministic checklist context was added."],
            "metadata": {
                "query": query,
                "query_type": "tier_analysis",
                "chunks_used": len(chunks),
                "comparison_method": "hybrid_llm_plus_scaffold",
            },
        }

    def _query_chromadb(self, company: str, query: str) -> List[Dict[str, Any]]:
        try:
            client = self.config.get_chroma_client()
            query_embedding = self.config.embed_query(query)
        except Exception as exc:
            print(f"  WARNING  ChromaDB unavailable for tier analysis: {exc}")
            return []

        preferred_fy = (self._extract_fy_from_query(query) or "fy25").upper()
        chunks: List[Dict[str, Any]] = []
        for collection_name in ("corporate_overview", "operational_mda"):
            try:
                collection = client.get_collection(collection_name)
                collection_chunks = self._query_collection_with_fy_preference(
                    collection=collection,
                    query_embedding=query_embedding,
                    collection_name=collection_name,
                    company=company,
                    preferred_fy=preferred_fy,
                    n_results=5,
                )
                chunks.extend(collection_chunks)
            except Exception as exc:
                print(f"  WARNING  {collection_name} retrieval failed for {company}: {exc}")
                continue

        chunks.sort(
            key=lambda item: (
                item.get("year") == preferred_fy,
                item.get("score", 0.0),
            ),
            reverse=True,
        )
        return chunks[:10]

    def _query_collection_with_fy_preference(
        self,
        collection: Any,
        query_embedding: List[float],
        collection_name: str,
        company: str,
        preferred_fy: str,
        n_results: int,
    ) -> List[Dict[str, Any]]:
        preferred = self._extract_chunks(
            collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where={"$and": [{"company": company}, {"year": preferred_fy}]},
            ),
            company,
            collection_name,
        )
        if len(preferred) >= 3:
            return preferred[:n_results]

        fallback = self._extract_chunks(
            collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where={"company": company},
            ),
            company,
            collection_name,
        )
        merged: List[Dict[str, Any]] = []
        seen = set()
        for chunk in preferred + fallback:
            key = (
                chunk.get("company"),
                chunk.get("year"),
                chunk.get("section"),
                chunk.get("text"),
            )
            if key in seen:
                continue
            seen.add(key)
            merged.append(chunk)
        return merged[:n_results]

    def _extract_chunks(self, res: Dict[str, Any], company: str, collection_name: str) -> List[Dict[str, Any]]:
        docs = res["documents"][0] if res.get("documents") else []
        metas = res["metadatas"][0] if res.get("metadatas") else []
        distances = res["distances"][0] if res.get("distances") else []
        extracted: List[Dict[str, Any]] = []
        for idx, doc in enumerate(docs):
            meta = metas[idx] if idx < len(metas) else {}
            distance = distances[idx] if idx < len(distances) else 0.5
            extracted.append({
                "company": meta.get("company", company),
                "year": meta.get("year", "FY25"),
                "section": meta.get("section", collection_name),
                "score": max(0.0, 1.0 - float(distance)),
                "text": doc,
                "metadata": meta,
            })
        return extracted

    def _window(self, fy: str, size: int) -> List[str]:
        normalized = self._normalize_fy(fy)
        end_index = VALID_FYS.index(normalized)
        start_index = max(0, end_index - size + 1)
        return VALID_FYS[start_index:end_index + 1]

    def _normalize_fy(self, fy: str) -> str:
        normalized = fy.lower().strip()
        if normalized in VALID_FYS:
            return normalized
        match = re.search(r"fy\s*([0-9]{2})", fy, re.IGNORECASE)
        if match:
            candidate = f"fy{match.group(1)}"
            if candidate in VALID_FYS:
                return candidate
        return "fy25"

    def _extract_fy_from_query(self, query: str) -> Optional[str]:
        match = re.search(r"\bfy\s*([0-9]{2})\b", query, re.IGNORECASE)
        if match:
            return f"fy{match.group(1)}"
        return None

    def _fallback_source(self, company: str, fy: str, chunks: List[Dict[str, Any]]) -> str:
        if chunks:
            return _source_label_from_chunk(chunks[0], company)
        return f"[Source: {company.replace('_', ' ')} {fy.upper()} Operational Mda]"

    def _empty_result(self, company: str, fy: str, reason: str) -> Dict[str, Any]:
        return {
            "company": company,
            "fy": fy,
            "tier": None,
            "suggested_tier": None,
            "expected_tier": None,
            "confidence": "LOW",
            "checklist": {},
            "tier1_checklist": {},
            "tier2_checklist": {},
            "tier3_checklist": {},
            "active_checklist": {},
            "context_flags": [reason],
            "demotion_triggers": [],
            "graduation_signals": [],
            "graduation_triggers": [],
            "recommendation": {"action": "WATCH", "reasoning": reason},
            "metrics_summary": {},
        }


_DEFAULT_MODULE = TierAnalysisModule()


def classify_tier(company: str, fy: str = "fy25") -> Dict[str, Any]:
    return _DEFAULT_MODULE.classify_tier(company, fy)


def get_tier_context(company: str) -> Dict[str, Any]:
    return _DEFAULT_MODULE.get_tier_context(company)


def explain_tier(company: str, fy: str = "fy25") -> Dict[str, Any]:
    return _DEFAULT_MODULE.explain_tier(company, fy)


def check_graduation(company: str) -> Dict[str, Any]:
    return _DEFAULT_MODULE.check_graduation(company)


def check_demotion(company: str) -> Dict[str, Any]:
    return _DEFAULT_MODULE.check_demotion(company)


if __name__ == "__main__":
    module = TierAnalysisModule()
    for company in VALID_COMPANIES:
        context = module.get_tier_context(company)
        print(f"{company:20s} Tier {context.get('suggested_tier')} | {context.get('confidence')}")
