import sys as _sys
import os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__)))
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "..", "generation"))

"""
Factual lookup for the grounding layer.

This module reads only structured JSON files under `data/processed/structured`
and returns exact or derived financial metrics. It never calls an LLM and never
touches ChromaDB.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


ROOT = Path(__file__).resolve().parent.parent.parent.parent
STRUCTURED_DIR = ROOT / "data" / "processed" / "structured"

VALID_COMPANIES = [
    "Asian_Paints",
    "Bajaj_Finance",
    "Berger_Paints",
    "Dixon_Technologies",
    "HDFC_Bank",
    "Kalyan_Jewellers",
    "Marico",
    "Pidilite",
    "Polycab",
    "Titan_Company",
    "Zomato",
]

VALID_FYS = ["fy22", "fy23", "fy24", "fy25"]

FY_TO_DATE = {
    "fy22": "2022-03-31",
    "fy23": "2023-03-31",
    "fy24": "2024-03-31",
    "fy25": "2025-03-31",
}

NBFC_COMPANIES = {"Bajaj_Finance"}
BANKING_COMPANIES = {"HDFC_Bank"}

SAFE_FALLBACK_METRICS = {
    "revenue",
    "pat",
    "pbt",
    "roce",
    "roe",
    "nim",
    "gnpa_ratio",
    "nnpa_ratio",
    "car",
    "credit_cost",
    "pat_margin",
    "operating_margin",
    "ebitda_margin",
    "gross_margin",
    "cfo",
    "fcf",
    "capex",
    "debt_to_equity",
    "current_ratio",
    "asset_turnover",
    "working_capital",
    "working_capital_days",
    "total_assets",
    "total_liabilities",
    "borrowings",
    "deposits",
    "loans",
    "inventory",
    "receivables",
}

TOKEN_STOPWORDS = {
    "what",
    "is",
    "was",
    "the",
    "of",
    "for",
    "in",
    "on",
    "and",
    "or",
    "to",
    "from",
    "show",
    "find",
    "give",
    "tell",
    "me",
    "please",
    "company",
    "companies",
    "stock",
    "stocks",
    "asian",
    "paints",
    "bajaj",
    "finance",
    "berger",
    "dixon",
    "technologies",
    "hdfc",
    "bank",
    "kalyan",
    "jewellers",
    "marico",
    "pidilite",
    "polycab",
    "titan",
    "zomato",
}

COMPANY_ALIASES = {
    "asian_paints": "Asian_Paints",
    "asian paints": "Asian_Paints",
    "bajaj_finance": "Bajaj_Finance",
    "bajaj finance": "Bajaj_Finance",
    "berger_paints": "Berger_Paints",
    "berger paints": "Berger_Paints",
    "dixon_technologies": "Dixon_Technologies",
    "dixon technologies": "Dixon_Technologies",
    "dixon": "Dixon_Technologies",
    "hdfc_bank": "HDFC_Bank",
    "hdfc bank": "HDFC_Bank",
    "kalyan_jewellers": "Kalyan_Jewellers",
    "kalyan jewellers": "Kalyan_Jewellers",
    "kalyan": "Kalyan_Jewellers",
    "marico": "Marico",
    "pidilite": "Pidilite",
    "polycab": "Polycab",
    "titan_company": "Titan_Company",
    "titan company": "Titan_Company",
    "titan": "Titan_Company",
    "zomato": "Zomato",
}

METRIC_ALIASES = {
    "sales": "revenue",
    "net_profit": "pat",
    "profit_after_tax": "pat",
    "profit_for_the_year": "pat",
    "return_on_equity": "roe",
    "return_on_capital_employed": "roce",
    "free_cash_flow": "fcf",
    "capital_expenditure": "capex",
    "cash_from_operating_activity": "cfo",
    "cash_from_operating_activities": "cfo",
    "cash_flow_from_operations": "cfo",
    "capital_adequacy_ratio": "car",
    "gross_npa_ratio": "gnpa_ratio",
    "net_npa_ratio": "nnpa_ratio",
    "d_e": "debt_to_equity",
    "de_ratio": "debt_to_equity",
    "debt_equity": "debt_to_equity",
    "total_equity": "equity",
    "total_equity_and_liabilities": "total_assets",
    "total_liabilities_and_equity": "total_assets",
    "capex_pct_revenue": "capex_to_revenue",
    "capex_percent_revenue": "capex_to_revenue",
}

SINGLE_YEAR_DERIVED_METRICS = {
    "roce",
    "roe",
    "pat_margin",
    "ebitda_margin",
    "operating_margin",
    "gross_margin",
    "debt_to_equity",
    "current_ratio",
    "asset_turnover",
    "fcf",
    "capex_to_revenue",
    "working_capital",
    "working_capital_days",
    "nim",
    "gnpa_ratio",
    "nnpa_ratio",
    "car",
    "credit_cost",
    "revenue_yoy",
    "pat_yoy",
}

MULTI_YEAR_METRICS = {
    "revenue_cagr_3y",
    "pat_cagr_3y",
    "roce_trend",
    "revenue_yoy_by_year",
    "pat_yoy_by_year",
    "revenue_by_year",
    "pat_by_year",
    "roce_by_year",
    "roe_by_year",
    "cfo_by_year",
    "fcf_by_year",
}

SCREENER_SECTION_MAP = {
    "PROFIT_AND_LOSS": {
        "revenue": "Sales",
        "pat": "Net profit",
        "pbt": "Profit before tax",
        "tax": "Tax",
        "depreciation": "Depreciation",
        "interest": "Interest",
        "other_income": "Other Income",
        "employee_cost": "Employee Cost",
        "raw_material_cost": "Raw Material Cost",
        "change_in_inventory": "Change in Inventory",
        "power_and_fuel": "Power and Fuel",
        "other_mfr_exp": "Other Mfr. Exp",
        "selling_and_admin": "Selling and admin",
        "other_expenses": "Other Expenses",
        "dividend_amount": "Dividend Amount",
    },
    "BALANCE_SHEET": {
        "equity_share_capital": "Equity Share Capital",
        "share_capital": "Equity Share Capital",
        "reserves": "Reserves",
        "borrowings": "Borrowings",
        "total_assets": "Total",
        "net_block": "Net Block",
        "capital_work_in_progress": "Capital Work in Progress",
        "investments": "Investments",
        "other_assets": "Other Assets",
        "receivables": "Receivables",
        "inventory": "Inventory",
        "cash_and_bank": "Cash & Bank",
        "cash": "Cash & Bank",
        "number_of_equity_shares": "No. of Equity Shares",
        "face_value": "Face value",
    },
    "CASH_FLOW": {
        "cfo": "Cash from Operating Activity",
        "cash_from_operating_activity": "Cash from Operating Activity",
        "cash_from_investing_activity": "Cash from Investing Activity",
        "cash_from_financing_activity": "Cash from Financing Activity",
        "net_cash_flow": "Net Cash Flow",
    },
}


@dataclass
class LocalConfig:
    structured_data_path: Path = STRUCTURED_DIR
    valid_companies: List[str] = field(default_factory=lambda: list(VALID_COMPANIES))
    valid_fys: List[str] = field(default_factory=lambda: list(VALID_FYS))


def _warn(message: str) -> None:
    print(f"WARNING  {message}")


def _round(value: Optional[float], digits: int = 4) -> Optional[float]:
    if value is None:
        return None
    return round(float(value), digits)


def _safe_div(numerator: Optional[float], denominator: Optional[float], multiplier: float = 1.0) -> Optional[float]:
    if numerator is None or denominator in (None, 0):
        return None
    return _round((float(numerator) / float(denominator)) * multiplier)


def _normalize_text(value: str) -> str:
    lowered = value.strip().lower().replace("&", " and ")
    lowered = re.sub(r"[%(),.:/-]+", " ", lowered)
    lowered = re.sub(r"\s+", " ", lowered)
    return lowered.strip()


def _normalize_metric_name(metric: str) -> str:
    normalized = metric.strip().lower()
    normalized = normalized.replace("&", " and ")
    normalized = normalized.replace("%", " pct ")
    normalized = re.sub(r"[\(\)\[\],.:/+-]+", " ", normalized)
    normalized = re.sub(r"\s+", "_", normalized)
    normalized = normalized.strip("_")
    normalized = re.sub(r"_(pct|percent|percentage)$", "", normalized)
    normalized = re.sub(r"_(cr|crore|crores|rs|inr)$", "", normalized)
    normalized = METRIC_ALIASES.get(normalized, normalized)
    normalized = normalized.removesuffix("_value")
    normalized = normalized.removesuffix("_metric")
    return METRIC_ALIASES.get(normalized, normalized)


def _singularize_token(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _metric_tokens(value: str) -> List[str]:
    normalized = _normalize_metric_name(value)
    tokens = []
    for token in normalized.split("_"):
        if not token or token in TOKEN_STOPWORDS:
            continue
        if re.fullmatch(r"fy\d{2}", token):
            continue
        tokens.append(_singularize_token(token))
    return tokens


def _normalize_fy(fy: Optional[str]) -> Optional[str]:
    if fy is None:
        return None
    candidate = fy.strip().lower().replace(" ", "")
    if candidate in VALID_FYS:
        return candidate
    match = re.search(r"fy(\d{2})", candidate)
    if match:
        normalized = f"fy{match.group(1)}"
        if normalized in VALID_FYS:
            return normalized
    match = re.search(r"20(\d{2})", candidate)
    if match:
        normalized = f"fy{match.group(1)}"
        if normalized in VALID_FYS:
            return normalized
    return None


def _fy_to_label(fy: str) -> str:
    return fy.upper()


def _previous_fy(fy: str) -> Optional[str]:
    try:
        index = VALID_FYS.index(fy)
    except ValueError:
        return None
    return VALID_FYS[index - 1] if index > 0 else None


class FactualLookupModule:

    def __init__(self) -> None:
        self.config = LocalConfig()
        self._fy_cache: Dict[tuple[str, str], Dict[str, Any]] = {}
        self._unit_scale_cache: Dict[tuple[str, str], float] = {}
        self._screener_cache: Dict[str, Dict[str, Any]] = {}
        self._direct_metric_cache: Dict[tuple[str, str], Dict[str, Any]] = {}
        self._raw_metric_cache: Dict[tuple[str, str], Dict[str, Any]] = {}
        self._all_metric_cache: Dict[tuple[str, str], Dict[str, Any]] = {}

    def get_metric(self, company: str, metric: str, fy: str = None) -> Any:
        canonical_company = self._resolve_company(company)
        if canonical_company is None:
            _warn(f"Unknown company '{company}'")
            return None

        metric_key = _normalize_metric_name(metric)
        if fy is None:
            if metric_key in MULTI_YEAR_METRICS:
                return self.get_metrics_all_years(canonical_company).get("multi_year", {}).get(metric_key)
            return {
                year: self.get_all_metrics_for_fy(canonical_company, year).get(metric_key)
                for year in VALID_FYS
            }

        normalized_fy = _normalize_fy(fy)
        if normalized_fy is None:
            _warn(f"Unsupported FY '{fy}' for {canonical_company}")
            return None

        if metric_key in MULTI_YEAR_METRICS:
            return self.get_metrics_all_years(canonical_company).get("multi_year", {}).get(metric_key)

        metrics = self.get_all_metrics(canonical_company, normalized_fy)
        if metric_key not in metrics:
            raw_value = self._lookup_raw_metric(canonical_company, normalized_fy, metric_key)
            if raw_value is not None:
                return raw_value
            _warn(f"Metric '{metric}' not available for {canonical_company} {normalized_fy}")
            return None
        value = metrics.get(metric_key)
        if value is None:
            raw_value = self._lookup_raw_metric(canonical_company, normalized_fy, metric_key)
            if raw_value is not None:
                return raw_value
        return value

    def get_all_metrics(self, company: str, fy: str) -> Dict[str, Any]:
        return self.get_all_metrics_for_fy(company, fy)

    def get_metrics_all_years(self, company: str) -> Dict[str, Any]:
        canonical_company = self._resolve_company(company)
        if canonical_company is None:
            _warn(f"Unknown company '{company}'")
            return {}

        result: Dict[str, Any] = {}
        for fy in VALID_FYS:
            result[fy] = self.get_all_metrics_for_fy(canonical_company, fy)
        result["multi_year"] = self._build_multi_year_metrics(canonical_company, result)
        return result

    def get_all_metrics_for_fy(self, company: str, fy: str) -> Dict[str, Any]:
        canonical_company = self._resolve_company(company)
        normalized_fy = _normalize_fy(fy)
        if canonical_company is None:
            _warn(f"Unknown company '{company}'")
            return {}
        if normalized_fy is None:
            _warn(f"Unsupported FY '{fy}' for {canonical_company}")
            return {}

        cache_key = (canonical_company, normalized_fy)
        if cache_key in self._all_metric_cache:
            return dict(self._all_metric_cache[cache_key])

        direct = self._get_direct_metrics(canonical_company, normalized_fy)
        raw_metrics = self._collect_raw_metrics(canonical_company, normalized_fy)
        derived = self._calculate_single_year_metrics(canonical_company, normalized_fy, direct)
        result = {
            "company": canonical_company,
            "fy": normalized_fy,
            "is_nbfc": canonical_company in NBFC_COMPANIES,
            "is_banking": canonical_company in BANKING_COMPANIES,
        }
        result.update(direct)
        for key, value in raw_metrics.items():
            if key not in result or result[key] is None:
                result[key] = value
        result.update(derived)
        self._all_metric_cache[cache_key] = dict(result)
        return dict(result)

    def list_available_metrics(self, company: str, fy: str = "fy25") -> List[str]:
        metrics = self.get_all_metrics_for_fy(company, fy)
        available = {
            key
            for key, value in metrics.items()
            if key not in {"company", "fy", "is_nbfc", "is_banking"} and value is not None
        }
        available.update(SINGLE_YEAR_DERIVED_METRICS)
        available.update(MULTI_YEAR_METRICS)
        return sorted(available)

    def run(self, query_context: Dict[str, Any]) -> Dict[str, Any]:
        query = query_context.get("query", "")
        companies = query_context.get("companies", []) or []
        company = companies[0] if companies else self._extract_company_from_query(query)
        if company is None:
            return {
                "error": "no_company_specified",
                "message": "Please specify one of the 11 supported companies.",
            }

        fy = self._extract_fy_from_query(query) or "fy25"
        metrics = self.get_all_metrics_for_fy(company, fy)
        metric = self._extract_metric_from_available(query, metrics) or self._extract_metric_from_query(query)
        value = self.get_metric(company, metric, fy) if metric else None
        if metric and value is not None and metric not in metrics:
            metrics = dict(metrics)
            metrics[metric] = value
        return {
            "query_type": "factual_lookup",
            "company": self._resolve_company(company),
            "year": fy,
            "requested_metric": metric,
            "metrics": metrics,
            "value": value,
        }

    def _resolve_company(self, company: str) -> Optional[str]:
        if company in VALID_COMPANIES:
            return company
        normalized = company.strip()
        normalized = normalized.replace("-", " ").replace("_", " ").lower()
        normalized = re.sub(r"\s+", " ", normalized).strip()
        lookup_key = normalized.replace(" ", "_")
        return COMPANY_ALIASES.get(lookup_key) or COMPANY_ALIASES.get(normalized)

    def _load_fy_json(self, company: str, fy: str) -> Dict[str, Any]:
        cache_key = (company, fy)
        if cache_key in self._fy_cache:
            return self._fy_cache[cache_key]

        path = self.config.structured_data_path / company / f"{fy}.json"
        if not path.exists():
            _warn(f"Missing structured file: {path}")
            self._fy_cache[cache_key] = {}
            return {}

        try:
            with open(path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except Exception as exc:
            _warn(f"Failed reading {path}: {exc}")
            data = {}

        self._fy_cache[cache_key] = data
        return data

    def _load_screener_json(self, company: str) -> Dict[str, Any]:
        if company in self._screener_cache:
            return self._screener_cache[company]

        path = self.config.structured_data_path / company / "screener_financials.json"
        if not path.exists():
            _warn(f"Missing screener file: {path}")
            self._screener_cache[company] = {}
            return {}

        try:
            with open(path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except Exception as exc:
            _warn(f"Failed reading {path}: {exc}")
            data = {}

        self._screener_cache[company] = data
        return data

    def _get_unit_scale(self, company: str, fy: str) -> float:
        cache_key = (company, fy)
        if cache_key in self._unit_scale_cache:
            return self._unit_scale_cache[cache_key]

        data = self._load_fy_json(company, fy)
        scale = 1.0
        for section_name in ["PROFIT_AND_LOSS", "BALANCE_SHEET", "CASH_FLOW"]:
            section = data.get(section_name, [])
            if not isinstance(section, list):
                continue
            for item in section:
                if not isinstance(item, dict) or not item.get("is_section"):
                    continue
                label = _normalize_text(str(item.get("label", "")))
                if "million" in label:
                    scale = 0.1
                    break
                if "lakhs" in label or "lakh" in label:
                    scale = 0.01
                    break
            if scale != 1.0:
                break

        self._unit_scale_cache[cache_key] = scale
        return scale

    def _get_rows(self, company: str, fy: str, section: str) -> List[Dict[str, Any]]:
        data = self._load_fy_json(company, fy)
        rows = data.get(section, [])
        if not isinstance(rows, list):
            return []
        scale = self._get_unit_scale(company, fy)
        normalized_rows: List[Dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, dict) or row.get("is_section"):
                continue
            value = row.get("value")
            if isinstance(value, (int, float)):
                row = dict(row)
                row["value"] = _round(float(value) * scale)
            normalized_rows.append(row)
        return normalized_rows

    def _get_screener_year_data(self, company: str, fy: str, section: str) -> Dict[str, Any]:
        data = self._load_screener_json(company)
        return data.get(section, {}).get(FY_TO_DATE[fy], {}) if data else {}

    def _exact(self, rows: Iterable[Dict[str, Any]], *labels: str) -> Optional[float]:
        wanted = {_normalize_text(label) for label in labels}
        for row in rows:
            label = _normalize_text(str(row.get("label", "")))
            if label in wanted:
                value = row.get("value")
                return None if value is None else float(value)
        return None

    def _last_exact(self, rows: Iterable[Dict[str, Any]], *labels: str) -> Optional[float]:
        wanted = {_normalize_text(label) for label in labels}
        found = None
        for row in rows:
            label = _normalize_text(str(row.get("label", "")))
            if label in wanted:
                value = row.get("value")
                found = None if value is None else float(value)
        return found

    def _contains(self, rows: Iterable[Dict[str, Any]], include: Iterable[str], exclude: Iterable[str] = ()) -> Optional[float]:
        include_tokens = [_normalize_text(token) for token in include]
        exclude_tokens = [_normalize_text(token) for token in exclude]
        for row in rows:
            label = _normalize_text(str(row.get("label", "")))
            if all(token in label for token in include_tokens) and not any(token in label for token in exclude_tokens):
                value = row.get("value")
                return None if value is None else float(value)
        return None

    def _sum_contains(self, rows: Iterable[Dict[str, Any]], include_groups: Iterable[Iterable[str]], exclude: Iterable[str] = (), absolute: bool = False) -> Optional[float]:
        exclude_tokens = [_normalize_text(token) for token in exclude]
        total = 0.0
        matched = False
        for row in rows:
            label = _normalize_text(str(row.get("label", "")))
            if any(all(_normalize_text(token) in label for token in group) for group in include_groups):
                if any(token in label for token in exclude_tokens):
                    continue
                value = row.get("value")
                if value is None:
                    continue
                matched = True
                total += abs(float(value)) if absolute else float(value)
        return _round(total) if matched else None

    def _get_screener_value(self, company: str, fy: str, metric: str) -> Optional[float]:
        for section, mapping in SCREENER_SECTION_MAP.items():
            if metric in mapping:
                value = self._get_screener_year_data(company, fy, section).get(mapping[metric])
                return None if value is None else float(value)
        return None

    def _get_direct_metrics(self, company: str, fy: str) -> Dict[str, Any]:
        cache_key = (company, fy)
        if cache_key in self._direct_metric_cache:
            return dict(self._direct_metric_cache[cache_key])

        pnl_rows = self._get_rows(company, fy, "PROFIT_AND_LOSS")
        bs_rows = self._get_rows(company, fy, "BALANCE_SHEET")
        cf_rows = self._get_rows(company, fy, "CASH_FLOW")

        direct: Dict[str, Any] = {
            "revenue": None,
            "pat": None,
            "pbt": None,
            "tax": None,
            "depreciation": None,
            "interest": None,
            "other_income": None,
            "ebitda": None,
            "ebit": None,
            "operating_profit": None,
            "gross_profit": None,
            "cfo": None,
            "capex": None,
            "equity": None,
            "equity_share_capital": None,
            "share_capital": None,
            "reserves": None,
            "total_debt": None,
            "borrowings": None,
            "current_assets": None,
            "current_liabilities": None,
            "total_assets": None,
            "inventory": None,
            "receivables": None,
            "cash_and_bank": None,
            "investments": None,
            "other_assets": None,
            "net_block": None,
            "capital_work_in_progress": None,
            "number_of_equity_shares": None,
            "face_value": None,
            "loans": None,
            "advances": None,
            "deposits": None,
            "provisions": None,
            "gross_advances": None,
            "net_advances": None,
            "gross_npa": None,
            "net_npa": None,
            "capital_adequacy_ratio": None,
            "net_interest_income": None,
            "average_earning_assets": None,
            "average_advances": None,
        }

        is_bank_or_nbfc = company in NBFC_COMPANIES or company in BANKING_COMPANIES

        if is_bank_or_nbfc:
            direct["revenue"] = self._exact(pnl_rows, "Total revenue from operations", "Interest earned", "Interest income", "Sales")
            if direct["revenue"] is None:
                direct["revenue"] = self._get_screener_value(company, fy, "revenue")
        else:
            direct["revenue"] = self._exact(pnl_rows, "Total revenue from operations", "Revenue from operations")
            if direct["revenue"] is None:
                revenue_parts = [
                    self._exact(pnl_rows, "Revenue from Sale of Products"),
                    self._exact(pnl_rows, "Revenue from Sale of Services"),
                    self._exact(pnl_rows, "Other Operating Revenue"),
                    self._exact(pnl_rows, "Sale of services"),
                    self._exact(pnl_rows, "Other operating income"),
                ]
                revenue_parts = [value for value in revenue_parts if value is not None]
                if revenue_parts:
                    direct["revenue"] = _round(sum(revenue_parts))
            if direct["revenue"] is None:
                direct["revenue"] = self._get_screener_value(company, fy, "revenue")

        direct["pat"] = self._exact(
            pnl_rows,
            "PROFIT AFTER TAX",
            "Profit after tax",
            "Profit/(loss) for the year",
            "Consolidated Net Profit for the year attributable to the group",
        )
        if direct["pat"] is None:
            direct["pat"] = self._get_screener_value(company, fy, "pat")

        direct["pbt"] = self._exact(
            pnl_rows,
            "PROFIT BEFORE TAX",
            "Profit before tax",
            "Profit/(loss) before tax (VII=V-VI)",
            "Consolidated profit before income tax and after minority interest",
        )
        if direct["pbt"] is None:
            direct["pbt"] = self._get_screener_value(company, fy, "pbt")

        direct["tax"] = self._exact(
            pnl_rows,
            "Total tax expense",
            "Total tax expense (VIII)",
            "Tax expense",
        )
        if direct["tax"] is None:
            tax_components = [
                self._contains(pnl_rows, ["current", "tax"]),
                self._contains(pnl_rows, ["deferred", "tax"]),
            ]
            tax_components = [value for value in tax_components if value is not None]
            if tax_components:
                direct["tax"] = _round(sum(tax_components))
        if direct["tax"] is None:
            direct["tax"] = self._get_screener_value(company, fy, "tax")

        direct["depreciation"] = self._contains(pnl_rows, ["depreciation"], exclude=["eps"])
        if direct["depreciation"] is None:
            direct["depreciation"] = self._get_screener_value(company, fy, "depreciation")

        direct["interest"] = self._exact(pnl_rows, "Finance costs", "Interest expended")
        if direct["interest"] is None:
            direct["interest"] = self._contains(cf_rows, ["interest", "expense"], exclude=["income"])
        if direct["interest"] is None:
            direct["interest"] = self._get_screener_value(company, fy, "interest")

        direct["other_income"] = self._exact(pnl_rows, "Other income", "Other Income")
        if direct["other_income"] is None:
            direct["other_income"] = self._get_screener_value(company, fy, "other_income")

        direct["ebitda"] = self._contains(pnl_rows, ["ebitda"])
        if direct["ebitda"] is None and direct["pbt"] is not None and direct["interest"] is not None and direct["depreciation"] is not None:
            direct["ebitda"] = _round(direct["pbt"] + direct["interest"] + direct["depreciation"])

        direct["ebit"] = self._contains(pnl_rows, ["operating", "profit"])
        if direct["ebit"] is None and direct["pbt"] is not None and direct["interest"] is not None:
            direct["ebit"] = _round(direct["pbt"] + direct["interest"])

        direct["operating_profit"] = direct["ebit"]

        raw_material = self._exact(pnl_rows, "Cost of Materials Consumed")
        purchases = self._exact(pnl_rows, "Purchases of Stock-in-Trade", "Purchases of stock-in-trade")
        change_inventory = self._exact(
            pnl_rows,
            "Changes in inventories of finished goods, Stock-in-Trade and Work-in-progress",
            "Changes in inventories of stock-in-trade",
        )
        power_fuel = self._get_screener_value(company, fy, "power_and_fuel")
        other_mfr = self._get_screener_value(company, fy, "other_mfr_exp")
        if direct["revenue"] is not None:
            cogs_parts = [raw_material, purchases, change_inventory, power_fuel, other_mfr]
            cogs_parts = [value for value in cogs_parts if value is not None]
            if cogs_parts:
                direct["gross_profit"] = _round(direct["revenue"] - sum(cogs_parts))

        direct["cfo"] = self._exact(
            cf_rows,
            "Net Cash generated from Operating activities",
            "Net Cash generated from Operating activities",
            "Net Cash used in operating activities (I)",
            "Net cash generated from/(used in) operating activities (A)",
            "Net cash flows from operating activities",
        )
        if direct["cfo"] is None:
            direct["cfo"] = self._get_screener_value(company, fy, "cfo")

        direct["capex"] = self._sum_contains(
            cf_rows,
            include_groups=[
                ["purchase", "property", "plant"],
                ["purchase", "ppe"],
                ["payment", "property", "plant"],
                ["payments", "property", "plant"],
                ["payment", "ppe"],
                ["payments", "ppe"],
                ["purchase", "fixed", "assets"],
                ["purchase", "other", "intangible"],
                ["purchase", "intangible"],
                ["payments", "intangible"],
                ["payment", "intangible"],
                ["payment", "right", "use"],
                ["payments", "right", "use"],
                ["payment", "rou"],
                ["payments", "rou"],
                ["purchase", "capital", "work"],
                ["capital", "expenditure", "property", "plant"],
                ["payments", "capital", "advances"],
            ],
            exclude=["sale", "proceeds"],
            absolute=True,
        )

        direct["equity"] = self._exact(bs_rows, "Total Equity", "Total equity")
        if direct["equity"] is None:
            direct["equity"] = self._exact(
                bs_rows,
                "Equity attributable to owners of the Company",
                "Equity attributable to owners",
            )

        direct["equity_share_capital"] = self._exact(bs_rows, "Equity Share Capital", "Equity share capital", "Capital")
        direct["share_capital"] = direct["equity_share_capital"]

        direct["reserves"] = self._exact(bs_rows, "Other Equity", "Other equity", "Reserves and surplus")
        if direct["reserves"] is None:
            direct["reserves"] = self._get_screener_value(company, fy, "reserves")

        if direct["equity"] is None:
            share_capital = direct["equity_share_capital"] or self._get_screener_value(company, fy, "equity_share_capital")
            reserves = direct["reserves"]
            if share_capital is not None and reserves is not None:
                direct["equity"] = _round(share_capital + reserves)

        direct["borrowings"] = self._get_screener_value(company, fy, "borrowings")

        direct["total_debt"] = self._sum_contains(
            bs_rows,
            include_groups=[
                ["borrowings"],
                ["lease", "liabilities"],
                ["debt", "securities"],
                ["subordinated", "liabilities"],
            ],
            absolute=True,
        )
        if direct["total_debt"] is None:
            direct["total_debt"] = direct["borrowings"]

        direct["current_assets"] = self._exact(bs_rows, "Total Current Assets", "Total current assets")
        direct["current_liabilities"] = self._exact(bs_rows, "Total Current Liabilities", "Total current liabilities")

        direct["total_assets"] = self._exact(bs_rows, "TOTAL ASSETS", "Total assets", "TOTAL ASSETS AND LIABILITIES")
        if direct["total_assets"] is None:
            direct["total_assets"] = self._get_screener_value(company, fy, "total_assets")

        direct["inventory"] = self._last_exact(bs_rows, "Inventories", "Inventory")
        if direct["inventory"] is None:
            direct["inventory"] = self._get_screener_value(company, fy, "inventory")

        direct["receivables"] = self._last_exact(bs_rows, "Trade Receivables", "Trade receivables", "Receivables")
        if direct["receivables"] is None:
            direct["receivables"] = self._get_screener_value(company, fy, "receivables")

        cash = self._last_exact(
            bs_rows,
            "Cash and Cash Equivalents",
            "Bank balances other than cash and cash equivalents",
            "Cash and balances with Reserve Bank of India",
            "Balances with banks and money at call and short notice",
        )
        if cash is None:
            cash = self._get_screener_value(company, fy, "cash_and_bank")
        direct["cash_and_bank"] = cash

        direct["investments"] = self._last_exact(bs_rows, "Investments")
        if direct["investments"] is None:
            direct["investments"] = self._get_screener_value(company, fy, "investments")

        direct["other_assets"] = self._get_screener_value(company, fy, "other_assets")
        direct["net_block"] = self._get_screener_value(company, fy, "net_block")
        direct["capital_work_in_progress"] = self._get_screener_value(company, fy, "capital_work_in_progress")
        direct["number_of_equity_shares"] = self._get_screener_value(company, fy, "number_of_equity_shares")
        direct["face_value"] = self._get_screener_value(company, fy, "face_value")

        direct["loans"] = self._exact(bs_rows, "Loans")
        direct["advances"] = self._exact(bs_rows, "Advances")
        direct["deposits"] = self._exact(bs_rows, "Deposits")
        direct["gross_advances"] = direct["loans"] or direct["advances"]
        direct["net_advances"] = direct["gross_advances"]

        direct["provisions"] = self._exact(pnl_rows, "Provisions and contingencies", "Impairment on financial instruments")
        direct["capital_adequacy_ratio"] = self._contains(bs_rows, ["capital", "adequacy", "ratio"])
        direct["gross_npa"] = self._contains(bs_rows, ["gross", "npa"])
        direct["net_npa"] = self._contains(bs_rows, ["net", "npa"])

        if is_bank_or_nbfc:
            interest_income = self._exact(pnl_rows, "Interest earned", "Interest income")
            if interest_income is None:
                interest_income = direct["revenue"]
            if interest_income is not None and direct["interest"] is not None:
                direct["net_interest_income"] = _round(interest_income - direct["interest"])

        prev_fy = _previous_fy(fy)
        if prev_fy:
            previous = self._get_direct_metrics(company, prev_fy)
            current_earning_assets = sum(
                value for value in [direct["loans"], direct["advances"], direct["investments"]]
                if value is not None
            )
            previous_earning_assets = sum(
                value for value in [previous.get("loans"), previous.get("advances"), previous.get("investments")]
                if value is not None
            )
            if current_earning_assets and previous_earning_assets:
                direct["average_earning_assets"] = _round((current_earning_assets + previous_earning_assets) / 2.0)

            current_advances = direct["gross_advances"]
            previous_advances = previous.get("gross_advances")
            if current_advances is not None and previous_advances is not None:
                direct["average_advances"] = _round((current_advances + previous_advances) / 2.0)

        for key, value in list(direct.items()):
            direct[key] = _round(value) if isinstance(value, (int, float)) and value is not None else value

        self._direct_metric_cache[cache_key] = dict(direct)
        return dict(direct)

    def _collect_raw_metrics(self, company: str, fy: str) -> Dict[str, Any]:
        cache_key = (company, fy)
        if cache_key in self._raw_metric_cache:
            return dict(self._raw_metric_cache[cache_key])

        raw_metrics: Dict[str, Any] = {}
        skip_keys = {"total", "basic", "diluted", "subtotal"}

        for section in ["PROFIT_AND_LOSS", "BALANCE_SHEET", "CASH_FLOW", "CHANGES_IN_EQUITY"]:
            for row in self._get_rows(company, fy, section):
                label = str(row.get("label", "")).strip()
                value = row.get("value")
                if not label or value is None:
                    continue
                normalized = _normalize_metric_name(label)
                if normalized and normalized not in skip_keys:
                    numeric_value = _round(float(value))
                    if normalized in raw_metrics and section == "CHANGES_IN_EQUITY":
                        raw_metrics[normalized] = _round(raw_metrics[normalized] + numeric_value)
                    elif normalized not in raw_metrics:
                        raw_metrics[normalized] = numeric_value
                scoped = _normalize_metric_name(f"{section.lower()} {label}")
                if scoped:
                    numeric_value = _round(float(value))
                    if scoped in raw_metrics and section == "CHANGES_IN_EQUITY":
                        raw_metrics[scoped] = _round(raw_metrics[scoped] + numeric_value)
                    elif scoped not in raw_metrics:
                        raw_metrics[scoped] = numeric_value

        screener = self._load_screener_json(company)
        for section in ["PROFIT_AND_LOSS", "BALANCE_SHEET", "CASH_FLOW", "META", "DERIVED"]:
            section_data = screener.get(section, {})
            if section in {"META"}:
                year_data = section_data
            elif section == "DERIVED":
                year_data = section_data.get(FY_TO_DATE[fy], {})
            else:
                year_data = section_data.get(FY_TO_DATE[fy], {})
            if not isinstance(year_data, dict):
                continue
            for label, value in year_data.items():
                if value is None:
                    continue
                normalized = _normalize_metric_name(str(label))
                if normalized and normalized not in skip_keys and normalized not in raw_metrics:
                    raw_metrics[normalized] = _round(float(value))
                scoped = _normalize_metric_name(f"{section.lower()} {label}")
                if scoped and scoped not in raw_metrics:
                    raw_metrics[scoped] = _round(float(value))

        self._raw_metric_cache[cache_key] = dict(raw_metrics)
        return dict(raw_metrics)

    def _lookup_raw_metric(self, company: str, fy: str, metric_key: str) -> Optional[float]:
        raw_metrics = self._collect_raw_metrics(company, fy)
        if metric_key in raw_metrics:
            return raw_metrics[metric_key]

        compact_metric = metric_key.replace("_", "")
        for key, value in raw_metrics.items():
            compact_key = key.replace("_", "")
            if compact_key == compact_metric:
                return value

        metric_tokens = set(_metric_tokens(metric_key))
        if metric_tokens:
            best_match: Optional[str] = None
            best_score = -1
            for key in raw_metrics:
                key_tokens = set(_metric_tokens(key))
                if not key_tokens or not key_tokens.issubset(metric_tokens):
                    continue
                score = len(key_tokens)
                if score > best_score:
                    best_match = key
                    best_score = score
            if best_match is not None:
                return raw_metrics[best_match]
        return None

    def _calculate_single_year_metrics(self, company: str, fy: str, direct: Dict[str, Any]) -> Dict[str, Any]:
        derived: Dict[str, Any] = {}

        capital_employed = None
        if direct.get("total_assets") is not None and direct.get("current_liabilities") is not None:
            capital_employed = direct["total_assets"] - direct["current_liabilities"]
        elif direct.get("equity") is not None and direct.get("total_debt") is not None:
            capital_employed = direct["equity"] + direct["total_debt"]

        if company in NBFC_COMPANIES or company in BANKING_COMPANIES:
            derived["roce"] = None
        elif direct.get("ebit") is not None:
            derived["roce"] = _safe_div(direct["ebit"], capital_employed, 100.0)
        else:
            fallback_ebit = None
            if direct.get("pat") is not None and direct.get("tax") is not None and direct.get("interest") is not None:
                fallback_ebit = direct["pat"] + direct["tax"] + direct["interest"]
            derived["roce"] = _safe_div(fallback_ebit, capital_employed, 100.0)

        derived["roe"] = _safe_div(direct.get("pat"), direct.get("equity"), 100.0)
        derived["pat_margin"] = _safe_div(direct.get("pat"), direct.get("revenue"), 100.0)
        derived["ebitda_margin"] = _safe_div(direct.get("ebitda"), direct.get("revenue"), 100.0)
        derived["operating_margin"] = _safe_div(direct.get("operating_profit"), direct.get("revenue"), 100.0)
        derived["gross_margin"] = _safe_div(direct.get("gross_profit"), direct.get("revenue"), 100.0)
        derived["debt_to_equity"] = _safe_div(direct.get("total_debt"), direct.get("equity"))
        derived["current_ratio"] = _safe_div(direct.get("current_assets"), direct.get("current_liabilities"))
        derived["asset_turnover"] = _safe_div(direct.get("revenue"), direct.get("total_assets"))
        derived["fcf"] = None
        if direct.get("cfo") is not None and direct.get("capex") is not None:
            derived["fcf"] = _round(direct["cfo"] - direct["capex"])
        derived["capex_to_revenue"] = _safe_div(direct.get("capex"), direct.get("revenue"), 100.0)
        derived["working_capital"] = None
        if direct.get("current_assets") is not None and direct.get("current_liabilities") is not None:
            derived["working_capital"] = _round(direct["current_assets"] - direct["current_liabilities"])
        derived["working_capital_days"] = _safe_div(derived.get("working_capital"), direct.get("revenue"), 365.0)

        if company in NBFC_COMPANIES or company in BANKING_COMPANIES:
            derived["nim"] = _safe_div(direct.get("net_interest_income"), direct.get("average_earning_assets"), 100.0)
            derived["gnpa_ratio"] = _safe_div(direct.get("gross_npa"), direct.get("gross_advances"), 100.0)
            derived["nnpa_ratio"] = _safe_div(direct.get("net_npa"), direct.get("net_advances"), 100.0)
            derived["car"] = direct.get("capital_adequacy_ratio")
            derived["credit_cost"] = _safe_div(direct.get("provisions"), direct.get("average_advances"), 100.0)
        else:
            derived["nim"] = None
            derived["gnpa_ratio"] = None
            derived["nnpa_ratio"] = None
            derived["car"] = None
            derived["credit_cost"] = None

        previous_fy = _previous_fy(fy)
        if previous_fy:
            previous = self.get_all_metrics_for_fy(company, previous_fy)
            derived["revenue_yoy"] = self._compute_yoy(direct.get("revenue"), previous.get("revenue"))
            derived["pat_yoy"] = self._compute_yoy(direct.get("pat"), previous.get("pat"))
        else:
            derived["revenue_yoy"] = None
            derived["pat_yoy"] = None

        return derived

    def _compute_yoy(self, current: Optional[float], previous: Optional[float]) -> Optional[float]:
        if current is None or previous in (None, 0):
            return None
        return _round(((current / previous) - 1.0) * 100.0)

    def _compute_cagr(self, start: Optional[float], end: Optional[float], years: int = 3) -> Optional[float]:
        if start in (None, 0) or end is None or years <= 0:
            return None
        if start <= 0 or end <= 0:
            return None
        return _round((((end / start) ** (1.0 / years)) - 1.0) * 100.0)

    def _compute_trend(self, values: List[Optional[float]]) -> Optional[str]:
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

    def _build_multi_year_metrics(self, company: str, yearly_metrics: Dict[str, Any]) -> Dict[str, Any]:
        revenue_by_year = {_fy_to_label(fy): yearly_metrics.get(fy, {}).get("revenue") for fy in VALID_FYS}
        pat_by_year = {_fy_to_label(fy): yearly_metrics.get(fy, {}).get("pat") for fy in VALID_FYS}
        roce_by_year = {_fy_to_label(fy): yearly_metrics.get(fy, {}).get("roce") for fy in VALID_FYS}
        roe_by_year = {_fy_to_label(fy): yearly_metrics.get(fy, {}).get("roe") for fy in VALID_FYS}
        cfo_by_year = {_fy_to_label(fy): yearly_metrics.get(fy, {}).get("cfo") for fy in VALID_FYS}
        fcf_by_year = {_fy_to_label(fy): yearly_metrics.get(fy, {}).get("fcf") for fy in VALID_FYS}

        revenue_yoy_by_year: Dict[str, Optional[float]] = {}
        pat_yoy_by_year: Dict[str, Optional[float]] = {}
        for fy in VALID_FYS:
            previous = _previous_fy(fy)
            label = _fy_to_label(fy)
            if previous is None:
                revenue_yoy_by_year[label] = None
                pat_yoy_by_year[label] = None
                continue
            revenue_yoy_by_year[label] = self._compute_yoy(
                yearly_metrics.get(fy, {}).get("revenue"),
                yearly_metrics.get(previous, {}).get("revenue"),
            )
            pat_yoy_by_year[label] = self._compute_yoy(
                yearly_metrics.get(fy, {}).get("pat"),
                yearly_metrics.get(previous, {}).get("pat"),
            )

        multi_year = {
            "revenue_by_year": revenue_by_year,
            "pat_by_year": pat_by_year,
            "roce_by_year": roce_by_year,
            "roe_by_year": roe_by_year,
            "cfo_by_year": cfo_by_year,
            "fcf_by_year": fcf_by_year,
            "revenue_cagr_3y": self._compute_cagr(revenue_by_year.get("FY22"), revenue_by_year.get("FY25")),
            "pat_cagr_3y": self._compute_cagr(pat_by_year.get("FY22"), pat_by_year.get("FY25")),
            "revenue_yoy_by_year": revenue_yoy_by_year,
            "pat_yoy_by_year": pat_yoy_by_year,
            "roce_trend": self._compute_trend([roce_by_year.get("FY23"), roce_by_year.get("FY24"), roce_by_year.get("FY25")]),
        }
        return multi_year

    def _extract_company_from_query(self, query: str) -> Optional[str]:
        lowered = query.lower()
        for alias, canonical in COMPANY_ALIASES.items():
            alias_text = alias.replace("_", " ")
            if alias_text in lowered:
                return canonical
        return None

    def _extract_fy_from_query(self, query: str) -> Optional[str]:
        match = re.search(r"\bfy\s*([0-9]{2})\b", query, re.IGNORECASE)
        if match:
            return _normalize_fy(f"fy{match.group(1)}")
        return None

    def _extract_metric_from_query(self, query: str) -> Optional[str]:
        normalized_query = _normalize_metric_name(query)
        metric_candidates = sorted(
            SAFE_FALLBACK_METRICS,
            key=len,
            reverse=True,
        )
        for candidate in metric_candidates:
            normalized_candidate = _normalize_metric_name(candidate)
            pattern = rf"(^|_){re.escape(normalized_candidate)}($|_)"
            if re.search(pattern, normalized_query):
                return _normalize_metric_name(candidate)
        return None

    def _extract_metric_from_available(self, query: str, metrics: Dict[str, Any]) -> Optional[str]:
        normalized_query = _normalize_metric_name(query)
        query_tokens = set(_metric_tokens(query))
        query_metric_token_count = len(query_tokens)

        searchable_keys = [
            key for key in metrics.keys()
            if key not in {"company", "fy", "is_nbfc", "is_banking"}
        ]

        for key in sorted(searchable_keys, key=len, reverse=True):
            if key in {"company", "fy", "is_nbfc", "is_banking"}:
                continue
            if key and key in normalized_query:
                return key
            phrase = key.replace("_", " ")
            if phrase and phrase in query.lower():
                return key

        best_match: Optional[str] = None
        best_score = -1
        for key in searchable_keys:
            key_tokens = set(_metric_tokens(key))
            if not key_tokens or not key_tokens.issubset(query_tokens):
                continue
            if query_metric_token_count >= 3 and len(key_tokens) == 1 and key not in SAFE_FALLBACK_METRICS:
                continue
            score = (len(key_tokens) * 100) + len(key)
            if score > best_score:
                best_match = key
                best_score = score
        if best_match is not None:
            return best_match
        return None


_DEFAULT_MODULE = FactualLookupModule()


def get_metric(company: str, metric: str, fy: str = None) -> Any:
    return _DEFAULT_MODULE.get_metric(company, metric, fy)


def get_metrics_all_years(company: str) -> Dict[str, Any]:
    return _DEFAULT_MODULE.get_metrics_all_years(company)


def get_all_metrics_for_fy(company: str, fy: str) -> Dict[str, Any]:
    return _DEFAULT_MODULE.get_all_metrics_for_fy(company, fy)


def list_available_metrics(company: str, fy: str = "fy25") -> List[str]:
    return _DEFAULT_MODULE.list_available_metrics(company, fy)


if __name__ == "__main__":
    module = FactualLookupModule()
    for name in VALID_COMPANIES:
        metrics = module.get_all_metrics_for_fy(name, "fy25")
        print(name, metrics.get("revenue"), metrics.get("roce"), metrics.get("fcf"))
