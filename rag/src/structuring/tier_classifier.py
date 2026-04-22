#!/usr/bin/env python3
"""
Tier Classifier  —  Structuring Phase Script

Reads:  data/processed/structured/{Company}/fy22.json ... fy25.json
        data/processed/structured/{Company}/screener_financials.json  (fallback)

Writes: data/processed/tier_classifications/{Company}_tier_analysis.json

Output schema is designed so that tier_analysis.py (retrieval layer) can read
it directly without recalculating anything. The only thing tier_analysis.py
does on top is refresh demotion triggers when a query is run.

Architecture:
  1. RawExtractor   — pulls numbers from fyXX.json or screener fallback
  2. MetricBuilder  — computes derived metrics (ROCE, ROE, FCF, margins, CAGRs)
  3. TierChecker    — ALL-must-pass checklist for each tier
  4. DemotionChecker— demotion + graduation trigger detection
  5. Classifier     — determines final tier
  6. Writer         — saves JSON with schema tier_analysis.py expects

Key decisions:
  - 4 years of data: fy22, fy23, fy24, fy25. CAGR = fy22→fy25 (3Y).
  - Operating Profit = PBT + Finance Costs (EBIT proxy), not always labeled directly.
  - PAT = attributable to owners (not total including NCI).
  - Trade Payables = sum section children when header value is null.
  - Capex from fyXX.json only (screener investing activity is net, unreliable).
  - NBFC: ROE replaces ROCE as primary capital efficiency metric.
  - HDFC Bank: banking_metrics dict used if present (NIM, GNPA, CASA, CAR, ROA).
  - ALL-must-pass logic: zero FAILs = PASS. SKIPs are allowed (data missing).
"""

import json
import sys
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any

# ── path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent.parent   # dalal_street/rag
sys.path.insert(0, str(ROOT / "src"))

from utils.company_master import get_all_companies, get_company, is_nbfc, is_banking
from utils.file_helpers import safe_read_json, safe_write_json, ensure_directory
from utils.logging_config import get_logger
from utils.error_handlers import safe_divide, safe_percentage
from utils.validation import calculate_cagr, calculate_percentage_change, detect_trend


# ============================================================================
# THRESHOLDS  (from Three-Tier.yaml — single source of truth)
# ============================================================================

T1 = {
    "roce_min":          18.0,
    "roce_review_min":   15.0,
    "roe_min":           15.0,
    "pat_cagr_min":      12.0,
    "fcf_positive_yrs":  2,
}

T2 = {
    "revenue_cagr_min":  25.0,
    "op_profit_yrs":     2,
    "pat_positive_yrs":  2,
    "roce_min":          12.0,
}

T3 = {
    "revenue_cagr_min":  40.0,
}

DEMOTION_AUTO = {
    "roce_below_15_years":   2,
    "pat_yoy_decline":      -30.0,
    "fcf_negative_years":    2,
    "margin_compression_pp": -5.0,
}

# ── Screener date keys (fiscal year end) ─────────────────────────────────────
SCREENER_DATE = {
    "fy22": "2022-03-31",
    "fy23": "2023-03-31",
    "fy24": "2024-03-31",
    "fy25": "2025-03-31",
}

YEARS = ["fy22", "fy23", "fy24", "fy25"]   # oldest → newest


# ============================================================================
# 1. RAW EXTRACTOR
# Pulls raw numbers from fyXX.json arrays or screener dicts.
# Returns a flat dict of raw metrics for one fiscal year.
# ============================================================================

class RawExtractor:
    """
    Extracts raw financial line items from structured JSON files.

    Two input formats:
      A) fyXX.json   — list of {label, value, is_section, row} items
      B) screener_financials.json — dict keyed by date string

    Extraction priority: fyXX.json first, screener fallback for any None.
    """

    def __init__(self, logger):
        self.log = logger

    # ── PUBLIC ────────────────────────────────────────────────────────────────

    def extract_year(self, year: str, fy_data: Optional[Dict],
                     screener_data: Optional[Dict]) -> Dict:
        """
        Returns flat dict of raw metrics for one year.
        Falls back to screener for any metric that is None from fyXX.json.
        """
        raw = self._from_fy_json(fy_data) if fy_data else {}
        screener_year = self._screener_year(year, screener_data)

        # Fill in anything missing from annual report with screener
        for key, screener_val in screener_year.items():
            if raw.get(key) is None and screener_val is not None:
                raw[key] = screener_val
                raw[f"_{key}_source"] = "screener"

        return raw

    # ── FROM fyXX.json ────────────────────────────────────────────────────────

    def _from_fy_json(self, data: Dict) -> Dict:
        """Extract all metrics from a single fyXX.json file."""
        raw = {}

        pl = data.get("PROFIT_AND_LOSS", [])
        bs = data.get("BALANCE_SHEET", [])
        cf = data.get("CASH_FLOW", [])
        bm = data.get("banking_metrics", {})   # HDFC Bank only

        # ── P&L ───────────────────────────────────────────────────────────────
        raw["revenue"] = self._find(pl, [
            "Revenue from operations",
            "Net sales",
            "Revenue from Operations",
            "Revenue",
        ])

        raw["pat"] = self._find(pl, [
            "Owners",                            # preferred — attributable to owners
            "Profit for the year (A)",
            "Profit after tax",
            "Profit for the year",
            "Net profit",
            "PAT",
            "Profit/(loss) for the year",
        ])

        raw["pbt"] = self._find(pl, [
            "Profit before tax",
            "Profit/(loss) before tax",
            "Loss before tax",
            "PBT",
            "Profit before income tax",
        ])

        raw["finance_costs"] = self._find(pl, [
            "Finance costs",
            "Interest and finance charges",
            "Finance Cost",
        ])

        raw["depreciation"] = self._find(pl, [
            "Depreciation and amortization expense",
            "Depreciation and amortisation expense",
            "Depreciation",
        ])

        # Operating Profit: look for direct label first, compute from PBT + FC if missing
        raw["operating_profit"] = self._find(pl, [
            "EBIT",
            "Operating profit",
            "Profit before interest and tax",
            "Operating Profit",
            "Operating profit before working capital changes",
        ])
        if raw["operating_profit"] is None and raw.get("pbt") and raw.get("finance_costs"):
            raw["operating_profit"] = raw["pbt"] + raw["finance_costs"]
            raw["_op_source"] = "computed_pbt_plus_fc"

        # ── Balance Sheet ─────────────────────────────────────────────────────
        raw["total_assets"] = self._find(bs, [
            "Total assets",
            "Total Assets",
        ])

        raw["total_equity"] = self._find(bs, [
            "Total equity",
            "Total Equity",
            "Equity attributable to owners",  # use consolidated equity if available
        ])

        # Non-current borrowings
        nc_borrow = self._find(bs, [
            "Non-current borrowings",
            "Long-term borrowings",
            "Borrowings",               # non-current section label
        ])

        # Current borrowings
        curr_borrow = self._find(bs, [
            "(i) Borrowings",           # Marico-style label under Current liabilities
            "Current borrowings",
            "Short-term borrowings",
        ])

        # If only one was found, use it; if both, sum them
        if nc_borrow is not None and curr_borrow is not None:
            raw["total_debt"] = nc_borrow + curr_borrow
        elif nc_borrow is not None:
            raw["total_debt"] = nc_borrow
        elif curr_borrow is not None:
            raw["total_debt"] = curr_borrow
        else:
            raw["total_debt"] = 0.0

        raw["inventories"] = self._find(bs, ["Inventories", "Inventory"])

        raw["receivables"] = self._find(bs, [
            "(ii) Trade receivables",
            "Trade receivables",
            "Receivables",
        ])

        # Trade payables: header is often a section with null value → sum children
        raw["payables"] = self._extract_payables(bs)

        # ── Cash Flow ─────────────────────────────────────────────────────────
        raw["cfo"] = self._find(cf, [
            "Net cash generated from operating activities (A)",
            "Net cash from operating activities",
            "Net cash generated from/(used in) operating activities",
            "Cash flow from operating activities",
            "Cash generated from operating activities",
        ])

        capex_raw = self._find(cf, [
            "Payment for property, plant and equipment and intangible assets",
            "Purchase of property, plant and equipment",
            "Purchase of PPE (including CWIP)",
            "Purchase of PPE",
            "Capital expenditure",
            "Purchase of fixed assets",
        ])
        # Capex is always reported as negative outflow — store as positive
        raw["capex"] = abs(capex_raw) if capex_raw is not None else None

        # ── Banking metrics (HDFC Bank) ───────────────────────────────────────
        if bm:
            raw["nim"]        = bm.get("nim")
            raw["gnpa_ratio"] = bm.get("gnpa_ratio")
            raw["casa_ratio"] = bm.get("casa_ratio")
            raw["car"]        = bm.get("car")
            raw["roa"]        = bm.get("roa")
            raw["is_banking"] = True

        return raw

    # ── FROM screener_financials.json ─────────────────────────────────────────

    def _screener_year(self, year: str, screener_data: Optional[Dict]) -> Dict:
        """Extract metrics from screener for a single year."""
        if not screener_data:
            return {}

        date_key = SCREENER_DATE.get(year)
        if not date_key:
            return {}

        pl  = screener_data.get("PROFIT_AND_LOSS", {}).get(date_key, {})
        bs  = screener_data.get("BALANCE_SHEET", {}).get(date_key, {})
        cfs = screener_data.get("CASH_FLOW", {}).get(date_key, {})

        raw = {}

        # P&L
        raw["revenue"]          = pl.get("Sales")
        raw["pat"]              = pl.get("Net profit")
        raw["pbt"]              = pl.get("Profit before tax")
        raw["depreciation"]     = pl.get("Depreciation")
        raw["finance_costs"]    = pl.get("Interest")

        # Operating profit from screener: Sales - Expenses - Depreciation
        # Screener has a direct "Operating Profit" in quarterly but not in annual P&L.
        # Compute as PBT + Interest (same EBIT proxy).
        if pl.get("Profit before tax") and pl.get("Interest"):
            raw["operating_profit"] = pl["Profit before tax"] + pl["Interest"]

        # Balance Sheet
        equity = (bs.get("Equity Share Capital") or 0) + (bs.get("Reserves") or 0)
        raw["total_equity"] = equity if equity > 0 else None
        raw["total_debt"]   = bs.get("Borrowings")
        raw["inventories"]  = bs.get("Inventory")
        raw["receivables"]  = bs.get("Receivables")
        # Screener doesn't have a payables line

        # Cash Flow
        raw["cfo"] = cfs.get("Cash from Operating Activity")
        # Screener has only net investing activity — not usable as capex proxy

        return raw

    # ── HELPERS ───────────────────────────────────────────────────────────────

    def _find(self, data: List[Dict], patterns: List[str]) -> Optional[float]:
        """
        Case-insensitive label search through a fyXX.json statement array.
        If a matching section header has null value, sums its children.
        Returns first match found across patterns (patterns are tried in order).
        """
        for pattern in patterns:
            p_lower = pattern.lower()
            for idx, item in enumerate(data):
                label = (item.get("label") or "").lower()
                if p_lower not in label:
                    continue

                value    = item.get("value")
                is_sect  = item.get("is_section", False)

                # Section with null value → sum immediate children
                if is_sect and value is None:
                    total = self._sum_children(data, idx)
                    if total is not None:
                        return total
                elif not is_sect and value is not None:
                    return float(value)
        return None

    def _sum_children(self, data: List[Dict], section_idx: int) -> Optional[float]:
        """Sum non-section items immediately under a section header."""
        total = 0.0
        found = False
        for item in data[section_idx + 1:]:
            if item.get("is_section", False):
                break
            v = item.get("value")
            if v is not None:
                total += float(v)
                found = True
        return total if found else None

    def _extract_payables(self, bs: List[Dict]) -> Optional[float]:
        """
        Trade payables always appears as a section with null header value
        and two children: MSME + Other creditors.
        Example: "(iii) Trade payables" → [MSME: 89, Other: 1274] → 1363
        """
        return self._find(bs, [
            "(iii) Trade payables",
            "Trade payables",
            "Trade Payables",
            "Payables",
        ])


# ============================================================================
# 2. METRIC BUILDER
# Computes derived metrics from raw extractions for all 4 years.
# ============================================================================

class MetricBuilder:
    """
    Takes raw dicts {fy22, fy23, fy24, fy25} and produces:
      - per_year: {fy22: {...}, fy23: {...}, fy24: {...}, fy25: {...}}
      - multi_year: the aggregated dict tier_analysis.py expects directly
    """

    def __init__(self, is_nbfc: bool, is_banking: bool, logger):
        self.is_nbfc    = is_nbfc
        self.is_banking = is_banking
        self.log        = logger

    def build(self, raw: Dict[str, Dict]) -> Dict:
        """
        raw: {"fy22": {...}, "fy23": {...}, "fy24": {...}, "fy25": {...}}
        Returns {"per_year": {...}, "multi_year": {...}}
        """
        per_year = {}
        for yr in YEARS:
            per_year[yr] = self._derive_year(yr, raw.get(yr, {}))

        multi = self._aggregate(raw, per_year)
        return {"per_year": per_year, "multi_year": multi}

    # ── PER-YEAR DERIVATION ───────────────────────────────────────────────────

    def _derive_year(self, year: str, r: Dict) -> Dict:
        """Compute all derived metrics for a single year from raw."""
        d = dict(r)   # start with raw, add derived

        # Capital Employed = Total Equity + Total Debt
        ce = None
        if r.get("total_equity") is not None and r.get("total_debt") is not None:
            ce = r["total_equity"] + r["total_debt"]
        d["capital_employed"] = ce

        # EBITDA
        op   = r.get("operating_profit")
        dep  = r.get("depreciation")
        d["ebitda"] = (op + dep) if (op is not None and dep is not None) else None

        # FCF = CFO - Capex
        cfo  = r.get("cfo")
        capex = r.get("capex")
        d["fcf"] = (cfo - capex) if (cfo is not None and capex is not None) else None

        # ROCE = Operating Profit / Capital Employed × 100
        if self.is_banking or self.is_nbfc:
            d["roce"] = None   # not meaningful for banks/NBFCs
        else:
            d["roce"] = safe_percentage(op, ce)

        # ROE = PAT / Total Equity × 100
        d["roe"] = safe_percentage(r.get("pat"), r.get("total_equity"))

        # ROA = PAT / Total Assets × 100  (useful for banks too)
        d["roa"] = safe_percentage(r.get("pat"), r.get("total_assets"))

        # Margins (as %)
        rev = r.get("revenue")
        d["pat_margin"]       = safe_percentage(r.get("pat"), rev)
        d["operating_margin"] = safe_percentage(op, rev)
        d["ebitda_margin"]    = safe_percentage(d.get("ebitda"), rev)

        # Debt/Equity
        d["debt_to_equity"] = safe_divide(
            r.get("total_debt", 0), r.get("total_equity")
        )

        return d

    # ── MULTI-YEAR AGGREGATION ────────────────────────────────────────────────

    def _aggregate(self, raw: Dict, per_year: Dict) -> Dict:
        """
        Build the multi_year dict exactly as tier_analysis.py expects it.
        Uses fy22-fy25 for 3Y CAGR.  Uses fy23-fy25 as "recent 3 years" for
        checklist counts (to match tier_analysis.py's existing logic).
        """
        m = {}

        py = per_year   # shorthand

        # ── By-year dicts (for display + tier_analysis access) ────────────────
        m["roce_by_year"]    = self._by_year(py, "roce")
        m["roe_by_year"]     = self._by_year(py, "roe")
        m["pat_by_year"]     = self._by_year(raw, "pat")
        m["cfo_by_year"]     = self._by_year(raw, "cfo")
        m["fcf_by_year"]     = self._by_year(py, "fcf")
        m["revenue_by_year"] = self._by_year(raw, "revenue")

        # ── Counts over fy23-fy25 (3 most recent years for checklist) ─────────
        recent = ["fy23", "fy24", "fy25"]

        m["roce_years_above_18"] = sum(
            1 for yr in recent
            if py[yr].get("roce") is not None and py[yr]["roce"] >= T1["roce_min"]
        )
        m["roce_years_above_15"] = sum(
            1 for yr in recent
            if py[yr].get("roce") is not None and py[yr]["roce"] >= T1["roce_review_min"]
        )
        m["roe_years_above_15"] = sum(
            1 for yr in recent
            if py[yr].get("roe") is not None and py[yr]["roe"] >= T1["roe_min"]
        )
        m["fcf_positive_years"] = sum(
            1 for yr in recent if (py[yr].get("fcf") or 0) > 0
        )
        m["fcf_data_years"] = sum(
            1 for yr in recent if py[yr].get("fcf") is not None
        )
        m["cfo_positive_years"] = sum(
            1 for yr in recent if (raw.get(yr, {}).get("cfo") or 0) > 0
        )
        m["op_profit_positive_years"] = sum(
            1 for yr in recent if (raw.get(yr, {}).get("operating_profit") or 0) > 0
        )
        m["pat_positive_years"] = sum(
            1 for yr in recent if (raw.get(yr, {}).get("pat") or 0) > 0
        )

        # ── 3-year CAGR (fy22 → fy25) ─────────────────────────────────────────
        rev22 = raw.get("fy22", {}).get("revenue")
        rev25 = raw.get("fy25", {}).get("revenue")
        pat22 = raw.get("fy22", {}).get("pat")
        pat25 = raw.get("fy25", {}).get("pat")

        if rev22 and rev25 and rev22 > 0:
            m["revenue_cagr_3y"] = calculate_cagr(rev22, rev25, years=3)
        elif raw.get("fy23", {}).get("revenue") and rev25:
            # Fallback: fy23→fy25 (2 years) if fy22 unavailable
            m["revenue_cagr_3y"] = calculate_cagr(
                raw["fy23"]["revenue"], rev25, years=2
            )
            m["revenue_cagr_note"] = "2Y CAGR (fy22 unavailable)"
        else:
            m["revenue_cagr_3y"] = None

        if pat22 and pat25 and pat22 > 0 and pat25 > 0:
            m["pat_cagr_3y"] = calculate_cagr(pat22, pat25, years=3)
            m["pat_cagr_note"] = None
        elif pat22 and pat22 <= 0:
            m["pat_cagr_3y"] = None
            m["pat_cagr_note"] = "Negative base year PAT (fy22)"
        else:
            m["pat_cagr_3y"] = None
            m["pat_cagr_note"] = "PAT data incomplete for 3Y CAGR"

        # ── YoY changes (fy24 → fy25) ─────────────────────────────────────────
        m["revenue_yoy_fy25"] = calculate_percentage_change(
            raw.get("fy25", {}).get("revenue"),
            raw.get("fy24", {}).get("revenue"),
        )
        m["pat_yoy_fy25"] = calculate_percentage_change(
            raw.get("fy25", {}).get("pat"),
            raw.get("fy24", {}).get("pat"),
        )

        # PAT margin compression: fy24 → fy25
        pm25 = py.get("fy25", {}).get("pat_margin")
        pm24 = py.get("fy24", {}).get("pat_margin")
        m["pat_margin_compression_pp"] = (
            (pm25 - pm24) if (pm25 is not None and pm24 is not None) else None
        )

        # ── Trends over fy23-fy25 ─────────────────────────────────────────────
        m["roce_trend"] = detect_trend([
            py["fy23"].get("roce"), py["fy24"].get("roce"), py["fy25"].get("roce")
        ])
        m["roe_trend"] = detect_trend([
            py["fy23"].get("roe"), py["fy24"].get("roe"), py["fy25"].get("roe")
        ])
        m["cfo_trend"] = detect_trend([
            raw.get("fy23", {}).get("cfo"),
            raw.get("fy24", {}).get("cfo"),
            raw.get("fy25", {}).get("cfo"),
        ])
        m["pat_margin_trend"] = detect_trend([
            py["fy23"].get("pat_margin"),
            py["fy24"].get("pat_margin"),
            py["fy25"].get("pat_margin"),
        ])

        # ── Discontinuity detection ────────────────────────────────────────────
        m["discontinuity"] = self._detect_discontinuity(raw)

        # ── Context flags ─────────────────────────────────────────────────────
        m["context_flags"] = self._build_context_flags(raw, per_year, m)

        return m

    def _by_year(self, data: Dict, key: str) -> Dict:
        """Build {FY22: val, FY23: val, FY24: val, FY25: val} for a metric."""
        return {
            yr.upper(): data.get(yr, {}).get(key)
            for yr in YEARS
        }

    def _detect_discontinuity(self, raw: Dict) -> Dict:
        """
        Flag if revenue changed >50% between adjacent years — indicates M&A,
        demerger, or restructuring that makes CAGR misleading.
        """
        pairs = [("fy22", "fy23"), ("fy23", "fy24"), ("fy24", "fy25")]
        for yr_a, yr_b in pairs:
            ra = raw.get(yr_a, {}).get("revenue")
            rb = raw.get(yr_b, {}).get("revenue")
            if ra and rb and ra > 0:
                change = abs((rb - ra) / ra * 100)
                if change > 50:
                    return {
                        "discontinuous": True,
                        "reason": (
                            f"Revenue changed {change:.1f}% between "
                            f"{yr_a.upper()}→{yr_b.upper()} (possible M&A/demerger)"
                        ),
                    }
        return {"discontinuous": False}

    def _build_context_flags(self, raw: Dict, per_year: Dict, m: Dict) -> List[str]:
        """Generate analyst-facing context flags."""
        flags = []
        py = per_year

        # Capex >5% of revenue
        for yr in YEARS:
            rev  = raw.get(yr, {}).get("revenue")
            capx = raw.get(yr, {}).get("capex")
            if rev and capx and rev > 0:
                pct = (capx / rev) * 100
                if pct > 5:
                    flags.append(
                        f"Capex >{pct:.1f}% of revenue in {yr.upper()} "
                        f"(Rs.{capx:.0f} Cr)"
                    )

        # CFO negative
        for yr in YEARS:
            cfo = raw.get(yr, {}).get("cfo")
            if cfo is not None and cfo < 0:
                flags.append(f"CFO negative in {yr.upper()} (Rs.{cfo:.0f} Cr)")

        # Operating margin compression >2pp YoY
        adj_pairs = [("fy23", "fy24"), ("fy24", "fy25")]
        for yr_a, yr_b in adj_pairs:
            om_a = py.get(yr_a, {}).get("operating_margin")
            om_b = py.get(yr_b, {}).get("operating_margin")
            if om_a is not None and om_b is not None:
                delta = om_b - om_a
                if delta < -2:
                    flags.append(
                        f"Operating margin compressed {abs(delta):.1f}pp "
                        f"in {yr_b.upper()}"
                    )

        # PAT decline >30% YoY
        for yr_a, yr_b in adj_pairs:
            pa = raw.get(yr_a, {}).get("pat")
            pb = raw.get(yr_b, {}).get("pat")
            if pa and pb:
                chg = calculate_percentage_change(pb, pa)
                if chg is not None and chg < -30:
                    flags.append(
                        f"PAT declined {abs(chg):.1f}% in {yr_b.upper()}"
                    )

        # ROCE declined >10pp over full period
        roce22 = py.get("fy22", {}).get("roce")
        roce25 = py.get("fy25", {}).get("roce")
        if roce22 and roce25:
            delta = roce25 - roce22
            if delta < -10:
                flags.append(
                    f"ROCE declined {abs(delta):.1f}pp from FY22→FY25 "
                    f"({roce22:.1f}%→{roce25:.1f}%)"
                )

        # Discontinuity
        if m.get("discontinuity", {}).get("discontinuous"):
            flags.append(m["discontinuity"]["reason"])

        return flags


# ============================================================================
# 3. TIER CHECKER
# ALL-must-pass logic: PASS only if zero FAILs (SKIPs allowed).
# ============================================================================

class TierChecker:
    """
    Builds pass/fail checklists for Tier 1, 2, 3.
    Uses the same keys and logic as tier_analysis.py so outputs are compatible.
    """

    # Banking-specific Tier 1 thresholds (kept here — only TierChecker uses them)
    BANKING_T1 = {
        "roe_min":  15.0,
        "nim_min":   3.5,
    }

    def __init__(self, is_nbfc: bool, is_banking: bool):
        self.is_nbfc    = is_nbfc
        self.is_banking = is_banking

    # ── TIER 1 ────────────────────────────────────────────────────────────────

    def check_tier1(self, per_year: Dict, multi: Dict) -> Dict:
        """
        ALL must pass:
          1. ROCE ≥18% for 2+ of 3 recent years  (NBFC: ROE ≥15% instead)
          2. ROE  ≥15% for 2+ of 3 recent years
          3. PAT CAGR 3Y ≥12%
          4. FCF positive in 2 of 3 recent years
          5. Revenue stable or growing (CAGR ≥ -5%)
        """
        cl = {}
        fy25 = per_year.get("fy25", {})

        # 1. ROCE / ROE for NBFCs
        if self.is_nbfc or self.is_banking:
            roe_yrs = multi.get("roe_years_above_15", 0)
            cl["roce_or_roe_check"] = {
                "label":     "ROE ≥15% for 2+ years (NBFC/Bank: ROE replaces ROCE)",
                "value":     roe_yrs,
                "threshold": 2,
                "unit":      "years",
                "result":    "PASS" if roe_yrs >= 2 else "FAIL",
                "by_year":   multi.get("roe_by_year", {}),
                "note":      "ROE used as capital efficiency proxy",
            }
            # For banking: also check NIM
            if self.is_banking:
                nim25 = per_year.get("fy25", {}).get("nim")
                cl["nim_check"] = {
                    "label":     f"NIM ≥{self.BANKING_T1['nim_min']}% (Bank threshold)",
                    "value":     nim25,
                    "threshold": self.BANKING_T1["nim_min"],
                    "unit":      "%",
                    "result":    (
                        "PASS" if (nim25 is not None and nim25 >= self.BANKING_T1["nim_min"])
                        else ("SKIP" if nim25 is None else "FAIL")
                    ),
                }
        else:
            roce_yrs   = multi.get("roce_years_above_18", 0)
            latest_roce = fy25.get("roce")
            borderline  = (
                latest_roce is not None and
                T1["roce_review_min"] <= latest_roce < T1["roce_min"]
            )
            cl["roce_check"] = {
                "label":     "ROCE ≥18% for 2+ of 3 years",
                "value":     roce_yrs,
                "threshold": 2,
                "unit":      "years",
                "result":    "PASS" if roce_yrs >= 2 else "FAIL",
                "by_year":   multi.get("roce_by_year", {}),
                "latest":    latest_roce,
                "note":      (
                    f"BORDERLINE: {latest_roce:.1f}% in 15-18% review range"
                    if borderline else None
                ),
            }

        # 2. ROE ≥15%
        roe_yrs = multi.get("roe_years_above_15", 0)
        cl["roe_check"] = {
            "label":     "ROE ≥15% for 2+ of 3 years",
            "value":     roe_yrs,
            "threshold": 2,
            "unit":      "years",
            "result":    "PASS" if roe_yrs >= 2 else "FAIL",
            "by_year":   multi.get("roe_by_year", {}),
        }

        # 3. PAT CAGR
        pat_cagr = multi.get("pat_cagr_3y")
        if pat_cagr is not None:
            cl["pat_cagr_check"] = {
                "label":     "PAT CAGR 3Y ≥12%",
                "value":     pat_cagr,
                "threshold": T1["pat_cagr_min"],
                "unit":      "%",
                "result":    "PASS" if pat_cagr >= T1["pat_cagr_min"] else "FAIL",
                "by_year":   multi.get("pat_by_year", {}),
            }
        else:
            cl["pat_cagr_check"] = {
                "label":     "PAT CAGR 3Y ≥12%",
                "value":     None,
                "threshold": T1["pat_cagr_min"],
                "unit":      "%",
                "result":    "SKIP",
                "note":      multi.get("pat_cagr_note", "PAT CAGR unavailable"),
                "pat_positive_years": multi.get("pat_positive_years", 0),
            }

        # 4. FCF positive 2 of 3 years
        fcf_yrs = multi.get("fcf_positive_years", 0)
        data_yrs = multi.get("fcf_data_years", 3)
        if data_yrs >= 2:
            cl["fcf_check"] = {
                "label":      "FCF positive in 2 of 3 years",
                "value":      fcf_yrs,
                "threshold":  T1["fcf_positive_yrs"],
                "unit":       "years",
                "result":     "PASS" if fcf_yrs >= T1["fcf_positive_yrs"] else "FAIL",
                "by_year":    multi.get("fcf_by_year", {}),
                "data_years": data_yrs,
            }
        else:
            cl["fcf_check"] = {
                "label":      "FCF positive in 2 of 3 years",
                "value":      fcf_yrs,
                "threshold":  T1["fcf_positive_yrs"],
                "unit":       "years",
                "result":     "SKIP",
                "note":       f"FCF data available for {data_yrs}/3 years only",
            }

        # 5. Revenue stable / growing
        rev_cagr = multi.get("revenue_cagr_3y")
        if rev_cagr is not None:
            cl["revenue_check"] = {
                "label":     "Revenue stable or growing (CAGR ≥ -5%)",
                "value":     rev_cagr,
                "threshold": -5.0,
                "unit":      "% CAGR",
                "result":    "PASS" if rev_cagr >= -5.0 else "FAIL",
                "by_year":   multi.get("revenue_by_year", {}),
            }
        else:
            cl["revenue_check"] = {
                "label":     "Revenue stable or growing",
                "value":     None,
                "threshold": -5.0,
                "unit":      "% CAGR",
                "result":    "SKIP",
                "note":      "Revenue CAGR unavailable",
            }

        cl["overall"] = self._verdict(cl)
        return cl

    # ── TIER 2 ────────────────────────────────────────────────────────────────

    def check_tier2(self, per_year: Dict, multi: Dict) -> Dict:
        """
        ALL must pass:
          1. Revenue CAGR 3Y ≥25%
          2. Operating profit positive 2+ of 3 years
          3. PAT positive 2 of 3 years
          4. CFO positive or improving trend
          5. ROCE ≥12% OR improving trend
        """
        cl = {}
        fy25 = per_year.get("fy25", {})

        rev_cagr = multi.get("revenue_cagr_3y")
        cl["revenue_cagr_check"] = {
            "label":     "Revenue CAGR 3Y ≥25%",
            "value":     rev_cagr,
            "threshold": T2["revenue_cagr_min"],
            "unit":      "%",
            "result":    (
                "PASS" if (rev_cagr is not None and rev_cagr >= T2["revenue_cagr_min"])
                else ("SKIP" if rev_cagr is None else "FAIL")
            ),
        }

        op_yrs = multi.get("op_profit_positive_years", 0)
        cl["op_profit_check"] = {
            "label":     "Operating profit positive in 2+ of 3 years",
            "value":     op_yrs,
            "threshold": T2["op_profit_yrs"],
            "unit":      "years",
            "result":    "PASS" if op_yrs >= T2["op_profit_yrs"] else "FAIL",
        }

        pat_yrs = multi.get("pat_positive_years", 0)
        cl["pat_positive_check"] = {
            "label":     "PAT positive in 2 of 3 years",
            "value":     pat_yrs,
            "threshold": T2["pat_positive_yrs"],
            "unit":      "years",
            "result":    "PASS" if pat_yrs >= T2["pat_positive_yrs"] else "FAIL",
            "by_year":   multi.get("pat_by_year", {}),
        }

        cfo_yrs  = multi.get("cfo_positive_years", 0)
        cfo_trnd = multi.get("cfo_trend", "unknown")
        cfo_pass = (cfo_yrs >= 2) or (cfo_trnd in ("↑", "improving"))
        cl["cfo_check"] = {
            "label":          "CFO positive or improving trend",
            "positive_years": cfo_yrs,
            "trend":          cfo_trnd,
            "result":         "PASS" if cfo_pass else "FAIL",
            "by_year":        multi.get("cfo_by_year", {}),
        }

        roce25    = fy25.get("roce")
        roce_trnd = multi.get("roce_trend", "unknown")
        roce_pass = (
            (roce25 is not None and roce25 >= T2["roce_min"])
            or roce_trnd in ("↑", "improving")
        )
        cl["roce_check"] = {
            "label":     "ROCE ≥12% OR improving trend",
            "value":     roce25,
            "threshold": T2["roce_min"],
            "trend":     roce_trnd,
            "result":    (
                "PASS" if roce_pass
                else ("SKIP" if roce25 is None and roce_trnd == "unknown" else "FAIL")
            ),
            "by_year":   multi.get("roce_by_year", {}),
        }

        cl["overall"] = self._verdict(cl)
        return cl

    # ── TIER 3 ────────────────────────────────────────────────────────────────

    def check_tier3(self, per_year: Dict, multi: Dict) -> Dict:
        """
        Tier 3 — Scalers (relaxed):
          1. Revenue CAGR 3Y ≥40%
          2. Gross margin stable or improving
          3. Cash burn slowing (CFO improving or FCF improving)
        """
        cl = {}
        fy25 = per_year.get("fy25", {})
        fy22 = per_year.get("fy22", {})

        rev_cagr = multi.get("revenue_cagr_3y")
        cl["revenue_cagr_check"] = {
            "label":     "Revenue CAGR 3Y ≥40% (hyper-growth)",
            "value":     rev_cagr,
            "threshold": T3["revenue_cagr_min"],
            "unit":      "%",
            "result":    (
                "PASS" if (rev_cagr is not None and rev_cagr >= T3["revenue_cagr_min"])
                else ("SKIP" if rev_cagr is None else "FAIL")
            ),
        }

        gm25 = fy25.get("operating_margin")   # gross margin proxy
        gm22 = fy22.get("operating_margin")
        if gm25 is not None and gm22 is not None:
            delta  = gm25 - gm22
            stable = delta >= -2.0
            cl["gross_margin_check"] = {
                "label":    "Operating margin stable or improving (≤2pp compression)",
                "fy22":     gm22,
                "fy25":     gm25,
                "delta_pp": round(delta, 2),
                "result":   "PASS" if stable else "FAIL",
            }
        else:
            cl["gross_margin_check"] = {
                "label":  "Operating margin stable or improving",
                "result": "SKIP",
                "note":   "Margin data unavailable",
            }

        cfo_trnd = multi.get("cfo_trend", "unknown")
        fcf_by_yr = multi.get("fcf_by_year", {})
        fcf25 = fcf_by_yr.get("FY25")
        fcf22 = fcf_by_yr.get("FY22")
        if cfo_trnd in ("↑", "improving"):
            burn_slowing = True
        elif fcf25 is not None and fcf22 is not None:
            burn_slowing = fcf25 > fcf22
        else:
            burn_slowing = None

        cl["cash_burn_check"] = {
            "label":     "Cash burn slowing (CFO/FCF improving)",
            "cfo_trend": cfo_trnd,
            "fcf_fy22":  fcf22,
            "fcf_fy25":  fcf25,
            "result":    (
                "PASS" if burn_slowing is True
                else ("SKIP" if burn_slowing is None else "FAIL")
            ),
        }

        cl["overall"] = self._verdict(cl)
        return cl

    # ── HELPER ────────────────────────────────────────────────────────────────

    def _verdict(self, cl: Dict) -> Dict:
        """ALL-must-pass: zero FAILs → PASS. SKIPs allowed."""
        fails  = [k for k, v in cl.items()
                  if isinstance(v, dict) and v.get("result") == "FAIL"]
        skips  = [k for k, v in cl.items()
                  if isinstance(v, dict) and v.get("result") == "SKIP"]
        passes = [k for k, v in cl.items()
                  if isinstance(v, dict) and v.get("result") == "PASS"]
        return {
            "pass":    len(fails) == 0,
            "passes":  passes,
            "fails":   fails,
            "skips":   skips,
            "summary": (
                f"{len(passes)} pass, {len(fails)} fail, {len(skips)} skip"
                f" → {'PASS' if not fails else 'FAIL'}"
            ),
        }


# ============================================================================
# 4. DEMOTION CHECKER
# ============================================================================

class DemotionChecker:
    """
    is_nbfc / is_banking: when True, FCF and CFO-based triggers are suppressed.
    For NBFCs and banks, loan disbursements run through operating cash flows,
    so negative CFO/FCF signals growth in the loan book, not cash burn.
    """

    def __init__(self, is_nbfc: bool = False, is_banking: bool = False):
        self.is_nbfc    = is_nbfc
        self.is_banking = is_banking

    def check(self, per_year: Dict, multi: Dict) -> List[Dict]:
        triggers = []

        fy24 = per_year.get("fy24", {})
        fy25 = per_year.get("fy25", {})

        roce24 = fy24.get("roce")
        roce25 = fy25.get("roce")

        # AUTO: ROCE <15% for 2 consecutive years
        if (roce24 is not None and roce25 is not None
                and roce24 < T1["roce_review_min"]
                and roce25 < T1["roce_review_min"]):
            triggers.append({
                "severity": "AUTOMATIC",
                "type":     "roce_sustained_low",
                "message":  (
                    f"ROCE below 15% for 2 consecutive years "
                    f"(FY24: {roce24:.1f}%, FY25: {roce25:.1f}%)"
                ),
                "action": "DEMOTE",
            })

        # AUTO: PAT YoY decline >30%
        pat_yoy = multi.get("pat_yoy_fy25")
        if pat_yoy is not None and pat_yoy < DEMOTION_AUTO["pat_yoy_decline"]:
            triggers.append({
                "severity": "AUTOMATIC",
                "type":     "pat_sharp_decline",
                "message":  (
                    f"PAT declined {abs(pat_yoy):.1f}% in FY25 "
                    f"(threshold: >{abs(DEMOTION_AUTO['pat_yoy_decline'])}%)"
                ),
                "action": "DEMOTE_OR_REVIEW",
            })

        # AUTO: FCF negative 2 consecutive years
        # Skipped for NBFCs/banks — negative FCF means growing loan book, not cash burn
        fcf_by_yr = multi.get("fcf_by_year", {})
        fcf24 = fcf_by_yr.get("FY24")
        fcf25 = fcf_by_yr.get("FY25")
        if (not (self.is_nbfc or self.is_banking)
                and fcf24 is not None and fcf25 is not None
                and fcf24 < 0 and fcf25 < 0):
            triggers.append({
                "severity": "AUTOMATIC",
                "type":     "fcf_consecutive_negative",
                "message":  (
                    f"FCF negative 2 consecutive years "
                    f"(FY24: Rs.{fcf24:.0f} Cr, FY25: Rs.{fcf25:.0f} Cr)"
                ),
                "action": "DEMOTE_OR_REVIEW",
            })

        # AUTO: Margin compression >5pp
        mcomp = multi.get("pat_margin_compression_pp")
        if mcomp is not None and mcomp < DEMOTION_AUTO["margin_compression_pp"]:
            triggers.append({
                "severity": "AUTOMATIC",
                "type":     "severe_margin_compression",
                "message":  (
                    f"PAT margin compressed {abs(mcomp):.1f}pp in FY25 "
                    f"(threshold: >{abs(DEMOTION_AUTO['margin_compression_pp'])}pp)"
                ),
                "action": "DEMOTE_OR_REVIEW",
            })

        # REVIEW: ROCE borderline 15-18%
        if roce25 is not None and T1["roce_review_min"] <= roce25 < T1["roce_min"]:
            triggers.append({
                "severity": "REVIEW",
                "type":     "roce_borderline",
                "message":  (
                    f"ROCE {roce25:.1f}% in FY25 — borderline 15-18% range"
                ),
                "action": "REVIEW",
            })

        # REVIEW: CFO negative 1 year
        # Skipped for NBFCs/banks — CFO negativity reflects loan disbursements
        cfo25 = fy25.get("cfo") or per_year.get("fy25", {}).get("cfo")
        if (not (self.is_nbfc or self.is_banking)
                and cfo25 is not None and cfo25 < 0):
            triggers.append({
                "severity": "REVIEW",
                "type":     "cfo_negative",
                "message":  f"CFO negative in FY25 (Rs.{cfo25:.0f} Cr)",
                "action":   "REVIEW",
            })

        # REVIEW: Mild revenue decline
        rev_yoy = multi.get("revenue_yoy_fy25")
        if rev_yoy is not None and -10.0 < rev_yoy < 0:
            triggers.append({
                "severity": "REVIEW",
                "type":     "mild_revenue_decline",
                "message":  f"Revenue declined {abs(rev_yoy):.1f}% in FY25",
                "action":   "REVIEW",
            })

        # REVIEW: Moderate margin compression 2-5pp
        if mcomp is not None and DEMOTION_AUTO["margin_compression_pp"] < mcomp < -2.0:
            triggers.append({
                "severity": "REVIEW",
                "type":     "moderate_margin_compression",
                "message":  f"PAT margin compressed {abs(mcomp):.1f}pp in FY25",
                "action":   "REVIEW",
            })

        return triggers


# ============================================================================
# 5. CLASSIFIER
# Combines checklists + triggers into final tier + recommendation.
# ============================================================================

class Classifier:

    def __init__(self, is_nbfc: bool = False, is_banking: bool = False):
        self.is_nbfc    = is_nbfc
        self.is_banking = is_banking

    def classify(
        self,
        t1_cl: Dict, t2_cl: Dict, t3_cl: Dict,
        demotion_triggers: List[Dict],
        per_year: Dict, multi: Dict,
    ) -> tuple:
        """
        Returns (final_tier, active_checklist, confidence, recommendation_dict)
        """
        t1_pass = t1_cl["overall"]["pass"]
        t2_pass = t2_cl["overall"]["pass"]

        # ── ROCE override ─────────────────────────────────────────────────────
        # A company with ROCE ≥18% for 2+ years AND ROE ≥15% for 2+ years is
        # a capital compounder by definition. One bad year (PAT CAGR miss, revenue
        # dip) should NOT push it to Tier 3. The correct signal is Tier 1 WATCH.
        #
        # This handles the Asian Paints FY25 case: ROCE 32%, ROE strong, but
        # PAT CAGR 6.56% due to a single down year → still Tier 1, not Tier 3.
        #
        # Override only fires when T1 failed purely on growth metrics, not when
        # ROCE itself has been weak for 2+ years (roce_sustained_low trigger).
        roce_override = False
        if not t1_pass:
            roce_yrs = multi.get("roce_years_above_18", 0)
            roe_yrs  = multi.get("roe_years_above_15", 0)
            t1_fails = t1_cl["overall"]["fails"]
            # ROCE and ROE checks must themselves be passing
            roce_check_pass = "roce_check" not in t1_fails
            roe_check_pass  = "roe_check"  not in t1_fails
            # Only override growth-metric failures (PAT CAGR, revenue, FCF)
            # Never override if ROCE itself is failing
            growth_only_fails = all(
                f in ("pat_cagr_check", "revenue_check", "fcf_check")
                for f in t1_fails
            )
            if roce_yrs >= 2 and roe_yrs >= 2 and growth_only_fails:
                roce_override = True

        # ── Tier 3 scaler lock ────────────────────────────────────────────────
        # A company that has NEVER had positive ROCE across all 4 years is a
        # pre-profitability scaler by definition — even if it passes Tier 2's
        # growth checks. Lock it at Tier 3 so the RAG system frames it correctly.
        #
        # This handles Zomato: passes T2 on revenue CAGR 69%, but ROCE has been
        # negative every year (FY22: -7.3%, FY23: -5.0%, FY24: 1.8%, FY25: 2.8%).
        # Note: FY24/25 ROCE is positive but tiny (<3%) — "never meaningfully positive"
        # threshold is set at 5% to exclude near-zero noise.
        roce_by_yr = multi.get("roce_by_year", {})
        roce_values = [v for v in roce_by_yr.values() if v is not None]
        never_profitable_roce = (
            len(roce_values) >= 3
            and all(v < 5.0 for v in roce_values)
        )
        t3_scaler_lock = (
            never_profitable_roce
            and t3_cl.get("revenue_cagr_check", {}).get("result") == "PASS"
            and not (self.is_nbfc or self.is_banking)  # NBFCs never have meaningful ROCE
        )

        # Determine base tier
        if t1_pass or roce_override:
            base_tier  = 1
            active_cl  = t1_cl
            if roce_override:
                active_cl = dict(t1_cl)   # copy so we can annotate
                active_cl["_override_note"] = (
                    "ROCE override applied: strong capital efficiency "
                    f"(ROCE ≥18% for {multi.get('roce_years_above_18',0)}/3 years, "
                    f"ROE ≥15% for {multi.get('roe_years_above_15',0)}/3 years). "
                    f"Growth metric failures: {t1_cl['overall']['fails']}. "
                    "Action set to WATCH."
                )
        elif t3_scaler_lock:
            # Passes T2 on paper but ROCE has never been meaningful → Tier 3 scaler
            base_tier = 3
            active_cl = dict(t3_cl)
            active_cl["_override_note"] = (
                "Tier 3 scaler lock: ROCE never exceeded 5% across all years "
                f"({roce_by_yr}). "
                "Revenue CAGR qualifies for T2/T3 but capital returns have not "
                "materialised — classify as pre-profitability scaler."
            )
        elif t2_pass:
            base_tier  = 2
            active_cl  = t2_cl
        elif t3_cl.get("revenue_cagr_check", {}).get("result") == "PASS":
            base_tier  = 3
            active_cl  = t3_cl
        else:
            base_tier  = 3
            active_cl  = t3_cl

        # Apply demotion logic
        auto = [t for t in demotion_triggers if t["severity"] == "AUTOMATIC"]
        review = [t for t in demotion_triggers if t["severity"] == "REVIEW"]

        final_tier = base_tier
        action     = "HOLD"
        reasons    = []

        if base_tier == 1 and auto:
            severe = sum(1 for t in auto
                         if t["type"] in ("pat_sharp_decline",
                                          "severe_margin_compression",
                                          "roce_sustained_low"))
            if severe >= 2:
                final_tier = 2
                action = "DEMOTE"
                reasons.append(
                    f"{len(auto)} automatic trigger(s) fired — demoting to Tier 2"
                )
            else:
                action = "REVIEW"
                reasons.append(
                    f"{len(auto)} automatic trigger(s) — keeping Tier 1, review required"
                )
        elif base_tier == 1 and review:
            action = "WATCH"
            reasons.append(
                f"{len(review)} review trigger(s) — monitor closely"
            )
        elif base_tier == 2:
            action = "HOLD"
            reasons.append("Tier 2 growth stock — monitor for Tier 1 graduation")
        elif base_tier == 3:
            action = "WATCH"
            reasons.append("Tier 3 scaler — verify growth sustainability")

        if not reasons:
            reasons.append(f"Stable Tier {final_tier} — no demotion signals")

        # ROCE override always produces WATCH regardless of other signals
        if roce_override and action == "HOLD":
            action = "WATCH"
            reasons.append(
                "ROCE override active — monitor PAT CAGR and revenue recovery"
            )

        # Confidence
        t1_skips = len(t1_cl["overall"]["skips"])
        t2_skips = len(t2_cl["overall"]["skips"])
        borderline = any(
            t["type"] in ("roce_borderline", "moderate_margin_compression")
            for t in demotion_triggers
        )
        total_skips = t1_skips + t2_skips

        if total_skips > 2:
            confidence = "LOW"
        elif total_skips > 0 or borderline or auto:
            confidence = "MEDIUM"
        else:
            confidence = "HIGH"

        recommendation = {
            "action":    action,
            "reasoning": ". ".join(reasons),
        }

        return final_tier, active_cl, confidence, recommendation


# ============================================================================
# 6. MAIN PIPELINE
# ============================================================================

class _CompanyStub:
    """
    Minimal stand-in for companies not yet registered in company_master.py.
    Allows processing to proceed — update company_master.py afterwards to
    set the correct expected_tier and sector.
    """
    def __init__(self, name: str):
        self.canonical_name = name
        self.sector         = "Unknown — update company_master.py"
        self.expected_tier  = 0   # 0 = not yet set


def process_company(
    company_name: str,
    structured_dir: Path,
    output_dir: Path,
    logger,
) -> bool:
    """Full pipeline for one company. Returns True on success."""

    company_meta = get_company(company_name)
    if not company_meta:
        logger.warning(
            f"  {company_name}: not in company_master — processing with defaults. "
            f"Add to company_master.py to set expected_tier and sector."
        )
        company_meta = _CompanyStub(company_name)

    company_dir = structured_dir / company_name
    if not company_dir.exists():
        logger.error(f"{company_name}: directory not found at {company_dir}")
        return False

    # ── Load files ────────────────────────────────────────────────────────────
    fy_data = {}
    for yr in YEARS:
        path = company_dir / f"{yr}.json"
        data = safe_read_json(path) if path.exists() else None
        fy_data[yr] = data
        if data is None:
            logger.warning(f"  {yr}.json not found — will use screener fallback")

    screener_path = company_dir / "screener_financials.json"
    screener_data = safe_read_json(screener_path) if screener_path.exists() else None
    if screener_data is None:
        logger.warning(f"  screener_financials.json not found — no fallback available")

    # ── Extract raw metrics ───────────────────────────────────────────────────
    _is_nbfc    = is_nbfc(company_name)
    _is_banking = is_banking(company_name)

    extractor = RawExtractor(logger)
    raw = {}
    for yr in YEARS:
        raw[yr] = extractor.extract_year(yr, fy_data.get(yr), screener_data)
        logger.debug(
            f"  {yr}: revenue={raw[yr].get('revenue')}, "
            f"pat={raw[yr].get('pat')}, "
            f"cfo={raw[yr].get('cfo')}, "
            f"roce-inputs: op={raw[yr].get('operating_profit')}, "
            f"equity={raw[yr].get('total_equity')}, "
            f"debt={raw[yr].get('total_debt')}"
        )

    # ── Build derived metrics ─────────────────────────────────────────────────
    builder = MetricBuilder(_is_nbfc, _is_banking, logger)
    built   = builder.build(raw)
    per_year = built["per_year"]
    multi    = built["multi_year"]

    logger.info(
        f"  Revenue CAGR 3Y: {multi.get('revenue_cagr_3y')}, "
        f"PAT CAGR 3Y: {multi.get('pat_cagr_3y')}, "
        f"ROCE FY25: {per_year['fy25'].get('roce')}"
    )

    # ── Run checklists ────────────────────────────────────────────────────────
    checker  = TierChecker(_is_nbfc, _is_banking)
    t1_cl    = checker.check_tier1(per_year, multi)
    t2_cl    = checker.check_tier2(per_year, multi)
    t3_cl    = checker.check_tier3(per_year, multi)

    logger.info(
        f"  T1 checklist: {t1_cl['overall']['summary']} | "
        f"T2: {t2_cl['overall']['summary']}"
    )

    # ── Demotion triggers ─────────────────────────────────────────────────────
    dem_chkr          = DemotionChecker(is_nbfc=_is_nbfc, is_banking=_is_banking)
    demotion_triggers = dem_chkr.check(per_year, multi)

    # ── Final classification ──────────────────────────────────────────────────
    clf = Classifier(is_nbfc=_is_nbfc, is_banking=_is_banking)
    final_tier, active_cl, confidence, recommendation = clf.classify(
        t1_cl, t2_cl, t3_cl, demotion_triggers, per_year, multi
    )

    match_sym = "✓" if final_tier == company_meta.expected_tier else "≠"
    logger.info(
        f"  {match_sym} Tier {final_tier} ({confidence}) "
        f"[expected: {company_meta.expected_tier}]"
    )
    if demotion_triggers:
        for t in demotion_triggers:
            logger.info(f"    [{t['severity']}] {t['message']}")

    # ── Build output JSON ─────────────────────────────────────────────────────
    # This schema is what tier_analysis.py reads via _enrich_from_tier_file()
    # Field names match what tier_analysis.py's _calculate_tier_from_scratch()
    # produces — so the retrieval layer can skip recalculation entirely.

    output = {
        "company":         company_name,
        "canonical_name":  getattr(company_meta, "canonical_name", company_name),
        "sector":          getattr(company_meta, "sector", ""),
        "suggested_tier":  final_tier,
        "expected_tier":   company_meta.expected_tier,
        "confidence":      confidence,
        "is_nbfc":         _is_nbfc,
        "is_banking":      _is_banking,
        "analysis_date":   datetime.now().isoformat(),

        # Per-year flat dicts (tier_analysis.py calls these fy23/fy24/fy25)
        "fy22": _round_dict(per_year.get("fy22", {})),
        "fy23": _round_dict(per_year.get("fy23", {})),
        "fy24": _round_dict(per_year.get("fy24", {})),
        "fy25": _round_dict(per_year.get("fy25", {})),

        # Aggregated multi-year dict (tier_analysis.py reads this directly)
        "multi_year": _round_dict(multi),

        # Pre-computed checklists (saves recalculation at query time)
        "tier1_checklist":   t1_cl,
        "tier2_checklist":   t2_cl,
        "tier3_checklist":   t3_cl,
        "active_checklist":  active_cl,

        # Demotion triggers (refreshed at query time in tier_analysis.py)
        "demotion_triggers": demotion_triggers,

        # Recommendation
        "recommendation": recommendation,
    }

    # ── Save ──────────────────────────────────────────────────────────────────
    out_path = output_dir / f"{company_name}_tier_analysis.json"
    if safe_write_json(output, out_path):
        logger.info(f"  Saved → {out_path}")
        return True
    else:
        logger.error(f"  Failed to write {out_path}")
        return False


# ── Utility ───────────────────────────────────────────────────────────────────

def _round_dict(d: Dict) -> Dict:
    """Round floats to 2 decimal places for clean JSON output."""
    out = {}
    for k, v in d.items():
        if isinstance(v, float):
            out[k] = round(v, 2)
        elif isinstance(v, dict):
            out[k] = _round_dict(v)
        elif isinstance(v, list):
            out[k] = v   # lists (context_flags, etc.) pass through unchanged
        else:
            out[k] = v
    return out


# ============================================================================
# ENTRY POINT
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Tier Classifier — Phase 1.5 (11 companies)"
    )
    parser.add_argument(
        "--structured-dir", type=Path,
        default=Path("/home/rushi/dalal_street/rag/data/processed/structured"),
        help="Directory containing per-company structured JSON folders",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("/home/rushi/dalal_street/rag/data/processed/tier_classifications"),
        help="Output directory for tier analysis JSONs",
    )
    parser.add_argument(
        "--company", type=str, default=None,
        help="Process single company by name (default: all companies)",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Enable debug-level metric logging",
    )
    args = parser.parse_args()

    logger = get_logger("tier_classifier")
    if args.debug:
        import logging
        logger.setLevel(logging.DEBUG)

    ensure_directory(args.output_dir)

    if args.company:
        companies = [args.company]
    else:
        # Discover from disk — every subdirectory that has at least one fyXX.json
        companies = sorted([
            d.name for d in args.structured_dir.iterdir()
            if d.is_dir() and any((d / f"{yr}.json").exists() for yr in YEARS)
        ])
        logger.info(f"Discovered {len(companies)} companies from {args.structured_dir}")

    logger.info("=" * 70)
    logger.info("TIER CLASSIFIER  —  Phase 1.5")
    logger.info(f"Companies: {len(companies)}  |  Output: {args.output_dir}")
    logger.info("=" * 70)

    results = {"pass": [], "fail": [], "mismatch": []}

    for company in companies:
        logger.info(f"\n{'─' * 50}")
        logger.info(f"  {company}")
        logger.info(f"{'─' * 50}")

        ok = process_company(company, args.structured_dir, args.output_dir, logger)

        if ok:
            results["pass"].append(company)
        else:
            results["fail"].append(company)

    logger.info("\n" + "=" * 70)
    logger.info("SUMMARY")
    logger.info("=" * 70)
    logger.info(f"Processed: {len(results['pass'])} ok, {len(results['fail'])} failed")
    if results["fail"]:
        logger.warning(f"Failed: {results['fail']}")
    logger.info("DONE")


if __name__ == "__main__":
    main()