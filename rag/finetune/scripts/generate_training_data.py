#!/usr/bin/env python3
"""
Generate ChatML fine-tuning data from existing tier analysis JSONs and chunk files.

No LLM calls are made. Every pair is programmatically templated from structured
artifacts already present on disk.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


ROOT = Path(__file__).resolve().parent.parent.parent
TIER_DIR = ROOT / "data" / "processed" / "tier_classifications"
CHUNK_DIR = ROOT / "data" / "processed" / "chunks"
OUTPUT_DIR = ROOT / "finetune" / "data"
TRAIN_PATH = OUTPUT_DIR / "train_pairs.jsonl"
VAL_PATH = OUTPUT_DIR / "val_pairs.jsonl"
STATS_PATH = OUTPUT_DIR / "dataset_stats.json"

SYSTEM_PROMPT = (
    "You are a financial analyst specializing in Indian equity markets. "
    "Answer questions about company financials with specific numbers, always "
    "attributing each figure to its source using [Source: Company FY Section] "
    "format. Use the three-tier framework: Tier 1 = capital compounders "
    "(ROCE >=18%, ROE >=15%, PAT CAGR >=12%, FCF positive 2/3 years), "
    "Tier 2 = growth stocks (Revenue CAGR >=25%), Tier 3 = pre-profitability "
    "scalers (Revenue CAGR >=40%). Be precise, cite every number, and flag "
    "data gaps explicitly."
)

PAIR_TARGETS = {"1": 400, "2": 400, "3": 400, "4": 300, "5": 300}
RAW_TARGETS = {pair_type: target * 2 for pair_type, target in PAIR_TARGETS.items()}
VAL_COUNTS = {"1": 40, "2": 40, "3": 40, "4": 30, "5": 30}
PRIMARY_YEAR = "fy25"
PRIORITY_PAIR = frozenset({"Asian_Paints", "Berger_Paints"})

PEER_CLUSTERS = [
    ["Asian_Paints", "Berger_Paints", "Pidilite"],
    ["Asian_Paints", "Berger_Paints"],
    ["Titan_Company", "Kalyan_Jewellers"],
    ["Dixon_Technologies", "Polycab"],
    ["Bajaj_Finance", "HDFC_Bank"],
    ["Marico", "Pidilite"],
]

DISPLAY_NAMES = {
    "Asian_Paints": "Asian Paints",
    "Bajaj_Finance": "Bajaj Finance",
    "Berger_Paints": "Berger Paints",
    "Dixon_Technologies": "Dixon Technologies",
    "HDFC_Bank": "HDFC Bank",
    "Kalyan_Jewellers": "Kalyan Jewellers",
    "Marico": "Marico",
    "Pidilite": "Pidilite",
    "Polycab": "Polycab",
    "Titan_Company": "Titan Company",
    "Zomato": "Zomato",
}

METRICS: Dict[str, Dict[str, str]] = {
    "revenue": {"label": "revenue", "kind": "currency"},
    "pat": {"label": "PAT", "kind": "currency"},
    "roce": {"label": "ROCE", "kind": "percent"},
    "roe": {"label": "ROE", "kind": "percent"},
    "pat_margin": {"label": "PAT margin", "kind": "percent"},
    "operating_margin": {"label": "operating margin", "kind": "percent"},
    "ebitda_margin": {"label": "EBITDA margin", "kind": "percent"},
    "cfo": {"label": "CFO", "kind": "currency"},
    "fcf": {"label": "FCF", "kind": "currency"},
    "capex": {"label": "capex", "kind": "currency"},
    "debt_to_equity": {"label": "debt-to-equity", "kind": "ratio"},
    "revenue_cagr_3y": {"label": "3-year revenue CAGR", "kind": "percent"},
    "pat_cagr_3y": {"label": "3-year PAT CAGR", "kind": "percent"},
}

TYPE2_METRICS = [
    "revenue",
    "pat",
    "roce",
    "roe",
    "pat_margin",
    "operating_margin",
    "ebitda_margin",
    "cfo",
    "fcf",
    "debt_to_equity",
]

TYPE3_METRICS_BY_CLUSTER: Dict[frozenset[str], List[str]] = {
    frozenset({"Asian_Paints", "Berger_Paints"}): [
        "revenue",
        "pat",
        "roce",
        "roe",
        "pat_margin",
        "operating_margin",
        "ebitda_margin",
        "cfo",
        "fcf",
        "capex",
    ],
    frozenset({"Asian_Paints", "Berger_Paints", "Pidilite"}): [
        "revenue",
        "pat",
        "roce",
        "roe",
        "pat_margin",
        "operating_margin",
        "ebitda_margin",
        "cfo",
        "fcf",
        "capex",
    ],
    frozenset({"Titan_Company", "Kalyan_Jewellers"}): [
        "revenue",
        "pat",
        "roce",
        "roe",
        "pat_margin",
        "operating_margin",
        "ebitda_margin",
        "cfo",
        "fcf",
        "capex",
    ],
    frozenset({"Dixon_Technologies", "Polycab"}): [
        "revenue",
        "pat",
        "roce",
        "roe",
        "pat_margin",
        "operating_margin",
        "ebitda_margin",
        "cfo",
        "fcf",
        "capex",
    ],
    frozenset({"Bajaj_Finance", "HDFC_Bank"}): [
        "revenue",
        "pat",
        "roe",
        "pat_margin",
        "debt_to_equity",
    ],
    frozenset({"Marico", "Pidilite"}): [
        "revenue",
        "pat",
        "roce",
        "roe",
        "pat_margin",
        "operating_margin",
        "ebitda_margin",
        "cfo",
        "fcf",
        "capex",
    ],
}

FALLBACK_OPER_MDA_ONLY = {"Pidilite", "Zomato"}


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps({"messages": row["messages"]}, ensure_ascii=True) + "\n")


def ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def fmt_company(company: str) -> str:
    return DISPLAY_NAMES.get(company, company.replace("_", " "))


def possessive(name: str) -> str:
    return f"{name}'" if name.endswith("s") else f"{name}'s"


def fmt_section(section: str) -> str:
    return section.replace("_", " ").title()


def fmt_year(year: str) -> str:
    return year.upper()


def normalize_trend(trend: Any) -> str:
    mapping = {
        "↑": "up",
        "↓": "down",
        "→": "flat",
        "up": "up",
        "down": "down",
        "flat": "flat",
        "improving": "up",
        "stable": "flat",
    }
    return mapping.get(str(trend), "mixed")


def fmt_number(value: float) -> str:
    text = f"{value:,.2f}"
    return text.rstrip("0").rstrip(".")


def fmt_metric(value: Optional[float], kind: str) -> str:
    if value is None:
        return "not available"
    if kind == "currency":
        if value < 0:
            return f"negative Rs.{fmt_number(abs(value))} Cr"
        return f"Rs.{fmt_number(value)} Cr"
    if kind == "percent":
        return f"{fmt_number(value)}%"
    if kind == "ratio":
        return f"{fmt_number(value)}x"
    return fmt_number(value)


def diff_text(a: float, b: float, kind: str) -> str:
    diff = abs(a - b)
    if kind == "percent":
        return f"{fmt_number(diff)} percentage points"
    if kind == "ratio":
        return f"{fmt_number(diff)}x"
    return f"Rs.{fmt_number(diff)} Cr"


def compare_word(current: float, previous: float) -> str:
    if current > previous:
        return "higher"
    if current < previous:
        return "lower"
    return "flat"


def citation(company: str, year: str, section: str) -> str:
    return f"[Source: {fmt_company(company)} {fmt_year(year)} {fmt_section(section)}]"


def clean_text(text: str) -> str:
    text = re.sub(r"--- PAGE \d+ ---", " ", text)
    text = re.sub(r"[=]{3,}", " ", text)
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_snippet(chunks: List[Dict[str, Any]]) -> Optional[str]:
    bad_phrases = {
        "chairman's message",
        "management discussion",
        "integrated annual report",
        "financial statements",
        "company overview",
        "statutory reports",
    }
    for chunk in chunks:
        text = clean_text(chunk.get("text", ""))
        sentences = re.split(r"(?<=[.!?])\s+", text)
        for sentence in sentences:
            sentence = sentence.strip(" -|")
            words = sentence.split()
            if len(words) < 8 or len(words) > 30:
                continue
            lowered = sentence.lower()
            if any(phrase in lowered for phrase in bad_phrases):
                continue
            alpha_tokens = sum(1 for word in words if any(ch.isalpha() for ch in word))
            if alpha_tokens / max(len(words), 1) < 0.75:
                continue
            return sentence

        words = [word for word in text.split() if not re.fullmatch(r"[-|=]+", word)]
        if len(words) >= 18:
            snippet = " ".join(words[:18]).strip(" ,.;:")
            if snippet:
                return snippet + "."
    return None


def load_tier_data() -> Dict[str, Dict[str, Any]]:
    tier_data: Dict[str, Dict[str, Any]] = {}
    for path in sorted(TIER_DIR.glob("*_tier_analysis.json")):
        company = path.stem.replace("_tier_analysis", "")
        tier_data[company] = load_json(path)
    return tier_data


def load_chunk_catalog(companies: Iterable[str]) -> Dict[str, Dict[str, Dict[str, Dict[str, Any]]]]:
    catalog: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    for company in companies:
        company_dir = CHUNK_DIR / company
        if not company_dir.exists():
            continue
        for path in sorted(company_dir.glob("*_chunks.json")):
            payload = load_json(path)
            year = payload["metadata"]["year"].lower()
            section = payload["metadata"]["section"]
            catalog[company][year][section] = {
                "path": path,
                "metadata": payload["metadata"],
                "snippet": extract_snippet(payload.get("chunks", [])),
            }
    return catalog


def choose_section(
    chunk_catalog: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]],
    company: str,
    year: str,
    pair_type: str,
) -> str:
    available = chunk_catalog[company][year]
    if company in FALLBACK_OPER_MDA_ONLY:
        return "operational_mda"
    preferred = "corporate_overview" if pair_type == "4" else "operational_mda"
    if preferred in available:
        return preferred
    if "operational_mda" in available:
        return "operational_mda"
    return next(iter(available))


def grounding_sentence(
    chunk_catalog: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]],
    company: str,
    year: str,
    section: str,
) -> str:
    snippet = chunk_catalog[company][year][section].get("snippet")
    if not snippet:
        return ""
    return f'The underlying discussion says "{snippet}" {citation(company, year, section)}'


def year_metric_value(data: Dict[str, Any], year: str, metric: str) -> Optional[float]:
    return data.get(year, {}).get(metric)


def metric_series(data: Dict[str, Any], metric: str) -> Dict[str, Optional[float]]:
    multi_key_map = {
        "revenue": "revenue_by_year",
        "pat": "pat_by_year",
        "roce": "roce_by_year",
        "roe": "roe_by_year",
        "cfo": "cfo_by_year",
        "fcf": "fcf_by_year",
    }
    if metric in multi_key_map:
        series = data["multi_year"].get(multi_key_map[metric], {})
        return {year: series.get(fmt_year(year)) for year in ("fy22", "fy23", "fy24", "fy25")}
    return {year: year_metric_value(data, year, metric) for year in ("fy22", "fy23", "fy24", "fy25")}


def pair_message(question: str, answer: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]


def word_count(text: str) -> int:
    return len(text.split())


def validate_pair(pair: Dict[str, Any]) -> bool:
    answer = pair["answer"]
    if any(ch.isdigit() for ch in answer) and "[Source:" not in answer:
        return False
    words = word_count(answer)
    if words < 50 or words > 400:
        return False
    if pair["pair_type"] == "3" and answer.count("[Source:") < 2:
        return False
    if pair["pair_type"] in {"4", "5"}:
        if not re.search(r"(threshold|requires).{0,50}\d+(?:\.\d+)?%", answer, flags=re.IGNORECASE):
            return False
    return True


def previous_year(year: str) -> Optional[str]:
    years = ["fy22", "fy23", "fy24", "fy25"]
    index = years.index(year)
    return years[index - 1] if index > 0 else None


def build_type1_year_answer(
    chunk_catalog: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]],
    company: str,
    data: Dict[str, Any],
    metric: str,
    year: str,
) -> str:
    kind = METRICS[metric]["kind"]
    label = METRICS[metric]["label"]
    section = choose_section(chunk_catalog, company, year, "1")
    cite = citation(company, year, section)
    current = year_metric_value(data, year, metric)

    if current is None:
        alt_metric = "roe" if metric == "roce" and (data.get("is_nbfc") or data.get("is_banking")) else "revenue"
        alt_value = year_metric_value(data, year, alt_metric)
        alt_label = METRICS[alt_metric]["label"]
        alt_text = fmt_metric(alt_value, METRICS[alt_metric]["kind"])
        explanation = (
            f"{fmt_company(company)} does not carry a usable {label} figure in {fmt_year(year)}. {cite} "
            f"For lenders, ROE is the cleaner capital-efficiency lens than ROCE, and {fmt_company(company)} "
            f"reported {alt_label} of {alt_text} in {fmt_year(year)} {cite}. "
            f"The data gap is therefore explicit rather than forced into a misleading number, which is exactly how the tier file stores it."
        )
        return explanation

    prev = previous_year(year)
    if prev:
        prev_value = year_metric_value(data, prev, metric)
        prev_section = choose_section(chunk_catalog, company, prev, "1")
        prev_cite = citation(company, prev, prev_section)
        delta_text = ""
        if prev_value is not None:
            delta_text = (
                f" In {fmt_year(prev)}, the same metric was {fmt_metric(prev_value, kind)} {prev_cite}, "
                f"so {fmt_year(year)} was {compare_word(current, prev_value)} by {diff_text(current, prev_value, kind)}."
            )
    else:
        latest_section = choose_section(chunk_catalog, company, "fy25", "1")
        latest_cite = citation(company, "fy25", latest_section)
        latest_value = year_metric_value(data, "fy25", metric)
        if latest_value is not None:
            delta_text = (
                f" By FY25, the metric stood at {fmt_metric(latest_value, kind)} {latest_cite}, "
                f"which shows how the business moved over the full FY22 to FY25 period."
            )
        else:
            delta_text = ""

    tier = data["suggested_tier"]
    confidence = data["confidence"]
    return (
        f"{fmt_company(company)} reported {label} of {fmt_metric(current, kind)} in {fmt_year(year)}. {cite}"
        f"{delta_text} The company is currently classified as Tier {tier} with {confidence} confidence, "
        f"so this figure should be read in the context of that broader quality and growth profile."
    )


def build_type1_cagr_answer(
    chunk_catalog: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]],
    company: str,
    data: Dict[str, Any],
    metric: str,
) -> str:
    label = METRICS[metric]["label"]
    value = data["multi_year"].get(metric)
    section25 = choose_section(chunk_catalog, company, "fy25", "1")
    cite25 = citation(company, "fy25", section25)
    if value is None:
        return (
            f"{fmt_company(company)} does not have a usable {label} value through FY25. {cite25} "
            f"That usually means the FY22 base was missing or negative, so the CAGR was intentionally left blank "
            f"in the tier analysis instead of manufacturing a number."
        )

    base_metric = "revenue" if "revenue" in metric else "pat"
    base_value = year_metric_value(data, "fy22", base_metric)
    end_value = year_metric_value(data, "fy25", base_metric)
    section22 = choose_section(chunk_catalog, company, "fy22", "1")
    cite22 = citation(company, "fy22", section22)
    threshold_text = "25%" if metric == "revenue_cagr_3y" else "12%"
    return (
        f"{fmt_company(company)}'s {label} through FY25 was {fmt_metric(value, 'percent')}. {cite25} "
        f"That comes from {base_metric} moving from {fmt_metric(base_value, METRICS[base_metric]['kind'])} in FY22 {cite22} "
        f"to {fmt_metric(end_value, METRICS[base_metric]['kind'])} in FY25 {cite25}. "
        f"This matters because the framework watches {label} against a {threshold_text} reference point when it evaluates quality or growth."
    )


def build_type2_answer(
    chunk_catalog: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]],
    company: str,
    data: Dict[str, Any],
    metric: str,
) -> str:
    series = metric_series(data, metric)
    kind = METRICS[metric]["kind"]
    label = METRICS[metric]["label"]
    parts = []
    values = []
    for year in ("fy22", "fy23", "fy24", "fy25"):
        value = series.get(year)
        if value is None:
            continue
        values.append(value)
        section = choose_section(chunk_catalog, company, year, "2")
        parts.append(f"{fmt_year(year)}: {fmt_metric(value, kind)} {citation(company, year, section)}")

    trend_key = {
        "roce": "roce_trend",
        "roe": "roe_trend",
        "cfo": "cfo_trend",
        "pat_margin": "pat_margin_trend",
    }.get(metric)
    raw_trend = data["multi_year"].get(trend_key) if trend_key else None
    trend = normalize_trend(raw_trend or infer_trend_from_values(values))
    trend_words = {"up": "improving", "down": "declining", "flat": "stable", "mixed": "mixed"}
    high = max(values)
    low = min(values)
    section25 = choose_section(chunk_catalog, company, "fy25", "2")
    ground = grounding_sentence(chunk_catalog, company, "fy25", section25)
    grounding_bit = f" {ground}" if ground else ""
    return (
        f"{fmt_company(company)}'s {label} across FY22 to FY25 was {', '.join(parts)}. "
        f"Overall, the trend is {trend_words[trend]} ({trend}). "
        f"The range over the four years runs from {fmt_metric(low, kind)} to {fmt_metric(high, kind)}, "
        f"which shows the scale and direction of change rather than a single-point snapshot.{grounding_bit}"
    )


def infer_trend_from_values(values: List[float]) -> str:
    if len(values) < 2:
        return "mixed"
    first = values[0]
    last = values[-1]
    if abs(last - first) <= max(abs(first) * 0.03, 0.03):
        return "flat"
    return "up" if last > first else "down"


def build_type3_answer(
    chunk_catalog: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]],
    company_a: str,
    company_b: str,
    data_a: Dict[str, Any],
    data_b: Dict[str, Any],
    metric: str,
    year: str,
) -> str:
    kind = METRICS[metric]["kind"]
    label = METRICS[metric]["label"]
    value_a = year_metric_value(data_a, year, metric)
    value_b = year_metric_value(data_b, year, metric)
    section_a = choose_section(chunk_catalog, company_a, year, "3")
    section_b = choose_section(chunk_catalog, company_b, year, "3")
    cite_a = citation(company_a, year, section_a)
    cite_b = citation(company_b, year, section_b)
    if value_a >= value_b:
        leader, laggard = company_a, company_b
        leader_value, laggard_value = value_a, value_b
    else:
        leader, laggard = company_b, company_a
        leader_value, laggard_value = value_b, value_a

    gap = diff_text(leader_value, laggard_value, kind)
    return (
        f"In {fmt_year(year)}, {fmt_company(company_a)} reported {label} of {fmt_metric(value_a, kind)} {cite_a}, "
        f"while {fmt_company(company_b)} reported {fmt_metric(value_b, kind)} {cite_b}. "
        f"{fmt_company(leader)} led by {gap} on this metric. "
        f"That makes {fmt_company(leader)} the stronger performer on this specific FY view, "
        f"although both names still need to be read through their current tier context and broader trend profile."
    )


def summarize_tier1(company: str, data: Dict[str, Any], chunk_catalog: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]]) -> str:
    section = choose_section(chunk_catalog, company, "fy25", "4")
    cite25 = citation(company, "fy25", section)
    active = data["active_checklist"]
    summary = active["overall"]["summary"]
    if data.get("is_nbfc") or data.get("is_banking"):
        roe23 = year_metric_value(data, "fy23", "roe")
        roe24 = year_metric_value(data, "fy24", "roe")
        roe25 = year_metric_value(data, "fy25", "roe")
        cite23 = citation(company, "fy23", choose_section(chunk_catalog, company, "fy23", "4"))
        cite24 = citation(company, "fy24", choose_section(chunk_catalog, company, "fy24", "4"))
        return (
            f"{fmt_company(company)} is currently classified as Tier 1. {cite25} "
            f"Tier 1 requires ROE above 15%, PAT CAGR above 12%, and stable or growing top-line, while lender cash-flow checks are intentionally skipped. "
            f"ROE came in at {fmt_metric(roe23, 'percent')} in FY23 {cite23}, {fmt_metric(roe24, 'percent')} in FY24 {cite24}, and {fmt_metric(roe25, 'percent')} in FY25 {cite25}. "
            f"PAT CAGR stands at {fmt_metric(data['multi_year'].get('pat_cagr_3y'), 'percent')}, and revenue CAGR is {fmt_metric(data['multi_year'].get('revenue_cagr_3y'), 'percent')}. "
            f"Current checklist summary: {summary}."
        )

    roce23 = year_metric_value(data, "fy23", "roce")
    roce24 = year_metric_value(data, "fy24", "roce")
    roce25 = year_metric_value(data, "fy25", "roce")
    cite23 = citation(company, "fy23", choose_section(chunk_catalog, company, "fy23", "4"))
    cite24 = citation(company, "fy24", choose_section(chunk_catalog, company, "fy24", "4"))
    base = (
        f"{fmt_company(company)} is currently classified as Tier 1. {cite25} "
        f"Tier 1 requires ROCE above 18%, ROE above 15%, PAT CAGR above 12%, and positive FCF in at least 2 of 3 recent years. "
        f"ROCE was {fmt_metric(roce23, 'percent')} in FY23 {cite23}, {fmt_metric(roce24, 'percent')} in FY24 {cite24}, and {fmt_metric(roce25, 'percent')} in FY25 {cite25}. "
        f"PAT CAGR is {fmt_metric(data['multi_year'].get('pat_cagr_3y'), 'percent')}, and FCF was positive in {data['multi_year'].get('fcf_positive_years')} of the last 3 years. "
        f"Current checklist summary: {summary}."
    )
    override_note = active.get("_override_note")
    if override_note:
        base += f" The active checklist also notes: {override_note}"
    return base


def summarize_tier2(company: str, data: Dict[str, Any], chunk_catalog: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]]) -> str:
    section = choose_section(chunk_catalog, company, "fy25", "4")
    cite25 = citation(company, "fy25", section)
    revenue_cagr = data["multi_year"].get("revenue_cagr_3y")
    roce25 = year_metric_value(data, "fy25", "roce")
    roe25 = year_metric_value(data, "fy25", "roe")
    tier1_fails = ", ".join(data["tier1_checklist"]["overall"]["fails"]) or "none"
    return (
        f"{fmt_company(company)} is currently classified as Tier 2. {cite25} "
        f"Tier 2 requires revenue CAGR above 25%, operating profit positive in at least 2 of 3 years, PAT positive in 2 of 3 years, and ROCE above 12% or improving. "
        f"{fmt_company(company)} has 3-year revenue CAGR of {fmt_metric(revenue_cagr, 'percent')}, FY25 ROCE of {fmt_metric(roce25, 'percent')} {cite25}, and FY25 ROE of {fmt_metric(roe25, 'percent')} {cite25}. "
        f"It clears the growth-stock tests, but Tier 1 is still blocked by these checklist failures: {tier1_fails}. "
        f"That is why the active classification stays in Tier 2 rather than graduating to Tier 1."
    )


def summarize_tier3(company: str, data: Dict[str, Any], chunk_catalog: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]]) -> str:
    section = choose_section(chunk_catalog, company, "fy25", "4")
    cite25 = citation(company, "fy25", section)
    revenue_cagr = data["multi_year"].get("revenue_cagr_3y")
    roce24 = year_metric_value(data, "fy24", "roce")
    roce25 = year_metric_value(data, "fy25", "roce")
    active = data["active_checklist"]
    override_note = active.get("_override_note", "")
    return (
        f"{fmt_company(company)} is currently classified as Tier 3. {cite25} "
        f"Tier 3 is the scaler bucket and requires revenue CAGR above 40% plus improving unit economics, while Tier 1 still requires ROCE above 18% and Tier 2 still requires ROCE above 12% or improving quality markers. "
        f"{fmt_company(company)} has revenue CAGR of {fmt_metric(revenue_cagr, 'percent')}, but ROCE was only {fmt_metric(roce24, 'percent')} in FY24 and {fmt_metric(roce25, 'percent')} in FY25 {cite25}. "
        f"The active Tier 3 checklist summary is {active['overall']['summary']}. "
        f"{override_note}"
    )


def build_type4_answer(
    chunk_catalog: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]],
    company: str,
    data: Dict[str, Any],
) -> str:
    tier = data["suggested_tier"]
    if tier == 1:
        return summarize_tier1(company, data, chunk_catalog)
    if tier == 2:
        return summarize_tier2(company, data, chunk_catalog)
    return summarize_tier3(company, data, chunk_catalog)


def build_type5_answer(
    chunk_catalog: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]],
    company: str,
    data: Dict[str, Any],
) -> str:
    section = choose_section(chunk_catalog, company, "fy25", "5")
    cite25 = citation(company, "fy25", section)
    triggers = data.get("demotion_triggers", [])
    action = data["recommendation"]["action"]

    if not triggers:
        if data.get("is_nbfc") or data.get("is_banking"):
            roe25 = year_metric_value(data, "fy25", "roe")
            return (
                f"{fmt_company(company)} does not have any active demotion triggers after FY25. {cite25} "
                f"For lenders, the framework focuses on ROE and growth rather than raw CFO or FCF, because loan-book expansion can distort operating cash. "
                f"The current ROE is {fmt_metric(roe25, 'percent')} {cite25}, and the automatic trigger set is still anchored to threshold ideas like PAT declines above 30% or sustained quality deterioration. "
                f"None of those thresholds are active here, so the recommended action remains {action}."
            )

        roce25 = year_metric_value(data, "fy25", "roce")
        pat_margin25 = year_metric_value(data, "fy25", "pat_margin")
        return (
            f"{fmt_company(company)} does not have any active demotion triggers after FY25. {cite25} "
            f"The automatic checks look for threshold breaches such as PAT declining by more than 30%, ROCE sitting below 15% for two consecutive years, or severe margin compression above 5 percentage points. "
            f"{fmt_company(company)} closed FY25 with ROCE of {fmt_metric(roce25, 'percent')} and PAT margin of {fmt_metric(pat_margin25, 'percent')} {cite25}, so those risk thresholds are not currently breached. "
            f"The recommendation therefore stays at {action}."
        )

    if company == "Asian_Paints":
        pat24 = year_metric_value(data, "fy24", "pat")
        pat25 = year_metric_value(data, "fy25", "pat")
        rev24 = year_metric_value(data, "fy24", "revenue")
        rev25 = year_metric_value(data, "fy25", "revenue")
        cite24 = citation(company, "fy24", choose_section(chunk_catalog, company, "fy24", "5"))
        return (
            f"{fmt_company(company)} does have active demotion and review signals after FY25. {cite25} "
            f"The automatic PAT-decline threshold is >30%, and PAT fell from {fmt_metric(pat24, 'currency')} in FY24 {cite24} to {fmt_metric(pat25, 'currency')} in FY25 {cite25}, which is why that trigger fired. "
            f"There are also review flags because revenue slipped from {fmt_metric(rev24, 'currency')} in FY24 {cite24} to {fmt_metric(rev25, 'currency')} in FY25 {cite25}, and PAT margin compressed versus the prior year. "
            f"Current recommendation: {action}."
        )

    if company == "Titan_Company":
        cfo25 = year_metric_value(data, "fy25", "cfo")
        return (
            f"{fmt_company(company)} has a review-level trigger active after FY25. {cite25} "
            f"The review framework flags negative operating cash in the latest year, even when Tier 1 quality remains intact, and FY25 CFO was {fmt_metric(cfo25, 'currency')} {cite25}. "
            f"This is not the same as the automatic PAT-decline threshold of >30%, and no such automatic threshold has been breached here. "
            f"The outcome is therefore WATCH rather than a forced demotion."
        )

    if company == "Zomato":
        roce24 = year_metric_value(data, "fy24", "roce")
        roce25 = year_metric_value(data, "fy25", "roce")
        cite24 = citation(company, "fy24", choose_section(chunk_catalog, company, "fy24", "5"))
        return (
            f"{fmt_company(company)} is clearly at demotion risk because an automatic quality trigger is active. {cite25} "
            f"The rule watches for ROCE staying below the 15% threshold for two consecutive years, and Zomato posted {fmt_metric(roce24, 'percent')} in FY24 {cite24} and {fmt_metric(roce25, 'percent')} in FY25 {cite25}. "
            f"That keeps the company in the Tier 3 scaler bucket even though revenue growth is strong. "
            f"The current recommendation remains {action} until capital efficiency improves materially."
        )

    if company == "Dixon_Technologies":
        return (
            f"{fmt_company(company)} has a review flag, but it is a data-quality flag rather than a business deterioration trigger. {cite25} "
            f"No automatic threshold like PAT decline above 30% or ROCE below 15% for two consecutive years is active here. "
            f"Instead, the tier file marks a discontinuity because annual-report units changed across FY23 to FY25, so screener-normalized values were used. "
            f"The recommendation remains {action}, which is cautious but not punitive."
        )

    trigger_text = "; ".join(trigger["message"] for trigger in triggers)
    return (
        f"{fmt_company(company)} has active risk signals after FY25. {cite25} "
        f"The framework reacts when named thresholds are crossed, and the current trigger set is: {trigger_text}. "
        f"That is why the recommendation is {action} rather than a clean bill of health."
    )


def type1_candidates(
    tier_data: Dict[str, Dict[str, Any]],
    chunk_catalog: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]],
) -> List[Dict[str, Any]]:
    questions_year = [
        "What was {company_pos} {metric} in {fy}?",
        "Give me {company_pos} {metric} for {fy}.",
        "How much was {company_pos} {metric} in {fy}?",
    ]
    questions_cagr = [
        "What was {company_pos} {metric} through FY25?",
        "How did {company_pos} {metric} look through FY25?",
        "What 3-year {metric} did {company} post through FY25?",
    ]
    candidates = []
    for company, data in sorted(tier_data.items()):
        for metric in ["revenue", "pat", "roce", "roe", "pat_margin", "operating_margin", "ebitda_margin", "cfo", "fcf", "capex", "debt_to_equity"]:
            for year in ("fy22", "fy23", "fy24", "fy25"):
                value = year_metric_value(data, year, metric)
                if value is None and metric not in {"roce"}:
                    continue
                for template in questions_year:
                    question = template.format(
                        company=fmt_company(company),
                        company_pos=possessive(fmt_company(company)),
                        metric=METRICS[metric]["label"],
                        fy=fmt_year(year),
                    )
                    answer = build_type1_year_answer(chunk_catalog, company, data, metric, year)
                    candidates.append(
                        {
                            "pair_type": "1",
                            "question": question,
                            "answer": answer,
                            "messages": pair_message(question, answer),
                        }
                    )
        for metric in ("revenue_cagr_3y", "pat_cagr_3y"):
            for template in questions_cagr:
                question = template.format(
                    company=fmt_company(company),
                    company_pos=possessive(fmt_company(company)),
                    metric=METRICS[metric]["label"],
                )
                answer = build_type1_cagr_answer(chunk_catalog, company, data, metric)
                candidates.append(
                    {
                        "pair_type": "1",
                        "question": question,
                        "answer": answer,
                        "messages": pair_message(question, answer),
                    }
                )
    return candidates


def type2_candidates(
    tier_data: Dict[str, Dict[str, Any]],
    chunk_catalog: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]],
) -> List[Dict[str, Any]]:
    templates = [
        "How has {company_pos} {metric} trended from FY22 to FY25?",
        "Show the FY22 to FY25 trend in {metric} for {company}.",
        "Walk me through {company_pos} {metric} from FY22 through FY25.",
        "What is the four-year trend in {metric} for {company}?",
        "How did {company_pos} {metric} move across FY22, FY23, FY24, and FY25?",
        "Summarize the FY22 to FY25 path of {metric} for {company}.",
        "Can you trace {company_pos} {metric} over FY22 to FY25?",
        "What happened to {company_pos} {metric} over the last four fiscal years?",
        "How consistent was {company_pos} {metric} from FY22 to FY25?",
        "Give me the year-by-year trend in {metric} for {company}.",
    ]
    candidates = []
    for company, data in sorted(tier_data.items()):
        for metric in TYPE2_METRICS:
            series = metric_series(data, metric)
            if sum(1 for value in series.values() if value is not None) < 4:
                continue
            for template in templates:
                question = template.format(
                    company=fmt_company(company),
                    company_pos=possessive(fmt_company(company)),
                    metric=METRICS[metric]["label"],
                )
                answer = build_type2_answer(chunk_catalog, company, data, metric)
                candidates.append(
                    {
                        "pair_type": "2",
                        "question": question,
                        "answer": answer,
                        "messages": pair_message(question, answer),
                    }
                )
    return candidates


def peer_pairs_from_cluster(cluster: List[str]) -> List[Tuple[str, str]]:
    return list(combinations(cluster, 2))


def type3_candidates(
    tier_data: Dict[str, Dict[str, Any]],
    chunk_catalog: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]],
) -> List[Dict[str, Any]]:
    templates = [
        "Compare {company_a} and {company_b} on {metric} in {fy}.",
        "Which company was stronger on {metric} in {fy}: {company_a} or {company_b}?",
        "How did {company_a} stack up against {company_b} on {metric} in {fy}?",
        "What was the {fy} gap between {company_a} and {company_b} on {metric}?",
    ]
    candidates = []
    for cluster in PEER_CLUSTERS:
        cluster_key = frozenset(cluster)
        metrics = TYPE3_METRICS_BY_CLUSTER[cluster_key]
        for company_a, company_b in peer_pairs_from_cluster(cluster):
            for metric in metrics:
                for year in ("fy22", "fy23", "fy24", "fy25"):
                    value_a = year_metric_value(tier_data[company_a], year, metric)
                    value_b = year_metric_value(tier_data[company_b], year, metric)
                    if value_a is None or value_b is None:
                        continue
                    for template in templates:
                        question = template.format(
                            company_a=fmt_company(company_a),
                            company_b=fmt_company(company_b),
                            metric=METRICS[metric]["label"],
                            fy=fmt_year(year),
                        )
                        answer = build_type3_answer(chunk_catalog, company_a, company_b, tier_data[company_a], tier_data[company_b], metric, year)
                        candidates.append(
                            {
                                "pair_type": "3",
                                "question": question,
                                "answer": answer,
                                "messages": pair_message(question, answer),
                                "priority_pair": frozenset({company_a, company_b}) == PRIORITY_PAIR,
                            }
                        )
    return candidates


def type4_candidates(
    tier_data: Dict[str, Dict[str, Any]],
    chunk_catalog: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]],
) -> List[Dict[str, Any]]:
    stems = [
        "Why is {company} classified as Tier {tier}?",
        "Explain {company_pos} current Tier {tier} classification.",
        "What puts {company} into Tier {tier} under the framework?",
        "How does {company} qualify for Tier {tier} right now?",
        "Walk me through why {company} sits in Tier {tier}.",
        "What checklist logic drives {company_pos} Tier {tier} label?",
        "How should I interpret {company_pos} Tier {tier} status?",
        "Why does the model keep {company} in Tier {tier}?",
        "Which checklist items matter most for {company_pos} Tier {tier} call?",
        "What is the reasoning behind {company_pos} Tier {tier} bucket?",
    ]
    suffixes = [
        "",
        " Use the current checklist.",
        " Include the key thresholds.",
        " Be explicit about the pass/fail logic.",
        " Focus on the most recent data.",
        " Mention the 2-of-3-year tests.",
        " Explain it using the three-tier framework.",
        " Tell me what the active checklist is saying.",
    ]
    candidates = []
    for company, data in sorted(tier_data.items()):
        tier = data["suggested_tier"]
        answer = build_type4_answer(chunk_catalog, company, data)
        for stem in stems:
            for suffix in suffixes:
                question = (stem + suffix).format(
                    company=fmt_company(company),
                    company_pos=possessive(fmt_company(company)),
                    tier=tier,
                )
                candidates.append(
                    {
                        "pair_type": "4",
                        "question": question,
                        "answer": answer,
                        "messages": pair_message(question, answer),
                    }
                )
    return candidates


def type5_candidates(
    tier_data: Dict[str, Dict[str, Any]],
    chunk_catalog: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]],
) -> List[Dict[str, Any]]:
    stems = [
        "Is {company} at risk of tier demotion after FY25?",
        "What demotion risk does {company} carry after FY25?",
        "Does {company} have any active demotion triggers right now?",
        "How clean is {company_pos} post-FY25 demotion picture?",
        "Should I worry about {company_pos} tier status after FY25?",
        "What does the trigger framework say about {company} after FY25?",
        "Is {company} on watch for quality deterioration after FY25?",
        "How risky is {company_pos} current recommendation after FY25?",
        "What is the demotion logic saying about {company}?",
        "Explain {company_pos} current trigger and recommendation status.",
    ]
    suffixes = [
        "",
        " Mention the threshold involved.",
        " Be specific about automatic versus review triggers.",
        " Include the current recommendation.",
        " Explain which threshold was crossed or cleared.",
        " Focus on the latest-year risk signals.",
        " Use the demotion checklist logic.",
        " Spell out why the action is HOLD, WATCH, or REVIEW.",
    ]
    candidates = []
    for company, data in sorted(tier_data.items()):
        answer = build_type5_answer(chunk_catalog, company, data)
        for stem in stems:
            for suffix in suffixes:
                question = (stem + suffix).format(
                    company=fmt_company(company),
                    company_pos=possessive(fmt_company(company)),
                )
                candidates.append(
                    {
                        "pair_type": "5",
                        "question": question,
                        "answer": answer,
                        "messages": pair_message(question, answer),
                    }
                )
    return candidates


def dedupe_and_validate(raw_pairs: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    seen_questions = set()
    valid_pairs = []
    rejected = 0
    for pair in raw_pairs:
        question = pair["question"]
        if question in seen_questions:
            rejected += 1
            continue
        if not validate_pair(pair):
            rejected += 1
            continue
        seen_questions.add(question)
        valid_pairs.append(pair)
    return valid_pairs, rejected


def select_used_pairs(pair_type: str, valid_pairs: List[Dict[str, Any]], target: int) -> List[Dict[str, Any]]:
    if pair_type == "3":
        priority = [pair for pair in valid_pairs if pair.get("priority_pair")]
        others = [pair for pair in valid_pairs if not pair.get("priority_pair")]
        random.shuffle(priority)
        random.shuffle(others)
        reserved = min(24, len(priority))
        selected = priority[:reserved]
        needed = target - len(selected)
        selected.extend(others[:needed])
        if len(selected) < target:
            selected.extend(priority[reserved : reserved + (target - len(selected))])
        return selected[:target]

    random.shuffle(valid_pairs)
    return valid_pairs[:target]


def make_train_val_split(used_by_type: Dict[str, List[Dict[str, Any]]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    for pair_type, rows in sorted(used_by_type.items()):
        rows_copy = list(rows)
        random.shuffle(rows_copy)
        val_count = VAL_COUNTS[pair_type]
        val_rows.extend(rows_copy[:val_count])
        train_rows.extend(rows_copy[val_count:])

    random.shuffle(train_rows)
    random.shuffle(val_rows)
    return train_rows, val_rows


def print_type_progress(stats: Dict[str, Dict[str, Any]]) -> None:
    for pair_type in ("1", "2", "3", "4", "5"):
        item = stats[pair_type]
        print(
            f"Type {pair_type} Generated: {item['raw']} raw -> {item['valid']} valid -> "
            f"{item['used']} used | reject rate: {item['reject_rate']:.2f}%"
        )


def print_summary_table(stats: Dict[str, Dict[str, Any]]) -> None:
    print("\nFinal Summary")
    headers = ["Type", "Target", "Used", "Train", "Val"]
    rows = [
        ["1", "400", str(stats["1"]["used"]), str(stats["1"]["train"]), str(stats["1"]["val"])],
        ["2", "400", str(stats["2"]["used"]), str(stats["2"]["train"]), str(stats["2"]["val"])],
        ["3", "400", str(stats["3"]["used"]), str(stats["3"]["train"]), str(stats["3"]["val"])],
        ["4", "300", str(stats["4"]["used"]), str(stats["4"]["train"]), str(stats["4"]["val"])],
        ["5", "300", str(stats["5"]["used"]), str(stats["5"]["train"]), str(stats["5"]["val"])],
    ]
    widths = [max(len(row[index]) for row in [headers] + rows) for index in range(len(headers))]
    print(" | ".join(headers[index].ljust(widths[index]) for index in range(len(headers))))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(" | ".join(row[index].ljust(widths[index]) for index in range(len(row))))


def main() -> None:
    random.seed(42)
    ensure_output_dir()

    tier_data = load_tier_data()
    chunk_catalog = load_chunk_catalog(tier_data.keys())

    generators = {
        "1": type1_candidates,
        "2": type2_candidates,
        "3": type3_candidates,
        "4": type4_candidates,
        "5": type5_candidates,
    }

    used_by_type: Dict[str, List[Dict[str, Any]]] = {}
    type_stats: Dict[str, Dict[str, Any]] = {}
    total_raw = 0
    total_rejected = 0

    for pair_type in ("1", "2", "3", "4", "5"):
        pool = generators[pair_type](tier_data, chunk_catalog)
        random.shuffle(pool)
        raw_pairs = pool[: RAW_TARGETS[pair_type]]
        valid_pairs, rejected = dedupe_and_validate(raw_pairs)
        if len(valid_pairs) < PAIR_TARGETS[pair_type]:
            raise RuntimeError(
                f"Type {pair_type} only produced {len(valid_pairs)} valid pairs; "
                f"target is {PAIR_TARGETS[pair_type]}"
            )
        used_pairs = select_used_pairs(pair_type, valid_pairs, PAIR_TARGETS[pair_type])
        used_by_type[pair_type] = used_pairs
        total_raw += len(raw_pairs)
        total_rejected += rejected
        type_stats[pair_type] = {
            "raw": len(raw_pairs),
            "valid": len(valid_pairs),
            "used": len(used_pairs),
            "reject_rate": (rejected / len(raw_pairs) * 100.0) if raw_pairs else 0.0,
        }

    all_questions = set()
    for pair_type, rows in used_by_type.items():
        unique_rows = []
        for row in rows:
            if row["question"] in all_questions:
                continue
            all_questions.add(row["question"])
            unique_rows.append(row)
        if len(unique_rows) != PAIR_TARGETS[pair_type]:
            raise RuntimeError(f"Cross-type dedupe reduced Type {pair_type} below target")
        used_by_type[pair_type] = unique_rows

    train_rows, val_rows = make_train_val_split(used_by_type)

    for pair_type, rows in used_by_type.items():
        type_stats[pair_type]["val"] = VAL_COUNTS[pair_type]
        type_stats[pair_type]["train"] = len(rows) - VAL_COUNTS[pair_type]

    write_jsonl(TRAIN_PATH, train_rows)
    write_jsonl(VAL_PATH, val_rows)

    dataset_stats = {
        "total_pairs": len(train_rows) + len(val_rows),
        "train_pairs": len(train_rows),
        "val_pairs": len(val_rows),
        "split_ratio": 0.90,
        "type_distribution": {pair_type: PAIR_TARGETS[pair_type] for pair_type in ("1", "2", "3", "4", "5")},
        "companies_covered": sorted(tier_data.keys()),
        "overall_reject_rate": round((total_rejected / total_raw * 100.0), 2) if total_raw else 0.0,
        "total_rejected": total_rejected,
    }
    STATS_PATH.write_text(json.dumps(dataset_stats, indent=2, ensure_ascii=True), encoding="utf-8")

    print_type_progress(type_stats)
    print_summary_table(type_stats)
    print(
        f"\nWrote {len(train_rows)} training pairs to {TRAIN_PATH}\n"
        f"Wrote {len(val_rows)} validation pairs to {VAL_PATH}\n"
        f"Wrote dataset stats to {STATS_PATH}"
    )


if __name__ == "__main__":
    main()
