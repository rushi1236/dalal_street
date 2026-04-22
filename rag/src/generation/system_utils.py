"""
System Utilities - Formatting and Display Functions

UPDATED: Complete formatting for all query types
"""

from typing import Dict, Any
from config import get_config


def print_welcome():
    """Print welcome message"""
    config = get_config()
    
    print()
    print("=" * 70)
    print(" " * 15 + "🏛️  DALAL STREET RAG SYSTEM")
    print("=" * 70)
    print()
    print(f"Model: {config.primary_model}")
    print(f"Companies: {len(config.valid_companies)} available")
    print(f"Query Types: {len(config.query_types)}")
    print()
    print("Tiered Timeouts:")
    print("  • Base (300s):    factual_lookup, screening")
    print("  • Medium (450s):  financial_analysis, peer_comparison, tier_analysis, decision_making")
    print("  • Max (600s):     thesis_generation, company_deep_dive, exploratory")
    print()
    print("=" * 70)
    print()


def print_separator():
    """Print separator line"""
    print("-" * 70)


def print_help():
    """Print help message"""
    print()
    print("=" * 70)
    print("HELP")
    print("=" * 70)
    print()
    print("Commands:")
    print("  help, h, ?     - Show this help")
    print("  examples, ex   - Show example queries")
    print("  config         - Show system configuration")
    print("  exit, quit, q  - Exit the system")
    print()
    print("Query Types:")
    print("  1. factual_lookup     - What is Asian Paints' ROCE in FY25?")
    print("  2. financial_analysis - Why did margins compress in FY25?")
    print("  3. peer_comparison    - Compare Asian Paints vs Titan")
    print("  4. decision_making    - Should I invest in Asian Paints?")
    print("  5. screening          - Show companies with ROCE > 18% for 2+ years")
    print("  6. tier_analysis      - Which tier is Dixon on track for?")
    print()
    print("  (company_deep_dive / thesis_generation / exploratory reserved for Phase 2)")
    print()
    print("=" * 70)
    print()


def format_response(result: Dict, query: str = "") -> str:
    """
    Route result to the correct formatter based on query_type and key presence.
    Handles all 6 active module output formats.
    """
    import json

    if "error" in result:
        return format_error(result)

    qt = result.get("query_type", "")

    # LLM synthesis response (financial_analysis, peer_comparison, decision_making)
    if "answer" in result:
        return format_synthesis_response(result)

    # factual_lookup -- flat metrics dict
    if "metrics" in result or qt == "factual_lookup":
        return format_metrics_response(result, query)

    # tier_analysis -- tier_context key
    if "tier_context" in result or qt == "tier_analysis":
        return format_tier_response(result)

    # screening -- matches list
    if "matches" in result or qt == "screening":
        return format_screening_matches(result)

    # Fallback: raw JSON
    return json.dumps(result, indent=2)


def format_error(result: Dict) -> str:
    """Format error response"""
    lines = []
    lines.append("")
    lines.append("❌ ERROR")
    lines.append(f"   {result.get('error', 'Unknown error')}")
    if "message" in result:
        lines.append(f"   {result['message']}")
    lines.append("")
    return "\n".join(lines)


def format_synthesis_response(result: Dict) -> str:
    """Format synthesis response (from LLM)"""
    lines = []
    
    # Answer
    lines.append("")
    lines.append("📊 ANALYSIS")
    lines.append("")
    lines.append(result.get("answer", "No answer provided"))
    lines.append("")
    
    # Confidence
    confidence = result.get("confidence", "UNKNOWN")
    confidence_emoji = {
        "HIGH": "✅",
        "MEDIUM": "⚠️ ",
        "LOW": "❌"
    }.get(confidence, "❓")
    
    lines.append(f"{confidence_emoji} Confidence: {confidence}")
    lines.append("")
    
    # Sources
    sources = result.get("sources_used", [])
    if sources:
        lines.append("📚 Sources:")
        for source in sources:
            lines.append(f"   • {source}")
        lines.append("")
    
    # Warnings
    warnings = result.get("warnings", [])
    if warnings:
        lines.append("⚠️  Warnings:")
        for warning in warnings:
            lines.append(f"   {warning}")
        lines.append("")
    
    # Metadata
    metadata = result.get("metadata", {})
    if metadata:
        lines.append("ℹ️  Metadata:")
        if "chunks_used" in metadata:
            lines.append(f"   Chunks: {metadata['chunks_used']}")
        if "timeout_used" in metadata:
            lines.append(f"   Timeout: {metadata['timeout_used']}s")
        lines.append("")
    
    return "\n".join(lines)


def format_metrics_response(result: Dict, query: str = "") -> str:
    """Format metrics response (from factual lookup)"""
    lines = []
    metrics = result.get("metrics", {})
    
    # Try to extract which specific metric was requested
    requested_key = result.get("requested_metric", "")
    if not requested_key and result.get("value") is not None:
        requested_key = _extract_metric_from_query(query.lower(), metrics)
    
    lines.append("")
    
    if requested_key and requested_key in metrics:
        # Show requested metric prominently
        val = result.get("value")
        if val is None:
            val = metrics[requested_key]
        company = result.get("company", "").replace("_", " ")
        year = result.get("year", "").upper()
        
        lines.append(f"📊 {company} — {requested_key.upper()} ({year})")
        lines.append("")
        if isinstance(val, float):
            lines.append(f"   {val:.2f}")
        else:
            lines.append(f"   {val}")
        lines.append("")
        
        # Show remaining metrics as context (collapsed)
        other_keys = [k for k in metrics.keys() if k != requested_key and metrics[k] is not None]
        if other_keys and len(other_keys) <= 10:
            lines.append("   Other metrics:")
            for key in sorted(other_keys)[:10]:
                value = metrics[key]
                if isinstance(value, float):
                    lines.append(f"     {key}: {value:.2f}")
                else:
                    lines.append(f"     {key}: {value}")
    else:
        # No specific metric identified or query was generic — show all
        lines.append("📊 METRICS")
        lines.append("")
        for key, value in metrics.items():
            if value is not None:
                if isinstance(value, float):
                    lines.append(f"   {key}: {value:.2f}")
                else:
                    lines.append(f"   {key}: {value}")
    
    lines.append("")
    return "\n".join(lines)


def _extract_metric_from_query(query: str, available_metrics: dict) -> str:
    """
    Parse query to identify which single metric is being asked for.
    Returns the metric key if found, else empty string.
    """
    # Common metric keywords
    metric_map = {
        "roce": "roce",
        "roe": "roe",
        "nim": "nim",
        "gnpa": "gnpa_ratio",
        "gross npa": "gnpa_ratio",
        "nnpa": "nnpa_ratio",
        "net npa": "nnpa_ratio",
        "car": "car",
        "credit cost": "credit_cost",
        "revenue": "revenue",
        "sales": "revenue",
        "pat ": "pat",  # space prevents matching "pat_margin"
        "net profit": "pat",
        "profit after tax": "pat",
        "ebit": "ebit",
        "operating profit": "ebit",
        "ebitda": "ebitda",
        "gross margin": "gross_margin",
        "pat margin": "pat_margin",
        "net margin": "pat_margin",
        "operating margin": "operating_margin",
        "ebitda margin": "ebitda_margin",
        "cfo": "cfo",
        "cash flow": "cfo",
        "fcf": "fcf",
        "free cash": "fcf",
        "capex": "capex",
        "equity": "equity",
        "total equity": "equity",
        "total assets": "total_assets",
        "assets": "total_assets",
        "total equity and liabilities": "total_assets",
        "total liabilities and equity": "total_assets",
        "current ratio": "current_ratio",
        "asset turnover": "asset_turnover",
        "debt": "total_debt",
        "working capital": "working_capital",
        "working capital days": "working_capital_days",
        "face value": "face_value",
        "shares": "number_of_equity_shares",
        "receivables": "trade_receivables",
        "payables": "trade_payables",
    }
    
    # Check each pattern (longest first to avoid partial matches)
    for phrase in sorted(metric_map.keys(), key=len, reverse=True):
        if phrase in query:
            key = metric_map[phrase]
            if key in available_metrics:
                return key

    for key in sorted(available_metrics.keys(), key=len, reverse=True):
        phrase = key.replace("_", " ")
        if phrase and phrase in query:
            return key
    
    return ""


def format_screening_response(result: Dict) -> str:
    """Format old-style screening response (list of company names)."""
    return format_screening_matches(result)


def format_screening_matches(result: Dict) -> str:
    """Format new-style ScreeningModule output with matches list."""
    lines = ["", "SCREENING RESULTS", ""]

    matches = result.get("matches", result.get("companies", []))
    message = result.get("message", "")

    if message:
        lines.append(f"   {message}")

    criteria = result.get("criteria", {})
    logic = result.get("logic")
    if criteria:
        crit_str = _format_screening_criteria(criteria)
        if logic and isinstance(criteria, list):
            lines.append(f"   Criteria ({logic}): {crit_str}")
        else:
            lines.append(f"   Criteria: {crit_str}")

    lines.append("")

    if not matches:
        lines.append("   No companies match the criteria")
    else:
        for m in matches:
            if isinstance(m, dict):
                company = m.get("company", "Unknown")
                tier = m.get("tier")
                score = m.get("score")
                bits = []
                if tier not in (None, "?"):
                    bits.append(f"Tier {tier}")
                if score is not None:
                    bits.append(f"score={score:.2f}")
                suffix = f"  ({', '.join(bits)})" if bits else ""
                lines.append(f"   * {company}{suffix}")

                if "metric_value" in m:
                    value = m["metric_value"]
                    fy = m.get("fy", "")
                    if isinstance(value, float):
                        lines.append(f"     value: {value:.2f}" + (f"  [{fy.upper()}]" if fy else ""))
                    else:
                        lines.append(f"     value: {value}" + (f"  [{fy.upper()}]" if fy else ""))

                matched = m.get("matched_criteria", {})
                if not matched and "results" in m:
                    matched = m.get("results", {})

                for k, v in matched.items():
                    if isinstance(v, float):
                        lines.append(f"     {k}: {v:.1f}")
                    else:
                        lines.append(f"     {k}: {v}")
                # Context flags
                flags = m.get("context_flags", [])
                for flag in flags[:2]:
                    lines.append(f"     {flag}")
            else:
                lines.append(f"   * {m}")

    lines.append("")
    return "\n".join(lines)


def _format_screening_criteria(criteria: Any) -> str:
    """Format screening criteria across old and new payload shapes."""
    if isinstance(criteria, list):
        parts = []
        for item in criteria:
            if not isinstance(item, dict):
                parts.append(str(item))
                continue
            metric = item.get("metric", "?")
            op = item.get("op", "?")
            if op == "between":
                parts.append(f"{metric} between {item.get('low')} and {item.get('high')}")
            elif op == "positive_in":
                parts.append(f"{metric} positive in {item.get('n')} of {item.get('of')}")
            elif op == "trend":
                parts.append(f"{metric} trend {item.get('direction')}")
            else:
                parts.append(f"{metric} {op} {item.get('value')}")
        return ", ".join(parts)

    if isinstance(criteria, dict):
        if {"metric", "op"} <= set(criteria.keys()):
            op = criteria.get("op")
            if op == "between":
                return f"{criteria.get('metric')} between {criteria.get('low')} and {criteria.get('high')}"
            if op == "positive_in":
                return f"{criteria.get('metric')} positive in {criteria.get('n')} of {criteria.get('of')}"
            if op == "trend":
                return f"{criteria.get('metric')} trend {criteria.get('direction')}"
            return f"{criteria.get('metric')} {op} {criteria.get('value')}"

        parts = []
        for k, v in criteria.items():
            if isinstance(v, dict):
                op = v.get("op", "?")
                if op == "between":
                    parts.append(f"{k} between {v.get('low')} and {v.get('high')}")
                elif op == "positive_in":
                    parts.append(f"{k} positive in {v.get('n')} of {v.get('of')}")
                elif op == "trend":
                    parts.append(f"{k} trend {v.get('direction')}")
                else:
                    parts.append(f"{k} {op} {v.get('value')}")
            else:
                parts.append(f"{k}: {v}")
        return ", ".join(parts)

    return str(criteria)


def format_tier_response(result: Dict) -> str:
    """Format TierAnalysisModule output."""
    lines = [""]

    company = result.get("company", "")
    tiers   = result.get("tiers")   # get_all_tiers() path
    message = result.get("message", "")

    if tiers:
        # All-companies path
        lines.append("TIER ANALYSIS -- All Companies")
        lines.append("")
        for c, t in tiers.items():
            lines.append(f"   {c:30s} Tier {t}")
        lines.append("")
        return "\n".join(lines)

    ctx = result.get("tier_context", {})
    if not ctx:
        import json
        return json.dumps(result, indent=2)

    tier = ctx.get("suggested_tier", "?")
    conf = ctx.get("confidence", "?")
    rec  = ctx.get("recommendation", {})

    lines.append(f"TIER ANALYSIS -- {company}")
    lines.append("")
    lines.append(f"   Tier: {tier}  |  Confidence: {conf}")
    lines.append("")

    # Active checklist
    active = ctx.get("active_checklist", {})
    if active:
        lines.append("   Checklist:")
        for k, v in active.items():
            if k == "overall" or not isinstance(v, dict): continue
            res   = v.get("result", "?")
            label = v.get("label", k)
            val   = v.get("value")
            val_s = f"  ({val:.1f})" if isinstance(val, float) else (f"  ({val})" if val is not None else "")
            lines.append(f"     [{res}] {label}{val_s}")
        lines.append("")

    # Demotion triggers
    dt = ctx.get("demotion_triggers", [])
    if dt:
        lines.append("   Demotion Triggers:")
        for t in dt:
            sev = "[RED] " if t.get("severity") == "AUTOMATIC" else "[WARN]"
            lines.append(f"     {sev} {t.get('message','')}")
        lines.append("")

    # Graduation triggers
    gt = ctx.get("graduation_triggers", [])
    if gt:
        lines.append("   Graduation Signals:")
        for t in gt:
            lines.append(f"     [UP] {t.get('message','')}")
        lines.append("")

    # Context flags
    flags = ctx.get("context_flags", [])
    if flags:
        lines.append("   Context Flags:")
        for f in flags:
            lines.append(f"     {f}")
        lines.append("")

    if rec:
        lines.append(f"   Recommendation: {rec.get('action','')}")
        lines.append(f"   Reasoning: {rec.get('reasoning','')}")
        lines.append("")

    return "\n".join(lines)


def format_table(data: list, headers: list) -> str:
    """Format data as ASCII table"""
    if not data:
        return "No data"
    
    # Calculate column widths
    widths = [len(h) for h in headers]
    for row in data:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))
    
    # Build table
    lines = []
    
    # Header
    header_line = " | ".join(h.ljust(w) for h, w in zip(headers, widths))
    lines.append(header_line)
    lines.append("-" * len(header_line))
    
    # Rows
    for row in data:
        row_line = " | ".join(str(cell).ljust(w) for cell, w in zip(row, widths))
        lines.append(row_line)
    
    return "\n".join(lines)


def truncate_text(text: str, max_length: int = 100) -> str:
    """Truncate text to max length"""
    if len(text) <= max_length:
        return text
    return text[:max_length-3] + "..."


def format_currency(amount: float, currency: str = "₹") -> str:
    """Format currency in Indian notation"""
    if amount >= 10000000:  # 1 Crore
        return f"{currency}{amount/10000000:.2f} Cr"
    elif amount >= 100000:  # 1 Lakh
        return f"{currency}{amount/100000:.2f} L"
    else:
        return f"{currency}{amount:,.2f}"


def format_percentage(value: float) -> str:
    """Format percentage"""
    return f"{value:.2f}%"


# Test
if __name__ == "__main__":
    print_welcome()
    print_help()
    
    # Test formatting
    sample_result = {
        "answer": "Asian Paints' ROE declined from 28.5% to 18.9% due to margin compression [SOURCE 1].",
        "confidence": "HIGH",
        "sources_used": ["SOURCE 1", "SOURCE 2"],
        "warnings": [],
        "metadata": {
            "chunks_used": 5,
            "timeout_used": 450
        }
    }
    
    print(format_response(sample_result))
    print("✅ System utils test complete")
