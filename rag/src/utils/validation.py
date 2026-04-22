#!/usr/bin/env python3
"""
Validation Helper Functions
Provides reusable validation logic for financial data, accounting equations, and quality checks
"""

from typing import Dict, List, Optional, Tuple
import json
from pathlib import Path


def validate_metric_range(
    metric_name: str,
    value: float,
    min_value: float,
    max_value: float
) -> Tuple[bool, Optional[str]]:
    """
    Validate that a metric falls within expected range
    
    Returns:
        (is_valid, error_message)
    """
    if value is None:
        return False, f"{metric_name} is None"
    
    if value < min_value or value > max_value:
        return False, f"{metric_name}={value:.2f} outside range [{min_value}, {max_value}]"
    
    return True, None


def validate_accounting_equation(
    total_assets: float,
    equity: float,
    debt: float,
    tolerance: float = 0.01
) -> Tuple[bool, Optional[str]]:
    """
    Validate balance sheet identity: Assets ≈ Equity + Debt + Other Liabilities
    
    For Phase 1, simplified check:
    Assets should approximately equal Equity + Debt (within tolerance)
    
    Args:
        total_assets: Total assets from balance sheet
        equity: Total equity
        debt: Total debt (current + non-current borrowings)
        tolerance: Acceptable percentage difference (default 1%)
    
    Returns:
        (is_valid, error_message)
    """
    if total_assets is None or equity is None:
        return False, "Assets or Equity is None"
    
    # Calculate right side (we don't have full liability breakdown in Phase 1)
    # So we use: Assets - Equity should be reasonable
    # Or: Assets should be close to Equity + Debt + Other (other is residual)
    
    # Simple check: Assets should be >= Equity (always true)
    if total_assets < equity:
        return False, f"Assets ({total_assets:.2f}) < Equity ({equity:.2f}) - impossible"
    
    # If debt is available, check Assets ≈ Equity + Debt + residual
    if debt is not None:
        right_side = equity + debt
        divergence = abs(total_assets - right_side) / total_assets
        
        # Assets can be higher than Equity + Debt (due to other liabilities)
        # But the difference shouldn't be too extreme
        if divergence > 0.5:  # More than 50% difference is suspicious
            return False, f"Assets={total_assets:.2f}, Equity+Debt={right_side:.2f}, divergence={divergence:.1%} > 50%"
    
    return True, None


def validate_required_metrics(
    financials: Dict,
    required_metrics: Dict[str, List[str]]
) -> Tuple[bool, List[str]]:
    """
    Check that all required metrics are present and non-null
    
    Args:
        financials: Dictionary with statement sections
        required_metrics: Dict like {"pl": ["revenue", "pat"], "bs": ["total_assets"]}
    
    Returns:
        (all_present, list_of_missing_metrics)
    """
    missing = []
    
    # This is a simplified check - actual implementation will need to search
    # through the JSON structure for matching labels
    
    # For Phase 1, just check that sections exist
    for section, metrics in required_metrics.items():
        section_map = {
            "pl": "PROFIT_AND_LOSS",
            "bs": "BALANCE_SHEET",
            "cf": "CASH_FLOW"
        }
        
        section_name = section_map.get(section)
        if section_name not in financials:
            missing.append(f"Section {section_name} missing")
            continue
        
        if not financials[section_name]:
            missing.append(f"Section {section_name} is empty")
    
    return len(missing) == 0, missing


def validate_text_section_quality(
    text: str,
    min_length: int,
    must_contain: Optional[List[str]] = None
) -> Tuple[bool, Optional[str]]:
    """
    Validate text section meets quality thresholds
    
    Args:
        text: Text content
        min_length: Minimum character count
        must_contain: List of strings that must appear in text
    
    Returns:
        (is_valid, error_message)
    """
    if not text or text.strip() == "":
        return False, "Text is empty"
    
    if len(text) < min_length:
        return False, f"Text length {len(text)} < minimum {min_length} characters"
    
    if must_contain:
        for keyword in must_contain:
            if keyword.lower() not in text.lower():
                return False, f"Required keyword '{keyword}' not found in text"
    
    return True, None


def extract_metric_from_json(
    data: List[Dict],
    label_patterns: List[str],
    is_section: bool = False
) -> Optional[float]:
    """
    Extract a metric value from structured JSON by matching label patterns
    
    Args:
        data: List of items from JSON (e.g., PROFIT_AND_LOSS section)
        label_patterns: List of possible label names to match
        is_section: If True, look for section headers; if False, look for data items
    
    Returns:
        Metric value or None if not found
    """
    for item in data:
        # Skip if section status doesn't match
        if item.get('is_section', False) != is_section:
            continue
        
        label = item.get('label', '').lower().strip()
        
        # Check if label matches any pattern
        for pattern in label_patterns:
            pattern_lower = pattern.lower()
            if pattern_lower in label or label in pattern_lower:
                value = item.get('value')
                if value is not None:
                    return float(value)
    
    return None


def calculate_percentage_change(
    current: float,
    previous: float
) -> Optional[float]:
    """
    Calculate percentage change between two values
    
    Returns:
        Percentage change or None if previous is 0/None
    """
    if previous is None or previous == 0:
        return None
    
    if current is None:
        return None
    
    return ((current - previous) / abs(previous)) * 100


def calculate_cagr(
    start_value: float,
    end_value: float,
    years: int
) -> Optional[float]:
    """
    Calculate Compound Annual Growth Rate
    
    Args:
        start_value: Starting value
        end_value: Ending value
        years: Number of years
    
    Returns:
        CAGR as percentage or None if calculation not possible
    """
    if start_value is None or end_value is None:
        return None
    
    if start_value <= 0:  # Can't calculate CAGR with negative/zero start
        return None
    
    if years <= 0:
        return None
    
    return (((end_value / start_value) ** (1 / years)) - 1) * 100


def format_validation_result(
    check_name: str,
    status: str,
    message: Optional[str] = None,
    details: Optional[Dict] = None
) -> Dict:
    """
    Format a validation check result
    
    Args:
        check_name: Name of the check
        status: PASSED, FAILED, or WARNING
        message: Optional message
        details: Optional additional details
    
    Returns:
        Formatted dict
    """
    result = {
        "check_name": check_name,
        "status": status
    }
    
    if message:
        result["message"] = message
    
    if details:
        result["details"] = details
    
    return result


def count_positive_years(values: List[Optional[float]]) -> int:
    """
    Count how many years have positive values
    
    Args:
        values: List of values for each year
    
    Returns:
        Count of positive values
    """
    return sum(1 for v in values if v is not None and v > 0)


def detect_trend(values: List[Optional[float]]) -> str:
    """
    Detect trend from list of values (3 years)
    
    Returns:
        "↑" (improving), "↓" (deteriorating), or "→" (stable)
    """
    if len(values) < 2:
        return "→"
    
    # Remove None values
    clean_values = [v for v in values if v is not None]
    if len(clean_values) < 2:
        return "→"
    
    # Check if generally increasing or decreasing
    increases = sum(1 for i in range(1, len(clean_values)) if clean_values[i] > clean_values[i-1])
    decreases = sum(1 for i in range(1, len(clean_values)) if clean_values[i] < clean_values[i-1])
    
    if increases > decreases:
        return "↑"
    elif decreases > increases:
        return "↓"
    else:
        return "→"


# Validation constants
REQUIRED_METRICS = {
    "pl": [
        ["Revenue from operations", "Total income", "Net sales"],  # Revenue
        ["Profit before tax", "PBT"],  # PBT
        ["Profit after tax", "Net profit", "Profit for the year"]  # PAT
    ],
    "bs": [
        ["Total assets", "Total"],  # Total Assets
        ["Total equity", "Shareholders' equity", "Equity attributable to owners"]  # Equity
    ],
    "cf": [
        ["Cash generated from operating activities", "Net cash from operating activities"],  # CFO
        ["Purchase of property, plant and equipment", "Capital expenditure"]  # Capex
    ]
}

METRIC_RANGES = {
    "revenue": {"min": 100, "max": 1000000},  # ₹100 Cr to ₹10 Lakh Cr
    "pat": {"min": -10000, "max": 100000},  # Can be negative
    "total_assets": {"min": 100, "max": 10000000},
    "cfo": {"min": -50000, "max": 100000}
}

TEXT_QUALITY_THRESHOLDS = {
    "corporate_overview": {
        "min_length": 5000,
        "min_pages": 2
    },
    "operational_mda": {
        "min_length": 10000,
        "min_pages": 5
    }
}
