#!/usr/bin/env python3
"""
Fixed Excel to JSON converter for Indian market financial data.
Properly extracts actual financial numbers instead of row numbers.
"""
from pathlib import Path
from openpyxl import load_workbook
import argparse
import json
import re
from datetime import datetime


PHASE_1_5_COMPANIES = {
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
}

COMPANY_ALIASES = {
    "Asian_Paints": "Asian_Paints",
    "Bajaj_Finance": "Bajaj_Finance",
    "Berger_Paints": "Berger_Paints",
    "Dixon_Technologies": "Dixon_Technologies",
    "HDFC_Bank": "HDFC_Bank",
    "Kalyan_Jewellers": "Kalyan_Jewellers",
    "Marico": "Marico",
    "Pidilite": "Pidilite",
    "Pidilite_Industries": "Pidilite",
    "Polycab": "Polycab",
    "Titan": "Titan_Company",
    "Titan_Company": "Titan_Company",
    "Zomato": "Zomato",
}

SUPPORTED_OUTPUT_FYS = {"fy22", "fy23", "fy24", "fy25"}
FISCAL_FILE_PATTERN = re.compile(r"^fy\d{2}\.json$")
WORKBOOK_FY_PATTERN = re.compile(r"_FY(\d{2})$", re.IGNORECASE)

# -------------------------
# Helpers
# -------------------------
def strip_footnotes(s):
    """Remove footnote markers from strings"""
    if s is None:
        return None
    return re.sub(r'[\*\†\‡\u200b]+$', '', str(s)).strip()

def clean_value(v):
    """Convert cell value to float, handling various formats"""
    if v is None:
        return None
    
    # Already a number
    if isinstance(v, (int, float)):
        return float(v) if v != 0 else 0.0
    
    # String processing
    s = str(v).strip()
    s = s.replace(",", "")  # Remove thousand separators
    s = s.replace("\u2013", "-").replace("\u2014", "-")  # Em/en dashes
    s = strip_footnotes(s)
    
    # Empty or dash values
    if s == "" or s in ("-", "—", "–", "na", "n/a", "N/A", "NA"):
        return None
    
    # Parentheses mean negative
    if s.startswith("(") and s.endswith(")"):
        s = "-" + s[1:-1].strip()
    
    # Try to convert to float
    try:
        val = float(s)
        return val
    except:
        return None

def normalize_label(val):
    """Clean up label text"""
    if val is None:
        return None
    s = strip_footnotes(val)
    s = str(s).strip()
    s = s.rstrip(":.")
    s = re.sub(r'\s+', ' ', s)
    return s if s else None


def extract_workbook_fy(stem):
    """Extract the workbook fiscal year suffix from a filename stem."""
    match = WORKBOOK_FY_PATTERN.search(stem)
    if not match:
        return None
    return int(match.group(1))


def canonicalize_company_name(raw_name):
    """Map workbook stems to the canonical company directory names used in the repo."""
    base_name = WORKBOOK_FY_PATTERN.sub("", raw_name)
    return COMPANY_ALIASES.get(base_name, base_name)


def is_phase_1_5_company_name(company_name):
    """Return True when the company is in the scoped Phase 1.5 universe."""
    return company_name in PHASE_1_5_COMPANIES


def workbook_sort_key(path):
    """
    Sort by company, then newest workbook first.

    This ensures FY25 is processed before FY24/FY23/FY22 so each year's
    current-year workbook can overwrite comparative-year data from newer files.
    """
    company_name = canonicalize_company_name(path.stem)
    workbook_fy = extract_workbook_fy(path.stem) or -1
    return (company_name.lower(), -workbook_fy, path.name.lower())

# -------------------------
# Year Detection - FIXED
# -------------------------
def detect_year_columns(ws, header_scan_rows=15, verbose=False):
    """
    Detect which columns contain year data.
    Returns dict mapping column_index -> year_string (e.g., "2025-03-31")
    
    IMPORTANT: Excludes column 1 since that's typically the label column.
    """
    year_cols = {}
    
    # Scan header rows for year patterns
    # START FROM COLUMN 2 to skip the label column (column 1)
    for r in range(1, min(header_scan_rows + 1, ws.max_row + 1)):
        for c in range(2, ws.max_column + 1):  # Changed from range(1, ...) to range(2, ...)
            cell_val = ws.cell(row=r, column=c).value
            if not cell_val:
                continue
            
            s = str(cell_val)
            
            # Look for year patterns: 2024, FY2024, FY24, 2024-03-31, etc.
            
            # Pattern: "Year ended 31 March 2024" or "Year ended 31st March 2024"
            year_ended_match = re.search(r'year\s+ended\s+\d+(?:st|nd|rd|th)?\s+\w+\s+(20\d{2})', s, re.I)
            if year_ended_match:
                year_str = year_ended_match.group(1)
                try:
                    year_num = int(year_str)
                    if 2020 <= year_num <= 2026:
                        year_cols[c] = f"{year_str}-03-31"
                        if verbose:
                            print(f"  Found 'Year ended' in col {c}, row {r}: {year_cols[c]} (from '{s}')")
                except:
                    pass
                continue
            
            # Pattern: "Year 2023-24" or "Year 2023-2024"
            year_range_match = re.search(r'year\s+(20\d{2})\s*[-/]\s*(\d{2,4})', s, re.I)
            if year_range_match:
                start_year = year_range_match.group(1)
                end_year = year_range_match.group(2)
                
                # Convert 2-digit to 4-digit
                if len(end_year) == 2:
                    end_year = start_year[:2] + end_year
                
                try:
                    year_num = int(end_year)
                    if 2020 <= year_num <= 2026:
                        year_cols[c] = f"{end_year}-03-31"
                        if verbose:
                            print(f"  Found 'Year YYYY-YY' in col {c}, row {r}: {year_cols[c]} (from '{s}')")
                except:
                    pass
                continue
            
            # Full date format
            date_match = re.search(r'(20\d{2})[-/](\d{2})[-/](\d{2})', s)
            if date_match:
                year_str = date_match.group(1)
                
                # Validate year
                try:
                    year_num = int(year_str)
                    if 2020 <= year_num <= 2026:
                        year_cols[c] = f"{date_match.group(1)}-{date_match.group(2)}-{date_match.group(3)}"
                        if verbose:
                            print(f"  Found year in col {c}, row {r}: {year_cols[c]} (from '{s}')")
                    else:
                        if verbose:
                            print(f"  WARNING: Rejecting invalid date year: {year_str} from '{s}'")
                except:
                    pass
                continue
            
            # FY patterns: "FY 2024-25", "FY2024", "FY24", "FY 2024"
            # For "FY 2024-25" format, take the END year (2025)
            fy_range_match = re.search(r'FY\s*["\']?(\d{2,4})\s*[-/]\s*(\d{2,4})["\']?', s, re.I)
            if fy_range_match:
                # This is "FY 2024-25" format - use the second year (end year)
                start_year_str = fy_range_match.group(1)
                end_year_str = fy_range_match.group(2)
                
                # Handle 2-digit end year: derive century from start year
                if len(end_year_str) == 2:
                    if len(start_year_str) == 4:
                        # Use first 2 digits of start year + end year
                        # "2024-25" → "2025"
                        end_year_str = start_year_str[:2] + end_year_str
                    else:
                        # Both are 2 digits: "24-25" → "2025"
                        end_year_str = "20" + end_year_str
                elif len(end_year_str) == 4:
                    # Already 4 digits, use as-is
                    pass
                else:
                    # Invalid format, skip
                    continue
                
                # Validate year is reasonable (2020-2026)
                try:
                    end_year_num = int(end_year_str)
                    if 2020 <= end_year_num <= 2026:
                        year_cols[c] = f"{end_year_str}-03-31"
                        if verbose:
                            print(f"  Found FY range in col {c}, row {r}: {year_cols[c]} (from '{s}')")
                    else:
                        if verbose:
                            print(f"  WARNING: Rejecting invalid FY range year: {end_year_str} from '{s}'")
                except:
                    pass
                continue
            
            # Single FY pattern: "FY 2024", "FY24"
            fy_match = re.search(r'FY\s*["\']?(\d{2,4})["\']?', s, re.I)
            if fy_match:
                year_str = fy_match.group(1)
                # Convert FY24 to 2024
                if len(year_str) == 2:
                    year_str = "20" + year_str
                
                # Validate year is reasonable
                try:
                    year_num = int(year_str)
                    if 2020 <= year_num <= 2026:
                        year_cols[c] = f"{year_str}-03-31"
                        if verbose:
                            print(f"  Found FY year in col {c}, row {r}: {year_cols[c]} (from '{s}')")
                    else:
                        if verbose:
                            print(f"  WARNING: Rejecting invalid FY year: {year_str} from '{s}'")
                except:
                    pass
                continue
            
            # Just a year: 2024, 2023, etc.
            year_match = re.search(r'\b(20\d{2})\b', s)
            if year_match:
                year_str = year_match.group(1)
                
                # Validate year is reasonable
                try:
                    year_num = int(year_str)
                    if 2020 <= year_num <= 2026:
                        year_cols[c] = f"{year_str}-03-31"
                        if verbose:
                            print(f"  Found year in col {c}, row {r}: {year_cols[c]} (from '{s}')")
                    else:
                        if verbose:
                            print(f"  WARNING: Rejecting invalid year: {year_str} from '{s}'")
                except:
                    pass
                continue
    
    if verbose:
        print(f"  Detected year columns (excluding col 1 for labels): {year_cols}")
    
    return year_cols

def extract_changes_in_equity(ws, verbose=False):
    """
    Flexible handler for Statement of Changes in Equity.
    
    Different companies use different formats:
    - Some have years in columns, some in rows
    - Some have wide tables with many components
    - Section headers vary: A., a., (a), etc.
    
    Strategy: Extract ALL non-empty rows and identify which year they belong to
    """
    if verbose:
        print("  Using flexible Changes in Equity parser")
    
    data = {}
    current_section = None
    
    # First pass: Find ALL years mentioned in the sheet
    all_years_found = set()
    for r in range(1, ws.max_row + 1):
        for c in range(1, ws.max_column + 1):
            val = ws.cell(row=r, column=c).value
            if not val:
                continue
            s = str(val)
            
            # Look for year patterns
            # Full dates: "31 March 2025", "31.03.2025", "2025-03-31"
            year_match = re.search(r'(20\d{2})', s)
            if year_match:
                year_num = int(year_match.group(1))
                if 2020 <= year_num <= 2026:
                    year_str = f"{year_num}-03-31"
                    all_years_found.add(year_str)
    
    if verbose:
        print(f"  Found years in sheet: {sorted(all_years_found)}")
    
    # If no years found, try to infer from file name or use default
    if not all_years_found:
        all_years_found = {"2025-03-31"}  # Default
    
    # Take the most recent year as primary (for this fiscal year's file)
    primary_year = max(all_years_found)
    
    if verbose:
        print(f"  Primary year for extraction: {primary_year}")
    
    # Initialize data structure
    if primary_year not in data:
        data[primary_year] = []
    
    # Second pass: Extract all meaningful rows
    for r in range(1, ws.max_row + 1):
        # Get first column value
        label_val = ws.cell(row=r, column=1).value
        label = normalize_label(label_val)
        
        if not label:
            continue
        
        # Skip pure header rows
        if any(skip in label.lower() for skip in [
            'consolidated', 'statement', 'ended', 'lakhs', 'crores', 'inr'
        ]):
            continue
        
        # Check if this is a section header
        is_section_header = (
            re.match(r'^[A-Za-z]\.\s+', label) or  # A., a., B., b.
            re.match(r'^\([a-z]\)\s+', label) or    # (a), (b)
            label.isupper() and len(label.split()) <= 5  # SHORT ALL CAPS
        )
        
        if is_section_header:
            current_section = label
            data[primary_year].append({
                "label": label,
                "value": None,
                "is_section": True,
                "row": r
            })
            if verbose:
                print(f"  Row {r}: Section header: {label}")
            continue
        
        # Extract all non-empty numeric values from this row
        row_values = []
        for c in range(2, min(ws.max_column + 1, 30)):  # Check up to 30 columns
            val = ws.cell(row=r, column=c).value
            cleaned = clean_value(val)
            if cleaned is not None:
                row_values.append(cleaned)
        
        # If this row has any data, extract it
        if row_values:
            # Add section header if we have one and haven't added it yet
            if current_section and not any(item['label'] == current_section for item in data[primary_year]):
                data[primary_year].append({
                    "label": current_section,
                    "value": None,
                    "is_section": True,
                    "row": r
                })
            
            # For rows with year in label, mark as subsection
            year_in_label = re.search(r'(20\d{2})', label)
            if year_in_label or "balance" in label.lower() or "as at" in label.lower():
                # This is likely a date marker or movement description
                data[primary_year].append({
                    "label": label,
                    "value": None,
                    "is_section": True,
                    "row": r
                })
                
                # Add the values
                if len(row_values) == 1:
                    data[primary_year].append({
                        "label": f"{label} - Amount",
                        "value": row_values[0],
                        "is_section": False,
                        "row": r
                    })
                elif len(row_values) == 2:
                    data[primary_year].append({
                        "label": f"{label} - Number",
                        "value": row_values[0],
                        "is_section": False,
                        "row": r
                    })
                    data[primary_year].append({
                        "label": f"{label} - Amount",
                        "value": row_values[1],
                        "is_section": False,
                        "row": r
                    })
                else:
                    # Multiple values - just take the first significant one
                    data[primary_year].append({
                        "label": f"{label} - Total",
                        "value": row_values[-1],  # Usually total is last
                        "is_section": False,
                        "row": r
                    })
            else:
                # Regular component row (like "Securities premium", "Retained earnings")
                # Take the first non-zero value or the last value
                primary_value = next((v for v in row_values if v != 0), row_values[-1] if row_values else None)
                
                if primary_value is not None:
                    data[primary_year].append({
                        "label": label,
                        "value": primary_value,
                        "is_section": False,
                        "row": r
                    })
            
            if verbose and row_values:
                print(f"  Row {r}: {label[:50]}: values={row_values[:3]}...")
    
    return data

# -------------------------
# Data Extraction - FIXED
# -------------------------
def extract_financial_data(ws, year_cols, label_col=1, data_start_row=1, verbose=False):
    """
    Extract financial data from worksheet.
    
    Args:
        ws: worksheet object
        year_cols: dict mapping column_index -> year_string
        label_col: column index for labels (usually 1)
        data_start_row: row to start reading data from
    
    Returns:
        dict: {year_string: [{"label": str, "value": float|None, "is_section": bool}, ...], ...}
    """
    data = {}
    
    # Initialize year dictionaries - now storing lists to preserve order
    for col_idx, year in year_cols.items():
        data[year] = []
    
    # Process each row
    for r in range(data_start_row, ws.max_row + 1):
        # Get label from first column
        label_val = ws.cell(row=r, column=label_col).value
        label = normalize_label(label_val)
        
        if not label:
            continue
        
        # Skip header-like rows
        if any(skip in label.lower() for skip in [
            'particulars', 'note', 'notes', 'crore', 'rs.', 'inr',
            'consolidated', 'statement', 'ended', 'year ended'
        ]):
            continue
        
        # Extract values for each year column
        row_data = {}
        has_any_data = False
        
        for col_idx, year in year_cols.items():
            # Get the actual cell value
            cell_val = ws.cell(row=r, column=col_idx).value
            cleaned = clean_value(cell_val)
            
            if cleaned is not None:
                has_any_data = True
            
            row_data[year] = cleaned
        
        # Determine if this is a section header (has label but no values in any year)
        is_section = not has_any_data
        
        # Add to each year's data - include sections AND line items
        for year, value in row_data.items():
            data[year].append({
                "label": label,
                "value": value,
                "is_section": is_section,
                "row": r  # Keep row number for reference
            })
        
        if verbose:
            status = "SECTION" if is_section else "DATA"
            print(f"  Row {r} [{status}]: {label[:50]}: {row_data}")
    
    return data

# -------------------------
# Sheet Classification
# -------------------------
def detect_sheet_type(ws, verbose=False):
    """Detect what type of financial statement this sheet contains"""
    title = (ws.title or "").lower().strip()
    
    # Sample first 40 rows to check content (increased for better detection)
    sample_text = ""
    for r in range(1, min(41, ws.max_row + 1)):
        for c in range(1, min(8, ws.max_column + 1)):  # Check more columns
            val = ws.cell(row=r, column=c).value
            if val:
                sample_text += str(val).lower() + " "
    
    # STRICT PRIORITY ORDER - most specific first
    
    # 1. Changes in Equity (most specific)
    equity_kw = ["changes in equity", "statement of changes", "changes equity"]
    if any(kw in title for kw in equity_kw):
        return "CHANGES_IN_EQUITY"
    
    # 2. Cash Flow (check before P&L since "income" might appear)
    cf_title_kw = ["cash flow", "cashflow", "cash flows", "statement of cash", 
                    "scf", "cf", "cash-flow"]
    cf_content_kw = ["operating activities", "investing activities", "financing activities", 
                      "cash generated from", "cash used in", "net cash", 
                      "cash and cash equivalents at beginning", "cash and cash equivalents at end"]
    
    # Strong title match for cash flow
    if any(kw in title for kw in cf_title_kw):
        return "CASH_FLOW"
    
    # Content-based detection (need 2+ indicators)
    cf_matches = sum(1 for kw in cf_content_kw if kw in sample_text)
    if cf_matches >= 2:
        return "CASH_FLOW"
    
    # 3. Balance Sheet
    bs_title_kw = ["balance sheet", "balance", "b/s", "b.s", "bs", 
                    "position", "financial position", "balance-sheet"]
    bs_content_kw = ["non-current assets", "current assets", "total assets", 
                      "non-current liabilities", "current liabilities", "total liabilities",
                      "shareholders equity", "total equity and liabilities"]
    
    # Strong title match
    if any(kw in title for kw in bs_title_kw):
        # But not if it's clearly cash flow
        if cf_matches < 2:
            return "BALANCE_SHEET"
    
    # Content-based (need 3+ indicators to avoid false positives)
    bs_matches = sum(1 for kw in bs_content_kw if kw in sample_text)
    if bs_matches >= 3:
        # Double-check it's not cash flow
        if cf_matches < 2:
            return "BALANCE_SHEET"
    
    # 4. Profit & Loss (most general, check last)
    pl_title_kw = ["profit", "loss", "p&l", "p & l", "p and l", "p/l", 
                    "pnl", "pl", "p-l", "income", "statement of profit", 
                    "profit-loss", "profit and loss"]
    pl_content_kw = ["revenue from operations", "other income", "total income", 
                      "total expenses", "profit before tax", "profit after tax",
                      "earnings per share", "revenue", "expenses"]
    
    # Strong title match
    if any(kw in title for kw in pl_title_kw):
        # But not if it's balance sheet or cash flow
        if bs_matches < 3 and cf_matches < 2:
            return "PROFIT_AND_LOSS"
    
    # Content-based (need 2+ indicators)
    pl_matches = sum(1 for kw in pl_content_kw if kw in sample_text)
    if pl_matches >= 2:
        # Double-check it's not cash flow or balance sheet
        if cf_matches < 2 and bs_matches < 3:
            return "PROFIT_AND_LOSS"
    
    # Log detection scores if verbose
    if verbose:
        print(f"    Detection scores - CF:{cf_matches}, BS:{bs_matches}, PL:{pl_matches}")
    
    return "UNCATEGORIZED"

# -------------------------
# Main Processing
# -------------------------
def process_excel_file(excel_path, verbose=False):
    """
    Process an Excel file containing financial statements.
    
    Returns:
        dict: Structured financial data
    """
    print(f"\nProcessing: {excel_path}")
    
    wb = load_workbook(filename=excel_path, data_only=True)
    canonical_company_name = canonicalize_company_name(Path(excel_path).stem)
    
    result = {
        "source": "fixed_fin_extractor",
        "company_name": canonical_company_name,
        "source_workbook": Path(excel_path).name,
        "source_workbook_fy": extract_workbook_fy(Path(excel_path).stem),
        "processed_date": datetime.utcnow().isoformat(),
        "PROFIT_AND_LOSS": {},
        "BALANCE_SHEET": {},
        "CASH_FLOW": {},
        "CHANGES_IN_EQUITY": {},
        "UNCATEGORIZED": {}
    }
    
    for ws in wb.worksheets:
        print(f"\n  Sheet: {ws.title}")
        
        # Detect sheet type
        sheet_type = detect_sheet_type(ws, verbose)
        print(f"    Type: {sheet_type}")
        
        if verbose:
            # Show why this classification was made
            title = (ws.title or "").lower().strip()
            sample = ""
            for r in range(1, min(41, ws.max_row + 1)):
                for c in range(1, min(8, ws.max_column + 1)):
                    val = ws.cell(row=r, column=c).value
                    if val:
                        sample += str(val).lower() + " "
            
            print(f"    Sheet title: '{ws.title}'")
            
            # Show what matched
            if "cash flow" in title or "cashflow" in title or "cash flows" in title:
                print(f"    ✓ Title contains cash flow keyword")
            if "profit" in title or "loss" in title:
                print(f"    ✓ Title contains profit/loss keyword")
            if "balance" in title:
                print(f"    ✓ Title contains balance keyword")
            
            # Show key content indicators
            indicators = []
            if "operating activities" in sample:
                indicators.append("operating activities")
            if "investing activities" in sample:
                indicators.append("investing activities")
            if "total assets" in sample:
                indicators.append("total assets")
            if "revenue from operations" in sample:
                indicators.append("revenue from operations")
            if "total income" in sample:
                indicators.append("total income")
            if "total expenses" in sample:
                indicators.append("total expenses")
            if indicators:
                print(f"    Content indicators: {', '.join(indicators[:5])}")
        
        # Use appropriate extraction method
        if sheet_type == "UNCATEGORIZED":
            if verbose:
                print(f"    WARNING: Sheet type unknown")
            # Try to extract anyway using regular parser
            year_cols = detect_year_columns(ws, verbose=verbose)
            if not year_cols:
                print(f"    Skipping - no year columns found")
                continue
            
            # Extract data and try to infer type from content
            data = extract_financial_data(ws, year_cols, verbose=verbose)
            
            if not data:
                print(f"    Skipping - no data extracted")
                continue
            
            # Infer type from extracted labels
            sample_labels = []
            for year_data in data.values():
                for item in year_data[:20]:  # Check first 20 items
                    sample_labels.append(item.get("label", "").lower())
            
            sample_text = " ".join(sample_labels)
            
            # Re-classify based on content
            if "operating activities" in sample_text and "investing activities" in sample_text:
                sheet_type = "CASH_FLOW"
                print(f"    Re-classified as: CASH_FLOW")
            elif "total assets" in sample_text or "total liabilities" in sample_text:
                sheet_type = "BALANCE_SHEET"
                print(f"    Re-classified as: BALANCE_SHEET")
            elif "revenue" in sample_text and "expenses" in sample_text:
                sheet_type = "PROFIT_AND_LOSS"
                print(f"    Re-classified as: PROFIT_AND_LOSS")
            else:
                print(f"    Could not classify, skipping")
                continue
        elif sheet_type == "CHANGES_IN_EQUITY":
            # Use special parser for changes in equity
            data = extract_changes_in_equity(ws, verbose=verbose)
            
            if not data:
                print(f"    WARNING: No data extracted from Changes in Equity sheet")
                continue
        else:
            # Detect year columns for regular sheets
            year_cols = detect_year_columns(ws, verbose=verbose)
            
            if not year_cols:
                print(f"    ⚠ WARNING: No year columns detected, skipping sheet")
                if verbose:
                    # Show what was checked
                    print(f"    Checked first 10 rows for year patterns (FY 2024-25, 2024, etc.)")
                    # Show sample of first few rows
                    print(f"    Sample of first 3 rows:")
                    for r in range(1, min(4, ws.max_row + 1)):
                        row_sample = []
                        for c in range(1, min(6, ws.max_column + 1)):
                            val = ws.cell(row=r, column=c).value
                            if val:
                                row_sample.append(str(val)[:30])
                        if row_sample:
                            print(f"      Row {r}: {' | '.join(row_sample[:4])}")
                continue
            
            # Extract data
            data = extract_financial_data(ws, year_cols, verbose=verbose)
        
        # Store in appropriate section
        result[sheet_type][ws.title] = data
        
        # Print summary
        if data:
            sample_year = list(data.keys())[0]
            total_items = len(data[sample_year])
            section_count = sum(1 for item in data[sample_year] if item.get("is_section"))
            data_count = total_items - section_count
            print(f"    Extracted {total_items} items ({data_count} data lines, {section_count} sections) across {len(data)} years")
        else:
            print(f"    WARNING: No data extracted")
    
    return result

# -------------------------
# CLI
# -------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Convert Excel financial statements to JSON (preserves hierarchical structure)"
    )
    parser.add_argument(
        "--input-file",
        help="Single Excel file to process"
    )
    parser.add_argument(
        "--input-dir",
        help="Directory containing Excel files"
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory for JSON files (e.g., /home/rushi/dalal_street/rag/data/processed/structured)"
    )
    parser.add_argument(
        "--all-companies",
        action="store_true",
        help="When using --input-dir, process every workbook instead of the Phase 1.5 11-company universe"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed extraction info"
    )
    
    args = parser.parse_args()
    
    # Collect files to process
    if args.input_file:
        files = [Path(args.input_file)]
    elif args.input_dir:
        files = sorted(Path(args.input_dir).glob("*.xlsx"), key=workbook_sort_key)
    else:
        raise ValueError("Provide either --input-file or --input-dir")

    if args.input_dir and not args.all_companies:
        selected_files = []
        skipped_files = []

        for path in files:
            company_name = canonicalize_company_name(path.stem)
            if is_phase_1_5_company_name(company_name):
                selected_files.append(path)
            else:
                skipped_files.append(path.name)

        files = selected_files

        if skipped_files:
            print(
                "Skipping non-Phase 1.5 workbooks: "
                + ", ".join(sorted(skipped_files))
            )

    if not files:
        print("No Excel files matched the requested scope.")
        return
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nOutput directory: {output_dir.absolute()}")
    print(f"Processing {len(files)} file(s)...\n")
    
    processed_company_dirs = set()
    
    # Process each file
    for excel_file in files:
        try:
            # Extract structured data
            structured = process_excel_file(excel_file, verbose=args.verbose)
            
            # Create company-specific directory
            company_name = structured["company_name"]
            company_dir = output_dir / company_name
            company_dir.mkdir(parents=True, exist_ok=True)
            processed_company_dirs.add(company_dir)
            
            # Collect all unique years across all sections
            all_years = set()
            for section in ["PROFIT_AND_LOSS", "BALANCE_SHEET", "CASH_FLOW", "CHANGES_IN_EQUITY"]:
                section_data = structured.get(section, {})
                for sheet_name, sheet_data in section_data.items():
                    all_years.update(sheet_data.keys())
            
            # STRICT VALIDATION: Only keep valid years (2020-2026 range for Indian FY)
            valid_years = []
            for year in all_years:
                try:
                    year_num = int(year.split("-")[0])
                    fy_name = f"fy{str(year_num)[-2:]}"
                    # Keep only the FY22-FY25 corpus needed for Phase 1.5
                    if 2020 <= year_num <= 2026 and fy_name in SUPPORTED_OUTPUT_FYS:
                        valid_years.append(year)
                    else:
                        if args.verbose:
                            print(f"  WARNING: Skipping out-of-scope year: {year}")
                except Exception:
                    if args.verbose:
                        print(f"  WARNING: Could not parse year: {year}")
            
            valid_years = sorted(valid_years, reverse=True)
            
            if args.verbose:
                print(f"  Keeping {len(valid_years)} supported years: {valid_years}")
            
            # Save one file per fiscal year
            for year in valid_years:
                # Convert "2025-03-31" to "fy25"
                year_num = year.split("-")[0]
                fy_name = f"fy{year_num[-2:]}"
                
                # Build data for this year
                year_data = {
                    "company_name": company_name,
                    "fiscal_year_end": year,
                    "processed_date": structured["processed_date"],
                    "source_workbook": structured.get("source_workbook"),
                    "source_workbook_fy": structured.get("source_workbook_fy"),
                    "BALANCE_SHEET": [],
                    "PROFIT_AND_LOSS": [],
                    "CASH_FLOW": [],
                    "CHANGES_IN_EQUITY": []
                }
                
                # Collect data for this year from all sections
                for section in ["BALANCE_SHEET", "PROFIT_AND_LOSS", "CASH_FLOW", "CHANGES_IN_EQUITY"]:
                    section_data = structured.get(section, {})
                    for sheet_name, sheet_data in section_data.items():
                        if year in sheet_data:
                            year_data[section].extend(sheet_data[year])
                
                # Save this year's file
                year_path = company_dir / f"{fy_name}.json"
                with open(year_path, 'w', encoding='utf-8') as f:
                    json.dump(year_data, f, indent=2, ensure_ascii=False)
                print(f"  ✓ Saved {fy_name}.json ({year})")
            
            # Cleanup only stale fiscal-year JSON files. Leave screener/validation artifacts intact.
            valid_files = {f"{fy}.json" for fy in SUPPORTED_OUTPUT_FYS}
            for file in company_dir.glob('fy*.json'):
                if FISCAL_FILE_PATTERN.match(file.name) and file.name not in valid_files:
                    if args.verbose:
                        print(f"  Removing stale fiscal-year file: {file.name}")
                    file.unlink()
            
        except Exception as e:
            print(f"\n  ✗ ERROR processing {excel_file}: {e}")
            if args.verbose:
                import traceback
                traceback.print_exc()
    
    # Final summary
    print(f"\n{'='*70}")
    print(f"PROCESSING COMPLETE")
    print(f"{'='*70}")
    
    # Count files created and show statement coverage
    total_companies = 0
    total_files = 0
    
    for company_dir in sorted(processed_company_dirs):
        if not company_dir.exists() or not company_dir.is_dir():
            continue
            
        total_companies += 1
        json_files = sorted(
            file for file in company_dir.glob('fy*.json')
            if FISCAL_FILE_PATTERN.match(file.name)
        )
        total_files += len(json_files)
        
        print(f"\n{company_dir.name}:")
        for json_file in json_files:
            # Load and check what statements are present
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                statements = []
                if data.get("BALANCE_SHEET") and len(data["BALANCE_SHEET"]) > 0:
                    statements.append("BS")
                if data.get("PROFIT_AND_LOSS") and len(data["PROFIT_AND_LOSS"]) > 0:
                    statements.append("P&L")
                if data.get("CASH_FLOW") and len(data["CASH_FLOW"]) > 0:
                    statements.append("CF")
                if data.get("CHANGES_IN_EQUITY") and len(data["CHANGES_IN_EQUITY"]) > 0:
                    statements.append("CE")
                
                status = " ".join(statements) if statements else "EMPTY!"
                missing = []
                if "BS" not in statements:
                    missing.append("BS")
                if "P&L" not in statements:
                    missing.append("P&L")
                if "CF" not in statements:
                    missing.append("CF")
                
                if missing:
                    print(f"  {json_file.stem}: {status} [MISSING: {', '.join(missing)}]")
                else:
                    print(f"  {json_file.stem}: {status} ✓")
            except:
                print(f"  {json_file.stem}: ERROR reading file")
    
    print(f"\nTotal: {total_companies} companies, {total_files} files")
    print(f"Output directory: {output_dir.absolute()}")
    print(f"\nLegend: BS=Balance Sheet, P&L=Profit & Loss, CF=Cash Flow, CE=Changes in Equity")

if __name__ == "__main__":
    main()
