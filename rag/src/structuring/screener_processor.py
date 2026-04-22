#!/usr/bin/env python3
"""
Process screener.in workbook exports into structured JSON.

The screener exports store the useful data in the last worksheet ("Data Sheet"):
META, PROFIT & LOSS, Quarters, BALANCE SHEET, CASH FLOW and DERIVED.
This script reads that last sheet dynamically and writes
data/processed/structured/{Company}/screener_financials.json.
"""

from datetime import date, datetime
import argparse
import json
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from openpyxl import load_workbook
    from openpyxl.utils.datetime import from_excel
except ImportError as exc:
    raise SystemExit(
        "ERROR: openpyxl is required for screener_processor.py. "
        "Install it in the active environment first."
    ) from exc


BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_INPUT_DIR = BASE_DIR / "data" / "raw" / "screener_data"
DEFAULT_OUTPUT_DIR = BASE_DIR / "data" / "processed" / "structured"

TARGET_COMPANIES = {
    "Asian_Paints": {
        "display_name": "Asian Paints",
        "aliases": {"asian paints"},
    },
    "Bajaj_Finance": {
        "display_name": "Bajaj Finance",
        "aliases": {"bajaj finance", "bajaj finserv"},
    },
    "Berger_Paints": {
        "display_name": "Berger Paints",
        "aliases": {"berger paints"},
    },
    "Dixon_Technologies": {
        "display_name": "Dixon Technologies",
        "aliases": {"dixon technolog", "dixon technologies", "dixon technologies india"},
    },
    "HDFC_Bank": {
        "display_name": "HDFC Bank",
        "aliases": {"hdfc bank"},
    },
    "Kalyan_Jewellers": {
        "display_name": "Kalyan Jewellers",
        "aliases": {"kalyan jewellers"},
    },
    "Marico": {
        "display_name": "Marico",
        "aliases": {"marico"},
    },
    "Pidilite": {
        "display_name": "Pidilite",
        "aliases": {"pidilite", "pidilite inds", "pidilite industries"},
    },
    "Polycab": {
        "display_name": "Polycab",
        "aliases": {"polycab", "polycab india"},
    },
    "Titan_Company": {
        "display_name": "Titan Company",
        "aliases": {"titan", "titan company"},
    },
    "Zomato": {
        "display_name": "Zomato",
        "aliases": {"zomato", "eternal"},
    },
}

SECTION_KEY_MAP = {
    "META": "META",
    "PROFIT & LOSS": "PROFIT_AND_LOSS",
    "QUARTERS": "QUARTERS",
    "BALANCE SHEET": "BALANCE_SHEET",
    "CASH FLOW": "CASH_FLOW",
    "DERIVED": "DERIVED",
    "PRICE": None,
}

ANNUAL_SECTIONS = {"PROFIT_AND_LOSS", "BALANCE_SHEET", "CASH_FLOW"}
NON_DATA_TOKENS = {"", "-", "--", "na", "n/a", "none"}


def normalize_lookup(value: Optional[str]) -> str:
    """Normalize company aliases and worksheet labels for loose matching."""
    if value is None:
        return ""
    text = str(value).strip().lower()
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\b(ltd|limited)\b", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_alias_lookup() -> Dict[str, str]:
    """Build alias -> canonical company mapping."""
    alias_lookup: Dict[str, str] = {}
    for canonical_name, config in TARGET_COMPANIES.items():
        aliases = set(config["aliases"])
        aliases.add(canonical_name.replace("_", " "))
        aliases.add(config["display_name"])
        for alias in aliases:
            alias_lookup[normalize_lookup(alias)] = canonical_name
    return alias_lookup


TARGET_ALIAS_LOOKUP = build_alias_lookup()


def fallback_canonical_name(stem: str) -> str:
    """Create a reasonable fallback company directory name from a workbook stem."""
    tokens = re.findall(r"[A-Za-z0-9]+", stem)
    if not tokens:
        return "Unknown_Company"
    normalized_tokens = []
    for token in tokens:
        if token.isupper():
            normalized_tokens.append(token)
        elif len(token) <= 3 and token.isalpha():
            normalized_tokens.append(token.upper())
        else:
            normalized_tokens.append(token.capitalize())
    return "_".join(normalized_tokens)


def fallback_display_name(stem: str) -> str:
    """Create a readable company name when the workbook is outside the target 11."""
    return fallback_canonical_name(stem).replace("_", " ")


def normalize_section_header(value: object) -> Optional[str]:
    """Map worksheet section labels to the canonical section names we parse."""
    if value is None:
        return None

    text = str(value).strip().upper()
    if not text:
        return None

    text = re.sub(r"\s+", " ", text).rstrip(":")

    if text == "META":
        return "META"
    if "PROFIT" in text and "LOSS" in text:
        return "PROFIT & LOSS"
    if text in {"QUARTERS", "QUARTERLY RESULTS"}:
        return "QUARTERS"
    if text.startswith("BALANCE SHEET"):
        return "BALANCE SHEET"
    if text.startswith("CASH FLOW"):
        return "CASH FLOW"
    if text.startswith("DERIVED"):
        return "DERIVED"
    if text.startswith("PRICE"):
        return "PRICE"

    return None


def clean_label(value: object) -> Optional[str]:
    """Normalize a metric label from column A."""
    if value is None:
        return None
    text = str(value).strip()
    text = re.sub(r"\s+", " ", text)
    return text or None


def clean_numeric(value: object) -> Optional[float]:
    """Convert a cell to float when it represents a numeric data point."""
    if value is None or isinstance(value, bool):
        return None

    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip()
    if normalize_lookup(text) in NON_DATA_TOKENS:
        return None

    text = text.replace(",", "")
    text = text.replace("%", "")
    if text.startswith("(") and text.endswith(")"):
        text = "-" + text[1:-1].strip()

    try:
        return float(text)
    except ValueError:
        return None


def clean_scalar(value: object) -> object:
    """Convert a cell to a simple JSON-serializable scalar."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip()
    if normalize_lookup(text) in NON_DATA_TOKENS:
        return None
    return text


def format_period(value: object) -> Optional[str]:
    """Convert screener report-date cells into ISO date keys."""
    if value is None:
        return None

    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()

    if isinstance(value, (int, float)):
        try:
            excel_date = from_excel(value)
            if isinstance(excel_date, datetime):
                return excel_date.date().isoformat()
            if isinstance(excel_date, date):
                return excel_date.isoformat()
        except Exception:
            return None

    text = str(value).strip()
    if not text:
        return None

    for fmt in (
        "%Y-%m-%d",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%d-%b-%Y",
        "%d %b %Y",
        "%b %Y",
        "%B %Y",
    ):
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue

    if re.fullmatch(r"20\d{2}", text):
        return f"{text}-03-31"

    return text


def first_non_empty(values: Sequence[object]) -> object:
    """Return the first non-empty scalar from a sequence of cells."""
    for value in values:
        cleaned = clean_scalar(value)
        if cleaned is not None:
            return cleaned
    return None


def parse_meta(section_rows: Sequence[Tuple[object, ...]]) -> Dict[str, object]:
    """Parse the META block from the last sheet."""
    meta: Dict[str, object] = {}

    for row in section_rows[1:]:
        key = clean_label(row[0] if row else None)
        if not key:
            continue
        meta[key] = first_non_empty(row[1:])

    return meta


def extract_periods_from_row(report_date_row: Sequence[object]) -> Tuple[List[str], List[int]]:
    """Extract period keys and source column indexes from a Report Date row."""
    periods: List[str] = []
    column_indexes: List[int] = []

    for col_idx in range(1, len(report_date_row)):
        period = format_period(report_date_row[col_idx])
        if period:
            periods.append(period)
            column_indexes.append(col_idx)

    return periods, column_indexes


def parse_timeseries(
    section_rows: Sequence[Tuple[object, ...]],
    fallback_periods: Optional[Sequence[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """Parse a section with Report Date columns and metric rows."""
    if len(section_rows) <= 1:
        return {}

    periods: List[str] = []
    column_indexes: List[int] = []
    data_start_index: Optional[int] = None

    for row_idx in range(1, len(section_rows)):
        label = clean_label(section_rows[row_idx][0] if section_rows[row_idx] else None)
        if normalize_lookup(label) == "report date":
            periods, column_indexes = extract_periods_from_row(section_rows[row_idx])
            data_start_index = row_idx + 1
            break

    if not periods and fallback_periods:
        periods = list(fallback_periods)
        column_indexes = list(range(1, len(periods) + 1))
        data_start_index = 1

    if not periods or data_start_index is None:
        return {}

    parsed: Dict[str, Dict[str, float]] = {period: {} for period in periods}

    for row in section_rows[data_start_index:]:
        label = clean_label(row[0] if row else None)
        if not label:
            continue

        has_any_value = False
        for col_idx, period in zip(column_indexes, periods):
            raw_value = row[col_idx] if col_idx < len(row) else None
            value = clean_numeric(raw_value)
            if value is None:
                continue
            parsed.setdefault(period, {})[label] = value
            has_any_value = True

        if not has_any_value:
            continue

    return {period: metrics for period, metrics in parsed.items() if metrics}


def merge_period_sections(
    existing: Dict[str, Dict[str, float]],
    incoming: Dict[str, Dict[str, float]],
) -> Dict[str, Dict[str, float]]:
    """Merge period-keyed section dicts without discarding earlier parsed rows."""
    merged = {period: dict(metrics) for period, metrics in existing.items()}
    for period, metrics in incoming.items():
        merged.setdefault(period, {}).update(metrics)
    return merged


class ScreenerProcessor:
    """Batch processor for screener.in workbook exports."""

    def __init__(
        self,
        input_dir: Path,
        output_dir: Path,
        include_all_companies: bool = False,
        verbose: bool = False,
    ):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.include_all_companies = include_all_companies
        self.verbose = verbose

    def discover_workbooks(self) -> List[Path]:
        """Find workbook inputs and optionally filter to the Phase 1.5 universe."""
        workbook_paths = sorted(self.input_dir.glob("*.xlsx"))

        if self.include_all_companies:
            return workbook_paths

        selected_paths = []
        skipped_paths = []

        for workbook_path in workbook_paths:
            lookup_key = normalize_lookup(workbook_path.stem)
            if lookup_key in TARGET_ALIAS_LOOKUP:
                selected_paths.append(workbook_path)
            else:
                skipped_paths.append(workbook_path.name)

        if skipped_paths:
            print(
                "Skipping non-target screener files: "
                + ", ".join(skipped_paths)
            )

        return selected_paths

    def resolve_company(
        self,
        workbook_path: Path,
        source_company_name: Optional[str],
    ) -> Tuple[Optional[str], Optional[str]]:
        """Resolve workbook/source names to the structured company directory name."""
        candidates = [workbook_path.stem, source_company_name]
        for candidate in candidates:
            lookup_key = normalize_lookup(candidate)
            if lookup_key in TARGET_ALIAS_LOOKUP:
                canonical = TARGET_ALIAS_LOOKUP[lookup_key]
                return canonical, TARGET_COMPANIES[canonical]["display_name"]

        if not self.include_all_companies:
            return None, None

        canonical = fallback_canonical_name(workbook_path.stem)
        display_name = fallback_display_name(source_company_name or workbook_path.stem)
        return canonical, display_name

    def load_rows(self, workbook_path: Path) -> Tuple[List[Tuple[object, ...]], Optional[str]]:
        """Load the last worksheet rows and source company header."""
        workbook = load_workbook(workbook_path, data_only=True, read_only=True)
        worksheet = workbook.worksheets[-1]
        rows = list(worksheet.iter_rows(values_only=True))

        source_company_name = None
        if rows and len(rows[0]) > 1:
            source_company_name = clean_label(rows[0][1])

        workbook.close()
        return rows, source_company_name

    def split_sections(
        self,
        rows: Sequence[Tuple[object, ...]],
    ) -> List[Tuple[str, Sequence[Tuple[object, ...]]]]:
        """Split the last worksheet into labeled section blocks."""
        section_markers: List[Tuple[int, str]] = []

        for row_idx, row in enumerate(rows):
            header = normalize_section_header(row[0] if row else None)
            if header:
                section_markers.append((row_idx, header))

        blocks: List[Tuple[str, Sequence[Tuple[object, ...]]]] = []
        for idx, (start_idx, header) in enumerate(section_markers):
            end_idx = section_markers[idx + 1][0] if idx + 1 < len(section_markers) else len(rows)
            blocks.append((header, rows[start_idx:end_idx]))

        return blocks

    def process_workbook(self, workbook_path: Path) -> Optional[Tuple[str, Dict[str, object]]]:
        """Read one screener workbook and build the output JSON payload."""
        rows, source_company_name = self.load_rows(workbook_path)
        canonical_company, display_name = self.resolve_company(workbook_path, source_company_name)

        if canonical_company is None or display_name is None:
            print(f"  ⚠ Skipping {workbook_path.name}: could not map it to a target company")
            return None

        output = {
            "source": "screener.in",
            "company_name": display_name,
            "source_workbook": workbook_path.name,
            "source_company_name": source_company_name,
            "processed_date": datetime.utcnow().isoformat(),
            "META": {},
            "PROFIT_AND_LOSS": {},
            "QUARTERS": {},
            "BALANCE_SHEET": {},
            "CASH_FLOW": {},
            "DERIVED": {},
        }

        annual_periods: Optional[List[str]] = None

        for header, section_rows in self.split_sections(rows):
            output_key = SECTION_KEY_MAP.get(header)
            if output_key is None:
                continue

            if output_key == "META":
                output[output_key] = parse_meta(section_rows)
                continue

            fallback_periods = annual_periods if output_key == "DERIVED" else None
            parsed_section = parse_timeseries(section_rows, fallback_periods=fallback_periods)
            output[output_key] = merge_period_sections(output[output_key], parsed_section)

            if output_key in ANNUAL_SECTIONS and parsed_section and annual_periods is None:
                annual_periods = list(parsed_section.keys())

        return canonical_company, output

    def save_output(self, company_key: str, payload: Dict[str, object]) -> Path:
        """Persist the parsed screener payload under the structured company directory."""
        company_dir = self.output_dir / company_key
        company_dir.mkdir(parents=True, exist_ok=True)

        output_path = company_dir / "screener_financials.json"
        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, ensure_ascii=False)

        return output_path

    def run(self, input_file: Optional[Path] = None) -> None:
        """Process either a single workbook or a whole directory."""
        if input_file:
            workbooks = [Path(input_file)]
        else:
            workbooks = self.discover_workbooks()

        if not workbooks:
            print("No screener workbooks matched the requested scope.")
            return

        print(f"Input source: {self.input_dir}")
        print(f"Output directory: {self.output_dir}")
        print(f"Processing {len(workbooks)} workbook(s)\n")

        processed = 0
        failed = 0

        for workbook_path in workbooks:
            print(f"Processing: {workbook_path.name}")
            try:
                result = self.process_workbook(workbook_path)
                if result is None:
                    failed += 1
                    continue

                company_key, payload = result
                output_path = self.save_output(company_key, payload)

                if self.verbose:
                    section_counts = {
                        key: len(payload.get(key, {}))
                        for key in ("PROFIT_AND_LOSS", "QUARTERS", "BALANCE_SHEET", "CASH_FLOW", "DERIVED")
                    }
                    print(f"  Company: {company_key}")
                    print(f"  Sections: {section_counts}")

                print(f"  ✓ Saved: {output_path}")
                processed += 1
            except Exception as exc:
                print(f"  ✗ Failed: {exc}")
                failed += 1

        print("\n" + "=" * 70)
        print("SCREENER PROCESSING COMPLETE")
        print("=" * 70)
        print(f"Processed: {processed}")
        print(f"Failed: {failed}")
        print(f"Output: {self.output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert screener.in exports into structured screener_financials.json files"
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing screener.in Excel exports",
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        help="Single screener workbook to process",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Structured output directory",
    )
    parser.add_argument(
        "--all-companies",
        action="store_true",
        help="Process every workbook found in the input directory, not just the 11 target companies",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print section-level parsing details",
    )

    args = parser.parse_args()

    processor = ScreenerProcessor(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        include_all_companies=args.all_companies,
        verbose=args.verbose,
    )
    processor.run(input_file=args.input_file)


if __name__ == "__main__":
    main()
