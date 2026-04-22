#!/usr/bin/env python3
"""
Chunking Pipeline - HYBRID Approach

Chunks narrative text from Corporate Overview and Operational MD&A.
Attaches tier-analysis and screener metadata to each chunk.

Input:
  - text_sections/{Company}/FY{year}_corporate_overview.txt
  - text_sections/{Company}/FY{year}_operational_mda.txt
  - tier_classifications/{Company}_tier_analysis.json
  - structured/{Company}/screener_financials.json

Output:
  - chunks/{Company}/corporate_overview_fy22_chunks.json
  - chunks/{Company}/operational_mda_fy22_chunks.json
  - chunks/chunking_validation_report.json

Usage:
    python chunking_pipeline.py
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    print("ERROR: langchain-text-splitters not installed.")
    print("Install with: pip install langchain-text-splitters")
    sys.exit(1)

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.company_master import get_all_companies
from utils.file_helpers import safe_read_json, safe_read_text
from utils.logging_config import LogProgress, get_logger

logger = get_logger()

SECTION_NAMES = ("corporate_overview", "operational_mda")
SECTION_PRIORITY = {
    "corporate_overview": "high",
    "operational_mda": "medium",
}
TEXT_FILE_PATTERN = re.compile(
    r"^(FY\d{2})_(corporate_overview|operational_mda)\.txt$",
    re.IGNORECASE,
)


def ensure_dir(path: Path) -> None:
    """Create directory if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)


class ChunkingPipeline:
    """Create narrative chunks for all configured company/year inputs."""

    def __init__(
        self,
        text_sections_dir: Path,
        tier_classifications_dir: Path,
        structured_dir: Path,
        output_dir: Path,
    ):
        self.text_dir = Path(text_sections_dir)
        self.tier_dir = Path(tier_classifications_dir)
        self.structured_dir = Path(structured_dir)
        self.output_dir = Path(output_dir)

        self.stats = {
            "company_years_processed": 0,
            "company_years_failed": 0,
            "section_files_created": 0,
            "section_files_failed": 0,
            "total_chunks": 0,
            "chunks_by_section": {
                "corporate_overview": 0,
                "operational_mda": 0,
            },
            "chunks_by_company": defaultdict(int),
            "years_processed": defaultdict(int),
            "issues": [],
        }

        self.corp_splitter = RecursiveCharacterTextSplitter(
            chunk_size=2000,
            chunk_overlap=400,
            separators=["\n\n\n", "\n\n", "\n", ". ", " "],
            keep_separator=True,
        )

        self.mda_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ". ", " "],
            keep_separator=True,
        )

    def run(self) -> None:
        """Execute the full chunking pipeline."""
        logger.info("=" * 70)
        logger.info("CHUNKING PIPELINE - HYBRID APPROACH")
        logger.info("=" * 70)
        logger.info("Philosophy: Embed narrative, attach metrics as metadata")
        logger.info("")

        ensure_dir(self.output_dir)

        discovered_inputs = self._discover_available_inputs()
        total_company_years = sum(len(year_map) for year_map in discovered_inputs.values())

        logger.info(
            "Discovered %d companies with %d company-year inputs",
            len(discovered_inputs),
            total_company_years,
        )
        logger.info("")

        for company_name in get_all_companies():
            year_map = discovered_inputs.get(company_name, {})
            if not year_map:
                issue = f"{company_name}: No text section inputs found"
                logger.warning(f"⚠ {issue}")
                self.stats["issues"].append(issue)
                continue

            for year in sorted(year_map):
                self._process_company_year(company_name, year, year_map[year])

        self._generate_report(discovered_inputs)
        self._print_summary()

    def _discover_available_inputs(self) -> Dict[str, Dict[str, Set[str]]]:
        """Discover which section text files exist for each company/year."""
        discovered: Dict[str, Dict[str, Set[str]]] = {}

        for company_name in get_all_companies():
            dir_name = self._get_text_dir_name(company_name)
            company_text_dir = self.text_dir / dir_name

            year_map: Dict[str, Set[str]] = defaultdict(set)

            if company_text_dir.exists():
                for text_file in sorted(company_text_dir.glob("FY*_*.txt")):
                    match = TEXT_FILE_PATTERN.match(text_file.name)
                    if not match:
                        continue

                    content = safe_read_text(text_file)
                    if not content or len(content.strip()) <= 100:
                        continue

                    year = match.group(1).lower()
                    section = match.group(2)
                    year_map[year].add(section)

            discovered[company_name] = {
                year: sections for year, sections in sorted(year_map.items())
            }

        return discovered

    def _process_company_year(
        self,
        company_name: str,
        year: str,
        available_sections: Set[str],
    ) -> None:
        """Process a single company-year combination."""
        logger.info(f"Processing: {company_name} {year.upper()}")

        if "operational_mda" not in available_sections:
            issue = f"{company_name} {year.upper()}: operational_mda missing or empty"
            logger.error(f"  ✗ {issue}")
            self.stats["company_years_failed"] += 1
            self.stats["issues"].append(issue)
            return

        metadata = self._load_metadata(company_name, year)
        if not metadata:
            issue = f"{company_name} {year.upper()}: metadata load failed"
            logger.error(f"  ✗ {issue}")
            self.stats["company_years_failed"] += 1
            self.stats["issues"].append(issue)
            return

        company_output_dir = self.output_dir / company_name
        ensure_dir(company_output_dir)

        total_chunks_saved = 0
        section_failed = False

        for section in SECTION_NAMES:
            if section not in available_sections:
                logger.info(f"  ℹ {section}: Not available (skipped)")
                continue

            chunks = self._chunk_text_section(company_name, year, section, metadata)
            if not chunks:
                issue = f"{company_name} {year.upper()} {section}: no chunks generated"
                logger.error(f"  ✗ {issue}")
                self.stats["section_files_failed"] += 1
                self.stats["issues"].append(issue)
                section_failed = True
                continue

            validation_errors = self._validate_chunks(chunks)
            if validation_errors:
                logger.error(
                    f"  ✗ {section}: chunk validation failed with {len(validation_errors)} errors"
                )
                for error in validation_errors[:3]:
                    logger.error(f"    - {error}")
                self.stats["section_files_failed"] += 1
                self.stats["issues"].append(
                    f"{company_name} {year.upper()} {section}: validation failed"
                )
                section_failed = True
                continue

            output_file = company_output_dir / f"{section}_{year}_chunks.json"
            self._save_chunk_file(output_file, company_name, year, section, chunks)

            logger.info(f"  ✓ {section}: {len(chunks)} chunks → {output_file.name}")

            self.stats["section_files_created"] += 1
            self.stats["total_chunks"] += len(chunks)
            self.stats["chunks_by_section"][section] += len(chunks)
            self.stats["chunks_by_company"][company_name] += len(chunks)
            total_chunks_saved += len(chunks)

        if section_failed:
            self.stats["company_years_failed"] += 1
        else:
            self.stats["company_years_processed"] += 1
            self.stats["years_processed"][year.upper()] += 1

        logger.info(f"  ✓ Total chunks saved: {total_chunks_saved}")
        logger.info("")

    def _load_metadata(self, company_name: str, year: str) -> Optional[Dict]:
        """Load year-specific metadata from tier analysis and screener outputs."""
        tier_file = self.tier_dir / f"{company_name}_tier_analysis.json"
        tier_data = safe_read_json(tier_file)
        if not tier_data:
            logger.warning(f"⚠ Tier analysis not found: {tier_file}")
            return None

        year_metrics = tier_data.get(year, {})
        if not year_metrics:
            logger.warning(f"⚠ Year metrics missing in {tier_file.name} for {year.upper()}")

        metadata: Dict = {
            "company": company_name,
            "year": year.upper(),
            "suggested_tier": tier_data.get("suggested_tier"),
            "expected_tier": tier_data.get("expected_tier"),
            "confidence": tier_data.get("confidence"),
        }

        financial_fields = {
            "revenue": year_metrics.get("revenue"),
            "pat": year_metrics.get("pat"),
            "operating_profit": year_metrics.get("operating_profit"),
            "total_assets": year_metrics.get("total_assets"),
            "total_equity": year_metrics.get("total_equity"),
            "total_debt": year_metrics.get("total_debt"),
            "cfo": year_metrics.get("cfo"),
            "capex": year_metrics.get("capex"),
            "fcf": year_metrics.get("fcf"),
            "roce": year_metrics.get("roce"),
            "roe": year_metrics.get("roe"),
            "operating_margin": year_metrics.get("operating_margin"),
            "pat_margin": year_metrics.get("pat_margin"),
            "ebitda_margin": year_metrics.get("ebitda_margin"),
            "debt_to_equity": year_metrics.get("debt_to_equity"),
        }
        for key, value in financial_fields.items():
            if value is not None:
                metadata[key] = value

        multi_year = tier_data.get("multi_year", {})

        if multi_year.get("revenue_cagr_3y") is not None:
            metadata["revenue_cagr"] = multi_year.get("revenue_cagr_3y")
        if multi_year.get("pat_cagr_3y") is not None:
            metadata["pat_cagr"] = multi_year.get("pat_cagr_3y")

        trends = {}
        trend_mapping = {
            "roce": "roce_trend",
            "roe": "roe_trend",
            "cfo": "cfo_trend",
            "pat_margin": "pat_margin_trend",
        }
        for output_key, source_key in trend_mapping.items():
            value = multi_year.get(source_key)
            if value:
                trends[output_key] = value
        if trends:
            metadata["trends"] = trends

        context_flags = multi_year.get("context_flags") or tier_data.get("context_flags") or []
        if context_flags:
            metadata["context_flags"] = context_flags

        screener_file = self.structured_dir / company_name / "screener_financials.json"
        screener_data = safe_read_json(screener_file)
        if screener_data:
            meta_section = screener_data.get("META", {})
            screener_fields = {
                "market_cap": meta_section.get("Market Capitalization"),
                "current_price": meta_section.get("Current Price"),
                "face_value": meta_section.get("Face Value"),
                "num_shares": meta_section.get("Number of shares"),
            }
            for key, value in screener_fields.items():
                if value is not None:
                    metadata[key] = value
        else:
            logger.warning(f"⚠ Screener financials not found: {screener_file}")

        return metadata

    def _get_text_dir_name(self, company_name: str) -> str:
        """Map canonical company name to text_sections directory."""
        if company_name == "Titan_Company":
            return "Titan"
        return company_name

    def _chunk_text_section(
        self,
        company_name: str,
        year: str,
        section: str,
        metadata: Dict,
    ) -> List[Dict]:
        """Chunk one text section and attach common metadata."""
        dir_name = self._get_text_dir_name(company_name)
        text_file = self.text_dir / dir_name / f"{year.upper()}_{section}.txt"

        text = safe_read_text(text_file)
        if not text or not text.strip():
            return []

        splitter = self.corp_splitter if section == "corporate_overview" else self.mda_splitter
        text_chunks = splitter.split_text(text)
        text_chunks = [chunk for chunk in text_chunks if len(chunk.strip()) >= 100]

        chunks = []
        for index, chunk_text in enumerate(text_chunks, 1):
            chunks.append(
                {
                    "chunk_id": self._generate_chunk_id(company_name, year, section, index),
                    "text": chunk_text,
                    "pages": [],
                    "metadata": {
                        **metadata,
                        "section": section,
                        "priority": SECTION_PRIORITY[section],
                    },
                }
            )

        return self._track_pages_across_chunks(text, chunks)

    def _track_pages_across_chunks(self, original_text: str, chunks: List[Dict]) -> List[Dict]:
        """Attach page numbers to each chunk using embedded page markers."""
        page_markers = []
        for match in re.finditer(r"---\s*PAGE\s+(\d+)\s*---", original_text, re.IGNORECASE):
            page_markers.append((match.start(), int(match.group(1))))

        if not page_markers:
            logger.warning("  ⚠ No page markers found in source text")
            return chunks

        page_markers.sort(key=lambda item: item[0])

        for chunk in chunks:
            direct_markers = re.findall(r"---\s*PAGE\s+(\d+)\s*---", chunk["text"], re.IGNORECASE)
            if direct_markers:
                chunk["pages"] = [int(direct_markers[0])]
                continue

            chunk_position = -1
            for snippet_size in (100, 75, 50):
                snippet = chunk["text"][:snippet_size].strip()
                if not snippet:
                    continue
                chunk_position = original_text.find(snippet)
                if chunk_position != -1:
                    break

            if chunk_position == -1:
                continue

            assigned_page = None
            for marker_position, page_number in page_markers:
                if chunk_position >= marker_position:
                    assigned_page = page_number
                else:
                    break

            if assigned_page is not None:
                chunk["pages"] = [assigned_page]

        return chunks

    def _generate_chunk_id(
        self,
        company_name: str,
        year: str,
        section: str,
        sequence: int,
    ) -> str:
        """Generate a stable chunk identifier."""
        company_slug = company_name.lower().replace(" ", "_")
        return f"{company_slug}_{year}_{section}_{sequence:03d}"

    def _save_chunk_file(
        self,
        output_file: Path,
        company_name: str,
        year: str,
        section: str,
        chunks: List[Dict],
    ) -> None:
        """Save chunks using the established JSON schema."""
        payload = {
            "metadata": {
                "company": company_name,
                "year": year.upper(),
                "section": section,
                "total_chunks": len(chunks),
                "chunk_date": datetime.now().isoformat(),
            },
            "chunks": chunks,
        }

        with open(output_file, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, ensure_ascii=False)

    def _validate_chunks(self, chunks: List[Dict]) -> List[str]:
        """Validate generated chunks before writing them."""
        errors = []
        seen_ids = set()

        for chunk in chunks:
            chunk_id = chunk.get("chunk_id")
            if not chunk_id:
                errors.append("Missing chunk_id")
                continue

            if chunk_id in seen_ids:
                errors.append(f"Duplicate chunk_id: {chunk_id}")
            seen_ids.add(chunk_id)

            text = chunk.get("text", "")
            text_length = len(text.strip())
            if text_length < 100:
                errors.append(f"Chunk too small ({text_length} chars): {chunk_id}")
            elif text_length > 3200:
                errors.append(f"Chunk too large ({text_length} chars): {chunk_id}")

            metadata = chunk.get("metadata", {})
            for field in ("company", "year", "section", "suggested_tier"):
                if field not in metadata:
                    errors.append(f"Missing metadata field '{field}' in {chunk_id}")

        return errors

    def _generate_report(self, discovered_inputs: Dict[str, Dict[str, Set[str]]]) -> None:
        """Write chunking run summary."""
        report = {
            "validation_date": datetime.now().isoformat(),
            "statistics": {
                "company_years_processed": self.stats["company_years_processed"],
                "company_years_failed": self.stats["company_years_failed"],
                "section_files_created": self.stats["section_files_created"],
                "section_files_failed": self.stats["section_files_failed"],
                "total_chunks": self.stats["total_chunks"],
                "chunks_by_section": self.stats["chunks_by_section"],
                "chunks_by_company": dict(self.stats["chunks_by_company"]),
                "years_processed": dict(self.stats["years_processed"]),
                "issues": self.stats["issues"],
            },
            "inputs_discovered": {
                company: {
                    year.upper(): sorted(sections) for year, sections in year_map.items()
                }
                for company, year_map in discovered_inputs.items()
            },
            "validation_status": (
                "PASSED"
                if self.stats["company_years_failed"] == 0
                and self.stats["section_files_failed"] == 0
                else "FAILED"
            ),
        }

        report_file = self.output_dir / "chunking_validation_report.json"
        with open(report_file, "w", encoding="utf-8") as file:
            json.dump(report, file, indent=2, ensure_ascii=False)

        logger.info(f"Validation report saved: {report_file}")

    def _print_summary(self) -> None:
        """Print a concise chunking summary."""
        logger.info("")
        logger.info("=" * 70)
        logger.info("CHUNKING SUMMARY")
        logger.info("=" * 70)
        logger.info(f"Company-years processed: {self.stats['company_years_processed']}")
        logger.info(f"Company-years failed: {self.stats['company_years_failed']}")
        logger.info(f"Section files created: {self.stats['section_files_created']}")
        logger.info(f"Section files failed: {self.stats['section_files_failed']}")
        logger.info(f"Total chunks: {self.stats['total_chunks']}")
        logger.info("")

        logger.info("Chunks by Section:")
        for section, count in self.stats["chunks_by_section"].items():
            logger.info(f"  {section:25s} {count:4d}")
        logger.info("")

        logger.info("Chunks by Company:")
        for company, count in sorted(self.stats["chunks_by_company"].items()):
            logger.info(f"  {company:25s} {count:4d}")
        logger.info("")

        logger.info("Years Processed:")
        for year, count in sorted(self.stats["years_processed"].items()):
            logger.info(f"  {year:25s} {count:4d}")
        logger.info("")

        if self.stats["company_years_failed"] == 0 and self.stats["section_files_failed"] == 0:
            logger.info("✓ CHUNKING COMPLETE - All inputs processed successfully")
        else:
            logger.error(
                "✗ CHUNKING INCOMPLETE - %d company-years failed, %d section files failed",
                self.stats["company_years_failed"],
                self.stats["section_files_failed"],
            )

        logger.info("=" * 70)


def main() -> int:
    """CLI entrypoint."""
    base_dir = Path(__file__).resolve().parent.parent.parent

    parser = argparse.ArgumentParser(
        description="Chunk narrative text sections and attach financial metadata"
    )
    parser.add_argument(
        "--text-sections-dir",
        type=Path,
        default=base_dir / "data" / "processed" / "text_sections",
        help="Directory containing extracted text sections",
    )
    parser.add_argument(
        "--tier-classifications-dir",
        type=Path,
        default=base_dir / "data" / "processed" / "tier_classifications",
        help="Directory containing tier analysis JSON files",
    )
    parser.add_argument(
        "--structured-dir",
        type=Path,
        default=base_dir / "data" / "processed" / "structured",
        help="Directory containing structured company outputs",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=base_dir / "data" / "processed" / "chunks",
        help="Directory for chunk outputs",
    )

    args = parser.parse_args()

    if not args.text_sections_dir.exists():
        logger.error(f"Text sections directory not found: {args.text_sections_dir}")
        return 1

    if not args.tier_classifications_dir.exists():
        logger.error(f"Tier classifications directory not found: {args.tier_classifications_dir}")
        return 1

    with LogProgress(logger, "Chunking pipeline"):
        pipeline = ChunkingPipeline(
            text_sections_dir=args.text_sections_dir,
            tier_classifications_dir=args.tier_classifications_dir,
            structured_dir=args.structured_dir,
            output_dir=args.output_dir,
        )
        pipeline.run()

    return 0


if __name__ == "__main__":
    sys.exit(main())
