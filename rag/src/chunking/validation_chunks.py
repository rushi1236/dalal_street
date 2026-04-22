#!/usr/bin/env python3
"""
Chunk Validation Script

Validates chunked data to ensure:
1. Directory structure is correct
2. All expected chunk files are present
3. Chunk IDs are globally unique
4. Metadata is complete
5. Page numbers are present where possible
6. Chunk sizes are reasonable
7. Output mirrors available text-section inputs

Usage:
    python validation_chunks.py
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Set

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.company_master import get_all_companies
from utils.file_helpers import safe_read_json, safe_read_text
from utils.logging_config import LogProgress, get_logger

logger = get_logger()

SECTION_NAMES = ("corporate_overview", "operational_mda")
TEXT_FILE_PATTERN = re.compile(
    r"^(FY\d{2})_(corporate_overview|operational_mda)\.txt$",
    re.IGNORECASE,
)


class ChunkValidator:
    """Validate chunk outputs against discovered text-section inputs."""

    def __init__(self, chunks_dir: Path, text_sections_dir: Path):
        self.chunks_dir = Path(chunks_dir)
        self.text_sections_dir = Path(text_sections_dir)
        self.all_chunk_ids: Set[str] = set()
        self.validation_results: Dict[str, Dict] = {}
        self.stats = {
            "total_companies": 0,
            "total_expected_files": 0,
            "total_files_validated": 0,
            "total_chunks": 0,
            "chunks_by_section": defaultdict(int),
            "chunks_by_company": defaultdict(int),
            "issues": [],
            "warnings": [],
        }

    def run(self) -> None:
        """Execute the full validation flow."""
        logger.info("=" * 70)
        logger.info("CHUNK VALIDATION")
        logger.info("=" * 70)
        logger.info("")

        expected_inputs = self._discover_expected_inputs()
        total_company_years = sum(len(years) for years in expected_inputs.values())
        logger.info(
            "Validating chunk outputs for %d companies across %d company-years",
            len(expected_inputs),
            total_company_years,
        )
        logger.info("")

        for company_name in get_all_companies():
            self._validate_company(company_name, expected_inputs.get(company_name, {}))

        self._validate_chunk_id_uniqueness()
        self._generate_report(expected_inputs)
        self._print_summary()

    def _discover_expected_inputs(self) -> Dict[str, Dict[str, Set[str]]]:
        """Discover expected chunk files from available text-section files."""
        expected: Dict[str, Dict[str, Set[str]]] = {}

        for company_name in get_all_companies():
            dir_name = self._get_text_dir_name(company_name)
            company_text_dir = self.text_sections_dir / dir_name
            expected_years: Dict[str, Set[str]] = defaultdict(set)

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
                    expected_years[year].add(section)

            expected[company_name] = {
                year: sections for year, sections in sorted(expected_years.items())
            }

        return expected

    def _validate_company(self, company_name: str, expected_years: Dict[str, Set[str]]) -> None:
        """Validate all expected chunk outputs for one company."""
        logger.info(f"Validating: {company_name}")

        if not expected_years:
            warning = f"{company_name}: No source text sections found"
            self.stats["warnings"].append(warning)
            logger.warning(f"  ⚠ {warning}")
            logger.info("")
            self.validation_results[company_name] = {
                "files_validated": 0,
                "expected_files": 0,
                "total_chunks": 0,
                "issues": [],
                "warnings": [warning],
            }
            return

        company_dir = self.chunks_dir / company_name
        company_results = {
            "files_validated": 0,
            "expected_files": 0,
            "total_chunks": 0,
            "issues": [],
            "warnings": [],
        }

        self.stats["total_companies"] += 1

        if not company_dir.exists():
            issue = f"{company_name}: Directory not found"
            self.stats["issues"].append(issue)
            company_results["issues"].append(issue)
            logger.error(f"  ✗ Directory not found: {company_dir}")
            logger.info("")
            self.validation_results[company_name] = company_results
            return

        for year, expected_sections in expected_years.items():
            for section in sorted(expected_sections):
                company_results["expected_files"] += 1
                self.stats["total_expected_files"] += 1
                result = self._validate_chunk_file(company_name, company_dir, section, year)

                if result["exists"]:
                    company_results["files_validated"] += 1
                    company_results["total_chunks"] += result["total_chunks"]

                company_results["issues"].extend(result["issues"])
                company_results["warnings"].extend(result["warnings"])

            for section in SECTION_NAMES:
                if section in expected_sections:
                    continue
                unexpected_file = company_dir / f"{section}_{year}_chunks.json"
                if unexpected_file.exists():
                    company_results["warnings"].append(
                        f"{unexpected_file.name}: Unexpected file for missing source section"
                    )

        if company_results["issues"]:
            logger.error(f"  ✗ {len(company_results['issues'])} issues found")
            for issue in company_results["issues"][:3]:
                logger.error(f"    - {issue}")
        elif company_results["warnings"]:
            logger.warning(f"  ⚠ {len(company_results['warnings'])} warnings")
        else:
            logger.info(f"  ✓ All validations passed ({company_results['total_chunks']} chunks)")

        logger.info("")
        self.validation_results[company_name] = company_results

    def _validate_chunk_file(
        self,
        company_name: str,
        company_dir: Path,
        section: str,
        year: str,
    ) -> Dict:
        """Validate one chunk JSON file."""
        filename = f"{section}_{year}_chunks.json"
        filepath = company_dir / filename

        result = {
            "file": filename,
            "exists": False,
            "total_chunks": 0,
            "issues": [],
            "warnings": [],
        }

        if not filepath.exists():
            result["issues"].append(f"{filename}: File not found")
            return result

        result["exists"] = True
        self.stats["total_files_validated"] += 1

        data = safe_read_json(filepath)
        if not data:
            result["issues"].append(f"{filename}: Failed to load JSON")
            return result

        if "metadata" not in data:
            result["issues"].append(f"{filename}: Missing 'metadata' key")
            return result

        if "chunks" not in data:
            result["issues"].append(f"{filename}: Missing 'chunks' key")
            return result

        chunks = data.get("chunks", [])
        result["total_chunks"] = len(chunks)
        self.stats["total_chunks"] += len(chunks)
        self.stats["chunks_by_section"][section] += len(chunks)
        self.stats["chunks_by_company"][company_name] += len(chunks)

        metadata = data.get("metadata", {})
        self._validate_metadata(metadata, filename, result, company_name, section, year)

        for index, chunk in enumerate(chunks, 1):
            self._validate_chunk(chunk, index, filename, result)

        return result

    def _validate_metadata(
        self,
        metadata: Dict,
        filename: str,
        result: Dict,
        company_name: str,
        section: str,
        year: str,
    ) -> None:
        """Validate file-level metadata."""
        required_fields = ["company", "year", "section", "total_chunks"]
        for field in required_fields:
            if field not in metadata:
                result["issues"].append(f"{filename}: Missing metadata field '{field}'")

        if metadata.get("company") != company_name:
            result["issues"].append(
                f"{filename}: Metadata company mismatch ({metadata.get('company')} != {company_name})"
            )

        if metadata.get("year") != year.upper():
            result["issues"].append(
                f"{filename}: Metadata year mismatch ({metadata.get('year')} != {year.upper()})"
            )

        if metadata.get("section") != section:
            result["issues"].append(
                f"{filename}: Metadata section mismatch ({metadata.get('section')} != {section})"
            )

        if metadata.get("total_chunks") != result["total_chunks"]:
            result["warnings"].append(
                f"{filename}: Metadata says {metadata.get('total_chunks')} chunks, "
                f"but found {result['total_chunks']}"
            )

    def _validate_chunk(self, chunk: Dict, index: int, filename: str, result: Dict) -> None:
        """Validate one chunk object."""
        required_fields = ["chunk_id", "text", "pages", "metadata"]
        for field in required_fields:
            if field not in chunk:
                result["issues"].append(f"{filename} chunk #{index}: Missing field '{field}'")
                return

        chunk_id = chunk.get("chunk_id")
        text = chunk.get("text", "")
        pages = chunk.get("pages", [])
        metadata = chunk.get("metadata", {})
        is_banner_chunk = self._is_banner_chunk(text, index)

        if not chunk_id:
            result["issues"].append(f"{filename} chunk #{index}: Empty chunk_id")
        else:
            self.all_chunk_ids.add(chunk_id)

        text_len = len(text.strip())
        if text_len == 0:
            result["issues"].append(f"{filename} chunk #{index}: Empty text")
        elif text_len < 100:
            result["warnings"].append(f"{filename} chunk #{index}: Very short text ({text_len} chars)")
        elif text_len > 3200:
            result["warnings"].append(f"{filename} chunk #{index}: Very long text ({text_len} chars)")

        if self._is_header_only(text) and not is_banner_chunk:
            result["warnings"].append(f"{filename} chunk #{index}: Appears to be header-only chunk")

        if not isinstance(pages, list):
            result["issues"].append(f"{filename} chunk #{index}: Pages is not a list")
        elif not pages and not is_banner_chunk:
            result["warnings"].append(f"{filename} chunk #{index}: No page numbers")

        required_metadata = ["company", "year", "section", "suggested_tier"]
        for field in required_metadata:
            if field not in metadata:
                result["issues"].append(
                    f"{filename} chunk #{index}: Missing metadata field '{field}'"
                )

    def _is_header_only(self, text: str) -> bool:
        """Detect header-only chunks that slipped through the splitter."""
        text_lower = text.strip().lower()
        header_patterns = [
            "management discussion & analysis",
            "management discussion and analysis",
            "chairman's message",
            "chairman's letter",
            "================================================================================",
        ]

        if len(text_lower) >= 220:
            return False

        cleaned = text_lower
        for pattern in header_patterns:
            cleaned = cleaned.replace(pattern, "")

        cleaned = re.sub(r"fy\d{2}", "", cleaned)
        cleaned = cleaned.replace("-", "").replace("\n", "").replace("=", "").strip()
        return len(cleaned) < 50

    def _is_banner_chunk(self, text: str, index: int) -> bool:
        """Treat the first title banner chunk in each file as intentional."""
        if index != 1:
            return False

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines or len(lines) > 4:
            return False

        has_separator = any(set(line) == {"="} for line in lines)
        has_year = any(re.search(r"\bFY\d{2}\b", line, re.IGNORECASE) for line in lines)
        return has_separator and has_year

    def _validate_chunk_id_uniqueness(self) -> None:
        """Ensure all chunk IDs are globally unique."""
        logger.info("Validating chunk ID uniqueness...")

        total_ids = len(self.all_chunk_ids)
        if total_ids != self.stats["total_chunks"]:
            issue = (
                f"Chunk ID uniqueness FAILED: "
                f"{self.stats['total_chunks']} chunks but only {total_ids} unique IDs"
            )
            self.stats["issues"].append(issue)
            logger.error(f"  ✗ {issue}")
        else:
            logger.info(f"  ✓ All {total_ids} chunk IDs are unique")

        logger.info("")

    def _get_text_dir_name(self, company_name: str) -> str:
        """Map canonical company name to text_sections directory."""
        if company_name == "Titan_Company":
            return "Titan"
        return company_name

    def _generate_report(self, expected_inputs: Dict[str, Dict[str, Set[str]]]) -> None:
        """Persist validation report JSON."""
        report = {
            "validation_date": datetime.now().isoformat(),
            "chunks_directory": str(self.chunks_dir),
            "text_sections_directory": str(self.text_sections_dir),
            "statistics": {
                "total_companies": self.stats["total_companies"],
                "total_expected_files": self.stats["total_expected_files"],
                "total_files_validated": self.stats["total_files_validated"],
                "total_chunks": self.stats["total_chunks"],
                "unique_chunk_ids": len(self.all_chunk_ids),
                "chunks_by_section": dict(self.stats["chunks_by_section"]),
                "chunks_by_company": dict(self.stats["chunks_by_company"]),
            },
            "expected_inputs": {
                company: {
                    year.upper(): sorted(sections) for year, sections in year_map.items()
                }
                for company, year_map in expected_inputs.items()
            },
            "validation_results": self.validation_results,
            "global_issues": self.stats["issues"],
            "global_warnings": self.stats["warnings"],
            "status": "PASSED" if not self.stats["issues"] else "FAILED",
        }

        report_file = self.chunks_dir / "chunk_validation_report.json"
        with open(report_file, "w", encoding="utf-8") as file:
            json.dump(report, file, indent=2, ensure_ascii=False)

        logger.info(f"Validation report saved: {report_file}")
        logger.info("")

    def _print_summary(self) -> None:
        """Print validation summary."""
        logger.info("=" * 70)
        logger.info("VALIDATION SUMMARY")
        logger.info("=" * 70)
        logger.info(f"Companies Validated: {self.stats['total_companies']}")
        logger.info(f"Expected Files: {self.stats['total_expected_files']}")
        logger.info(f"Files Validated: {self.stats['total_files_validated']}")
        logger.info(f"Total Chunks: {self.stats['total_chunks']}")
        logger.info(f"Unique Chunk IDs: {len(self.all_chunk_ids)}")
        logger.info("")

        logger.info("Chunks by Section:")
        for section, count in sorted(self.stats["chunks_by_section"].items()):
            logger.info(f"  {section:25s} {count:4d}")
        logger.info("")

        logger.info("Chunks by Company:")
        for company, count in sorted(self.stats["chunks_by_company"].items()):
            logger.info(f"  {company:25s} {count:4d}")
        logger.info("")

        total_issues = len(self.stats["issues"])
        total_warnings = len(self.stats["warnings"])

        for results in self.validation_results.values():
            total_issues += len(results.get("issues", []))
            total_warnings += len(results.get("warnings", []))

        if total_issues > 0:
            logger.error(f"Total Issues: {total_issues}")
        if total_warnings > 0:
            logger.warning(f"Total Warnings: {total_warnings}")

        if total_issues == 0:
            logger.info("✓ VALIDATION PASSED - All chunks are valid")
        else:
            logger.error("✗ VALIDATION FAILED - Issues found in chunk outputs")

        logger.info("=" * 70)


def main() -> int:
    """CLI entrypoint."""
    base_dir = Path(__file__).resolve().parent.parent.parent

    parser = argparse.ArgumentParser(description="Validate chunked narrative outputs")
    parser.add_argument(
        "--chunks-dir",
        type=Path,
        default=base_dir / "data" / "processed" / "chunks",
        help="Directory containing chunk outputs",
    )
    parser.add_argument(
        "--text-sections-dir",
        type=Path,
        default=base_dir / "data" / "processed" / "text_sections",
        help="Directory containing extracted text sections",
    )

    args = parser.parse_args()

    if not args.chunks_dir.exists():
        logger.error(f"Chunks directory not found: {args.chunks_dir}")
        return 1

    if not args.text_sections_dir.exists():
        logger.error(f"Text sections directory not found: {args.text_sections_dir}")
        return 1

    with LogProgress(logger, "Chunk validation"):
        validator = ChunkValidator(args.chunks_dir, args.text_sections_dir)
        validator.run()

    return 0


if __name__ == "__main__":
    sys.exit(main())
