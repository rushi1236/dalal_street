#!/usr/bin/env python3
"""
Validation Checkpoint - Quality Gate Before Tier Classification

Validates:
1. File presence (all 3 years for each company)
2. Financial completeness (required metrics present)
3. Accounting equations (balance sheet identity)
4. Text section quality (minimum length, content checks)
5. Metric ranges (values in sensible ranges)

Output: validation_report.json for each company
"""

import json
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
import argparse

# Add utils to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'utils'))

from validation import (
    validate_metric_range,
    validate_accounting_equation,
    validate_required_metrics,
    validate_text_section_quality,
    extract_metric_from_json,
    format_validation_result,
    REQUIRED_METRICS,
    METRIC_RANGES,
    TEXT_QUALITY_THRESHOLDS
)


class ValidationCheckpoint:
    """Main validation orchestrator"""
    
    def __init__(
        self,
        structured_dir: Path,
        text_sections_dir: Path,
        output_dir: Optional[Path] = None
    ):
        self.structured_dir = Path(structured_dir)
        self.text_sections_dir = Path(text_sections_dir)
        self.output_dir = Path(output_dir) if output_dir else self.structured_dir
        
        self.companies = self._discover_companies()
        self.validation_results = {}
    
    def _discover_companies(self) -> List[str]:
        """Discover companies from structured directory"""
        companies = []
        for company_dir in self.structured_dir.iterdir():
            if company_dir.is_dir():
                companies.append(company_dir.name)
        return sorted(companies)
    
    def validate_all(self, verbose: bool = False) -> Dict:
        """Run all validations for all companies"""
        print(f"{'='*70}")
        print(f"VALIDATION CHECKPOINT - Phase 1 MVP")
        print(f"{'='*70}\n")
        
        print(f"Discovered {len(self.companies)} companies:")
        for company in self.companies:
            print(f"  • {company}")
        print()
        
        summary = {
            "validation_timestamp": datetime.now().isoformat(),
            "total_companies": len(self.companies),
            "passed": 0,
            "passed_with_warnings": 0,
            "failed": 0,
            "companies": {}
        }
        
        for company in self.companies:
            print(f"\nValidating: {company}")
            print(f"{'-'*70}")
            
            result = self.validate_company(company, verbose=verbose)
            
            # Determine overall status
            if result['overall_status'] == 'PASSED':
                summary['passed'] += 1
            elif result['overall_status'] == 'PASSED_WITH_WARNINGS':
                summary['passed_with_warnings'] += 1
            else:
                summary['failed'] += 1
            
            summary['companies'][company] = result['overall_status']
            
            # Save individual validation report
            report_path = self.output_dir / company / "validation_report.json"
            report_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(report_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            
            print(f"  Status: {result['overall_status']}")
            print(f"  Report: {report_path}")
        
        # Print summary
        print(f"\n{'='*70}")
        print(f"VALIDATION SUMMARY")
        print(f"{'='*70}")
        print(f"  Total: {summary['total_companies']}")
        print(f"  ✓ Passed: {summary['passed']}")
        print(f"  ⚠ Passed with Warnings: {summary['passed_with_warnings']}")
        print(f"  ✗ Failed: {summary['failed']}")
        
        return summary
    
    def validate_company(self, company: str, verbose: bool = False) -> Dict:
        """Validate a single company"""
        result = {
            "company": company,
            "validation_timestamp": datetime.now().isoformat(),
            "overall_status": "PASSED",
            "checks": [],
            "files_validated": []
        }
        
        has_errors = False
        has_warnings = False
        
        # 1. File Presence Check
        check = self._check_file_presence(company)
        result['checks'].append(check)
        if check['status'] == 'FAILED':
            has_errors = True
        elif check['status'] == 'WARNING':
            has_warnings = True
        
        if verbose:
            print(f"  ✓ File Presence: {check['status']}")
        
        # 2. Validate each year file
        for year in ['fy23', 'fy24', 'fy25']:
            file_path = self.structured_dir / company / f"{year}.json"
            
            if not file_path.exists():
                continue  # Already caught in file presence check
            
            file_result = self._validate_year_file(company, year, file_path, verbose)
            result['files_validated'].append(file_result)
            
            if file_result['status'] == 'FAILED':
                has_errors = True
            elif file_result['status'] == 'PASSED_WITH_WARNINGS':
                has_warnings = True
        
        # 3. Text Section Quality Checks
        text_check = self._check_text_sections(company, verbose)
        result['checks'].append(text_check)
        if text_check['status'] == 'WARNING':
            has_warnings = True
        
        if verbose:
            print(f"  ✓ Text Sections: {text_check['status']}")
        
        # Determine overall status
        if has_errors:
            result['overall_status'] = 'FAILED'
        elif has_warnings:
            result['overall_status'] = 'PASSED_WITH_WARNINGS'
        else:
            result['overall_status'] = 'PASSED'
        
        return result
    
    def _check_file_presence(self, company: str) -> Dict:
        """Check that all 3 year files are present"""
        company_dir = self.structured_dir / company
        
        if not company_dir.exists():
            return format_validation_result(
                "file_presence",
                "FAILED",
                f"Company directory not found: {company_dir}"
            )
        
        required_files = ['fy23.json', 'fy24.json', 'fy25.json']
        missing = []
        
        for file_name in required_files:
            if not (company_dir / file_name).exists():
                missing.append(file_name)
        
        if missing:
            return format_validation_result(
                "file_presence",
                "FAILED",
                f"Missing files: {', '.join(missing)}"
            )
        
        return format_validation_result(
            "file_presence",
            "PASSED",
            "All 3 year files present (fy23, fy24, fy25)"
        )
    
    def _validate_year_file(
        self,
        company: str,
        year: str,
        file_path: Path,
        verbose: bool
    ) -> Dict:
        """Validate a single year JSON file"""
        file_result = {
            "file": f"{year}.json",
            "status": "PASSED",
            "errors": [],
            "warnings": []
        }
        
        # Load JSON
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            file_result['status'] = 'FAILED'
            file_result['errors'].append(f"Failed to load JSON: {str(e)}")
            return file_result
        
        # Check 1: Financial Completeness
        is_complete, missing = validate_required_metrics(data, REQUIRED_METRICS)
        if not is_complete:
            file_result['warnings'].append(f"Missing metrics: {', '.join(missing)}")
            file_result['status'] = 'PASSED_WITH_WARNINGS'
        
        # Check 2: Extract key metrics for accounting equation
        try:
            total_assets = self._extract_total_assets(data)
            total_equity = self._extract_total_equity(data)
            total_debt = self._extract_total_debt(data)
            
            # Validate accounting equation
            is_valid, error_msg = validate_accounting_equation(
                total_assets,
                total_equity,
                total_debt,
                tolerance=0.01
            )
            
            if not is_valid:
                file_result['warnings'].append(f"Accounting equation: {error_msg}")
                if file_result['status'] != 'FAILED':
                    file_result['status'] = 'PASSED_WITH_WARNINGS'
            
        except Exception as e:
            file_result['warnings'].append(f"Could not validate accounting equation: {str(e)}")
            if file_result['status'] != 'FAILED':
                file_result['status'] = 'PASSED_WITH_WARNINGS'
        
        # Check 3: Metric Ranges
        try:
            revenue = self._extract_revenue(data)
            pat = self._extract_pat(data)
            
            if revenue is not None:
                is_valid, error_msg = validate_metric_range(
                    "revenue",
                    revenue,
                    METRIC_RANGES["revenue"]["min"],
                    METRIC_RANGES["revenue"]["max"]
                )
                if not is_valid:
                    file_result['warnings'].append(error_msg)
                    if file_result['status'] != 'FAILED':
                        file_result['status'] = 'PASSED_WITH_WARNINGS'
            
            if pat is not None:
                is_valid, error_msg = validate_metric_range(
                    "pat",
                    pat,
                    METRIC_RANGES["pat"]["min"],
                    METRIC_RANGES["pat"]["max"]
                )
                if not is_valid:
                    file_result['warnings'].append(error_msg)
                    if file_result['status'] != 'FAILED':
                        file_result['status'] = 'PASSED_WITH_WARNINGS'
        
        except Exception as e:
            file_result['warnings'].append(f"Metric range validation error: {str(e)}")
            if file_result['status'] != 'FAILED':
                file_result['status'] = 'PASSED_WITH_WARNINGS'
        
        if verbose and file_result['warnings']:
            for warning in file_result['warnings']:
                print(f"    ⚠ {year}: {warning}")
        
        return file_result
    
    def _check_text_sections(self, company: str, verbose: bool) -> Dict:
        """Check text section quality"""
        text_dir = self.text_sections_dir / company
        
        if not text_dir.exists():
            return format_validation_result(
                "text_section_quality",
                "WARNING",
                f"Text sections directory not found: {text_dir}"
            )
        
        warnings = []
        
        # Check for each year
        for year in ['FY23', 'FY24', 'FY25']:
            # Corporate Overview
            co_file = text_dir / f"{year}_corporate_overview.txt"
            if co_file.exists():
                try:
                    with open(co_file, 'r', encoding='utf-8') as f:
                        text = f.read()
                    
                    is_valid, error_msg = validate_text_section_quality(
                        text,
                        TEXT_QUALITY_THRESHOLDS["corporate_overview"]["min_length"],
                        must_contain=[company.replace('_', ' ')]
                    )
                    
                    if not is_valid:
                        warnings.append(f"{year} Corporate Overview: {error_msg}")
                
                except Exception as e:
                    warnings.append(f"{year} Corporate Overview: Failed to read - {str(e)}")
            
            # Operational MD&A
            mda_file = text_dir / f"{year}_operational_mda.txt"
            if mda_file.exists():
                try:
                    with open(mda_file, 'r', encoding='utf-8') as f:
                        text = f.read()
                    
                    is_valid, error_msg = validate_text_section_quality(
                        text,
                        TEXT_QUALITY_THRESHOLDS["operational_mda"]["min_length"]
                    )
                    
                    if not is_valid:
                        warnings.append(f"{year} Operational MD&A: {error_msg}")
                
                except Exception as e:
                    warnings.append(f"{year} Operational MD&A: Failed to read - {str(e)}")
        
        if warnings:
            if verbose:
                for warning in warnings:
                    print(f"    ⚠ Text: {warning}")
            
            return format_validation_result(
                "text_section_quality",
                "WARNING",
                f"{len(warnings)} text quality issues",
                {"warnings": warnings}
            )
        
        return format_validation_result(
            "text_section_quality",
            "PASSED",
            "All text sections meet quality thresholds"
        )
    
    # Helper methods to extract specific metrics
    def _extract_total_assets(self, data: Dict) -> Optional[float]:
        """Extract total assets from balance sheet"""
        if "BALANCE_SHEET" not in data:
            return None
        
        # Total assets is typically the last item in ASSETS section
        bs_data = data["BALANCE_SHEET"]
        
        # Find "Total assets" or just "Total" in ASSETS section
        return extract_metric_from_json(
            bs_data,
            ["Total assets", "Total", "Total Assets"],
            is_section=False
        )
    
    def _extract_total_equity(self, data: Dict) -> Optional[float]:
        """Extract total equity from balance sheet"""
        if "BALANCE_SHEET" not in data:
            return None
        
        bs_data = data["BALANCE_SHEET"]
        
        return extract_metric_from_json(
            bs_data,
            ["Total equity", "Shareholders' equity", "Equity attributable to owners", "Total Equity"],
            is_section=False
        )
    
    def _extract_total_debt(self, data: Dict) -> Optional[float]:
        """Extract total debt (current + non-current borrowings)"""
        if "BALANCE_SHEET" not in data:
            return None
        
        bs_data = data["BALANCE_SHEET"]
        
        # Try to find borrowings
        current_borrowings = extract_metric_from_json(
            bs_data,
            ["Current borrowings", "Short-term borrowings"],
            is_section=False
        )
        
        non_current_borrowings = extract_metric_from_json(
            bs_data,
            ["Non-current borrowings", "Long-term borrowings"],
            is_section=False
        )
        
        if current_borrowings is None and non_current_borrowings is None:
            return None
        
        return (current_borrowings or 0) + (non_current_borrowings or 0)
    
    def _extract_revenue(self, data: Dict) -> Optional[float]:
        """Extract revenue from P&L"""
        if "PROFIT_AND_LOSS" not in data:
            return None
        
        pl_data = data["PROFIT_AND_LOSS"]
        
        return extract_metric_from_json(
            pl_data,
            ["Revenue from operations", "Total income", "Net sales", "Revenue"],
            is_section=False
        )
    
    def _extract_pat(self, data: Dict) -> Optional[float]:
        """Extract PAT from P&L"""
        if "PROFIT_AND_LOSS" not in data:
            return None
        
        pl_data = data["PROFIT_AND_LOSS"]
        
        return extract_metric_from_json(
            pl_data,
            ["Profit after tax", "Net profit", "Profit for the year", "PAT"],
            is_section=False
        )


def main():
    parser = argparse.ArgumentParser(
        description="Validation Checkpoint - Quality gate before tier classification"
    )
    parser.add_argument(
        '--structured-dir',
        type=Path,
        default=Path('/home/rushi/dalal_street/rag/data/processed/structured'),
        help='Directory with structured financial JSONs'
    )
    parser.add_argument(
        '--text-sections-dir',
        type=Path,
        default=Path('/home/rushi/dalal_street/rag/data/processed/text_sections'),
        help='Directory with text sections'
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        help='Output directory for validation reports (default: same as structured-dir)'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Show detailed validation output'
    )
    
    args = parser.parse_args()
    
    # Run validation
    validator = ValidationCheckpoint(
        args.structured_dir,
        args.text_sections_dir,
        args.output_dir
    )
    
    summary = validator.validate_all(verbose=args.verbose)
    
    # Exit with appropriate code
    if summary['failed'] > 0:
        print("\n⚠ VALIDATION FAILED - Some companies have errors")
        sys.exit(1)
    elif summary['passed_with_warnings'] > 0:
        print("\n✓ VALIDATION PASSED WITH WARNINGS")
        sys.exit(0)
    else:
        print("\n✓ ALL VALIDATIONS PASSED")
        sys.exit(0)


if __name__ == "__main__":
    main()
