#!/usr/bin/env python3
"""
Tier Classification Validation Checkpoint

Validates tier classification results before proceeding to chunking phase.

Checks:
1. Tier classifications match expected tiers
2. All metrics properly extracted (no unexpected nulls)
3. Data quality (payables, CFO, capex extracted)
4. Classification logic consistency

Usage:
    python tier_validation.py
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple
from datetime import datetime

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.file_helpers import safe_read_json
from utils.logging_config import get_logger, LogProgress
from utils.company_master import get_all_companies, get_company

logger = get_logger()


class TierValidator:
    """Validate tier classification results"""
    
    def __init__(self, tier_classifications_dir: Path):
        self.tier_dir = tier_classifications_dir
        self.issues = []
        self.warnings = []
        self.passed_checks = []
    
    def validate_all(self) -> Tuple[bool, Dict]:
        """
        Run all validation checks
        
        Returns:
            (success, report_dict)
        """
        logger.info("=" * 70)
        logger.info("TIER CLASSIFICATION VALIDATION")
        logger.info("=" * 70)
        
        companies = get_all_companies()
        logger.info(f"Validating {len(companies)} companies")
        logger.info("")
        
        results = {}
        
        for company_name in companies:
            logger.info(f"Validating: {company_name}")
            
            # Load tier analysis
            tier_file = self.tier_dir / f"{company_name}_tier_analysis.json"
            tier_data = safe_read_json(tier_file)
            
            if not tier_data:
                self.issues.append(f"{company_name}: Tier analysis file not found or invalid")
                results[company_name] = {"status": "FAILED", "reason": "File not found"}
                continue
            
            # Run validation checks
            company_results = self.validate_company(company_name, tier_data)
            results[company_name] = company_results
        
        # Generate summary
        success = len(self.issues) == 0
        
        report = {
            "validation_date": datetime.now().isoformat(),
            "total_companies": len(companies),
            "companies_validated": len(results),
            "passed_checks": self.passed_checks,
            "warnings": self.warnings,
            "issues": self.issues,
            "company_results": results,
            "overall_status": "PASSED" if success else "FAILED"
        }
        
        return success, report
    
    def validate_company(self, company_name: str, tier_data: Dict) -> Dict:
        """Validate single company tier classification"""
        
        company_metadata = get_company(company_name)
        results = {
            "status": "PASSED",
            "checks_passed": [],
            "checks_failed": [],
            "warnings": []
        }
        
        # Check 1: Tier matches expected
        suggested_tier = tier_data.get("suggested_tier")
        expected_tier = tier_data.get("expected_tier")
        
        if suggested_tier == expected_tier:
            results["checks_passed"].append(f"Tier matches expected ({expected_tier})")
            self.passed_checks.append(f"{company_name}: Tier {suggested_tier} matches expected")
        else:
            results["checks_failed"].append(
                f"Tier mismatch: Got {suggested_tier}, Expected {expected_tier}"
            )
            # Don't fail for Bajaj Finance (known NBFC issue per user acceptance)
            if company_name != "Bajaj_Finance":
                self.issues.append(
                    f"{company_name}: Tier mismatch (got {suggested_tier}, expected {expected_tier})"
                )
            else:
                self.warnings.append(
                    f"{company_name}: Tier 2 (expected 1) - Acceptable per user (NBFC growth)"
                )
                results["warnings"].append("NBFC classified as growth stock (acceptable)")
        
        # Check 2: All years present
        metrics_summary = tier_data.get("metrics_summary", {})
        years_present = [y for y in ["fy23", "fy24", "fy25"] if y in metrics_summary]
        
        if len(years_present) == 3:
            results["checks_passed"].append("All 3 years present")
        else:
            results["checks_failed"].append(f"Missing years: {set(['fy23','fy24','fy25']) - set(years_present)}")
            self.issues.append(f"{company_name}: Missing years data")
        
        # Check 3: Critical metrics extracted
        critical_metrics = ["revenue", "pat", "total_assets", "total_equity"]
        
        for year in years_present:
            year_data = metrics_summary[year]
            missing = [m for m in critical_metrics if year_data.get(m) is None]
            
            if missing:
                results["checks_failed"].append(f"{year.upper()}: Missing critical metrics {missing}")
                self.issues.append(f"{company_name} {year.upper()}: Missing {missing}")
            else:
                results["checks_passed"].append(f"{year.upper()}: All critical metrics present")
        
        # Check 4: Payables extracted (v7 section summing fix)
        payables_extracted = []
        for year in years_present:
            year_data = metrics_summary[year]
            if year_data.get("payables") is not None:
                payables_extracted.append(year)
        
        if len(payables_extracted) >= 2:
            results["checks_passed"].append(f"Payables extracted ({len(payables_extracted)}/3 years)")
        else:
            results["warnings"].append(f"Payables missing in {3 - len(payables_extracted)} years")
            self.warnings.append(f"{company_name}: Payables missing in some years")
        
        # Check 5: CFO extracted
        cfo_extracted = []
        for year in years_present:
            year_data = metrics_summary[year]
            if year_data.get("cfo") is not None:
                cfo_extracted.append(year)
        
        if len(cfo_extracted) >= 2:
            results["checks_passed"].append(f"CFO extracted ({len(cfo_extracted)}/3 years)")
        else:
            results["warnings"].append(f"CFO missing in {3 - len(cfo_extracted)} years (may be calculated)")
            self.warnings.append(f"{company_name}: CFO missing/calculated in some years")
        
        # Check 6: ROCE/ROE calculated
        roce_calculated = []
        roe_calculated = []
        
        for year in years_present:
            year_data = metrics_summary[year]
            if year_data.get("roce") is not None:
                roce_calculated.append(year)
            if year_data.get("roe") is not None:
                roe_calculated.append(year)
        
        if len(roce_calculated) >= 2:
            results["checks_passed"].append(f"ROCE calculated ({len(roce_calculated)}/3 years)")
        else:
            results["checks_failed"].append(f"ROCE missing in {3 - len(roce_calculated)} years")
            self.issues.append(f"{company_name}: ROCE not calculated")
        
        if len(roe_calculated) >= 2:
            results["checks_passed"].append(f"ROE calculated ({len(roe_calculated)}/3 years)")
        else:
            results["checks_failed"].append(f"ROE missing in {3 - len(roe_calculated)} years")
            self.issues.append(f"{company_name}: ROE not calculated")
        
        # Check 7: CAGR calculated
        cagr = tier_data.get("metrics_summary", {}).get("cagr", {})
        
        if cagr.get("revenue") is not None:
            results["checks_passed"].append("Revenue CAGR calculated")
        else:
            results["checks_failed"].append("Revenue CAGR missing")
            self.issues.append(f"{company_name}: Revenue CAGR not calculated")
        
        # Check 8: Tier checklist present
        tier_checklist = tier_data.get("tier_checklist", {})
        
        if tier_checklist:
            results["checks_passed"].append("Tier checklist generated")
        else:
            results["checks_failed"].append("Tier checklist missing")
            self.issues.append(f"{company_name}: Tier checklist not generated")
        
        # Check 9: Text excerpts present
        text_excerpts = tier_data.get("text_excerpts", {})
        
        if text_excerpts:
            results["checks_passed"].append(f"Text excerpts present ({len(text_excerpts)} sections)")
        else:
            results["warnings"].append("No text excerpts (may not be available)")
        
        # Check 10: Recommendation present
        recommendation = tier_data.get("recommendation", {})
        
        if recommendation.get("action") and recommendation.get("reasoning"):
            results["checks_passed"].append("Recommendation generated")
        else:
            results["warnings"].append("Recommendation incomplete")
        
        # Update overall status
        if results["checks_failed"]:
            results["status"] = "FAILED"
        elif results["warnings"]:
            results["status"] = "PASSED_WITH_WARNINGS"
        
        return results


def print_validation_report(report: Dict):
    """Print human-readable validation report"""
    
    logger.info("")
    logger.info("=" * 70)
    logger.info("VALIDATION SUMMARY")
    logger.info("=" * 70)
    
    logger.info(f"Total Companies: {report['total_companies']}")
    logger.info(f"Companies Validated: {report['companies_validated']}")
    logger.info(f"Overall Status: {report['overall_status']}")
    logger.info("")
    
    # Company-by-company results
    logger.info("COMPANY RESULTS:")
    logger.info("-" * 70)
    
    for company_name, results in report["company_results"].items():
        status = results["status"]
        
        if status == "PASSED":
            logger.info(f"✓ {company_name:25s} PASSED ({len(results['checks_passed'])} checks)")
        elif status == "PASSED_WITH_WARNINGS":
            logger.info(f"⚠ {company_name:25s} PASSED WITH WARNINGS")
        else:
            logger.info(f"✗ {company_name:25s} FAILED")
    
    logger.info("")
    
    # Warnings
    if report["warnings"]:
        logger.info("WARNINGS:")
        logger.info("-" * 70)
        for warning in report["warnings"]:
            logger.info(f"⚠ {warning}")
        logger.info("")
    
    # Issues
    if report["issues"]:
        logger.info("ISSUES:")
        logger.info("-" * 70)
        for issue in report["issues"]:
            logger.error(f"✗ {issue}")
        logger.info("")
    
    # Final verdict
    logger.info("=" * 70)
    if report["overall_status"] == "PASSED":
        logger.info("✓ VALIDATION PASSED - Ready to proceed to chunking phase")
    else:
        logger.error("✗ VALIDATION FAILED - Fix issues before proceeding")
    logger.info("=" * 70)


def main():
    """Main validation routine"""
    
    # Paths
    tier_dir = Path("../../data/processed/tier_classifications")
    output_dir = Path("../../data/processed/validation")
    
    # Ensure directories exist
    if not tier_dir.exists():
        logger.error(f"Tier classifications directory not found: {tier_dir}")
        return 1
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Run validation
    with LogProgress(logger, "Tier validation"):
        validator = TierValidator(tier_dir)
        success, report = validator.validate_all()
    
    # Print report
    print_validation_report(report)
    
    # Save report
    report_file = output_dir / "tier_validation_report.json"
    with open(report_file, 'w') as f:
        json.dump(report, f, indent=2)
    
    logger.info("")
    logger.info(f"Validation report saved: {report_file}")
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())