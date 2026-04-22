#!/usr/bin/env python3
"""
Company Master Data - Phase 1.5

Canonical company metadata for all 11 companies.
Used for:
- PDF filename matching
- Sector classification
- Expected tier validation
- Special handling flags
"""

from typing import Dict, List, Optional
from dataclasses import dataclass


@dataclass
class CompanyMetadata:
    """Company metadata schema"""
    company_name: str
    canonical_name: str
    sector: str
    expected_tier: int
    filename_patterns: List[str]
    has_chairman_letter: bool
    multi_segment: bool
    segments: Optional[List[str]] = None
    special_handling: Optional[str] = None
    fiscal_year_end: str = "March 31"  # Indian companies


# ============================================================================
# COMPANY MASTER DATA - PHASE 1.5 (11 Companies)
# ============================================================================

COMPANIES = {

    # ── Phase 1 (original 5) ─────────────────────────────────────────────────

    "Asian_Paints": CompanyMetadata(
        company_name="Asian_Paints",
        canonical_name="Asian Paints Limited",
        sector="Paints & Coatings",
        expected_tier=1,
        filename_patterns=[
            "Asian_Paints_AR_*",
            "asian_paints_AR_*",
            "AsianPaints_AR_*"
        ],
        has_chairman_letter=True,
        multi_segment=False,
        segments=None,
        special_handling=None
    ),

    "Bajaj_Finance": CompanyMetadata(
        company_name="Bajaj_Finance",
        canonical_name="Bajaj Finance Limited",
        sector="NBFC",
        expected_tier=1,
        filename_patterns=[
            "Bajaj_Finance_AR_*",
            "bajaj_finance_AR_*",
            "BajajFinance_AR_*"
        ],
        has_chairman_letter=True,
        multi_segment=False,
        segments=None,
        special_handling="leverage_driven"  # NBFC has high leverage naturally
    ),

    "Dixon_Technologies": CompanyMetadata(
        company_name="Dixon_Technologies",
        canonical_name="Dixon Technologies (India) Limited",
        sector="Electronics Manufacturing Services",
        expected_tier=2,
        filename_patterns=[
            "Dixon_Technologies_AR_*",
            "dixon_technologies_AR_*",
            "DixonTechnologies_AR_*"
        ],
        has_chairman_letter=True,
        multi_segment=False,
        segments=None,
        special_handling="high_growth_capex_cycle"
    ),

    "Titan_Company": CompanyMetadata(
        company_name="Titan_Company",
        canonical_name="Titan Company Limited",
        sector="Branded Consumer — Jewellery & Lifestyle",
        expected_tier=1,
        filename_patterns=[
            "Titan_AR_*",
            "titan_AR_*",
            "Titan_Company_AR_*"
        ],
        has_chairman_letter=True,
        multi_segment=True,
        segments=["Jewellery", "Watches", "Eyewear"],
        special_handling="multi_segment_reporting"
    ),

    "Zomato": CompanyMetadata(
        company_name="Zomato",
        canonical_name="Zomato Limited",
        sector="Technology Platform — Food Delivery",
        expected_tier=3,
        filename_patterns=[
            "Zomato_AR_*",
            "zomato_AR_*"
        ],
        has_chairman_letter=False,  # Has "Letter to Shareholders" instead
        multi_segment=True,
        segments=["Food Delivery", "Hyperpure", "Going Out"],
        special_handling="tech_platform_scaler"
    ),

    # ── Phase 1.5 additions (6 new companies) ────────────────────────────────

    "Berger_Paints": CompanyMetadata(
        company_name="Berger_Paints",
        canonical_name="Berger Paints India Limited",
        sector="Paints & Coatings",
        expected_tier=1,
        filename_patterns=[
            "Berger_Paints_AR_*",
            "berger_paints_AR_*",
            "BergerPaints_AR_*"
        ],
        has_chairman_letter=True,
        multi_segment=False,
        segments=None,
        special_handling=None  # Direct peer to Asian Paints — same sector rules apply
    ),

    "HDFC_Bank": CompanyMetadata(
        company_name="HDFC_Bank",
        canonical_name="HDFC Bank Limited",
        sector="Commercial Banking",
        expected_tier=1,
        filename_patterns=[
            "HDFC_Bank_AR_*",
            "hdfc_bank_AR_*",
            "HDFCBank_AR_*"
        ],
        has_chairman_letter=True,
        multi_segment=False,
        segments=None,
        special_handling="banking_metrics"  # Uses NIM/GNPA/CASA/CAR instead of ROCE
    ),

    "Kalyan_Jewellers": CompanyMetadata(
        company_name="Kalyan_Jewellers",
        canonical_name="Kalyan Jewellers India Limited",
        sector="Branded Consumer — Jewellery & Lifestyle",
        expected_tier=2,
        filename_patterns=[
            "Kalyan_Jewellers_AR_*",
            "kalyan_jewellers_AR_*",
            "KalyanJewellers_AR_*"
        ],
        has_chairman_letter=True,
        multi_segment=False,
        segments=None,
        # Franchise model (vs Titan's company-owned). Lower capital efficiency expected.
        special_handling="franchise_expansion_model"
    ),

    "Marico": CompanyMetadata(
        company_name="Marico",
        canonical_name="Marico Limited",
        sector="Branded Consumer — FMCG",
        expected_tier=1,
        filename_patterns=[
            "Marico_AR_*",
            "marico_AR_*",
            "Marico_FY*"
        ],
        has_chairman_letter=True,
        multi_segment=True,
        segments=["India Business", "International Business"],
        special_handling=None
    ),

    "Pidilite": CompanyMetadata(
        company_name="Pidilite",
        canonical_name="Pidilite Industries Limited",
        sector="Branded Consumer — Adhesives & Sealants",
        expected_tier=1,
        filename_patterns=[
            "Pidilite_AR_*",
            "pidilite_AR_*",
            "Pidilite_Industries_AR_*"
        ],
        has_chairman_letter=True,
        multi_segment=False,
        segments=None,
        # Adjacent peer to Asian Paints — capital-light brand moat, similar margin profile
        special_handling=None
    ),

    "Polycab": CompanyMetadata(
        company_name="Polycab",
        canonical_name="Polycab India Limited",
        sector="Manufacturing — Wires & Cables",
        expected_tier=1,
        filename_patterns=[
            "Polycab_AR_*",
            "polycab_AR_*",
            "PolycabIndia_AR_*"
        ],
        has_chairman_letter=True,
        multi_segment=True,
        segments=["Wires & Cables", "FMEG"],
        # PLI beneficiary with brand moat — different from Dixon's pure EMS model
        special_handling="pli_beneficiary"
    ),
}


# ============================================================================
# HELPER FUNCTIONS  (unchanged from Phase 1)
# ============================================================================

def get_company(company_name: str) -> Optional[CompanyMetadata]:
    """Get company metadata by name."""
    return COMPANIES.get(company_name)


def get_all_companies() -> List[str]:
    """Get sorted list of all company names."""
    return sorted(COMPANIES.keys())


def get_companies_by_sector(sector: str) -> List[CompanyMetadata]:
    """Get all companies in a sector (case-insensitive)."""
    return [
        c for c in COMPANIES.values()
        if c.sector.lower() == sector.lower()
    ]


def get_companies_by_tier(tier: int) -> List[CompanyMetadata]:
    """Get all companies expected in a tier."""
    return [c for c in COMPANIES.values() if c.expected_tier == tier]


def match_filename_to_company(filename: str) -> Optional[str]:
    """Match a PDF filename to a company."""
    filename_lower = filename.lower()
    for company_name, metadata in COMPANIES.items():
        for pattern in metadata.filename_patterns:
            pattern_lower = pattern.lower().replace("*", "")
            if pattern_lower in filename_lower:
                return company_name
    return None


def validate_company_master() -> bool:
    """
    Validate company master data integrity.
    Phase 1.5: expects 11 companies. Count check is dynamic going forward.
    """
    EXPECTED_COUNT = 11

    if len(COMPANIES) != EXPECTED_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_COUNT} companies for Phase 1.5, found {len(COMPANIES)}"
        )

    # No duplicate company_name fields
    names = [c.company_name for c in COMPANIES.values()]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate company names detected")

    # No duplicate filename patterns across companies
    all_patterns = []
    for company in COMPANIES.values():
        all_patterns.extend(company.filename_patterns)
    if len(all_patterns) != len(set(all_patterns)):
        raise ValueError("Duplicate filename patterns detected")

    return True


# ============================================================================
# SECTOR TAXONOMY  (updated for Phase 1.5)
# ============================================================================

SECTOR_CLASSIFICATIONS = {
    "Branded Consumer": [
        "Paints & Coatings",
        "Branded Consumer — Jewellery & Lifestyle",
        "Branded Consumer — FMCG",
        "Branded Consumer — Adhesives & Sealants",
    ],
    "Financial Services": [
        "NBFC",
        "Commercial Banking",
    ],
    "Manufacturing": [
        "Electronics Manufacturing Services",
        "Manufacturing — Wires & Cables",
    ],
    "Technology Platforms": [
        "Technology Platform — Food Delivery",
    ],
}


def get_sector_category(sector: str) -> Optional[str]:
    """Get high-level sector category for a specific sector string."""
    for category, sectors in SECTOR_CLASSIFICATIONS.items():
        if sector in sectors:
            return category
    return None


# ============================================================================
# SPECIAL HANDLING FLAGS  (for tier_classifier.py and tier_analysis.py)
# ============================================================================

def is_nbfc(company_name: str) -> bool:
    """True if company is an NBFC — ROE replaces ROCE as primary metric."""
    meta = COMPANIES.get(company_name)
    return meta is not None and meta.sector == "NBFC"


def is_banking(company_name: str) -> bool:
    """True if company is a commercial bank — uses banking_metrics schema."""
    meta = COMPANIES.get(company_name)
    return meta is not None and meta.special_handling == "banking_metrics"


# ============================================================================
# VALIDATION ON IMPORT
# ============================================================================

try:
    validate_company_master()
except ValueError as e:
    print(f"⚠️  WARNING: Company master validation failed: {e}")


# ============================================================================
# USAGE / SMOKE TEST
# ============================================================================

if __name__ == "__main__":
    print("Company Master Data - Phase 1.5")
    print("=" * 70)
    print(f"\nTotal Companies: {len(COMPANIES)}")

    print("\nCompanies by Tier:")
    for tier in [1, 2, 3]:
        companies = get_companies_by_tier(tier)
        print(f"\n  Tier {tier}:")
        for c in companies:
            print(f"    • {c.canonical_name:45}  [{c.sector}]")

    print("\nSpecial handling flags:")
    for name, meta in sorted(COMPANIES.items()):
        if meta.special_handling:
            print(f"  {name:25} → {meta.special_handling}")

    print("\nis_nbfc / is_banking checks:")
    for name in ["Bajaj_Finance", "HDFC_Bank", "Asian_Paints"]:
        print(f"  {name:25}  nbfc={is_nbfc(name)}  banking={is_banking(name)}")

    print("\nFilename matching:")
    test_files = [
        "Asian_Paints_AR_2024-25.pdf",
        "Berger_Paints_AR_2024-25.pdf",
        "HDFC_Bank_AR_FY25.pdf",
        "Marico_FY25.pdf",
        "Polycab_AR_2023-24.pdf",
    ]
    for f in test_files:
        match = match_filename_to_company(f)
        print(f"  {f:42} → {match}")

    print("\nValidation: ", end="")
    try:
        validate_company_master()
        print("✓ PASSED")
    except ValueError as e:
        print(f"✗ FAILED: {e}")