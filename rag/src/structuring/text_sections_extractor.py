#!/usr/bin/env python3
"""
Extract configured text sections from annual reports.

Output layout:
data/processed/text_sections/{Company_Dir}/
  FY22_sections.json
  FY22_corporate_overview.txt
  FY22_operational_mda.txt
  ...
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import pdfplumber


BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_AR_DIR = BASE_DIR / "data" / "raw" / "annual_reports"
OUTPUT_DIR = BASE_DIR / "data" / "processed" / "text_sections"


def build_pdf_config(
    company: str,
    company_dir: str,
    year: str,
    chairman_pages: Optional[Tuple[int, int]] = None,
    mda_pages: Optional[Tuple[int, int]] = None,
    chairman_title: str = "Chairman's Message",
    mda_title: str = "Management Discussion & Analysis",
) -> Dict:
    """Create a per-PDF extraction config."""
    sections = {}

    if chairman_pages:
        sections["corporate_overview"] = {
            "pages": chairman_pages,
            "section_name": chairman_title,
            "wrap_as_list": False,
        }

    if mda_pages:
        sections["operational_mda"] = {
            "pages": mda_pages,
            "section_name": mda_title,
            "wrap_as_list": True,
        }

    return {
        "company": company,
        "company_dir": company_dir,
        "year": year,
        "sections": sections,
    }


PDF_CONFIGS = {
    "Asian_Paints_AR_2021_22.pdf": build_pdf_config(
        "Asian Paints", "Asian_Paints", "FY22", chairman_pages=(7, 8), mda_pages=(12, 16)
    ),
    "Asian_Paints_AR_2022_23.pdf": build_pdf_config(
        "Asian Paints", "Asian_Paints", "FY23", chairman_pages=(11, 13), mda_pages=(65, 70)
    ),
    "Asian_Paints_AR_2023_24.pdf": build_pdf_config(
        "Asian Paints", "Asian_Paints", "FY24", chairman_pages=(26, 31), mda_pages=(140, 153)
    ),
    "Asian_Paints_AR_2024_25.pdf": build_pdf_config(
        "Asian Paints", "Asian_Paints", "FY25", chairman_pages=(15, 18), mda_pages=(22, 29)
    ),
    "bajaj_finance_AR_2021_22.pdf": build_pdf_config(
        "Bajaj Finance",
        "Bajaj_Finance",
        "FY22",
        chairman_pages=(26, 28),
        mda_pages=(29, 32),
        chairman_title="Chairman's Letter",
    ),
    "bajaj_finance_AR_2022_23.pdf": build_pdf_config(
        "Bajaj Finance",
        "Bajaj_Finance",
        "FY23",
        chairman_pages=(6, 8),
        mda_pages=(13, 45),
        chairman_title="Chairman's Letter",
    ),
    "bajaj_finance_AR_2023_24.pdf": build_pdf_config(
        "Bajaj Finance",
        "Bajaj_Finance",
        "FY24",
        chairman_pages=(6, 8),
        mda_pages=(15, 53),
        chairman_title="Chairman's Letter",
    ),
    "bajaj_finance_AR_2024_25.pdf": build_pdf_config(
        "Bajaj Finance",
        "Bajaj_Finance",
        "FY25",
        chairman_pages=(6, 9),
        mda_pages=(28, 68),
        chairman_title="Chairman's Letter",
    ),
    "dixon_AR_2021_22.pdf": build_pdf_config(
        "Dixon Technologies", "Dixon_Technologies", "FY22", chairman_pages=(23, 26), mda_pages=(72, 77)
    ),
    "dixon_AR_2022_23.pdf": build_pdf_config(
        "Dixon Technologies", "Dixon_Technologies", "FY23", chairman_pages=(7, 12), mda_pages=(111, 118)
    ),
    "dixon_AR_2023_24.pdf": build_pdf_config(
        "Dixon Technologies", "Dixon_Technologies", "FY24", chairman_pages=(7, 12), mda_pages=(136, 144)
    ),
    "dixon_AR_2024_25.pdf": build_pdf_config(
        "Dixon Technologies", "Dixon_Technologies", "FY25", chairman_pages=(11, 17), mda_pages=(89, 100)
    ),
    "Titan_AR_2021_22.pdf": build_pdf_config(
        "Titan", "Titan", "FY22", chairman_pages=(10, 11), mda_pages=(105, 114)
    ),
    "Titan_AR_2022_23.pdf": build_pdf_config(
        "Titan", "Titan", "FY23", chairman_pages=(10, 11), mda_pages=(145, 163)
    ),
    "Titan_AR_2023-24.pdf": build_pdf_config(
        "Titan", "Titan", "FY24", chairman_pages=(10, 11), mda_pages=(158, 170)
    ),
    "Titan_AR_2024-25.pdf": build_pdf_config(
        "Titan", "Titan", "FY25", chairman_pages=(14, 15), mda_pages=(147, 168)
    ),
    "Zomato_AR_2021_22.pdf": build_pdf_config(
        "Zomato", "Zomato", "FY22", mda_pages=(26, 33)
    ),
    "Zomato_AR_2022_23.pdf": build_pdf_config(
        "Zomato", "Zomato", "FY23", mda_pages=(34, 38)
    ),
    "Zomato_AR_2023_24.pdf": build_pdf_config(
        "Zomato", "Zomato", "FY24", mda_pages=(38, 42)
    ),
    "Zomato_AR_2024_25.pdf": build_pdf_config(
        "Zomato", "Zomato", "FY25", mda_pages=(41, 45)
    ),
    "berger_paints_AR_2021_22.pdf": build_pdf_config(
        "Berger Paints", "Berger_Paints", "FY22", chairman_pages=(9, 13), mda_pages=(76, 97)
    ),
    "berger_paints_AR_2022_23.pdf": build_pdf_config(
        "Berger Paints", "Berger_Paints", "FY23", chairman_pages=(7, 9), mda_pages=(47, 59)
    ),
    "berger_paints_AR_2023_24.pdf": build_pdf_config(
        "Berger Paints", "Berger_Paints", "FY24", chairman_pages=(20, 23), mda_pages=(93, 106)
    ),
    "berger_paints_AR_2024_25.pdf": build_pdf_config(
        "Berger Paints", "Berger_Paints", "FY25", chairman_pages=(11, 14), mda_pages=(78, 91)
    ),
    "marico_AR_2021_22.pdf": build_pdf_config(
        "Marico", "Marico", "FY22", chairman_pages=(23, 26), mda_pages=(86, 91)
    ),
    "marico_AR_2022_23.pdf": build_pdf_config(
        "Marico", "Marico", "FY23", chairman_pages=(26, 29), mda_pages=(87, 94)
    ),
    "marico_AR_2023_24.pdf": build_pdf_config(
        "Marico", "Marico", "FY24", chairman_pages=(31, 34), mda_pages=(123, 128)
    ),
    "marico_AR_2024_25.pdf": build_pdf_config(
        "Marico", "Marico", "FY25", chairman_pages=(31, 34), mda_pages=(122, 127)
    ),
    "pidilite_AR_2021_22.pdf": build_pdf_config(
        "Pidilite",
        "Pidilite",
        "FY22",
        mda_pages=(26, 41),
        mda_title="Management Discussion & Analysis / Directors Report",
    ),
    "pidilite_AR_2022_2023.pdf": build_pdf_config(
        "Pidilite",
        "Pidilite",
        "FY23",
        mda_pages=(30, 37),
        mda_title="Management Discussion & Analysis / Directors Report",
    ),
    "pidilite_AR_2023_24.pdf": build_pdf_config(
        "Pidilite",
        "Pidilite",
        "FY24",
        mda_pages=(23, 28),
        mda_title="Management Discussion & Analysis / Directors Report",
    ),
    "pidilite_AR_2024_25.pdf": build_pdf_config(
        "Pidilite",
        "Pidilite",
        "FY25",
        mda_pages=(19, 24),
        mda_title="Management Discussion & Analysis / Directors Report",
    ),
    "kalyan_jewellers_AR_2021_22.pdf": build_pdf_config(
        "Kalyan Jewellers", "Kalyan_Jewellers", "FY22", chairman_pages=(10, 10), mda_pages=(22, 25)
    ),
    "kalyan_jewellers_AR_2022_23.pdf": build_pdf_config(
        "Kalyan Jewellers", "Kalyan_Jewellers", "FY23", chairman_pages=(12, 12), mda_pages=(27, 30)
    ),
    "kalyan_jewellers_AR_2023_24.pdf": build_pdf_config(
        "Kalyan Jewellers", "Kalyan_Jewellers", "FY24", chairman_pages=(14, 14), mda_pages=(28, 33)
    ),
    "kalyan_jewellers_AR_2024_25.pdf": build_pdf_config(
        "Kalyan Jewellers", "Kalyan_Jewellers", "FY25", chairman_pages=(17, 17), mda_pages=(35, 38)
    ),
    "hdfcbank_AR_2021_22.pdf": build_pdf_config(
        "HDFC Bank",
        "HDFC_Bank",
        "FY22",
        chairman_pages=(28, 33),
        mda_pages=(146, 173),
        mda_title="Management Discussion & Analysis / Directors Report",
    ),
    "hdfcbank_AR_2022_23.pdf": build_pdf_config(
        "HDFC Bank",
        "HDFC_Bank",
        "FY23",
        chairman_pages=(15, 20),
        mda_pages=(165, 196),
        mda_title="Management Discussion & Analysis / Directors Report",
    ),
    "hdfcbank_AR_2023_24.pdf": build_pdf_config(
        "HDFC Bank",
        "HDFC_Bank",
        "FY24",
        chairman_pages=(21, 26),
        mda_pages=(216, 253),
        mda_title="Management Discussion & Analysis / Directors Report",
    ),
    "hdfcbank_AR_2024_25.pdf": build_pdf_config(
        "HDFC Bank",
        "HDFC_Bank",
        "FY25",
        chairman_pages=(32, 37),
        mda_pages=(221, 267),
        mda_title="Management Discussion & Analysis / Directors Report",
    ),
    "polycab_AR_2021_22.pdf": build_pdf_config(
        "Polycab", "Polycab", "FY22", chairman_pages=(15, 17), mda_pages=(46, 52)
    ),
    "polycab_AR_2022_23.pdf": build_pdf_config(
        "Polycab", "Polycab", "FY23", chairman_pages=(14, 17), mda_pages=(50, 60)
    ),
    "polycab_AR_2023_24.pdf": build_pdf_config(
        "Polycab", "Polycab", "FY24", chairman_pages=(6, 7), mda_pages=(64, 73)
    ),
    "polycab_AR_2024_25.pdf": build_pdf_config(
        "Polycab", "Polycab", "FY25", chairman_pages=(8, 11), mda_pages=(113, 133)
    ),
}


class TextSectionExtractor:
    """Extract configured text sections from a single PDF."""

    def __init__(self, pdf_path: Path, config: Dict, output_dir: Path):
        self.pdf_path = pdf_path
        self.config = config
        self.output_dir = Path(output_dir)
        self.company = config["company"]
        self.company_dir = config["company_dir"]
        self.year = config["year"]

    def extract_text_from_range(self, start_page: int, end_page: int, section_name: str) -> Dict:
        """Extract plain text from a 1-indexed inclusive page range."""
        text_parts = []
        pages_extracted = []

        print(f"  -> Extracting {section_name}: pages {start_page}-{end_page}")

        try:
            with pdfplumber.open(self.pdf_path) as pdf:
                for page_idx in range(start_page - 1, min(end_page, len(pdf.pages))):
                    page = pdf.pages[page_idx]
                    page_text = page.extract_text()

                    if page_text:
                        text_parts.append(f"\n--- PAGE {page_idx + 1} ---\n{page_text}")
                        pages_extracted.append(page_idx + 1)

            print(f"     Extracted {len(pages_extracted)} pages")
        except Exception as exc:
            print(f"     Error extracting {section_name}: {exc}")
            return {
                "text": "",
                "pages": [],
                "section_name": section_name,
            }

        return {
            "text": "\n".join(text_parts),
            "pages": pages_extracted,
            "section_name": section_name,
        }

    def extract_all_sections(self) -> Dict:
        """Extract every configured section for the PDF."""
        print("=" * 80)
        print(f"EXTRACTING TEXT SECTIONS: {self.company} {self.year}")
        print("=" * 80)
        print(f"PDF: {self.pdf_path.name}")
        print("=" * 80)

        sections = {}
        for section_key, section_config in self.config["sections"].items():
            start_page, end_page = section_config["pages"]
            extracted = self.extract_text_from_range(
                start_page, end_page, section_config["section_name"]
            )

            if section_config["wrap_as_list"]:
                sections[section_key] = [extracted]
            else:
                sections[section_key] = extracted

        if "corporate_overview" not in sections:
            print(f"  -> No corporate overview configured for {self.company} {self.year}")

        return sections

    def save_sections(self, sections: Dict) -> None:
        """Save JSON and TXT outputs using the established project layout."""
        company_output_dir = self.output_dir / self.company_dir
        company_output_dir.mkdir(parents=True, exist_ok=True)

        json_output = {
            "company": self.company,
            "year": self.year,
            "source_pdf": self.pdf_path.name,
            "extraction_date": datetime.now().isoformat(),
            "sections": sections,
        }

        json_path = company_output_dir / f"{self.year}_sections.json"
        with open(json_path, "w", encoding="utf-8") as file:
            json.dump(json_output, file, indent=2, ensure_ascii=False)

        print(f"\nSaved JSON: {json_path}")

        for section_key, section_data in sections.items():
            if isinstance(section_data, list):
                section_data = section_data[0]

            txt_path = company_output_dir / f"{self.year}_{section_key}.txt"
            with open(txt_path, "w", encoding="utf-8") as file:
                file.write(f"{self.company} - {self.year}\n")
                file.write(f"{section_data['section_name']}\n")
                file.write("=" * 80 + "\n\n")
                file.write(section_data["text"])

            print(f"  TXT: {txt_path}")

        print("\n" + "=" * 80)
        print("EXTRACTION COMPLETE")
        print("=" * 80)


def process_single_pdf(pdf_filename: str, input_dir: Path, output_dir: Path) -> bool:
    """Process one configured PDF."""
    if pdf_filename not in PDF_CONFIGS:
        print(f"Config not found for {pdf_filename}")
        return False

    pdf_path = Path(input_dir) / pdf_filename
    if not pdf_path.exists():
        print(f"PDF not found: {pdf_path}")
        return False

    try:
        extractor = TextSectionExtractor(pdf_path, PDF_CONFIGS[pdf_filename], output_dir)
        sections = extractor.extract_all_sections()
        extractor.save_sections(sections)
        return True
    except Exception as exc:
        print(f"Error processing {pdf_filename}: {exc}")
        import traceback
        traceback.print_exc()
        return False


def process_all_pdfs(input_dir: Path, output_dir: Path) -> None:
    """Process the full configured Phase 1.5 annual report corpus."""
    print("=" * 80)
    print("BATCH TEXT EXTRACTION - CONFIGURED PDF CORPUS")
    print("=" * 80)
    print(f"Configured PDFs: {len(PDF_CONFIGS)}")
    print("=" * 80)

    results = []
    for pdf_filename in sorted(PDF_CONFIGS):
        print("\n")
        success = process_single_pdf(pdf_filename, input_dir, output_dir)
        results.append((pdf_filename, success))

    successful = sum(1 for _, success in results if success)
    failed = len(results) - successful

    print("\n" + "=" * 80)
    print("BATCH PROCESSING COMPLETE")
    print("=" * 80)
    print(f"Total: {len(results)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")

    if failed:
        print("\nFailed PDFs:")
        for pdf_filename, success in results:
            if not success:
                print(f"  - {pdf_filename}")

    print("=" * 80)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract configured text sections from annual reports"
    )
    parser.add_argument(
        "pdf_file",
        nargs="?",
        help="Single configured PDF filename to process",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=RAW_AR_DIR,
        help="Annual report PDF directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Text sections output directory",
    )

    args = parser.parse_args()

    if args.pdf_file:
        process_single_pdf(args.pdf_file, args.input_dir, args.output_dir)
    else:
        process_all_pdfs(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
