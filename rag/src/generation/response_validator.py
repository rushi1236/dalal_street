"""
Response Validator - Hallucination Detection

Two-layer validation from Generation.yaml:
1. Citation check - Does each claim trace to a source?
2. Number verification - Do cited numbers match chunk text?

Confidence scoring: HIGH / MEDIUM / LOW
"""

import re
from typing import Dict, List, Optional

COMPANY_NAME_ALIASES = {
    "Kalyan Jeweller ": "Kalyan_Jewellers ",
    "Kalyan Jeweller F": "Kalyan_Jewellers F",
    "Asian Paint ": "Asian_Paints ",
    "Berger Paint ": "Berger_Paints ",
    "Dixon Technologie ": "Dixon_Technologies ",
    "Dixon Technology ": "Dixon_Technologies ",
    "Titan ": "Titan_Company ",
    "Bajaj Financ ": "Bajaj_Finance ",
    "HDFC Bank ": "HDFC_Bank ",
    "Polycab India": "Polycab",
}


def normalize_company_names(text: str) -> str:
    for alias, canonical in COMPANY_NAME_ALIASES.items():
        text = text.replace(alias, canonical)
    return text


class ResponseValidator:
    """Validate LLM responses for hallucinations"""

    CITATION_PATTERN = (
        r'\[(?:Source:\s*[\w\s]+FY\d{2}\s+[\w\s]+|Source:\s*Document\s+\d+)\]'
    )
    CITATION_REGEX = re.compile(
        CITATION_PATTERN,
        re.IGNORECASE,
    )
    
    def __init__(self):
        """Initialize validator"""
        pass
    
    def validate_response(
        self,
        answer: str,
        chunks: List[Dict],
        claimed_confidence: str
    ) -> Dict:
        """
        Full validation: citations + numbers + confidence
        
        Args:
            answer: LLM's answer text
            chunks: Retrieved chunks that were provided to LLM
            claimed_confidence: Confidence from LLM response
        
        Returns:
            {
                "citation_check": {...},
                "number_verification": {...},
                "final_confidence": "HIGH/MEDIUM/LOW",
                "warnings": [...]
            }
        """
        
        normalized_answer = normalize_company_names(answer)

        # Run checks
        citation_check = self.check_citations(normalized_answer, chunks)
        number_issues = self.verify_numbers(normalized_answer, chunks)
        
        # Compute final confidence
        final_confidence = self._compute_final_confidence(
            claimed_confidence,
            citation_check,
            number_issues
        )
        
        # Generate warnings
        warnings = self._generate_warnings(citation_check, number_issues)
        
        return {
            "citation_check": citation_check,
            "number_verification": number_issues,
            "final_confidence": final_confidence,
            "warnings": warnings
        }
    
    def check_citations(
        self,
        answer: str,
        chunks: List[Dict]
    ) -> Dict:
        """
        Citation grounding check from Generation.yaml Section 5a
        
        Checks:
        1. Cited sources exist (no phantom citations)
        2. Claims with numbers have citations
        3. Grounding score calculation
        
        Args:
            answer: LLM answer text
            chunks: Retrieved chunks
        
        Returns:
            {
                "cited_sources": [list of SOURCE tags found],
                "phantom_citations": [invalid SOURCE tags],
                "uncited_number_claims": [sentences with numbers but no citation],
                "grounding_score": float (0.0-1.0)
            }
        """
        
        # Extract all [Source: Company FY Section] citations
        cited_sources = self.CITATION_REGEX.findall(answer)

        # Valid source labels from retrieved chunks
        valid_source_labels = {
            self._normalize_citation(label)
            for idx, chunk in enumerate(chunks, 1)
            for label in [self._build_chunk_citation(chunk, idx)]
            if label
        }

        # Phantom citations (citation does not match any retrieved chunk label)
        phantom_citations = [
            s for s in cited_sources
            if self._normalize_citation(s) not in valid_source_labels
        ]
        
        # Find sentences with numbers (percentages, crores, etc.)
        sentences_with_numbers = re.findall(
            r'[^.!?]*(?:\d+(?:,\d+)*(?:\.\d+)?%?(?:\s*(?:crore|cr|lakh|₹))?)[^.!?]*[.!?]',
            answer
        )
        
        # Check which number sentences lack citations
        uncited_sentences = [
            s for s in sentences_with_numbers
            if '[Source:' not in s
        ]
        
        # Compute grounding score
        if len(sentences_with_numbers) > 0:
            grounding_score = len(cited_sources) / len(sentences_with_numbers)
        else:
            # No numbers in answer
            grounding_score = 1.0 if len(cited_sources) > 0 else 0.5
        
        return {
            "cited_sources": cited_sources,
            "phantom_citations": phantom_citations,
            "uncited_number_claims": uncited_sentences,
            "grounding_score": min(grounding_score, 1.0)
        }
    
    def verify_numbers(
        self,
        answer: str,
        chunks: List[Dict]
    ) -> List[Dict]:
        """
        Number verification check from Generation.yaml Section 5b
        
        For each number cited from a source, verify it appears in that source.
        
        Args:
            answer: LLM answer text
            chunks: Retrieved chunks
        
        Returns:
            List of issues found, each:
            {
                "claimed_number": str,
                "cited_source": str,
                "found_in_source": bool,
                "flag": "POSSIBLE_HALLUCINATION"
            }
        """
        
        issues = []
        
        # Extract patterns like "22.5% [Source: Company FY Section]"
        pattern = (
            r'([\d,\.]+%?(?:\s*(?:crore|cr|lakh|₹))?)\s*'
            rf'({self.CITATION_PATTERN})'
        )
        matches = re.findall(pattern, answer)

        chunk_text_by_citation = {}
        for idx, chunk in enumerate(chunks, 1):
            citation = self._build_chunk_citation(chunk, idx)
            if not citation:
                continue
            normalized = self._normalize_citation(citation)
            chunk_text_by_citation.setdefault(normalized, []).append(chunk.get("text", ""))
        
        for number, citation in matches:
            # Get the chunk text for this citation
            normalized_citation = self._normalize_citation(citation)
            chunk_texts = chunk_text_by_citation.get(normalized_citation)
            if not chunk_texts:
                issues.append({
                    "claimed_number": number,
                    "cited_source": citation,
                    "found_in_source": False,
                    "flag": "INVALID_SOURCE_INDEX"
                })
                continue

            chunk_text = "\n".join(chunk_texts)
            
            # Clean number for matching
            clean_num = number.replace(',', '').strip()
            
            # Check if number appears in chunk (exact or approximate)
            if number in chunk_text or clean_num in chunk_text:
                # Found - no issue
                continue
            
            # Not found - possible hallucination
            issues.append({
                "claimed_number": number,
                "cited_source": citation,
                "found_in_source": False,
                "flag": "POSSIBLE_HALLUCINATION"
            })
        
        return issues
    
    def _compute_final_confidence(
        self,
        claimed_confidence: str,
        citation_check: Dict,
        number_issues: List[Dict]
    ) -> str:
        """
        Compute final confidence from Generation.yaml Section 5c
        
        HIGH:   grounding >= 0.90 + no phantoms + all numbers verified
        MEDIUM: grounding >= 0.70 + 1-2 inferred claims
        LOW:    grounding < 0.70 OR phantoms OR multiple number mismatches
        """
        
        grounding_score = citation_check["grounding_score"]
        has_phantom_citations = len(citation_check["phantom_citations"]) > 0
        number_mismatch_count = len(number_issues)
        
        # LOW confidence conditions
        if grounding_score < 0.70:
            return "LOW"
        
        if has_phantom_citations:
            return "LOW"
        
        if number_mismatch_count >= 3:
            return "LOW"
        
        # HIGH confidence conditions
        if grounding_score >= 0.90 and number_mismatch_count == 0:
            return "HIGH"
        
        # MEDIUM confidence (everything else)
        return "MEDIUM"
    
    def _generate_warnings(
        self,
        citation_check: Dict,
        number_issues: List[Dict]
    ) -> List[str]:
        """Generate user-facing warnings"""
        
        warnings = []
        
        # Grounding warnings
        if citation_check["grounding_score"] < 0.90:
            warnings.append("⚠️  Some claims may not be fully grounded in retrieved sources")
        
        # Phantom citation warning
        if citation_check["phantom_citations"]:
            warnings.append(
                f"⚠️  Invalid source citations detected: {citation_check['phantom_citations']}"
            )
        
        # Number verification warning
        if number_issues:
            warnings.append(
                f"⚠️  {len(number_issues)} figure(s) could not be verified against cited sources"
            )
        
        # Uncited claims warning
        uncited_count = len(citation_check["uncited_number_claims"])
        if uncited_count > 0:
            warnings.append(
                f"⚠️  {uncited_count} claim(s) with numbers lack source citations"
            )
        
        return warnings

    def _build_chunk_citation(self, chunk: Dict, idx: Optional[int] = None) -> Optional[str]:
        metadata = chunk.get("metadata", {}) or {}
        company = metadata.get("company") or chunk.get("company")
        year = metadata.get("year") or chunk.get("year")
        section = metadata.get("section") or chunk.get("section")

        if company and year and section:
            company_label = str(company)
            year_label = str(year).upper()
            if year_label.startswith("FY") and len(year_label) == 4 and year_label[2:].isdigit():
                section_label = "_".join(
                    part.upper() if len(part) <= 3 else part.capitalize()
                    for part in str(section).split("_")
                )
                return f"[Source: {company_label} {year_label} {section_label}]"

        if idx is not None:
            return f"[Source: Document {idx}]"

        return None

    def _normalize_citation(self, citation: str) -> str:
        normalized = citation.strip().lower().replace("_", " ")
        normalized = re.sub(r'\s+', ' ', normalized)
        return normalized


# Convenience functions
def validate_response(
    answer: str,
    chunks: List[Dict],
    claimed_confidence: str
) -> Dict:
    """
    Validate LLM response for hallucinations
    
    Args:
        answer: LLM answer text
        chunks: Retrieved chunks
        claimed_confidence: Confidence from LLM
    
    Returns:
        Validation result dict
    """
    validator = ResponseValidator()
    return validator.validate_response(answer, chunks, claimed_confidence)


def check_citations(answer: str, chunks: List[Dict]) -> Dict:
    """Check citation grounding"""
    validator = ResponseValidator()
    return validator.check_citations(answer, chunks)


def verify_numbers(answer: str, chunks: List[Dict]) -> List[Dict]:
    """Verify numbers against sources"""
    validator = ResponseValidator()
    return validator.verify_numbers(answer, chunks)


# Test
if __name__ == "__main__":
    print("=" * 70)
    print("RESPONSE VALIDATOR TEST")
    print("=" * 70)
    print()
    
    # Sample answer with citations
    sample_answer = """Asian Paints' ROE declined from 28.5% in FY24 to 18.9% in FY25 [Source: Asian_Paints FY25 Operational_MDA].
This was primarily due to margin compression [Source: Asian_Paints FY25 Operational_MDA]. The PAT margin fell to 10.8% [Source: Asian_Paints FY25 Operational_MDA]."""
    
    # Sample chunks
    sample_chunks = [
        {
            "company": "Asian_Paints",
            "year": "FY25",
            "section": "Operational_MDA",
            "text": "ROE was 18.9% in FY25 compared to 28.5% in FY24. PAT margin was 10.8%. Margins were impacted by raw material cost inflation."
        }
    ]
    
    # Validate
    result = validate_response(sample_answer, sample_chunks, "HIGH")
    
    print("Validation Result:")
    print(f"  Grounding Score: {result['citation_check']['grounding_score']:.2f}")
    print(f"  Final Confidence: {result['final_confidence']}")
    print(f"  Warnings: {len(result['warnings'])}")
    for warning in result['warnings']:
        print(f"    {warning}")
    print()
    print("✅ Response validator test complete")
