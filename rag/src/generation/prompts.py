"""
Prompt Builder - Three-Tier RAG System

UPDATED for dalal-street-llm:
- Simplified system prompt (was 1,371 chars → now ~250 chars)
- Fixed get_output_schema() indentation
- Kept simplified JSON schema {answer, confidence}
- Reduced query-type instruction verbosity
"""

from typing import Dict, List, Optional


class PromptBuilder:
    MAX_CHUNK_CHARS = 900
    REASONING_QUERY_TYPES = {
        "financial_analysis",
        "tier_analysis",
        "decision_making",
        "peer_comparison",
    }

    @staticmethod
    def build_system_prompt_v3() -> str:
        """
        Simplified system prompt for dalal-street-llm.

        Keeps instructions short, explicit, and grounded in retrieved context.
        """
        return """You are a financial analyst for Indian equity markets.

Answer using ONLY the context provided below.

Rules:
- Always cite sources using the format [Source: CompanyName FY## SectionName]
- Include year with numbers: FY23/FY24/FY25
- If not in context: say "Not available in retrieved sections"
- Return valid JSON matching the schema

If an Analysis Context section is provided, treat it as the highest-priority
summary of pre-computed metrics and tier analysis."""

    @staticmethod
    def build_user_prompt(
        context_chunks: List[Dict],
        user_query: str,
        output_schema: str,
        query_type: Optional[str] = None
    ) -> str:
        """
        Build user prompt with context BEFORE query.
        Context ordering: score desc (analysis_context at 1.0 appears first).
        """
        if query_type in PromptBuilder.REASONING_QUERY_TYPES:
            return PromptBuilder._build_reasoning_user_prompt(
                context_chunks=context_chunks,
                user_query=user_query,
                query_type=query_type,
            )

        formatted_chunks = []
        for idx, chunk in enumerate(context_chunks, 1):
            text = PromptBuilder._prepare_chunk_text(chunk.get("text", ""))
            source_label = PromptBuilder._build_source_label(chunk, idx)
            formatted_chunks.append(
                f"---\n{source_label}\n{text}\n---"
            )

        context_block = (
            f"RETRIEVED CONTEXT ({len(context_chunks)} sources):\n"
            + "\n".join(formatted_chunks)
            + "\nEND OF RETRIEVED CONTEXT"
        )

        instruction = PromptBuilder._get_query_type_instruction(query_type)

        return (
            f"{context_block}\n\n"
            f"QUERY: {user_query}\n\n"
            f"{instruction}\n\n"
            f"Respond in this JSON format:\n{output_schema}\n\n"
            f"Use ONLY the context. Cite with [Source: Company FY Section].\n"
            f"Return ONLY the JSON object - no markdown fences."
        )

    @staticmethod
    def _build_reasoning_user_prompt(
        context_chunks: List[Dict],
        user_query: str,
        query_type: Optional[str],
    ) -> str:
        analysis_chunks: List[str] = []
        evidence_chunks: List[str] = []

        for idx, chunk in enumerate(context_chunks, 1):
            section = str(
                (chunk.get("metadata", {}) or {}).get("section")
                or chunk.get("section")
                or ""
            ).lower()
            text = PromptBuilder._prepare_chunk_text(chunk.get("text", ""))
            if section in {"analysis_context", "computed_metrics"}:
                analysis_chunks.append(text)
                continue

            source_label = PromptBuilder._build_source_label(chunk, idx)
            evidence_chunks.append(
                f"{source_label}\n{text}"
            )

        analysis_block = (
            "\n\n".join(analysis_chunks)
            if analysis_chunks else
            "No separate analysis summary was supplied."
        )
        evidence_block = (
            "\n\n---\n".join(evidence_chunks)
            if evidence_chunks else
            "No retrieved text evidence was available."
        )
        instruction = PromptBuilder._get_query_type_instruction(query_type)

        return (
            f"ANALYSIS CONTEXT (authoritative pre-computed metrics and checklist results):\n"
            f"{analysis_block}\n\n"
            f"RETRIEVED TEXT EVIDENCE (use this for narrative explanation and management language):\n"
            f"{evidence_block}\n\n"
            f"QUERY: {user_query}\n\n"
            f"{instruction}\n\n"
            "Write a grounded analytical answer in plain English.\n"
            "- Use the ANALYSIS CONTEXT for all numeric values and year-on-year comparisons.\n"
            "- Use the RETRIEVED TEXT EVIDENCE for qualitative why/so-what explanation.\n"
            "- Do NOT cite the ANALYSIS CONTEXT block. Cite only the RETRIEVED TEXT EVIDENCE labels exactly as shown.\n"
            "- Write 5 to 8 full sentences, not bullet points.\n"
            "- Include at least 2 inline citations in the exact format [Source: CompanyName FY## SectionName].\n"
            "- When mentioning thresholds or checklist rules, use only values explicitly stated in the ANALYSIS CONTEXT.\n"
            "- Do not output JSON.\n"
            "- Do not answer with TRUE/FALSE, ellipses, or a single sentence."
        )

    @staticmethod
    def _get_query_type_instruction(query_type: Optional[str]) -> str:
        """
        Query-type specific instructions - simplified for dalal-street-llm.

        Reduced verbosity while keeping essential guidance.
        """

        if query_type == "factual_lookup":
            return (
                "Extract the metric from the pre-computed metrics in the context.\n"
                "Include year (FY23/FY24/FY25). Format: Rs. Cr."
            )

        elif query_type == "financial_analysis":
            return (
                "Use the pre-computed metrics and demotion_triggers in the context.\n\n"
                "Explain:\n"
                "1. WHAT changed (metric + year from the context)\n"
                "2. WHY it happened (from MD&A/Corporate Overview)\n"
                "3. Tier implications (demotion_triggers from the context)\n\n"
                "Make the answer feel like a short analyst note, not a metric dump. Cite every claim."
            )

        elif query_type == "tier_analysis":
            return (
                "Use the tier analysis context: suggested_tier, checklist, demotion_triggers.\n\n"
                "Explain the classification:\n"
                "- State checklist items (PASS/FAIL) with values\n"
                "- Explain demotion_triggers\n"
                "- Note graduation signals if any\n\n"
                "Use pre-computed data - don't re-derive. Keep the explanation investor-facing, not implementation-facing."
            )

        elif query_type == "decision_making":
            return (
                "Use the tier, alignment_note, and demotion_triggers in the context.\n\n"
                "Structure:\n"
                "1. Company tier + key metrics\n"
                "2. Investor fit (alignment_note)\n"
                "3. Key risks (demotion_triggers)\n"
                "4. Position sizing (Tier 1=40-60%, Tier 2=20-35%, Tier 3=<10%)\n\n"
                "Give a real recommendation with reasoning, not just a checklist recap. Cite all claims."
            )

        elif query_type == "screening":
            return (
                "Use the screening context with filtered companies and scores.\n\n"
                "Present:\n"
                "1. Companies matching (with metrics)\n"
                "2. Ranked by score\n"
                "3. Tier for each\n\n"
                "If no matches, say so explicitly."
            )

        elif query_type == "peer_comparison":
            return (
                "Use the context containing data for both companies.\n\n"
                "Compare key metrics:\n"
                "- ROCE, ROE, Revenue CAGR\n"
                "- PAT margin, FCF\n"
                "- Tier for each\n\n"
                "State which is better on each metric and give a bottom line based on the overall scorecard, not tier alone. Cite sources."
            )

        return ""

    @staticmethod
    def _build_source_label(chunk: Dict, idx: int) -> str:
        metadata = chunk.get("metadata", {}) or {}
        company = metadata.get("company") or chunk.get("company")
        year = metadata.get("year") or chunk.get("year")
        section = metadata.get("section") or chunk.get("section")

        if company and year and section:
            company_label = str(company).replace("_", " ")
            year_label = str(year).upper()
            if year_label.startswith("FY") and len(year_label) == 4 and year_label[2:].isdigit():
                section_label = "_".join(
                    part.upper() if len(part) <= 3 else part.capitalize()
                    for part in str(section).split("_")
                )
                return f"[Source: {company_label} {year_label} {section_label}]"

        return f"[Source: Document {idx}]"

    @staticmethod
    def _prepare_chunk_text(text: str) -> str:
        compact = str(text).strip()
        if len(compact) <= PromptBuilder.MAX_CHUNK_CHARS:
            return compact
        truncated = compact[:PromptBuilder.MAX_CHUNK_CHARS]
        if " " in truncated:
            truncated = truncated.rsplit(" ", 1)[0]
        return truncated + " ... [truncated]"

    @staticmethod
    def get_output_schema(query_type: str) -> str:
        """
        SIMPLIFIED: Just answer + confidence.

        dalal-street-llm handles this simple schema reliably.
        Complex nested JSON (sources_used[], grounding_flags{}) caused failures.
        """
        return '{"answer": "...", "confidence": "HIGH|MEDIUM|LOW"}'


# Example queries (optional - not used by core system)
EXAMPLE_QUERIES = {
    "factual_lookup": {
        "description": "Direct metric retrieval",
        "examples": [
            "What is Asian Paints ROCE in FY25?",
            "What was Pidilite PAT margin in FY24?",
            "HDFC Bank NIM in FY25?",
            "Polycab revenue in FY24?",
            "Zomato GOV growth FY25?"
        ]
    },
    "financial_analysis": {
        "description": "Explain why metrics changed",
        "examples": [
            "Why did Asian Paints margins compress in FY25?",
            "What drove Kalyan Jewellers revenue growth?",
            "How did Bajaj Finance manage credit costs in FY24?",
            "Why did Dixon Technologies PAT drop in FY23?",
            "What explains Marico's margin expansion?"
        ]
    },
    "tier_analysis": {
        "description": "Company tier classification",
        "examples": [
            "Which tier is Asian Paints?",
            "Is Zomato a Tier 3 scaler?",
            "Can Dixon graduate to Tier 1?",
            "Why is Pidilite classified Tier 1?",
            "Is Kalyan Jewellers Tier 1 or Tier 2?"
        ]
    },
    "decision_making": {
        "description": "Investment decisions",
        "examples": [
            "Should I invest in Asian Paints?",
            "Is Polycab suitable for a Tier 1 portfolio?",
            "Position size for Titan?",
            "Is HDFC Bank a hold or buy at current valuations?",
            "Should I add Marico given recent margin trends?"
        ]
    },
    "screening": {
        "description": "Filter companies by criteria",
        "examples": [
            "Companies with ROCE > 18%",
            "Show Tier 1 compounders",
            "Find companies with positive FCF",
            "Which companies have Revenue CAGR above 25%?",
            "List all Tier 3 pre-profitability scalers"
        ]
    },
    "peer_comparison": {
        "description": "Compare two companies",
        "examples": [
            "Compare Asian Paints vs Berger Paints ROCE",
            "Titan vs Kalyan Jewellers revenue growth",
            "Pidilite vs Marico capital efficiency",
            "Dixon vs Polycab PAT margins",
            "Bajaj Finance vs HDFC Bank asset quality"
        ]
    }
}


def get_all_examples() -> Dict:
    """Return all example queries"""
    return EXAMPLE_QUERIES


def get_examples_by_type(query_type: str) -> List[str]:
    """Return examples for a specific query type"""
    return EXAMPLE_QUERIES.get(query_type, {}).get("examples", [])


# Test
if __name__ == "__main__":
    print("=" * 70)
    print("PROMPT BUILDER TEST")
    print("=" * 70)
    print()
    
    # Test system prompt
    sys_prompt = PromptBuilder.build_system_prompt_v3()
    print(f"System prompt length: {len(sys_prompt)} chars")
    print(f"First 200 chars: {sys_prompt[:200]}")
    print()
    
    # Test output schema
    schema = PromptBuilder.get_output_schema("financial_analysis")
    print(f"Output schema:\n{schema}")
    print()
    
    # Test user prompt
    sample_chunks = [
        {
            "company": "Asian_Paints",
            "year": "FY25",
            "section": "analysis_context",
            "score": 1.0,
            "text": "Pre-computed metrics: ROCE 23.98%, PAT declined 33.2%"
        }
    ]
    
    user_prompt = PromptBuilder.build_user_prompt(
        sample_chunks,
        "Why did margins compress?",
        schema,
        "financial_analysis"
    )
    
    print(f"User prompt length: {len(user_prompt)} chars")
    print(f"First 300 chars:\n{user_prompt[:300]}")
    print()
    print("✅ Prompt builder test complete")
