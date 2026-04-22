"""
Synthesis Module - Bridge Between Retrieval and Generation

UPDATED: Uses tiered timeouts (300/450/600) based on query complexity
"""

import sys
import re
from pathlib import Path
from typing import Dict, List, Optional

# Add generation to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "generation"))

from config import get_config
from llm_client import LLMClient
from prompts import PromptBuilder
from response_validator import validate_response


def synthesize(
    query: str,
    query_type: str,
    chunks: List[Dict],
    metrics: Optional[Dict] = None,
    extra_context: Optional[Dict] = None
) -> Dict:
    """
    Synthesize grounded answer from chunks using dalal-street-llm

    Uses tiered timeouts based on query complexity:
    - Base (300s): factual_lookup, screening
    - Medium (450s): financial_analysis, peer_comparison, tier_analysis, decision_making
    - Max (600s): thesis_generation, company_deep_dive, exploratory

    Args:
        query:         User's original query
        query_type:    One of 9 query types
        chunks:        Retrieved chunks from ChromaDB with metadata
        metrics:       Pre-computed metrics from structured JSON (optional)
        extra_context: Additional structured context dict (tier analysis, demotion
                       triggers, alignment notes, head-to-head deltas, etc.).
                       Serialised as a high-priority chunk prepended to the list
                       so the LLM always sees it regardless of retrieval quality.

    Returns:
        {
            "answer": str,
            "confidence": "HIGH/MEDIUM/LOW",
            "sources_used": ["[Source: Company FY Section]"],
            "grounding_flags": {...},
            "warnings": [...],
            "metadata": {...}
        }
    """

    config = get_config()

    # Get appropriate timeout for this query type
    timeout = config.get_timeout_for_query(query_type)

    # Inject extra_context as a priority chunk so the LLM always sees it.
    # Score 1.0 keeps it at position [0] after sort.
    if extra_context:
        extra_chunk = {
            "company": "system",
            "year":    "multi_year",
            "section": "analysis_context",
            "score":   1.0,
            "text":    _format_extra_context(extra_context),
        }
        chunks = [extra_chunk] + (chunks or [])

    # Inject metrics as a chunk (reuse existing helper via synthesize_with_metrics path)
    if metrics:
        metrics_chunk = {
            "company": next(iter(metrics), "Unknown") if isinstance(metrics, dict) else "Unknown",
            "year":    "computed",
            "section": "computed_metrics",
            "score":   1.0,
            "text":    _format_metrics_as_text(metrics),
        }
        chunks = [metrics_chunk] + (chunks or [])

    # Cap total chunks to keep prompt size manageable on low-spec hardware.
    # The 3B local model is materially more stable when we keep the prompt tight
    # and bias toward the most recent, highest-scoring evidence.
    if chunks and len(chunks) > 6:
        chunks = chunks[:6]

    # Handle empty chunks
    if not chunks or len(chunks) == 0:
        return {
            "error": "no_chunks_retrieved",
            "answer": "No relevant information found in retrieved sections.",
            "confidence": "LOW",
            "sources_used": [],
            "grounding_flags": {
                "fully_grounded": False,
                "inferred_claims": [],
                "missing_data": ["No chunks retrieved from ChromaDB"]
            },
            "warnings": ["⚠️  No relevant sections found in annual reports"],
            "metadata": {
                "query": query,
                "query_type": query_type,
                "chunks_used": 0,
                "timeout_used": timeout
            }
        }
    
    try:
        # Step 1: Build prompts
        system_prompt = PromptBuilder.build_system_prompt_v3()
        output_schema = PromptBuilder.get_output_schema(query_type)
        user_prompt = PromptBuilder.build_user_prompt(
            chunks,
            query,
            output_schema,
            query_type
        )
        
        # Step 2: Call LLM with appropriate timeout
        client = LLMClient()
        # Override client timeout for this specific query
        prompt_length = len(system_prompt) + len(user_prompt)
        raw_response = client.call_qwen(
            system_prompt, user_prompt,
            query_type=query_type,
            prompt_length=prompt_length
        )

        parsed = client.parse_json_response(raw_response)
        answer_text, claimed_confidence = _extract_answer_and_confidence(
            query_type=query_type,
            raw_response=raw_response,
            parsed=parsed,
        )

        if query_type in PromptBuilder.REASONING_QUERY_TYPES and _needs_reasoning_repair(answer_text):
            repair_prompt = PromptBuilder.build_user_prompt(
                chunks,
                (
                    f"{query}\n\n"
                    f"Your previous draft was too short or under-cited:\n{answer_text}\n\n"
                    "Rewrite it into a fuller analyst answer with at least 2 inline citations. "
                    "Use the same facts, but explain the reasoning clearly."
                ),
                output_schema,
                query_type,
            )
            repair_raw = client.call_qwen(
                system_prompt,
                repair_prompt,
                query_type=query_type,
                prompt_length=len(system_prompt) + len(repair_prompt),
            )
            repair_parsed = client.parse_json_response(repair_raw)
            repaired_answer, repaired_confidence = _extract_answer_and_confidence(
                query_type=query_type,
                raw_response=repair_raw,
                parsed=repair_parsed,
            )
            if _answer_quality_score(repaired_answer) > _answer_quality_score(answer_text):
                answer_text = repaired_answer
                claimed_confidence = repaired_confidence

        if not answer_text.strip():
            return {
                "error": "json_parse_failed",
                "answer": "Failed to parse LLM response",
                "confidence": "LOW",
                "sources_used": [],
                "grounding_flags": {
                    "fully_grounded": False,
                    "inferred_claims": [],
                    "missing_data": ["LLM returned no usable answer"]
                },
                "warnings": ["⚠️  LLM response did not contain a usable answer"],
                "metadata": {
                    "query": query,
                    "query_type": query_type,
                    "chunks_used": len(chunks),
                    "timeout_used": timeout
                }
            }

        # Step 4: Validate response (hallucination detection)
        validation = validate_response(
            answer_text,
            chunks,
            claimed_confidence
        )

        # Step 5: Assemble final response
        return {
            "answer": answer_text,
            "confidence": validation["final_confidence"],
            "sources_used": _extract_sources_used(answer_text),
            "grounding_flags": parsed.get("grounding_flags", {}) if isinstance(parsed, dict) else {},
            "citation_check": validation["citation_check"],
            "number_verification": validation["number_verification"],
            "warnings": validation["warnings"],
            "metadata": {
                "query": query,
                "query_type": query_type,
                "chunks_used": len(chunks),
                "model": config.primary_model,
                "timeout_used": timeout
            }
        }
    
    except Exception as e:
        # Graceful error handling
        error_msg = str(e)
        print(f"Error in synthesis: {error_msg}")
        
        return {
            "error": "synthesis_failed",
            "answer": f"An error occurred during synthesis: {error_msg}",
            "confidence": "LOW",
            "sources_used": [],
            "grounding_flags": {
                "fully_grounded": False,
                "inferred_claims": [],
                "missing_data": [f"Synthesis error: {error_msg}"]
            },
            "warnings": [f"⚠️  Synthesis failed: {error_msg}"],
            "metadata": {
                "query": query,
                "query_type": query_type,
                "chunks_used": len(chunks) if chunks else 0,
                "timeout_used": timeout
            }
        }


def synthesize_with_metrics(
    query: str,
    query_type: str,
    chunks: List[Dict],
    metrics: Dict,
    extra_context: Optional[Dict] = None
) -> Dict:
    """
    Synthesize with pre-computed metrics included.
    Thin wrapper around synthesize() -- kept for backwards compatibility.
    """
    return synthesize(query, query_type, chunks, metrics=metrics,
                      extra_context=extra_context)


def _extract_answer_and_confidence(
    query_type: str,
    raw_response: str,
    parsed: Dict,
) -> tuple[str, str]:
    if isinstance(parsed, dict) and "error" not in parsed and parsed.get("answer"):
        return str(parsed.get("answer", "")).strip(), str(parsed.get("confidence", "MEDIUM"))

    fallback = ""
    if isinstance(parsed, dict):
        fallback = str(parsed.get("fallback_answer", "")).strip()

    raw_text = _clean_raw_response(raw_response)
    if query_type in PromptBuilder.REASONING_QUERY_TYPES:
        return (raw_text or fallback, "MEDIUM")
    return (fallback or raw_text, "MEDIUM")


def _clean_raw_response(raw_response: str) -> str:
    cleaned = re.sub(r'```json\s*', '', raw_response, flags=re.IGNORECASE)
    cleaned = re.sub(r'```\s*', '', cleaned)
    cleaned = re.sub(r'(?i)json\s+response:\s*', '', cleaned).strip()
    return cleaned.strip()


def _needs_reasoning_repair(answer: str) -> bool:
    stripped = (answer or "").strip()
    if not stripped:
        return True
    if len(stripped) < 180:
        return True
    if stripped.count("[Source:") < 2:
        return True
    lowered = stripped.lower().strip("`\"' ")
    if lowered in {"true", "false", "yes", "no", "none", "null", "n/a", "na", "..."}:
        return True
    if "Your response with [Source:" in stripped:
        return True
    return False


def _answer_quality_score(answer: str) -> int:
    stripped = (answer or "").strip()
    if not stripped:
        return -10_000
    score = len(stripped)
    score += stripped.count("[Source:") * 120
    score += sum(ch.isalpha() for ch in stripped) // 5
    lowered = stripped.lower().strip("`\"' ")
    if lowered in {"true", "false", "yes", "no", "none", "null", "n/a", "na", "..."}:
        score -= 10_000
    if "Your response with [Source:" in stripped:
        score -= 10_000
    return score


def _extract_sources_used(answer_text: str) -> List[str]:
    seen: List[str] = []
    for citation in re.findall(r"\[Source:[^\]]+\]", answer_text or ""):
        if citation not in seen:
            seen.append(citation)
    return seen


def _format_metrics_as_text(metrics: Dict) -> str:
    """
    Format computed metrics as readable text for LLM.
    Handles flat dicts (single year) and nested dicts (multi-year from
    get_metrics_all_years: keys fy23/fy24/fy25/multi_year each a sub-dict).
    """
    lines = ["COMPUTED FINANCIAL METRICS:"]

    for key, value in metrics.items():
        if key in ("company", "year"):
            continue

        if value is None:
            continue

        if isinstance(value, dict):
            # Nested year block (e.g. fy25: {roce: 24.0, ...})
            lines.append(f"\n  [{key.upper()}]")
            for sub_key, sub_val in value.items():
                if sub_val is None:
                    continue
                if isinstance(sub_val, float):
                    lines.append(f"    {sub_key}: {sub_val:.2f}")
                elif isinstance(sub_val, list):
                    # e.g. context_flags list -- join as readable text
                    if sub_val:
                        lines.append(f"    {sub_key}: {' | '.join(str(s) for s in sub_val)}")
                else:
                    lines.append(f"    {sub_key}: {sub_val}")
        elif isinstance(value, float):
            lines.append(f"  {key}: {value:.2f}")
        elif isinstance(value, list):
            if value:
                lines.append(f"  {key}: {' | '.join(str(s) for s in value)}")
        else:
            lines.append(f"  {key}: {value}")

    return "\n".join(lines)


def _format_extra_context(ctx: Dict) -> str:
    """
    Serialise the extra_context dict into a readable text block for the LLM.
    Handles nested dicts, lists of dicts (triggers/flags), and primitives.
    """
    lines = ["ANALYSIS CONTEXT (pre-computed by tier/screening modules):"]

    def fmt_value(v, indent=2):
        pad = " " * indent
        if v is None:
            return f"{pad}--"
        if isinstance(v, bool):
            return f"{pad}{'Yes' if v else 'No'}"
        if isinstance(v, float):
            return f"{pad}{v:.2f}"
        if isinstance(v, (int, str)):
            return f"{pad}{v}"
        if isinstance(v, list):
            if not v:
                return f"{pad}(none)"
            parts = []
            for item in v:
                if isinstance(item, dict):
                    # e.g. demotion_triggers list of dicts
                    msg = item.get("message") or item.get("type") or str(item)
                    sev = item.get("severity", "")
                    parts.append(f"{pad}[{sev}] {msg}" if sev else f"{pad}- {msg}")
                else:
                    parts.append(f"{pad}- {item}")
            return "\n".join(parts)
        if isinstance(v, dict):
            parts = []
            for dk, dv in v.items():
                if dv is None:
                    continue
                if isinstance(dv, dict):
                    # e.g. active_checklist sub-items
                    result = dv.get("result", "")
                    label  = dv.get("label", dk)
                    val    = dv.get("value")
                    val_s  = f"  ({val:.1f})" if isinstance(val, float) else ""
                    parts.append(f"{pad}[{result}] {label}{val_s}")
                elif isinstance(dv, (list, dict)):
                    parts.append(fmt_value(dv, indent + 2))
                else:
                    parts.append(f"{pad}{dk}: {dv}")
            return "\n".join(parts)
        return f"{pad}{v}"

    for key, value in ctx.items():
        # Skip internal/redundant keys that would duplicate metrics
        if key in ("metrics_summary",):
            # summarise just the 3-year trend row
            if isinstance(value, dict):
                lines.append(f"\n  [METRICS 3-YEAR SUMMARY]")
                for mk, mv in value.items():
                    if isinstance(mv, dict):
                        fy23 = mv.get("FY23", "--")
                        fy24 = mv.get("FY24", "--")
                        fy25 = mv.get("FY25", "--")
                        trend = mv.get("trend", "")
                        lines.append(f"    {mk:20s} FY23={fy23}  FY24={fy24}  FY25={fy25}  {trend}")
                    else:
                        lines.append(f"    {mk}: {mv}")
            continue

        lines.append(f"\n  {key.upper().replace('_', ' ')}:")
        lines.append(fmt_value(value, indent=4))

    return "\n".join(lines)


# Test
if __name__ == "__main__":
    import time
    
    print("=" * 70)
    print("SYNTHESIS MODULE TEST (With Tiered Timeouts)")
    print("=" * 70)
    print()
    
    # Test imports
    print("Testing imports...")
    try:
        config = get_config()
        print(f"✅ Config loaded: {config.primary_model}")
        print()
        print("Tiered Timeouts:")
        print(f"  Base (300s):     factual_lookup, screening")
        print(f"  Medium (450s):   financial_analysis, peer_comparison, tier_analysis, decision_making")
        print(f"  Max (600s):      thesis_generation, company_deep_dive, exploratory")
        print()
    except Exception as e:
        print(f"❌ Config failed: {e}")
        sys.exit(1)
    
    # Sample chunks
    sample_chunks = [
        {
            "company": "Asian_Paints",
            "year": "FY25",
            "section": "corporate_overview",
            "score": 0.89,
            "text": "PAT margin declined to 10.8% in FY25 from 15.4% in FY24 due to raw material cost inflation."
        }
    ]
    
    print("Testing synthesis (financial_analysis - 450s timeout)...")
    print("⏱️  Starting timer...")
    print()
    
    start_time = time.time()
    
    result = synthesize(
        query="Why did Asian Paints' margins compress in FY25?",
        query_type="financial_analysis",  # Gets 450s timeout
        chunks=sample_chunks
    )
    
    elapsed = time.time() - start_time
    
    print()
    print(f"⏱️  Completed in {elapsed:.1f} seconds")
    print(f"   Timeout used: {result.get('metadata', {}).get('timeout_used')}s")
    print()
    print(f"Answer: {result.get('answer', 'N/A')[:150]}...")
    print(f"Confidence: {result.get('confidence')}")
    print(f"Sources: {result.get('sources_used')}")
    print(f"Warnings: {len(result.get('warnings', []))}")
    print()
    print("✅ Synthesis test complete")
    print()
    print("📊 PERFORMANCE DATA:")
    print(f"   Query Type: financial_analysis")
    print(f"   Timeout: 450s")
    print(f"   Actual: {elapsed:.1f}s")
    print(f"   Margin: {450 - elapsed:.1f}s")
