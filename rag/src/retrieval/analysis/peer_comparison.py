import sys as _sys
import os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__)))
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "..", "generation"))

"""
Peer Comparison Module - Reasoning Layer

This module always produces a side-by-side structured comparison for two
companies. ChromaDB + dalal-street-llm add narrative synthesis on top.
If synthesis fails, structured fallback is returned with citations.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

from config import get_config
from factual_lookup import VALID_COMPANIES, get_metric, get_metrics_all_years
from screening import get_universe_snapshot, rank_companies
from tier_analysis import TierAnalysisModule
from synthesis import synthesize


COLLECTIONS = ("corporate_overview", "operational_mda")


def _round(value: Optional[float], digits: int = 2) -> Optional[float]:
    if value is None:
        return None
    return round(float(value), digits)


def _source_label(chunk: Dict[str, Any], fallback_company: str) -> str:
    metadata = chunk.get("metadata", {}) or {}
    company = metadata.get("company") or chunk.get("company") or fallback_company
    year = metadata.get("year") or chunk.get("year") or "FY25"
    section = metadata.get("section") or chunk.get("section") or "operational_mda"
    company_label = str(company).replace("_", " ")
    year_label = str(year).upper()
    section_label = " ".join(part.capitalize() for part in str(section).split("_"))
    return f"[Source: {company_label} {year_label} {section_label}]"


class PeerComparisonModule:

    def __init__(self) -> None:
        self.config = get_config()
        self.tier_module = TierAnalysisModule()

    def run(self, query_context: dict) -> dict:
        query = query_context.get("query", "")
        companies = query_context.get("companies", []) or []

        if len(companies) != 2:
            return {
                "error": "need_two_companies",
                "message": "Peer comparison requires exactly 2 companies.",
                "query_type": "peer_comparison",
            }

        company1 = self.config.resolve_company(companies[0])
        company2 = self.config.resolve_company(companies[1])
        invalid = [company for company in (company1, company2) if company not in VALID_COMPANIES]
        if invalid:
            return {
                "error": "unknown_company",
                "message": f"Unknown company: {', '.join(invalid)}",
                "query_type": "peer_comparison",
            }

        all_years1 = get_metrics_all_years(company1)
        all_years2 = get_metrics_all_years(company2)
        if not all_years1 or not all_years2:
            return {
                "error": "missing_metrics_data",
                "message": "Missing structured metrics for one or both companies.",
                "companies": [company1, company2],
                "query_type": "peer_comparison",
            }

        tier1 = self.tier_module.get_tier_context(company1)
        tier2 = self.tier_module.get_tier_context(company2)
        universe_snapshot = get_universe_snapshot("fy25")
        fy = self._extract_fy_from_query(query) or "fy25"
        structured = self._structured_comparison(company1, company2, tier1, tier2, all_years1, all_years2, universe_snapshot, fy)

        print("  Attempting LLM synthesis...")
        llm_result = self._try_llm_synthesis(
            query=query,
            company1=company1,
            company2=company2,
            all_years1=all_years1,
            all_years2=all_years2,
            tier1=tier1,
            tier2=tier2,
            universe_snapshot=universe_snapshot,
        )

        if self._synthesis_succeeded(llm_result):
            print("  ✓ LLM synthesis succeeded")
            warnings = list(llm_result.get("warnings", []))
            if "[Source:" not in llm_result.get("answer", ""):
                warnings.append("Peer comparison answer missing [Source:] citation")
                llm_result["confidence"] = "LOW"
                fallback_source = structured["sources_used"][0] if structured.get("sources_used") else f"[Source: {company1.replace('_', ' ')} FY25 Operational Mda]"
                llm_result["answer"] = llm_result["answer"].rstrip() + " " + fallback_source
            if self._needs_structured_scaffold(llm_result.get("answer", "")) or self._needs_grounded_scaffold(llm_result):
                hybrid = self._hybrid_comparison(
                    structured,
                    llm_result.get("answer", ""),
                    warnings,
                    llm_result.get("metadata", {}) or {},
                )
                hybrid["companies"] = [company1, company2]
                hybrid["query_type"] = "peer_comparison"
                hybrid["tiers"] = {
                    company1: tier1.get("suggested_tier"),
                    company2: tier2.get("suggested_tier"),
                }
                return hybrid
            llm_result["warnings"] = warnings
            llm_result["companies"] = [company1, company2]
            llm_result["query_type"] = "peer_comparison"
            llm_result["tiers"] = {
                company1: tier1.get("suggested_tier"),
                company2: tier2.get("suggested_tier"),
            }
            llm_result["structured_comparison"] = structured["answer"]
            llm_result.setdefault("metadata", {})
            llm_result["metadata"]["comparison_method"] = "llm_synthesis"
            return llm_result

        print("  ✗ LLM failed, using structured comparison")
        structured["companies"] = [company1, company2]
        structured["query_type"] = "peer_comparison"
        structured["tiers"] = {
            company1: tier1.get("suggested_tier"),
            company2: tier2.get("suggested_tier"),
        }
        return structured

    def _try_llm_synthesis(
        self,
        query: str,
        company1: str,
        company2: str,
        all_years1: Dict[str, Any],
        all_years2: Dict[str, Any],
        tier1: Dict[str, Any],
        tier2: Dict[str, Any],
        universe_snapshot: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        try:
            chunks = self._query_chromadb([company1, company2], query)
            extra_context = self._build_comparison_context(
                company1,
                company2,
                tier1,
                tier2,
                all_years1,
                all_years2,
                universe_snapshot,
                self._extract_fy_from_query(query) or "fy25",
            )
            result = synthesize(
                query=query,
                query_type="peer_comparison",
                chunks=chunks,
                extra_context=extra_context,
            )
            if result.get("error"):
                print(
                    f"  WARNING  Synthesis returned {result['error']}: "
                    f"{result.get('message', result.get('answer', ''))[:200]}"
                )
            return result
        except Exception as e:
            print(f"  WARNING  Synthesis error: {type(e).__name__}: {e}")
            return {"error": "synthesis_exception", "message": str(e)}

    def _synthesis_succeeded(self, result: Dict) -> bool:
        if "error" in result:
            return False
        answer = result.get("answer", "")
        stripped = answer.strip()
        lowered = stripped.lower().strip("`\"' ")
        if not stripped:
            return False
        if lowered in {"true", "false", "yes", "no", "none", "null", "n/a", "na", "..."}:
            return False
        if len(stripped) < 80:
            return False
        if "Your response with [Source: Company FY Section] citations inline" in stripped:
            return False
        if re.fullmatch(r"[.\-_=~\s]+", stripped):
            return False
        if sum(ch.isalpha() for ch in stripped) < 30:
            return False
        return True

    def _needs_structured_scaffold(self, answer: str) -> bool:
        return len((answer or "").strip()) < 220 or answer.count("[Source:") < 2

    def _needs_grounded_scaffold(self, result: Dict[str, Any]) -> bool:
        if result.get("confidence") == "LOW":
            return True
        warnings = " | ".join(result.get("warnings", []))
        return any(
            phrase in warnings
            for phrase in (
                "Invalid source citations",
                "could not be verified",
                "lack source citations",
            )
        )

    def _build_comparison_context(
        self,
        company1: str,
        company2: str,
        tier1: Dict[str, Any],
        tier2: Dict[str, Any],
        all_years1: Dict[str, Any],
        all_years2: Dict[str, Any],
        universe_snapshot: Dict[str, Dict[str, Any]],
        fy: str,
    ) -> Dict[str, Any]:
        current1 = all_years1.get(fy, {})
        current2 = all_years2.get(fy, {})
        multi1 = all_years1.get("multi_year", {})
        multi2 = all_years2.get("multi_year", {})
        scorecard = self._metric_scorecard(company1, company2, current1, current2, multi1, multi2)
        return {
            "analysis_summary": self._build_comparison_summary(
                company1=company1,
                company2=company2,
                fy=fy,
                tier1=tier1,
                tier2=tier2,
                current1=current1,
                current2=current2,
                multi1=multi1,
                multi2=multi2,
                scorecard=scorecard,
            ),
            "response_guidance": (
                "Compare the two companies on tier classification, key metrics, trend analysis, "
                "risk flags, investment guidance, and bottom line. Use the narrative scorecard plus "
                "retrieved annual-report commentary. Cite claims with [Source: Company FY Section]."
            ),
        }

    def _build_comparison_summary(
        self,
        company1: str,
        company2: str,
        fy: str,
        tier1: Dict[str, Any],
        tier2: Dict[str, Any],
        current1: Dict[str, Any],
        current2: Dict[str, Any],
        multi1: Dict[str, Any],
        multi2: Dict[str, Any],
        scorecard: Dict[str, Any],
    ) -> str:
        company1_label = company1.replace("_", " ")
        company2_label = company2.replace("_", " ")
        return "\n".join([
            f"Peer comparison summary for {company1_label} vs {company2_label} ({fy.upper()} focus):",
            f"- {company1_label}: Tier {tier1.get('suggested_tier')}, ROCE {current1.get('roce')}, ROE {current1.get('roe')}, PAT margin {current1.get('pat_margin')}, Revenue CAGR 3Y {multi1.get('revenue_cagr_3y')}, FCF {current1.get('fcf')}.",
            f"- {company2_label}: Tier {tier2.get('suggested_tier')}, ROCE {current2.get('roce')}, ROE {current2.get('roe')}, PAT margin {current2.get('pat_margin')}, Revenue CAGR 3Y {multi2.get('revenue_cagr_3y')}, FCF {current2.get('fcf')}.",
            f"- Trend context: {company1_label} ROCE trend {multi1.get('roce_trend')}, ROE trend {multi1.get('roe_trend')}; {company2_label} ROCE trend {multi2.get('roce_trend')}, ROE trend {multi2.get('roe_trend')}.",
            f"- Risk flags: {company1_label} -> {'; '.join(flag.get('message', '') for flag in tier1.get('demotion_triggers', [])[:3]) or 'none'}; {company2_label} -> {'; '.join(flag.get('message', '') for flag in tier2.get('demotion_triggers', [])[:3]) or 'none'}.",
            f"- Scorecard: {company1_label} leads on {scorecard['score1']} metrics, {company2_label} leads on {scorecard['score2']} metrics, tied metrics: {', '.join(scorecard['ties']) if scorecard['ties'] else 'none'}.",
            f"- Leadership detail: {company1_label} wins {', '.join(scorecard['company1_leads']) if scorecard['company1_leads'] else 'none'}; {company2_label} wins {', '.join(scorecard['company2_leads']) if scorecard['company2_leads'] else 'none'}.",
            f"- Recommendation context: {company1_label} -> {tier1.get('recommendation', {}).get('action')}; {company2_label} -> {tier2.get('recommendation', {}).get('action')}.",
        ])

    def _metric_ranks(self, company: str) -> Dict[str, Any]:
        ranks: Dict[str, Any] = {}
        for metric in ("roce", "roe", "pat_margin", "revenue_cagr_3y", "fcf"):
            ranked = rank_companies(metric, fy="fy25")
            match = next((row for row in ranked if row.get("company") == company), None)
            ranks[metric] = {
                "rank": match.get("rank") if match else None,
                "value": match.get("value") if match else None,
                "universe_size": len(ranked),
            }
        return ranks

    def _structured_comparison(
        self,
        company1: str,
        company2: str,
        tier1: Dict[str, Any],
        tier2: Dict[str, Any],
        all_years1: Dict[str, Any],
        all_years2: Dict[str, Any],
        universe_snapshot: Dict[str, Dict[str, Any]],
        fy: str,
    ) -> Dict[str, Any]:
        current1 = all_years1.get(fy, {})
        current2 = all_years2.get(fy, {})
        multi1 = all_years1.get("multi_year", {})
        multi2 = all_years2.get("multi_year", {})
        source1 = f"[Source: {company1.replace('_', ' ')} {fy.upper()} Operational Mda]"
        source2 = f"[Source: {company2.replace('_', ' ')} {fy.upper()} Operational Mda]"

        metric_rows = [
            ("ROCE", current1.get("roce"), current2.get("roce"), "%"),
            ("ROE", current1.get("roe"), current2.get("roe"), "%"),
            ("PAT Margin", current1.get("pat_margin"), current2.get("pat_margin"), "%"),
            ("Revenue CAGR 3Y", multi1.get("revenue_cagr_3y"), multi2.get("revenue_cagr_3y"), "%"),
            ("FCF", current1.get("fcf"), current2.get("fcf"), "cr"),
        ]

        lines = [
            f"TIER CLASSIFICATION: {company1.replace('_', ' ')} is Tier {tier1.get('suggested_tier')} {source1}; "
            f"{company2.replace('_', ' ')} is Tier {tier2.get('suggested_tier')} {source2}.",
            self._format_metric_block(company1, company2, metric_rows, source1, source2),
            (
                f"TREND ANALYSIS: {company1.replace('_', ' ')} shows "
                f"ROCE trend {multi1.get('roce_trend', 'NA')} and ROE trend {multi1.get('roe_trend', 'NA')} {source1}, "
                f"while {company2.replace('_', ' ')} shows ROCE trend {multi2.get('roce_trend', 'NA')} and "
                f"ROE trend {multi2.get('roe_trend', 'NA')} {source2}."
            ),
            self._format_risk_flags(company1, company2, tier1, tier2, source1, source2),
            (
                f"INVESTMENT GUIDANCE: {company1.replace('_', ' ')} -> {tier1.get('recommendation', {}).get('action', 'WATCH')} "
                f"because {tier1.get('recommendation', {}).get('reasoning', 'tier context reviewed')} {source1}; "
                f"{company2.replace('_', ' ')} -> {tier2.get('recommendation', {}).get('action', 'WATCH')} because "
                f"{tier2.get('recommendation', {}).get('reasoning', 'tier context reviewed')} {source2}."
            ),
            self._bottom_line(company1, company2, tier1, tier2, metric_rows, source1, source2),
            "(Structured comparison - LLM synthesis unavailable)",
        ]

        answer = " ".join(line for line in lines if line)
        return {
            "answer": answer,
            "confidence": "HIGH",
            "sources_used": [source1, source2],
            "warnings": ["Structured fallback used for peer comparison"],
            "metadata": {
                "comparison_method": "structured_fallback",
                "company_a": company1,
                "company_b": company2,
                "chunks_used": 0,
                "timeout_used": 0,
            },
        }

    def _hybrid_comparison(
        self,
        structured: Dict[str, Any],
        llm_answer: str,
        warnings: List[str],
        llm_metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        scaffold_answer = structured["answer"].replace(" (Structured comparison - LLM synthesis unavailable)", "")
        filtered_warnings = [
            warning for warning in warnings
            if warning != "Peer comparison answer missing [Source:] citation"
        ]
        return {
            "answer": f"{llm_answer.strip()} Supporting side-by-side comparison: {scaffold_answer}",
            "confidence": "MEDIUM",
            "sources_used": structured.get("sources_used", []),
            "warnings": filtered_warnings + ["LLM synthesis was brief, so structured comparison context was added."],
            "metadata": {
                "comparison_method": "hybrid_llm_plus_scaffold",
                "chunks_used": llm_metadata.get("chunks_used", 0),
                "timeout_used": llm_metadata.get("timeout_used", 0),
                "model": llm_metadata.get("model"),
                "company_a": (structured.get("metadata", {}) or {}).get("company_a"),
                "company_b": (structured.get("metadata", {}) or {}).get("company_b"),
            },
        }

    def _format_metric_block(
        self,
        company1: str,
        company2: str,
        metric_rows: List[Tuple[str, Optional[float], Optional[float], str]],
        source1: str,
        source2: str,
    ) -> str:
        pieces = ["KEY METRICS (FY25):"]
        for label, value1, value2, unit in metric_rows:
            if unit == "%":
                value1_text = f"{_round(value1, 1)}%" if value1 is not None else "NA"
                value2_text = f"{_round(value2, 1)}%" if value2 is not None else "NA"
            else:
                value1_text = f"Rs.{_round(value1, 1)} Cr" if value1 is not None else "NA"
                value2_text = f"Rs.{_round(value2, 1)} Cr" if value2 is not None else "NA"
            leader = self._winner(company1, company2, value1, value2)
            pieces.append(
                f"{label}: {company1.replace('_', ' ')} {value1_text} {source1}; "
                f"{company2.replace('_', ' ')} {value2_text} {source2}; "
                f"leader: {leader}."
            )
        return " ".join(pieces)

    def _format_risk_flags(
        self,
        company1: str,
        company2: str,
        tier1: Dict[str, Any],
        tier2: Dict[str, Any],
        source1: str,
        source2: str,
    ) -> str:
        flags1 = tier1.get("demotion_triggers", [])
        flags2 = tier2.get("demotion_triggers", [])
        part1 = "; ".join(flag.get("message", "") for flag in flags1[:3]) or "No active demotion triggers"
        part2 = "; ".join(flag.get("message", "") for flag in flags2[:3]) or "No active demotion triggers"
        return (
            f"RISK FLAGS: {company1.replace('_', ' ')} -> {part1} {source1}; "
            f"{company2.replace('_', ' ')} -> {part2} {source2}."
        )

    def _bottom_line(
        self,
        company1: str,
        company2: str,
        tier1: Dict[str, Any],
        tier2: Dict[str, Any],
        metric_rows: List[Tuple[str, Optional[float], Optional[float], str]],
        source1: str,
        source2: str,
    ) -> str:
        score1 = 0
        score2 = 0
        wins1: List[str] = []
        wins2: List[str] = []
        for label, value1, value2, _ in metric_rows:
            if value1 is None or value2 is None:
                continue
            if value1 > value2:
                score1 += 1
                wins1.append(label)
            elif value2 > value1:
                score2 += 1
                wins2.append(label)
        if score1 > score2:
            return (
                f"BOTTOM LINE: Prefer {company1.replace('_', ' ')} because it leads on {score1} of the 5 key metrics "
                f"({', '.join(wins1)}), versus {score2} for {company2.replace('_', ' ')}. "
                f"Tier is supportive but not the primary tiebreaker here. {source1} {source2}"
            )
        if score2 > score1:
            return (
                f"BOTTOM LINE: Prefer {company2.replace('_', ' ')} because it leads on {score2} of the 5 key metrics "
                f"({', '.join(wins2)}), versus {score1} for {company1.replace('_', ' ')}. "
                f"Tier is supportive but not the primary tiebreaker here. {source1} {source2}"
            )
        tier_value_1 = tier1.get("suggested_tier")
        tier_value_2 = tier2.get("suggested_tier")
        if tier_value_1 is not None and tier_value_2 is not None and tier_value_1 != tier_value_2:
            preferred = company1 if tier_value_1 < tier_value_2 else company2
            preferred_source = source1 if preferred == company1 else source2
            return (
                f"BOTTOM LINE: The metric scorecard is tied, so use tier quality as the tiebreaker. "
                f"Prefer {preferred.replace('_', ' ')} because it sits in the higher tier. {preferred_source}"
            )
        return f"BOTTOM LINE: Both names are closely matched, so the choice depends on which risk/reward profile you prefer. {source1} {source2}"

    def _winner(self, company1: str, company2: str, value1: Optional[float], value2: Optional[float]) -> str:
        if value1 is None and value2 is None:
            return "No data"
        if value2 is None or (value1 is not None and value1 > value2):
            return company1.replace("_", " ")
        if value1 is None or value2 > value1:
            return company2.replace("_", " ")
        return "Tie"

    def _delta(self, left: Optional[float], right: Optional[float]) -> Optional[float]:
        if left is None or right is None:
            return None
        return _round(left - right, 2)

    def _metric_scorecard(
        self,
        company1: str,
        company2: str,
        current1: Dict[str, Any],
        current2: Dict[str, Any],
        multi1: Dict[str, Any],
        multi2: Dict[str, Any],
    ) -> Dict[str, Any]:
        comparisons = [
            ("ROCE", current1.get("roce"), current2.get("roce")),
            ("ROE", current1.get("roe"), current2.get("roe")),
            ("PAT Margin", current1.get("pat_margin"), current2.get("pat_margin")),
            ("Revenue CAGR 3Y", multi1.get("revenue_cagr_3y"), multi2.get("revenue_cagr_3y")),
            ("FCF", current1.get("fcf"), current2.get("fcf")),
        ]
        score1 = 0
        score2 = 0
        company1_leads: List[str] = []
        company2_leads: List[str] = []
        ties: List[str] = []
        for label, value1, value2 in comparisons:
            if value1 is None or value2 is None:
                ties.append(label)
            elif value1 > value2:
                score1 += 1
                company1_leads.append(label)
            elif value2 > value1:
                score2 += 1
                company2_leads.append(label)
            else:
                ties.append(label)
        return {
            "score1": score1,
            "score2": score2,
            "company1_leads": company1_leads,
            "company2_leads": company2_leads,
            "ties": ties,
        }

    def _extract_fy_from_query(self, query: str) -> Optional[str]:
        match = re.search(r"\bfy\s*([0-9]{2})\b", query, re.IGNORECASE)
        if match:
            return f"fy{match.group(1)}"
        return None

    def _query_chromadb(self, companies: List[str], query: str) -> List[Dict[str, Any]]:
        try:
            client = self.config.get_chroma_client()
            query_embedding = self.config.embed_query(query)
        except Exception as exc:
            print(f"  WARNING  ChromaDB connection failed: {exc}")
            return []

        preferred_fy = (self._extract_fy_from_query(query) or "fy25").upper()
        chunks: List[Dict[str, Any]] = []
        for company in companies:
            for collection_name in COLLECTIONS:
                params = self.config.retrieval_params.get(collection_name, {})
                n_results = min(5, int(params.get("n_results", 5)))
                try:
                    collection = client.get_collection(collection_name)
                    company_chunks = self._query_collection_with_fy_preference(
                        collection=collection,
                        query_embedding=query_embedding,
                        collection_name=collection_name,
                        company=company,
                        preferred_fy=preferred_fy,
                        n_results=n_results,
                    )
                    chunks.extend(company_chunks)
                except Exception as exc:
                    print(f"  WARNING  ChromaDB query failed for {company} / {collection_name}: {exc}")

        chunks.sort(
            key=lambda item: (
                item.get("year") == preferred_fy,
                item.get("score", 0.0),
            ),
            reverse=True,
        )
        return chunks[:10]

    def _query_collection_with_fy_preference(
        self,
        collection: Any,
        query_embedding: List[float],
        collection_name: str,
        company: str,
        preferred_fy: str,
        n_results: int,
    ) -> List[Dict[str, Any]]:
        preferred = self._extract_chunks(
            collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where={"$and": [{"company": company}, {"year": preferred_fy}]},
            ),
            company,
            collection_name,
        )
        if len(preferred) >= 3:
            return preferred[:n_results]

        fallback = self._extract_chunks(
            collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where={"company": company},
            ),
            company,
            collection_name,
        )
        merged: List[Dict[str, Any]] = []
        seen = set()
        for chunk in preferred + fallback:
            key = (
                chunk.get("company"),
                chunk.get("year"),
                chunk.get("section"),
                chunk.get("text"),
            )
            if key in seen:
                continue
            seen.add(key)
            merged.append(chunk)
        return merged[:n_results]

    def _extract_chunks(self, res: Dict[str, Any], company: str, collection_name: str) -> List[Dict[str, Any]]:
        docs = res["documents"][0] if res.get("documents") else []
        metas = res["metadatas"][0] if res.get("metadatas") else []
        distances = res["distances"][0] if res.get("distances") else []
        extracted: List[Dict[str, Any]] = []
        for idx, doc in enumerate(docs):
            meta = metas[idx] if idx < len(metas) else {}
            distance = float(distances[idx]) if idx < len(distances) else 0.5
            extracted.append({
                "company": meta.get("company", company),
                "year": meta.get("year", "FY25"),
                "section": meta.get("section", collection_name),
                "score": max(0.0, 1.0 - distance),
                "text": doc,
                "metadata": meta,
            })
        return extracted


if __name__ == "__main__":
    module = PeerComparisonModule()
    result = module.run({
        "query": "Compare Asian Paints vs Berger Paints ROCE",
        "companies": ["Asian_Paints", "Berger_Paints"],
    })
    print(result.get("answer", result))
