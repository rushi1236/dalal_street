import sys as _sys
import os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__)))
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "..", "generation"))

"""
Decision Making Module - Reasoning Layer

This module follows the two-layer architecture:
1. Grounding layer for deterministic metrics and tier context
2. Reasoning layer for retrieval + dalal-street-llm synthesis

If synthesis fails, the module still returns a deterministic recommendation
with cited structured fallback output.
"""

import re
from typing import Any, Dict, List, Optional

from config import get_config
from factual_lookup import VALID_COMPANIES, get_metric, get_metrics_all_years
from screening import get_universe_snapshot, rank_companies
from tier_analysis import check_demotion, check_graduation, get_tier_context
from synthesis import synthesize


VALID_FYS = ["fy22", "fy23", "fy24", "fy25"]
COLLECTIONS = ("corporate_overview", "operational_mda")


def _round(value: Optional[float], digits: int = 2) -> Optional[float]:
    if value is None:
        return None
    return round(float(value), digits)


def _source_label(chunk: Dict[str, Any], fallback_company: str, fallback_fy: str = "FY25") -> str:
    metadata = chunk.get("metadata", {}) or {}
    company = metadata.get("company") or chunk.get("company") or fallback_company
    year = metadata.get("year") or chunk.get("year") or fallback_fy
    section = metadata.get("section") or chunk.get("section") or "operational_mda"
    company_label = str(company).replace("_", " ")
    year_label = str(year).upper()
    section_label = " ".join(part.capitalize() for part in str(section).split("_"))
    return f"[Source: {company_label} {year_label} {section_label}]"


def _format_percent(value: Optional[float]) -> str:
    if value is None:
        return "NA"
    return f"{_round(value, 1)}%"


def _format_currency(value: Optional[float]) -> str:
    if value is None:
        return "NA"
    return f"Rs.{_round(value, 1)} Cr"


def _llm_answer_usable(answer: str) -> bool:
    stripped = (answer or "").strip()
    lowered = stripped.lower().strip("`\"' ")
    if not stripped:
        return False
    if lowered in {"true", "false", "yes", "no", "none", "null", "n/a", "na", "..."}:
        return False
    if len(stripped) < 80:
        return False
    if "Your response with [Source:" in stripped:
        return False
    if re.fullmatch(r"[.\-_=~\s]+", stripped):
        return False
    if sum(ch.isalpha() for ch in stripped) < 30:
        return False
    return True


def _llm_answer_salvageable(answer: str) -> bool:
    stripped = (answer or "").strip()
    lowered = stripped.lower().strip("`\"' ")
    if not stripped:
        return False
    if lowered in {"true", "false", "yes", "no", "none", "null", "n/a", "na", "..."}:
        return False
    if len(stripped) < 25:
        return False
    if sum(ch.isalpha() for ch in stripped) < 15:
        return False
    return True


def _needs_structured_scaffold(answer: str) -> bool:
    return len((answer or "").strip()) < 220 or answer.count("[Source:") < 2


def _needs_grounded_scaffold(result: Dict[str, Any]) -> bool:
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


class DecisionMakingModule:
    """Structured investment recommendation grounded in the tier framework."""

    def __init__(self) -> None:
        self.config = get_config()

    def run(self, query_context: dict) -> dict:
        query = query_context.get("query", "")
        companies = query_context.get("companies", []) or []

        if not companies:
            return {
                "error": "no_company_specified",
                "message": "No company found in query. Try: 'Should I invest in Polycab?'",
                "query_type": "decision_making",
            }

        company = self.config.resolve_company(companies[0])
        if company not in VALID_COMPANIES:
            return {
                "error": "unknown_company",
                "message": f"Unknown company: {company}",
                "company": company,
                "query_type": "decision_making",
            }

        fy = self._extract_fy_from_query(query) or "fy25"
        metrics_all_years = get_metrics_all_years(company)
        if not metrics_all_years:
            return {
                "error": "no_data_found",
                "message": f"No structured metrics found for {company}",
                "company": company,
                "query_type": "decision_making",
            }

        tier_ctx = get_tier_context(company)
        graduation_ctx = check_graduation(company)
        demotion_ctx = check_demotion(company)
        universe_snapshot = get_universe_snapshot(fy)
        user_tier = self._extract_user_tier(query)
        company_tier = tier_ctx.get("suggested_tier")
        tier_delta = None if user_tier is None or company_tier is None else user_tier - company_tier
        tier_alignment = None if tier_delta is None else abs(tier_delta) <= 1

        key_metrics = self._build_key_metrics(metrics_all_years, fy)
        peer_context = self._build_peer_context(company, fy, universe_snapshot)
        chunks = self._query_chromadb(company, query)

        deterministic_recommendation = tier_ctx.get("recommendation", {"action": "WATCH", "reasoning": "Tier context unavailable"})

        extra_context = {
            "analysis_summary": self._build_decision_summary(
                company=company,
                fy=fy,
                metrics_all_years=metrics_all_years,
                tier_ctx=tier_ctx,
                demotion_ctx=demotion_ctx,
                graduation_ctx=graduation_ctx,
                peer_context=peer_context,
                user_tier=user_tier,
                company_tier=company_tier,
                tier_alignment=tier_alignment,
                tier_delta=tier_delta,
                deterministic_recommendation=deterministic_recommendation,
            ),
            "response_guidance": (
                "Give the investment decision in the requested structure: tier classification, "
                "demotion status, graduation status, recommendation, reasoning, key metrics, and risk flags. "
                "Use the narrative summary plus retrieved management commentary, and cite claims with "
                "[Source: Company FY Section]."
            ),
        }

        print("  Calling LLM synthesis...")
        result = synthesize(
            query=query,
            query_type="decision_making",
            chunks=chunks,
            extra_context=extra_context,
        )

        answer = result.get("answer", "")
        if not _llm_answer_salvageable(answer):
            result = self._structured_fallback(
                company=company,
                fy=fy,
                query=query,
                metrics_all_years=metrics_all_years,
                tier_ctx=tier_ctx,
                demotion_ctx=demotion_ctx,
                graduation_ctx=graduation_ctx,
                peer_context=peer_context,
                user_tier=user_tier,
                tier_alignment=tier_alignment,
                chunks=chunks,
            )
        else:
            warnings = list(result.get("warnings", []))
            if "[Source:" not in result.get("answer", ""):
                warnings.append("Decision-making answer missing [Source:] citation")
                result["confidence"] = "LOW"
                result["answer"] = result["answer"].rstrip() + f" {self._fallback_source(company, fy, chunks)}"
            if (
                (not _llm_answer_usable(result.get("answer", "")))
                or _needs_structured_scaffold(result.get("answer", ""))
                or _needs_grounded_scaffold(result)
            ):
                result = self._hybrid_decision_answer(
                    company=company,
                    fy=fy,
                    query=query,
                    metrics_all_years=metrics_all_years,
                    tier_ctx=tier_ctx,
                    demotion_ctx=demotion_ctx,
                    graduation_ctx=graduation_ctx,
                    peer_context=peer_context,
                    user_tier=user_tier,
                    tier_alignment=tier_alignment,
                    chunks=chunks,
                    llm_answer=result.get("answer", ""),
                    llm_warnings=warnings,
                )
            else:
                result["warnings"] = warnings

        result["company"] = company
        result["query_type"] = "decision_making"
        result["user_tier"] = user_tier
        result["company_tier"] = company_tier
        result["tier_alignment"] = tier_alignment
        result["tier_delta"] = tier_delta
        result["tier_context"] = tier_ctx
        result["demotion_status"] = demotion_ctx
        result["graduation_status"] = graduation_ctx
        result["deterministic_recommendation"] = deterministic_recommendation
        result["key_metrics"] = key_metrics
        return result

    def _extract_user_tier(self, query: str) -> Optional[int]:
        q = query.lower()
        if "tier 1" in q or "tier-1" in q or "compounder" in q:
            return 1
        if "tier 2" in q or "tier-2" in q or "growth stock" in q or "growth stocks" in q:
            return 2
        if "tier 3" in q or "tier-3" in q or "scaler" in q:
            return 3
        if any(token in q for token in ("long term", "long-term", "forever", "10 year", "10-year", "decade")):
            return 1
        if any(token in q for token in ("medium term", "medium-term", "3-7 year", "3 to 7", "growth")):
            return 2
        if any(token in q for token in ("short term", "short-term", "1-3 year", "speculative", "high risk")):
            return 3
        return None

    def _alignment_note(
        self,
        user_tier: Optional[int],
        company_tier: Optional[int],
        tier_alignment: Optional[bool],
        tier_delta: Optional[int],
    ) -> str:
        tier_names = {1: "Tier 1 compounder", 2: "Tier 2 growth stock", 3: "Tier 3 scaler"}
        company_label = tier_names.get(company_tier, "unclassified company")
        if user_tier is None:
            return f"User risk preference is unspecified. Company is a {company_label}."
        user_label = tier_names.get(user_tier, f"Tier {user_tier} investor")
        if tier_alignment:
            return f"User preference ({user_label}) is broadly aligned with the company profile ({company_label})."
        if tier_delta is not None and tier_delta > 0:
            return f"User preference ({user_label}) is more conservative than the company profile ({company_label})."
        return f"User preference ({user_label}) is more aggressive than the company profile ({company_label})."

    def _build_key_metrics(self, metrics_all_years: Dict[str, Any], fy: str) -> Dict[str, Any]:
        current = metrics_all_years.get(fy, {})
        multi_year = metrics_all_years.get("multi_year", {})
        return {
            "roce": current.get("roce"),
            "roe": current.get("roe"),
            "pat_margin": current.get("pat_margin"),
            "revenue_cagr_3y": multi_year.get("revenue_cagr_3y"),
            "pat_cagr_3y": multi_year.get("pat_cagr_3y"),
            "fcf": current.get("fcf"),
            "cfo": current.get("cfo"),
        }

    def _build_peer_context(self, company: str, fy: str, universe_snapshot: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        current = universe_snapshot.get(company, {})
        rank_metrics = {}
        for metric in ("roce", "roe", "pat_margin", "revenue_cagr_3y", "fcf"):
            ranked = rank_companies(metric, fy=fy)
            match = next((row for row in ranked if row.get("company") == company), None)
            rank_metrics[metric] = {
                "value": current.get(metric),
                "rank": match.get("rank") if match else None,
                "universe_size": len(ranked),
            }
        return rank_metrics

    def _build_decision_summary(
        self,
        company: str,
        fy: str,
        metrics_all_years: Dict[str, Any],
        tier_ctx: Dict[str, Any],
        demotion_ctx: Dict[str, Any],
        graduation_ctx: Dict[str, Any],
        peer_context: Dict[str, Any],
        user_tier: Optional[int],
        company_tier: Optional[int],
        tier_alignment: Optional[bool],
        tier_delta: Optional[int],
        deterministic_recommendation: Dict[str, Any],
    ) -> str:
        company_label = company.replace("_", " ")
        current = metrics_all_years.get(fy, {})
        multi_year = metrics_all_years.get("multi_year", {})
        alignment_note = self._alignment_note(user_tier, company_tier, tier_alignment, tier_delta)

        lines = [
            f"{company_label} investment decision summary for {fy.upper()}:",
            (
                f"- Tier classification: Tier {tier_ctx.get('suggested_tier')} "
                f"({tier_ctx.get('confidence')} confidence)."
            ),
            (
                f"- Deterministic recommendation: {deterministic_recommendation.get('action')} "
                f"because {deterministic_recommendation.get('reasoning')}."
            ),
            f"- Demotion status: {demotion_ctx.get('demotion_status')}.",
            (
                f"- Graduation status: "
                f"{'signals present' if graduation_ctx.get('graduation_signals') else 'none'}."
            ),
            (
                f"- Current metrics: ROCE {_format_percent(current.get('roce'))}, "
                f"ROE {_format_percent(current.get('roe'))}, PAT margin {_format_percent(current.get('pat_margin'))}, "
                f"Revenue CAGR 3Y {_format_percent(multi_year.get('revenue_cagr_3y'))}, "
                f"PAT CAGR 3Y {_format_percent(multi_year.get('pat_cagr_3y'))}, "
                f"FCF {_format_currency(current.get('fcf'))}."
            ),
            (
                f"- Operating cash flow: {_format_currency(current.get('cfo'))}; "
                f"revenue {_format_currency(current.get('revenue'))}; PAT {_format_currency(current.get('pat'))}."
            ),
            (
                f"- Peer standing: ROCE rank {peer_context.get('roce', {}).get('rank')}/"
                f"{peer_context.get('roce', {}).get('universe_size')}, "
                f"ROE rank {peer_context.get('roe', {}).get('rank')}/"
                f"{peer_context.get('roe', {}).get('universe_size')}, "
                f"PAT margin rank {peer_context.get('pat_margin', {}).get('rank')}/"
                f"{peer_context.get('pat_margin', {}).get('universe_size')}."
            ),
            f"- Investor fit: {alignment_note}",
        ]

        if tier_ctx.get("demotion_triggers"):
            lines.append(
                "- Risk flags: " +
                "; ".join(trigger.get("message", "") for trigger in tier_ctx.get("demotion_triggers", [])[:4])
            )
        if graduation_ctx.get("graduation_signals"):
            lines.append(
                "- Graduation signals: " +
                "; ".join(signal.get("message", "") for signal in graduation_ctx.get("graduation_signals", [])[:4])
            )

        return "\n".join(lines)

    def _query_chromadb(self, company: str, query: str) -> List[Dict[str, Any]]:
        try:
            client = self.config.get_chroma_client()
            query_embedding = self.config.embed_query(query)
        except Exception as exc:
            print(f"  WARNING  ChromaDB unavailable for decision making: {exc}")
            return []

        preferred_fy = (self._extract_fy_from_query(query) or "fy25").upper()
        chunks: List[Dict[str, Any]] = []
        for collection_name in COLLECTIONS:
            params = self.config.retrieval_params.get(collection_name, {})
            n_results = int(params.get("n_results", 5))
            try:
                collection = client.get_collection(collection_name)
                collection_chunks = self._query_collection_with_fy_preference(
                    collection=collection,
                    query_embedding=query_embedding,
                    collection_name=collection_name,
                    company=company,
                    preferred_fy=preferred_fy,
                    n_results=n_results,
                )
                chunks.extend(collection_chunks)
            except Exception as exc:
                print(f"  WARNING  {collection_name} retrieval failed for {company}: {exc}")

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

    def _structured_fallback(
        self,
        company: str,
        fy: str,
        query: str,
        metrics_all_years: Dict[str, Any],
        tier_ctx: Dict[str, Any],
        demotion_ctx: Dict[str, Any],
        graduation_ctx: Dict[str, Any],
        peer_context: Dict[str, Any],
        user_tier: Optional[int],
        tier_alignment: Optional[bool],
        chunks: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        source = self._fallback_source(company, fy, chunks)
        company_label = company.replace("_", " ")
        current = metrics_all_years.get(fy, {})
        recommendation = tier_ctx.get("recommendation", {"action": "WATCH", "reasoning": "No recommendation available"})
        demotion_status = demotion_ctx.get("demotion_status", "None")
        graduation_signals = graduation_ctx.get("graduation_signals", [])
        risk_flags = tier_ctx.get("demotion_triggers", [])

        key_metrics = [
            f"ROCE: {_round(current.get('roce'), 1)}%" if current.get("roce") is not None else "ROCE: NA",
            f"ROE: {_round(current.get('roe'), 1)}%" if current.get("roe") is not None else "ROE: NA",
            f"PAT margin: {_round(current.get('pat_margin'), 1)}%" if current.get("pat_margin") is not None else "PAT margin: NA",
            f"Revenue CAGR 3Y: {_round(metrics_all_years.get('multi_year', {}).get('revenue_cagr_3y'), 1)}%" if metrics_all_years.get("multi_year", {}).get("revenue_cagr_3y") is not None else "Revenue CAGR 3Y: NA",
            f"FCF: {_round(current.get('fcf'), 1)}" if current.get("fcf") is not None else "FCF: NA",
        ]

        lines = [
            f"TIER CLASSIFICATION: Tier {tier_ctx.get('suggested_tier')} for {company_label}. {source}",
            f"DEMOTION STATUS: {demotion_status}. {source}",
            f"GRADUATION STATUS: {'Signals present' if graduation_signals else 'None'}. {source}",
            (
                f"RECOMMENDATION: {recommendation.get('action', 'WATCH')}. "
                f"Reasoning: {recommendation.get('reasoning', 'Tier-based review only')}."
                f" {source}"
            ),
            (
                f"KEY METRICS: {' | '.join(key_metrics)}. "
                f"Peer context: ROCE rank {peer_context.get('roce', {}).get('rank')} of "
                f"{peer_context.get('roce', {}).get('universe_size')} in the 11-stock universe. {source}"
            ),
            self._alignment_note(user_tier, tier_ctx.get("suggested_tier"), tier_alignment, None) + f" {source}",
        ]

        if risk_flags:
            lines.append(
                "RISK FLAGS: " +
                "; ".join(trigger.get("message", "") for trigger in risk_flags[:3]) +
                f". {source}"
            )
        if graduation_signals:
            lines.append(
                "GRADUATION SIGNALS: " +
                "; ".join(signal.get("message", "") for signal in graduation_signals[:3]) +
                f". {source}"
            )

        answer = " ".join(line for line in lines if line)
        return {
            "answer": answer,
            "confidence": tier_ctx.get("confidence", "MEDIUM"),
            "sources_used": [source],
            "warnings": ["Structured fallback used for decision making"],
            "metadata": {
                "query": query,
                "query_type": "decision_making",
                "chunks_used": len(chunks),
                "comparison_method": "structured_fallback",
            },
        }

    def _hybrid_decision_answer(
        self,
        company: str,
        fy: str,
        query: str,
        metrics_all_years: Dict[str, Any],
        tier_ctx: Dict[str, Any],
        demotion_ctx: Dict[str, Any],
        graduation_ctx: Dict[str, Any],
        peer_context: Dict[str, Any],
        user_tier: Optional[int],
        tier_alignment: Optional[bool],
        chunks: List[Dict[str, Any]],
        llm_answer: str,
        llm_warnings: List[str],
    ) -> Dict[str, Any]:
        scaffold = self._structured_fallback(
            company=company,
            fy=fy,
            query=query,
            metrics_all_years=metrics_all_years,
            tier_ctx=tier_ctx,
            demotion_ctx=demotion_ctx,
            graduation_ctx=graduation_ctx,
            peer_context=peer_context,
            user_tier=user_tier,
            tier_alignment=tier_alignment,
            chunks=chunks,
        )
        filtered_warnings = [
            warning for warning in llm_warnings
            if warning != "Decision-making answer missing [Source:] citation"
        ]
        return {
            "answer": f"{llm_answer.strip()} Supporting portfolio context: {scaffold['answer']}",
            "confidence": "MEDIUM",
            "sources_used": scaffold.get("sources_used", []),
            "warnings": filtered_warnings + ["LLM synthesis was brief, so deterministic decision context was added."],
            "metadata": {
                "query": query,
                "query_type": "decision_making",
                "chunks_used": len(chunks),
                "comparison_method": "hybrid_llm_plus_scaffold",
            },
        }

    def _fallback_source(self, company: str, fy: str, chunks: List[Dict[str, Any]]) -> str:
        if chunks:
            return _source_label(chunks[0], company, fy.upper())
        return f"[Source: {company.replace('_', ' ')} {fy.upper()} Operational Mda]"

    def _extract_fy_from_query(self, query: str) -> Optional[str]:
        match = re.search(r"\bfy\s*([0-9]{2})\b", query, re.IGNORECASE)
        if match:
            candidate = f"fy{match.group(1)}"
            if candidate in VALID_FYS:
                return candidate
        return None


if __name__ == "__main__":
    module = DecisionMakingModule()
    queries = [
        ("Should I invest in Asian Paints?", "Asian_Paints"),
        ("Is HDFC Bank a hold or buy?", "HDFC_Bank"),
        ("Should I add Marico to my portfolio?", "Marico"),
        ("Should I invest in Polycab as a long-term compounder?", "Polycab"),
    ]
    for query, company in queries:
        result = module.run({"query": query, "companies": [company]})
        print(f"\n{query}")
        print(result.get("answer", result))
