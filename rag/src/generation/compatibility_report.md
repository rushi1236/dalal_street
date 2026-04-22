# Compatibility Report

Audit scope:
- `src/generation/`
- `src/retrieval/`
- `src/retrieval/analysis/`

Audit date: 2026-03-16

Compatibility target:
- LLM model name: `dalal-street-llm`
- Chroma path: `data/processed/embeddings/six_new/chroma_db`
- Company universe: `Asian_Paints`, `Bajaj_Finance`, `Berger_Paints`, `Dixon_Technologies`, `HDFC_Bank`, `Kalyan_Jewellers`, `Marico`, `Pidilite`, `Polycab`, `Titan_Company`, `Zomato`
- Citation format: `[Source: Company FY Section]`
- Valid collection names: `corporate_overview`, `operational_mda`

## src/generation/__init__.py
STATUS: CLEAN
Issues:
- None.

## src/generation/analysis_router.py
STATUS: NEEDS UPDATE
Issues:
- Lines 99-104: self-test `companies` lists only cover `Asian_Paints`, `Dixon_Technologies`, and `Titan_Company`; missing `Bajaj_Finance`, `Berger_Paints`, `HDFC_Bank`, `Kalyan_Jewellers`, `Marico`, `Pidilite`, `Polycab`, and `Zomato`.

## src/generation/config.py
STATUS: NEEDS UPDATE
Issues:
- Line 20: ChromaDB path is defined as `data/processed/embeddings/chroma_db`; expected `data/processed/embeddings/six_new/chroma_db`.
- Line 25: inline comment still references legacy model `qwen3:4b`.
- Lines 92-95: `valid_companies` contains only 5 companies; missing `Berger_Paints`, `HDFC_Bank`, `Kalyan_Jewellers`, `Marico`, `Pidilite`, and `Polycab`.
- Lines 98-109: `company_aliases` only covers the original 5-company set and misses aliases for `Berger_Paints`, `HDFC_Bank`, `Kalyan_Jewellers`, `Marico`, `Pidilite`, and `Polycab`.
- Line 2: docstring still references legacy model `Qwen2.5:3B`.
- Line 151: timeout documentation still references legacy models `Qwen2.5:3B` and `Qwen3:4B`.
- Line 224: config print output still says `UPDATED TO QWEN2.5:3B`.

## src/generation/debug_live.py
STATUS: CLEAN
Issues:
- None.

## src/generation/fix_prompts_simple.py
STATUS: NEEDS UPDATE
Issues:
- Line 42: output schema placeholder still requires `[SOURCE X]` citations instead of `[Source: Company FY Section]`.

## src/generation/llm_client.py
STATUS: NEEDS UPDATE
Issues:
- Line 2: module docstring still references legacy model `Qwen3:4B`.
- Line 36: class docstring still references legacy model `Qwen2.5:4B`.
- Line 48: method docstring still says `Call Qwen2.54B via Ollama`.
- Line 185: convenience-wrapper docstring still references legacy model `Qwen2.5:4B`.

Notes:
- Context routing is correct: lines 70-75 pass both `system_prompt` and `user_prompt` to Ollama.

## src/generation/output_formatter.py
STATUS: CLEAN
Issues:
- None.

## src/generation/prompts.py
STATUS: NEEDS UPDATE
Issues:
- Lines 4-8: module header still references legacy model `Qwen2.5:3B`.
- Lines 19-22: `build_system_prompt_v3()` docstring still references legacy model `Qwen2.5:3B`.
- Lines 24-34: system prompt uses `SOURCE 1` / `[SOURCE X]` and does not specify the required citation format `[Source: Company FY Section]`.
- Line 55: retrieved context is labeled as `[SOURCE {idx}: ...]`, which is incompatible with the required citation format.
- Line 71: user prompt explicitly instructs `Cite with [SOURCE X]`.
- Lines 78-80: query-type instruction docstring still references legacy model `Qwen2.5:3B`.
- Lines 83-138: query-type instructions repeatedly refer to `SOURCE 1` / `SOURCE X` instead of `[Source: Company FY Section]`.
- Lines 147-148: output-schema docstring still references legacy model `Qwen2.5:3B`.
- Line 151: output schema placeholder still says `Your response with [SOURCE X] citations inline`.

## src/generation/query_system.py
STATUS: CLEAN
Issues:
- None.

## src/generation/response_validator.py
STATUS: NEEDS UPDATE
Issues:
- Lines 92-124: citation parsing logic only recognizes `[SOURCE X]`; it will not validate `[Source: Company FY Section]`.
- Line 110: uncited-number detection only checks for the substring `[SOURCE`, so the new citation format will be treated as uncited.
- Lines 153-155: number-verification regex only matches numeric `[SOURCE X]` citations.
- Lines 300-301: sample answer still uses the old `[SOURCE X]` citation format.

## src/generation/system_utils.py
STATUS: CLEAN
Issues:
- None.

## src/generation/test_minimal_llm.py
STATUS: NEEDS UPDATE
Issues:
- Line 18: diagnostic system prompt does not include the required citation format `[Source: Company FY Section]`.
- Lines 21-26: diagnostic user instructions do not require the target citation format.

## src/generation/test_ultra_minimal.py
STATUS: NEEDS UPDATE
Issues:
- Line 17: diagnostic system prompt does not include the required citation format `[Source: Company FY Section]`.
- Lines 20-28: diagnostic user instructions / JSON schema do not require the target citation format.

## src/retrieval/diagnose_synthesis.py
STATUS: NEEDS UPDATE
Issues:
- Line 23: diagnostic system prompt (`You are a helpful assistant.`) does not include the required citation format `[Source: Company FY Section]`.

## src/retrieval/synthesis.py
STATUS: NEEDS UPDATE
Issues:
- Line 28: synthesis docstring still references legacy model `Qwen3:4B`.

Notes:
- Context routing is correct: lines 113-120 build `user_prompt` from retrieved chunks, and lines 126-129 pass that context-bearing prompt to `LLMClient`.

## src/retrieval/analysis/__init__.py
STATUS: CLEAN
Issues:
- None.

## src/retrieval/analysis/decision_making.py
STATUS: NEEDS UPDATE
Issues:
- Lines 244-248: demo test coverage hardcodes only `Asian_Paints`, `Dixon_Technologies`, `Zomato`, and `Titan_Company`; missing `Bajaj_Finance`, `Berger_Paints`, `HDFC_Bank`, `Kalyan_Jewellers`, `Marico`, `Pidilite`, and `Polycab`.

## src/retrieval/analysis/diagnose.py
STATUS: NEEDS UPDATE
Issues:
- Line 13: model is hardcoded to `qwen3:4b`, not `dalal-street-llm`.
- Line 107: ChromaDB path is hardcoded to `data/processed/embeddings/chroma_db`, not `data/processed/embeddings/six_new/chroma_db`.

## src/retrieval/analysis/factual_lookup.py
STATUS: NEEDS UPDATE
Issues:
- Lines 931-932: self-test company list only covers 5 companies; missing `Berger_Paints`, `HDFC_Bank`, `Kalyan_Jewellers`, `Marico`, `Pidilite`, and `Polycab`.

## src/retrieval/analysis/factual_lookup_v2.py
STATUS: NEEDS UPDATE
Issues:
- Lines 974-975: self-test company list only covers 5 companies; missing `Berger_Paints`, `HDFC_Bank`, `Kalyan_Jewellers`, `Marico`, `Pidilite`, and `Polycab`.

## src/retrieval/analysis/financial_analysis.py
STATUS: NEEDS UPDATE
Issues:
- Lines 156-159: self-test query context hardcodes only `Asian_Paints`; missing the other 10 companies from the required universe.

## src/retrieval/analysis/peer_comparison.py
STATUS: NEEDS UPDATE
Issues:
- Line 7: module strategy text still references legacy model `Qwen2.5:3B`.
- Line 112: stale schema-template check looks for `Your response with [SOURCE X] citations inline`, which is incompatible with the required citation format.

## src/retrieval/analysis/peer_comparison_v2.py
STATUS: NEEDS UPDATE
Issues:
- Lines 244-246: self-test query context hardcodes only `Asian_Paints` and `Titan_Company`; missing the other 9 companies from the required universe.

## src/retrieval/analysis/screening.py
STATUS: CLEAN
Issues:
- None.

## src/retrieval/analysis/tier_analysis.py
STATUS: NEEDS UPDATE
Issues:
- Lines 936-945: self-test company list and `EXPECTED_TIERS` coverage only include 5 companies; missing `Berger_Paints`, `HDFC_Bank`, `Kalyan_Jewellers`, `Marico`, `Pidilite`, and `Polycab`.

## Files requiring changes (priority order)
1. `src/generation/config.py` — runtime-critical: wrong Chroma path, incomplete 11-company registry, and stale model references.
2. `src/generation/prompts.py` — runtime-critical: prompt and output schema still use `[SOURCE X]` instead of `[Source: Company FY Section]`.
3. `src/generation/response_validator.py` — runtime-critical: validator regexes only recognize `[SOURCE X]`, so new citations will fail validation.
4. `src/retrieval/analysis/diagnose.py` — diagnostic runtime mismatch: old model name and old Chroma path.
5. `src/generation/llm_client.py` — runtime-adjacent: legacy model references remain in the active Ollama client file.
6. `src/retrieval/synthesis.py` — runtime-adjacent: legacy model reference remains in the active synthesis layer.
7. `src/retrieval/analysis/peer_comparison.py` — logic still checks for an obsolete `[SOURCE X]` template string.
8. `src/generation/fix_prompts_simple.py` — utility script still writes the old citation placeholder format.
9. `src/generation/analysis_router.py` — demo coverage still assumes the original subset of companies.
10. `src/retrieval/analysis/tier_analysis.py` — self-test coverage only includes 5 companies.
11. `src/retrieval/analysis/factual_lookup.py` — self-test coverage only includes 5 companies.
12. `src/retrieval/analysis/factual_lookup_v2.py` — self-test coverage only includes 5 companies.
13. `src/retrieval/analysis/financial_analysis.py` — self-test uses only one company.
14. `src/retrieval/analysis/decision_making.py` — demo test set covers only 4 companies.
15. `src/retrieval/analysis/peer_comparison_v2.py` — self-test uses only one pair from the old company subset.
16. `src/retrieval/diagnose_synthesis.py` — diagnostic prompt still omits the target citation format.
17. `src/generation/test_minimal_llm.py` — diagnostic prompt does not enforce the target citation format.
18. `src/generation/test_ultra_minimal.py` — diagnostic prompt does not enforce the target citation format.

## Files confirmed clean
- `src/generation/__init__.py`
- `src/generation/debug_live.py`
- `src/generation/output_formatter.py`
- `src/generation/query_system.py`
- `src/generation/system_utils.py`
- `src/retrieval/analysis/__init__.py`
- `src/retrieval/analysis/screening.py`
