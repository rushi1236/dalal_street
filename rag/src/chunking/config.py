"""
Configuration Module - Centralized Paths and Constants

Single source of truth for:
- All data paths
- Model names and Ollama settings
- Metric name aliases (fixes "metric not found" errors)
- Timeouts
- ChromaDB collection names
"""

from pathlib import Path
import os


class Config:
    """Centralized configuration for all paths and constants"""

    def __init__(self):
        # -----------------------------------------------------------------------
        # PROJECT ROOT (manual override - auto-detection was unreliable)
        # -----------------------------------------------------------------------
        self.project_root = Path("/home/rushi/dalal_street/rag")

        # -----------------------------------------------------------------------
        # DATA PATHS
        # -----------------------------------------------------------------------
        self.data_root = self.project_root / "data"
        self.data_processed = self.data_root / "processed"

        self.structured_data_path = self.data_processed / "structured"
        self.tier_data_path = self.data_processed / "tier_classifications"
        self.embeddings_path = self.data_processed / "embeddings"
        self.chroma_db_path = self.embeddings_path / "chroma_db"
        self.chunks_path = self.data_processed / "chunks"

        # -----------------------------------------------------------------------
        # OLLAMA SETTINGS
        # -----------------------------------------------------------------------
        self.ollama_url = "http://localhost:11434"
        self.primary_model = "qwen3:4b"
        self.embedding_model = "nomic-embed-text"

        # Timeout in seconds
        # 300s because dual-core laptop — Qwen3:4B needs time for synthesis queries
        # factual_lookup and screening never use LLM so timeout is irrelevant for them
        self.llm_timeout = 300
        self.embed_timeout = 30   # Embedding is fast even on weak hardware

        # -----------------------------------------------------------------------
        # CHROMADB COLLECTION NAMES
        # -----------------------------------------------------------------------
        self.collections = {
            "corporate_overview": "corporate_overview",   # HIGH priority
            "operational_mda": "operational_mda",         # MEDIUM priority
            # "notes_to_financials": "notes_to_financials"  # Phase 2
        }

        # Default retrieval params per collection (matches embedding.yaml spec)
        self.retrieval_params = {
            "corporate_overview": {
                "n_results": 5,
                "similarity_threshold": 0.60
            },
            "operational_mda": {
                "n_results": 10,
                "similarity_threshold": 0.65
            }
        }

        # -----------------------------------------------------------------------
        # METRIC ALIASES
        # Root cause of "metric not found" errors:
        # Modules were looking for "ROE", "Revenue", "PAT" (user-facing names)
        # but structured JSONs store keys as "roe", "revenue", "pat" (lowercase)
        # This dict normalizes any incoming metric name to its JSON key
        # -----------------------------------------------------------------------
        self.metric_aliases = {
            # Return metrics
            "ROE": "roe",
            "ROCE": "roce",

            # P&L
            "Revenue": "revenue",
            "PAT": "pat",
            "Operating Profit": "operating_profit",
            "EBITDA": "ebitda",

            # Margins
            "PAT Margin": "pat_margin",
            "Operating Margin": "operating_margin",
            "EBITDA Margin": "ebitda_margin",

            # Cash flow
            "CFO": "cfo",
            "FCF": "fcf",
            "Capex": "capex",

            # Balance sheet
            "Total Assets": "total_assets",
            "Total Equity": "total_equity",
            "Debt": "total_debt",
            "Total Debt": "total_debt",
            "Debt to Equity": "debt_to_equity",

            # Growth
            "Revenue CAGR": "revenue_cagr",
            "PAT CAGR": "pat_cagr",

            # Market data
            "Market Cap": "market_cap",
            "Current Price": "current_price",
            "Face Value": "face_value",

            # Tier
            "Tier": "suggested_tier",
            "Suggested Tier": "suggested_tier",
            "Expected Tier": "expected_tier",
            "Confidence": "confidence",
        }

        # -----------------------------------------------------------------------
        # VALID YEARS
        # -----------------------------------------------------------------------
        self.valid_years = ["fy23", "fy24", "fy25"]
        self.default_year = "fy25"   # Most recent year used when year not specified

        # -----------------------------------------------------------------------
        # VALID COMPANIES (canonical names matching directory names)
        # -----------------------------------------------------------------------
        self.valid_companies = [
            "Asian_Paints",
            "Bajaj_Finance",
            "Dixon_Technologies",
            "Titan_Company",
            "Zomato"
        ]

        # Human-readable display names → canonical directory names
        self.company_aliases = {
            # Asian Paints
            "Asian Paints": "Asian_Paints",
            "AsianPaints": "Asian_Paints",
            "asian paints": "Asian_Paints",
            "ASIAN PAINTS": "Asian_Paints",

            # Bajaj Finance
            "Bajaj Finance": "Bajaj_Finance",
            "BajajFinance": "Bajaj_Finance",
            "bajaj finance": "Bajaj_Finance",
            "BAJAJ FINANCE": "Bajaj_Finance",
            "Bajaj": "Bajaj_Finance",

            # Dixon Technologies
            "Dixon Technologies": "Dixon_Technologies",
            "Dixon": "Dixon_Technologies",
            "dixon": "Dixon_Technologies",
            "DIXON": "Dixon_Technologies",
            "Dixon Tech": "Dixon_Technologies",

            # Titan Company
            "Titan Company": "Titan_Company",
            "Titan": "Titan_Company",
            "titan": "Titan_Company",
            "TITAN": "Titan_Company",

            # Zomato
            "Zomato": "Zomato",
            "zomato": "Zomato",
            "ZOMATO": "Zomato",
        }

        # -----------------------------------------------------------------------
        # QUERY TYPES
        # -----------------------------------------------------------------------
        self.query_types = [
            "factual_lookup",
            "financial_analysis",
            "peer_comparison",
            "company_deep_dive",
            "screening",
            "decision_making",
            "tier_analysis",
            "exploratory",
            "thesis_generation"
        ]

        # Query types that NEVER call the LLM (pure data operations)
        self.no_llm_query_types = ["factual_lookup", "screening"]

        # -----------------------------------------------------------------------
        # VALIDATE PATHS ON INIT
        # -----------------------------------------------------------------------
        self._validate_paths()

    # ---------------------------------------------------------------------------
    # PATH VALIDATION
    # ---------------------------------------------------------------------------
    def _validate_paths(self):
        """Validate that key paths exist on init"""
        warnings = []

        if not self.data_root.exists():
            warnings.append(f"data directory not found: {self.data_root}")
        if not self.structured_data_path.exists():
            warnings.append(f"structured data not found: {self.structured_data_path}")
        if not self.tier_data_path.exists():
            warnings.append(f"tier data not found: {self.tier_data_path}")
        if not self.chroma_db_path.exists():
            warnings.append(f"ChromaDB not found: {self.chroma_db_path}")

        for w in warnings:
            print(f"⚠️  WARNING: {w}")

    # ---------------------------------------------------------------------------
    # METRIC RESOLUTION (fixes "metric not found" errors)
    # ---------------------------------------------------------------------------
    def resolve_metric(self, metric_name: str) -> str:
        """
        Resolve a user-facing metric name to its JSON key.

        Example:
            resolve_metric("ROE")      → "roe"
            resolve_metric("Revenue")  → "revenue"
            resolve_metric("roe")      → "roe"  (already lowercase, pass-through)

        Usage in factual_lookup.py:
            json_key = config.resolve_metric(user_metric)
            value = fy_data.get(json_key)
        """
        # Already a valid key (lowercase)
        if metric_name in self.metric_aliases.values():
            return metric_name

        # Look up alias
        if metric_name in self.metric_aliases:
            return self.metric_aliases[metric_name]

        # Try case-insensitive match as last resort
        metric_lower = metric_name.lower()
        for alias, key in self.metric_aliases.items():
            if alias.lower() == metric_lower:
                return key

        # Return lowercase version (may still fail but is a better guess than raw)
        return metric_name.lower()

    # ---------------------------------------------------------------------------
    # COMPANY RESOLUTION
    # ---------------------------------------------------------------------------
    def resolve_company(self, company_name: str) -> str:
        """
        Resolve any company name variant to canonical directory name.

        Example:
            resolve_company("Asian Paints")  → "Asian_Paints"
            resolve_company("Titan")         → "Titan_Company"
            resolve_company("Asian_Paints")  → "Asian_Paints"  (pass-through)
        """
        if company_name in self.valid_companies:
            return company_name

        if company_name in self.company_aliases:
            return self.company_aliases[company_name]

        # Try case-insensitive
        for alias, canonical in self.company_aliases.items():
            if alias.lower() == company_name.lower():
                return canonical

        return company_name  # Return as-is, module will handle missing data

    # ---------------------------------------------------------------------------
    # CHROMADB CLIENT
    # ---------------------------------------------------------------------------
    def get_chroma_client(self):
        """Get ChromaDB persistent client"""
        import chromadb
        from chromadb.config import Settings

        return chromadb.PersistentClient(
            path=str(self.chroma_db_path),
            settings=Settings(anonymized_telemetry=False)
        )

    # ---------------------------------------------------------------------------
    # STRUCTURED DATA LOADER
    # ---------------------------------------------------------------------------
    def get_structured_data(self, company: str, year: str) -> dict:
        """
        Load structured JSON for a company/year combination.

        Returns the full FY JSON dict, or empty dict if not found.

        Usage in modules:
            data = config.get_structured_data("Asian_Paints", "FY25")
            roe = data.get("roe")
        """
        import json

        canonical_company = self.resolve_company(company)
        year_lower = year.lower()

        file_path = self.structured_data_path / canonical_company / f"{year_lower}.json"

        if not file_path.exists():
            print(f"⚠️  Structured data not found: {file_path}")
            return {}

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"⚠️  Error loading {file_path}: {e}")
            return {}

    def get_tier_data(self, company: str) -> dict:
        """
        Load tier classification JSON for a company.

        Returns tier analysis dict, or empty dict if not found.
        """
        import json

        canonical_company = self.resolve_company(company)
        file_path = self.tier_data_path / f"{canonical_company}_tier_analysis.json"

        if not file_path.exists():
            print(f"⚠️  Tier data not found: {file_path}")
            return {}

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"⚠️  Error loading {file_path}: {e}")
            return {}

    # ---------------------------------------------------------------------------
    # DEBUG PRINT
    # ---------------------------------------------------------------------------
    def print_config(self):
        """Print current configuration for debugging"""
        print("=" * 70)
        print("CONFIGURATION")
        print("=" * 70)
        print(f"Project Root:      {self.project_root}")
        print(f"Structured Data:   {self.structured_data_path}")
        print(f"Tier Data:         {self.tier_data_path}")
        print(f"ChromaDB:          {self.chroma_db_path}")
        print(f"Ollama URL:        {self.ollama_url}")
        print(f"Primary Model:     {self.primary_model}")
        print(f"LLM Timeout:       {self.llm_timeout}s")
        print("=" * 70)
        print("PATH STATUS:")
        print(f"  {'✅' if self.data_root.exists() else '❌'} data root")
        print(f"  {'✅' if self.structured_data_path.exists() else '❌'} structured data")
        print(f"  {'✅' if self.tier_data_path.exists() else '❌'} tier data")
        print(f"  {'✅' if self.chroma_db_path.exists() else '❌'} ChromaDB")
        print()


# -----------------------------------------------------------------------
# SINGLETON
# -----------------------------------------------------------------------
_config = None

def get_config() -> Config:
    """Get configuration singleton — import this everywhere"""
    global _config
    if _config is None:
        _config = Config()
    return _config


# -----------------------------------------------------------------------
# CONVENIENCE FUNCTIONS (backward compatible with existing imports)
# -----------------------------------------------------------------------
def get_structured_data_path() -> Path:
    return get_config().structured_data_path

def get_tier_data_path() -> Path:
    return get_config().tier_data_path

def get_chroma_db_path() -> Path:
    return get_config().chroma_db_path

def get_chroma_client():
    return get_config().get_chroma_client()

def resolve_metric(metric_name: str) -> str:
    return get_config().resolve_metric(metric_name)

def resolve_company(company_name: str) -> str:
    return get_config().resolve_company(company_name)


if __name__ == "__main__":
    import json

    config = get_config()
    config.print_config()

    # Test metric resolution
    print("METRIC RESOLUTION TEST:")
    test_metrics = ["ROE", "Revenue", "PAT Margin", "Debt", "roe", "revenue"]
    for m in test_metrics:
        print(f"  {m:20s} → {config.resolve_metric(m)}")
    print()

    # Test company resolution
    print("COMPANY RESOLUTION TEST:")
    test_companies = ["Asian Paints", "Titan", "Dixon", "Bajaj", "Zomato"]
    for c in test_companies:
        print(f"  {c:20s} → {config.resolve_company(c)}")
    print()

    # Test structured data load + show actual structure
    print("STRUCTURED DATA LOAD TEST:")
    data = config.get_structured_data("Asian_Paints", "fy25")
    if data:
        print(f"  ✅ fy25.json loaded — {len(data)} top-level keys")
        print(f"  Top-level keys: {list(data.keys())}")
        print()

        # Try flat access first
        roe_flat = data.get("roe")
        rev_flat = data.get("revenue")
        print(f"  Flat access — roe: {roe_flat}, revenue: {rev_flat}")

        # Hunt recursively for roe and revenue
        def find_key(d, target, path="root"):
            results = []
            if isinstance(d, dict):
                for k, v in d.items():
                    p = f"{path}.{k}"
                    if k == target:
                        results.append((p, v))
                    elif isinstance(v, (dict, list)):
                        results.extend(find_key(v, target, p))
            elif isinstance(d, list):
                for i, item in enumerate(d):
                    results.extend(find_key(item, target, f"{path}[{i}]"))
            return results

        print()
        print("  Recursive search results:")
        for metric in ["roe", "roce", "revenue", "pat", "cfo", "fcf"]:
            hits = find_key(data, metric)
            if hits:
                for path, val in hits[:1]:
                    print(f"  ✅ '{metric}' → {path} = {val}")
            else:
                print(f"  ❌ '{metric}' not found anywhere")
    else:
        print("  ❌ Load failed")
    print()

    # Test tier data load + show yoy
    print("TIER DATA LOAD TEST:")
    tier = config.get_tier_data("Asian_Paints")
    if tier:
        print(f"  ✅ tier_analysis.json loaded — {len(tier)} top-level keys")
        print(f"  Top-level keys: {list(tier.keys())}")

        def find_key(d, target, path="root"):
            results = []
            if isinstance(d, dict):
                for k, v in d.items():
                    p = f"{path}.{k}"
                    if k == target:
                        results.append((p, v))
                    elif isinstance(v, (dict, list)):
                        results.extend(find_key(v, target, p))
            elif isinstance(d, list):
                for i, item in enumerate(d):
                    results.extend(find_key(item, target, f"{path}[{i}]"))
            return results

        # Find yoy
        yoy_hits = find_key(tier, "yoy")
        if yoy_hits:
            path, val = yoy_hits[0]
            print(f"  ✅ 'yoy' at: {path}")
            if isinstance(val, dict):
                for k, v in val.items():
                    print(f"       {k}: {v}")

        # Find suggested_tier
        tier_hits = find_key(tier, "suggested_tier")
        if tier_hits:
            print(f"  ✅ suggested_tier at: {tier_hits[0][0]} = {tier_hits[0][1]}")

        # Show metrics_summary.fy25 if exists
        ms = tier.get("metrics_summary", {})
        if ms:
            print(f"  metrics_summary keys: {list(ms.keys())}")
            fy25 = ms.get("fy25", {})
            if fy25:
                print(f"  metrics_summary.fy25 (first 8 keys):")
                for k, v in list(fy25.items())[:8]:
                    print(f"    {k}: {v}")
    else:
        print("  ❌ Load failed")
    print()

    # Test ChromaDB
    print("CHROMADB TEST:")
    try:
        client = get_chroma_client()
        collections = client.list_collections()
        print(f"  ✅ Connected — {len(collections)} collections")
        for c in collections:
            print(f"     {c.name}: {c.count()} chunks")
    except Exception as e:
        print(f"  ❌ Failed: {e}")