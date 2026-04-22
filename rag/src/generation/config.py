"""
Configuration Module - updated for dalal-street-llm
"""

from pathlib import Path


class Config:

    def __init__(self):
        # PROJECT ROOT
        self.project_root = Path("/home/rushi/dalal_street/rag")

        # DATA PATHS
        self.data_root = self.project_root / "data"
        self.data_processed = self.data_root / "processed"
        self.structured_data_path = self.data_processed / "structured"
        self.tier_data_path = self.data_processed / "tier_classifications"
        self.embeddings_path = self.data_processed / "embeddings"
        self.chroma_db_path = self.embeddings_path / "six_new" / "chroma_db"
        self.chunks_path = self.data_processed / "chunks"

        # OLLAMA - UPDATED MODEL
        self.ollama_url = "http://localhost:11434"
        self.primary_model = "dalal-street-llm"
        self.embedding_model = "nomic-embed-text"

        # TIERED TIMEOUTS — dual-core laptop, do NOT reduce
        self.llm_timeout = {
            "min":    300,   # factual_lookup, screening      (no LLM, base value)
            "medium": 700,   # financial_analysis, tier_analysis, decision_making, peer_comparison
            "max":    900    # Phase 2 reserved
        }
        self.embed_timeout = 30  # Embedding is fast — keep as is

        # CHROMADB
        self.collections = {
            "corporate_overview": "corporate_overview",
            "operational_mda":    "operational_mda",
        }
        self.retrieval_params = {
            "corporate_overview": {"n_results": 5,  "similarity_threshold": 0.60},
            "operational_mda":    {"n_results": 10, "similarity_threshold": 0.65}
        }

        # QUERY TYPES — 6 active modules
        self.query_types = [
            "factual_lookup",
            "financial_analysis",
            "tier_analysis",
            "decision_making",
            "screening",
            "peer_comparison",
        ]
        self.no_llm_query_types = ["factual_lookup", "screening"]

        # METRIC ALIASES -- user-facing name -> JSON key
        self.metric_aliases = {
            "ROE": "roe", "ROCE": "roce",
            "Revenue": "revenue", "Sales": "revenue",
            "PAT": "pat", "Net Profit": "pat", "Profit After Tax": "pat",
            "EBIT": "ebit", "Operating Profit": "ebit",
            "EBITDA": "ebitda",
            "PAT Margin": "pat_margin", "Net Margin": "pat_margin",
            "Gross Margin": "gross_margin",
            "Operating Margin": "operating_margin",
            "EBITDA Margin": "ebitda_margin",
            "CFO": "cfo", "Operating Cash Flow": "cfo",
            "FCF": "fcf", "Free Cash Flow": "fcf",
            "Capex": "capex", "Capital Expenditure": "capex",
            "Capex % Revenue": "capex_pct_revenue",
            "Total Assets": "total_assets",
            "Total Equity": "total_equity",
            "Debt": "total_debt", "Total Debt": "total_debt",
            "Debt to Equity": "debt_to_equity", "D/E": "debt_to_equity",
            "Working Capital": "working_capital",
            "Trade Receivables": "trade_receivables",
            "Trade Payables": "trade_payables",
            "Revenue CAGR": "revenue_cagr_3y", "Revenue CAGR 3Y": "revenue_cagr_3y",
            "PAT CAGR": "pat_cagr_3y",         "PAT CAGR 3Y": "pat_cagr_3y",
            "Market Cap": "market_cap", "Current Price": "current_price",
            "Face Value": "face_value",
            "Tier": "suggested_tier",
            "Suggested Tier": "suggested_tier", "Expected Tier": "expected_tier",
            "Confidence": "confidence",
            "NBFC": "is_nbfc",
        }

        # VALID YEARS & COMPANIES
        self.valid_years = ["fy22", "fy23", "fy24", "fy25"]
        self.default_year = "fy25"
        self.valid_companies = [
            "Asian_Paints", "Bajaj_Finance", "Berger_Paints",
            "Dixon_Technologies", "HDFC_Bank", "Kalyan_Jewellers",
            "Marico", "Pidilite", "Polycab", "Titan_Company", "Zomato"
        ]

        # COMPANY ALIASES — any variant → canonical directory name
        self.company_aliases = {
            "Asian Paints": "Asian_Paints", "AsianPaints": "Asian_Paints",
            "asian paints": "Asian_Paints", "ASIAN PAINTS": "Asian_Paints",
            "asian": "Asian_Paints",
            "Bajaj Finance": "Bajaj_Finance", "BajajFinance": "Bajaj_Finance",
            "bajaj finance": "Bajaj_Finance", "BAJAJ FINANCE": "Bajaj_Finance",
            "Bajaj": "Bajaj_Finance",
            "Berger Paints": "Berger_Paints", "BergerPaints": "Berger_Paints",
            "berger paints": "Berger_Paints", "BERGER PAINTS": "Berger_Paints",
            "berger": "Berger_Paints",
            "Dixon Technologies": "Dixon_Technologies", "Dixon": "Dixon_Technologies",
            "dixon": "Dixon_Technologies", "DIXON": "Dixon_Technologies",
            "Dixon Tech": "Dixon_Technologies",
            "HDFC Bank": "HDFC_Bank", "HDFCBank": "HDFC_Bank",
            "hdfc bank": "HDFC_Bank", "HDFC BANK": "HDFC_Bank",
            "hdfc": "HDFC_Bank",
            "Kalyan Jewellers": "Kalyan_Jewellers", "KalyanJewellers": "Kalyan_Jewellers",
            "kalyan jewellers": "Kalyan_Jewellers", "KALYAN JEWELLERS": "Kalyan_Jewellers",
            "kalyan": "Kalyan_Jewellers",
            "Marico": "Marico", "marico": "Marico", "MARICO": "Marico",
            "Pidilite": "Pidilite", "pidilite": "Pidilite", "PIDILITE": "Pidilite",
            "Polycab": "Polycab", "polycab": "Polycab", "POLYCAB": "Polycab",
            "Titan Company": "Titan_Company", "Titan": "Titan_Company",
            "titan": "Titan_Company", "TITAN": "Titan_Company",
            "Zomato": "Zomato", "zomato": "Zomato", "ZOMATO": "Zomato",
        }

        self._validate_paths()

    def _validate_paths(self):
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

    def embed_query(self, text: str) -> list:
        """
        Embed a query string using nomic-embed-text via Ollama.
        """
        import requests
        response = requests.post(
            f"{self.ollama_url}/api/embeddings",
            json={"model": self.embedding_model, "prompt": text},
            timeout=self.embed_timeout
        )
        if response.status_code != 200:
            raise RuntimeError(f"Embedding failed: {response.status_code} {response.text}")
        return response.json()["embedding"]

    def get_timeout_for_query(self, query_type: str) -> int:
        """Static floor timeout by query type."""
        if query_type in self.no_llm_query_types:
            return self.llm_timeout["min"]
        return self.llm_timeout["medium"]

    def dynamic_timeout(self, prompt_length: int, query_type: str = "") -> int:
        """
        Dynamic timeout based on actual prompt character length.

        Tuned for dalal-street-llm prompt sizes on current local hardware.
        """
        if query_type in self.no_llm_query_types:
            return self.llm_timeout["min"]
        # 10x stronger: 7K→820s, 15K→capped at 900s
        estimated = 120 + (prompt_length // 10)
        return min(max(estimated, self.llm_timeout["medium"]), self.llm_timeout["max"])

    def resolve_metric(self, metric_name: str) -> str:
        if metric_name in self.metric_aliases.values():
            return metric_name
        if metric_name in self.metric_aliases:
            return self.metric_aliases[metric_name]
        for alias, key in self.metric_aliases.items():
            if alias.lower() == metric_name.lower():
                return key
        return metric_name.lower()

    def resolve_company(self, company_name: str) -> str:
        if company_name in self.valid_companies:
            return company_name
        if company_name in self.company_aliases:
            return self.company_aliases[company_name]
        for alias, canonical in self.company_aliases.items():
            if alias.lower() == company_name.lower():
                return canonical
        return company_name

    def get_chroma_client(self):
        import chromadb
        from chromadb.config import Settings
        return chromadb.PersistentClient(
            path=str(self.chroma_db_path),
            settings=Settings(anonymized_telemetry=False)
        )

    def get_structured_data(self, company: str, year: str) -> dict:
        import json
        canonical = self.resolve_company(company)
        path = self.structured_data_path / canonical / f"{year.lower()}.json"
        if not path.exists():
            print(f"⚠️  Not found: {path}")
            return {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"⚠️  Error: {e}")
            return {}

    def get_tier_data(self, company: str) -> dict:
        import json
        canonical = self.resolve_company(company)
        path = self.tier_data_path / f"{canonical}_tier_analysis.json"
        if not path.exists():
            print(f"⚠️  Not found: {path}")
            return {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"⚠️  Error: {e}")
            return {}

    def print_config(self):
        print("=" * 70)
        print("CONFIGURATION")
        print("=" * 70)
        print(f"Project Root:    {self.project_root}")
        print(f"Structured Data: {self.structured_data_path}")
        print(f"Tier Data:       {self.tier_data_path}")
        print(f"ChromaDB:        {self.chroma_db_path}")
        print(f"Ollama URL:      {self.ollama_url}")
        print(f"Primary Model:   DALAL-STREET-LLM (FINE-TUNED PHASE 1.5)")
        print(f"Embed Model:     {self.embedding_model} (768d)")
        print()
        print("TIERED TIMEOUTS:")
        print(f"  min    {self.llm_timeout['min']}s  → factual_lookup, screening")
        print(f"  medium {self.llm_timeout['medium']}s  → financial_analysis, tier_analysis, decision_making, peer_comparison")
        print(f"  max    {self.llm_timeout['max']}s  → Phase 2 reserved")
        print(f"  embed  {self.embed_timeout}s   → embedding")
        print()
        print("ACTIVE MODULES (6):")
        for qt in self.query_types:
            tag = "(no LLM, 300s)" if qt in self.no_llm_query_types else "(LLM, 700s)"
            print(f"  {qt:25s} {tag}")
        print("=" * 70)


# SINGLETON
_config = None

def get_config() -> Config:
    global _config
    if _config is None:
        _config = Config()
    return _config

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
    config = get_config()
    config.print_config()
    print()
    print("Testing embed_query()...")
    try:
        vec = config.embed_query("test query")
        print(f"✅ Embedding OK — dimension: {len(vec)}")
    except Exception as e:
        print(f"❌ Embedding failed: {e}")
