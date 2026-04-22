"""
Live diagnostics -- runs on YOUR machine to show exactly what's failing.
Usage: python diagnose.py
"""
import sys, json, re, requests
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "generation")
                if (Path(__file__).parent.parent.parent / "generation").exists()
                else ".")

OLLAMA = "http://localhost:11434"
MODEL  = "dalal-street-llm"

def hdr(s): print(f"\n{'='*60}\n{s}\n{'='*60}")
def ok(s):  print(f"  [OK  ] {s}")
def fail(s):print(f"  [FAIL] {s}")
def info(s):print(f"  [INFO] {s}")

# ── 1. Ollama reachable? ──────────────────────────────────────────────────────
hdr("1. OLLAMA CONNECTIVITY")
try:
    r = requests.get(f"{OLLAMA}/api/tags", timeout=5)
    models = [m["name"] for m in r.json().get("models", [])]
    ok(f"Ollama running  -- models: {models}")
    if MODEL not in models and not any(MODEL.split(":")[0] in m for m in models):
        fail(f"{MODEL} NOT found -- run: ollama pull {MODEL}")
    else:
        ok(f"{MODEL} available")
except Exception as e:
    fail(f"Cannot reach Ollama at {OLLAMA}: {e}")
    print("  Run: ollama serve")

# ── 2. Raw classifier output ──────────────────────────────────────────────────
hdr("2. CLASSIFIER RAW OUTPUT (no_think test)")
CLASSIFIER_PROMPT = """/no_think
You are a query classifier. Return ONLY valid JSON:
{"query_type": "factual_lookup", "confidence": 0.9, "companies": ["Asian_Paints"]}"""

try:
    r = requests.post(f"{OLLAMA}/api/chat", json={
        "model": MODEL,
        "messages": [
            {"role": "system", "content": CLASSIFIER_PROMPT},
            {"role": "user", "content": "Classify: What is Asian Paints ROCE in FY25? /no_think"}
        ],
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 600}
    }, timeout=120)
    raw = r.json()["message"]["content"]
    print(f"  RAW OUTPUT ({len(raw)} chars):")
    print(f"  {raw[:300]!r}")
    
    # Try parse
    try:
        result = json.loads(raw.strip())
        ok(f"Direct JSON parse OK: {result}")
    except Exception as e:
        info(f"Direct parse failed: {e}")
        # Try strip think
        stripped = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()
        stripped = re.sub(r'```json\s*', '', stripped)
        stripped = re.sub(r'```\s*', '', stripped).strip()
        print(f"  AFTER STRIP ({len(stripped)} chars): {stripped[:200]!r}")
        try:
            result = json.loads(stripped)
            ok(f"After strip parse OK: {result}")
        except Exception as e2:
            fail(f"Still fails after strip: {e2}")
            # Try brace extract
            start, end = stripped.find('{'), stripped.rfind('}')
            if start != -1 and end != -1:
                chunk = stripped[start:end+1]
                try:
                    result = json.loads(chunk)
                    ok(f"Brace extract OK: {result}")
                except Exception as e3:
                    fail(f"Brace extract failed: {e3}")
                    # comma repair
                    fixed = re.sub(r'([0-9.]+|"[^"]*"|\]|true|false)\s+("\w)', r'\1, \2', chunk)
                    try:
                        result = json.loads(fixed)
                        ok(f"Comma repair OK: {result}")
                    except Exception as e4:
                        fail(f"All strategies failed. Raw JSON chunk: {chunk!r}")
except Exception as e:
    fail(f"LLM call failed: {e}")

# ── 3. Embedding test ─────────────────────────────────────────────────────────
hdr("3. EMBEDDING (nomic-embed-text)")
try:
    r = requests.post(f"{OLLAMA}/api/embeddings", json={
        "model": "nomic-embed-text",
        "prompt": "test query"
    }, timeout=30)
    if r.status_code == 200:
        vec = r.json()["embedding"]
        ok(f"Embedding OK -- dimension: {len(vec)}")
    else:
        fail(f"Embedding HTTP {r.status_code}: {r.text[:100]}")
except Exception as e:
    fail(f"Embedding failed: {e}")
    info("Run: ollama pull nomic-embed-text")

# ── 4. ChromaDB ───────────────────────────────────────────────────────────────
hdr("4. CHROMADB")
CHROMA_PATH = Path("/home/rushi/dalal_street/rag/data/processed/embeddings/six_new/chroma_db")
try:
    import chromadb
    from chromadb.config import Settings
    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH),
        settings=Settings(anonymized_telemetry=False)
    )
    colls = client.list_collections()
    ok(f"ChromaDB connected -- collections: {[c.name for c in colls]}")
    for coll in colls:
        c = client.get_collection(coll.name)
        count = c.count()
        info(f"  {coll.name}: {count} chunks")
except Exception as e:
    fail(f"ChromaDB failed: {e}")

# ── 5. Financial analysis module path ─────────────────────────────────────────
hdr("5. WHICH financial_analysis.py IS BEING LOADED?")
try:
    import financial_analysis
    path = Path(financial_analysis.__file__)
    info(f"Loaded from: {path}")
    # Check if it has extra_context param
    src = path.read_text()
    if "extra_context" in src:
        ok("Has extra_context (updated version)")
    else:
        fail("Missing extra_context -- OLD version still in place!")
    if "_query_chromadb" in src:
        ok("Has _query_chromadb method")
    else:
        fail("Missing _query_chromadb!")
except Exception as e:
    fail(f"Cannot import financial_analysis: {e}")

# ── 6. Synthesis call test ─────────────────────────────────────────────────────
hdr("6. SYNTHESIS (1-chunk test, no ChromaDB)")
try:
    import synthesis
    info(f"synthesis.py loaded from: {synthesis.__file__}")
    result = synthesis.synthesize(
        query="What is Asian Paints ROCE?",
        query_type="factual_lookup",
        chunks=[{
            "company": "Asian_Paints",
            "year": "FY25",
            "section": "test",
            "score": 1.0,
            "text": "Asian Paints ROCE in FY25 was 23.98%."
        }]
    )
    if result.get("error"):
        fail(f"Synthesis error: {result['error']} -- {result.get('answer','')[:100]}")
    elif result.get("answer"):
        ok(f"Synthesis answer: {result['answer'][:100]}")
    else:
        fail(f"No answer key: {list(result.keys())}")
except Exception as e:
    import traceback
    fail(f"Synthesis exception: {e}")
    traceback.print_exc()

print("\n" + "="*60)
print("DONE -- share this output to diagnose issues")
print("="*60)
