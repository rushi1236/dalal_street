"""
Diagnose why synthesis is timing out
"""
import sys
import time
sys.path.insert(0, '/home/rushi/dalal_street/rag/src/generation')
sys.path.insert(0, '/home/rushi/dalal_street/rag/src/retrieval/analysis')

from config import get_config
from llm_client import LLMClient
from prompts import PromptBuilder

print("="*80)
print("SYNTHESIS TIMEOUT DIAGNOSTIC")
print("="*80)

# Test 1: Can Ollama respond to a simple prompt?
print("\n1. Testing Ollama with minimal prompt...")
client = LLMClient()
try:
    start = time.time()
    response = client.call_qwen(
        "You are a helpful assistant.",
        "Say 'hello' in one word.",
        query_type="financial_analysis"
    )
    elapsed = time.time() - start
    print(f"   ✓ Ollama responded in {elapsed:.1f}s")
    print(f"   Response: {response[:100]}")
except Exception as e:
    print(f"   ✗ Ollama failed: {e}")
    sys.exit(1)

# Test 2: Build actual system prompt
print("\n2. Building actual system prompt...")
try:
    system_prompt = PromptBuilder.build_system_prompt_v3()
    print(f"   System prompt length: {len(system_prompt)} chars")
    print(f"   First 200 chars: {system_prompt[:200]}")
except Exception as e:
    print(f"   ✗ Failed: {e}")

# Test 3: Build actual output schema
print("\n3. Building output schema for financial_analysis...")
try:
    schema = PromptBuilder.get_output_schema("financial_analysis")
    print(f"   Schema length: {len(schema)} chars")
    print(f"   Schema preview: {schema[:300]}")
except Exception as e:
    print(f"   ✗ Failed: {e}")

# Test 4: Build full user prompt with sample chunks
print("\n4. Building user prompt with sample chunks...")
sample_chunks = [
    {
        "company": "Asian_Paints",
        "year": "FY25",
        "section": "corporate_overview",
        "score": 0.89,
        "text": "Revenue grew 5% to Rs.34,478 Cr. PAT margin compressed to 10.8% from 15.4% due to raw material inflation."
    }
]

try:
    user_prompt = PromptBuilder.build_user_prompt(
        sample_chunks,
        "Why did Asian Paints' margins compress in FY25?",
        schema,
        "financial_analysis"
    )
    print(f"   User prompt length: {len(user_prompt)} chars")
    print(f"   First 300 chars: {user_prompt[:300]}")
except Exception as e:
    print(f"   ✗ Failed: {e}")

# Test 5: Calculate total prompt size
total = len(system_prompt) + len(user_prompt)
config = get_config()
timeout = config.dynamic_timeout(total, "financial_analysis")
print(f"\n5. Total prompt analysis:")
print(f"   System: {len(system_prompt):,} chars")
print(f"   User:   {len(user_prompt):,} chars")
print(f"   Total:  {total:,} chars")
print(f"   Dynamic timeout: {timeout}s")

# Test 6: Test with actual system + user prompt (WARNING: may timeout)
print(f"\n6. Testing ACTUAL prompt (timeout: {timeout}s)...")
print("   WARNING: This may take several minutes...")

start = time.time()
try:
    response = client.call_qwen(
        system_prompt,
        user_prompt,
        query_type="financial_analysis",
        prompt_length=total
    )
    elapsed = time.time() - start
    print(f"   ✓ SUCCESS in {elapsed:.1f}s")
    print(f"   Response length: {len(response)} chars")
    print(f"   First 300 chars: {response[:300]}")
except TimeoutError:
    elapsed = time.time() - start
    print(f"   ✗ TIMEOUT after {elapsed:.1f}s")
    print(f"   The model is genuinely too slow for this prompt")
except Exception as e:
    elapsed = time.time() - start
    print(f"   ✗ ERROR after {elapsed:.1f}s: {e}")

print("\n" + "="*80)
print("DIAGNOSTIC COMPLETE")
print("="*80)

# Recommendations
print("\nRECOMMENDATIONS:")
if total > 20000:
    print("  ⚠️  Prompt is VERY large (>20K chars)")
    print("     Consider reducing chunk count or simplifying system prompt")
if timeout > 600:
    print("  ⚠️  Timeout >600s suggests prompt is too complex")
    print("     Try: reduce chunks from 8 to 4, simplify output schema")

print("\nDEBUG INFO:")
print(f"  Model: {config.primary_model}")
print(f"  Ollama URL: {config.ollama_url}")
print(f"  Hardware: Check CPU/RAM usage during synthesis")
