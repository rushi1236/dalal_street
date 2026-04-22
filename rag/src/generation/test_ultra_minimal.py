"""
Ultra minimal test - simplest possible system prompt
"""
import sys
import time
sys.path.insert(0, '/home/rushi/dalal_street/rag/src/generation')

from llm_client import LLMClient

print("="*80)
print("ULTRA MINIMAL TEST - Absolute simplest prompt")
print("="*80)

client = LLMClient()

# ULTRA minimal system prompt - no framework, no rules
system = "You are a financial analyst. Answer based only on the context provided."

# ULTRA minimal user prompt
user = """Context from annual report:
Asian Paints FY25: PAT margin fell from 15.4% to 10.8% due to raw material cost increases.

Question: Why did margins compress?

Answer in 2 sentences with this JSON format:
{"answer": "Your answer here", "confidence": "HIGH or MEDIUM or LOW"}

Return ONLY the JSON, nothing else:"""

print("\nPrompt:")
print(f"  System: {len(system)} chars")
print(f"  User: {len(user)} chars")
print(f"  Total: {len(system) + len(user)} chars")

print("\nCalling model (timeout: 300s)...")
start = time.time()

try:
    response = client.call_qwen(system, user, query_type="financial_analysis")
    elapsed = time.time() - start
    
    print(f"\n✓ Got response in {elapsed:.1f}s")
    print(f"Response length: {len(response)} chars")
    print(f"\nRaw response:")
    print(response)
    print("\n" + "="*80)
    
    # Try to parse as JSON
    import json
    try:
        parsed = json.loads(response)
        print("✓ Valid JSON!")
        print(f"  answer: {parsed.get('answer', 'N/A')[:100]}")
        print(f"  confidence: {parsed.get('confidence', 'N/A')}")
    except:
        print("✗ Not valid JSON - but at least got a response")
        
except TimeoutError:
    elapsed = time.time() - start
    print(f"\n✗ TIMEOUT after {elapsed:.1f}s")
except Exception as e:
    elapsed = time.time() - start
    print(f"\n✗ ERROR after {elapsed:.1f}s: {e}")

print("\n" + "="*80)
