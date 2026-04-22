"""
Minimal test - bypass all the synthesis complexity
Just test if LLM can answer a basic RAG query
"""
import sys
import time
sys.path.insert(0, '/home/rushi/dalal_street/rag/src/generation')

from llm_client import LLMClient

print("="*80)
print("MINIMAL LLM TEST - No fancy prompts, just basic RAG")
print("="*80)

client = LLMClient()

# Minimal system prompt
system = "You are a financial analyst. Answer based only on the provided context."

# Minimal user prompt with context
user = """Context:
Asian Paints FY25: Revenue Rs.34,478 Cr. PAT margin 10.8% (vs 15.4% in FY24). Raw material costs increased significantly.

Question: Why did margins compress in FY25?

Answer in 2-3 sentences:"""

print("\nPrompt size:")
print(f"  System: {len(system)} chars")
print(f"  User:   {len(user)} chars")
print(f"  Total:  {len(system) + len(user)} chars")

print("\nSending to LLM (timeout: 120s)...")
start = time.time()

try:
    response = client.call_qwen(system, user, query_type="financial_analysis")
    elapsed = time.time() - start
    
    print(f"\n✓ SUCCESS in {elapsed:.1f}s")
    print(f"\nResponse:")
    print(response)
    
    if elapsed < 60:
        print(f"\n✓✓ Model is FAST (<60s)")
        print("   Problem is in YOUR complex prompts, not the model")
    elif elapsed < 300:
        print(f"\n⚠️  Model is OK but slow ({elapsed:.1f}s)")
        print("   Complex prompts will timeout")
    else:
        print(f"\n✗ Model is VERY slow ({elapsed:.1f}s)")
        print("   Even minimal prompts take too long")
        
except TimeoutError:
    elapsed = time.time() - start
    print(f"\n✗ TIMEOUT after {elapsed:.1f}s")
    print("   Even minimal prompt times out - model or hardware issue")
except Exception as e:
    elapsed = time.time() - start
    print(f"\n✗ ERROR after {elapsed:.1f}s: {e}")

print("\n" + "="*80)
