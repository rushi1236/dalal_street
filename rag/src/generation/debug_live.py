"""
Live debugging - run this to see exactly what's happening
"""
import sys
sys.path.insert(0, '/home/rushi/dalal_street/rag/src/generation')
sys.path.insert(0, '/home/rushi/dalal_street/rag/src/retrieval/analysis')

print("="*70)
print("LIVE DEBUG - Asian Paints Tier Issue")
print("="*70)

# 1. Check which tier_analysis.py is loaded
import tier_analysis
print(f"\n1. tier_analysis.py loaded from:")
print(f"   {tier_analysis.__file__}")

# 2. Read the actual file to see line 144
with open(tier_analysis.__file__, 'r') as f:
    lines = f.readlines()
    print(f"\n2. Line 144 (the guard condition):")
    print(f"   {lines[143].strip()}")  # line 144 is index 143

# 3. Read _enrich_from_tier_file function
start = None
for i, line in enumerate(lines):
    if 'def _enrich_from_tier_file' in line:
        start = i
        break

if start:
    print(f"\n3. _enrich_from_tier_file function (lines {start+1}-{start+20}):")
    for i in range(start, min(start+20, len(lines))):
        print(f"   {i+1:4d} {lines[i].rstrip()}")

# 4. Check the tier JSON file
import json
tier_file = '/home/rushi/dalal_street/rag/data/processed/tier_classifications/Asian_Paints_tier_analysis.json'
try:
    with open(tier_file, 'r') as f:
        tier_data = json.load(f)
    print(f"\n4. Asian_Paints tier JSON file:")
    print(f"   suggested_tier: {tier_data.get('suggested_tier')}")
    print(f"   expected_tier:  {tier_data.get('expected_tier')}")  
    print(f"   confidence:     {tier_data.get('confidence')}")
    print(f"   Has tier_checklist key: {'tier_checklist' in tier_data}")
except Exception as e:
    print(f"\n4. ERROR reading tier JSON: {e}")

# 5. Test the actual module
from tier_analysis import TierAnalysisModule
module = TierAnalysisModule()
result = module.get_tier_context("Asian_Paints")

print(f"\n5. Live module output:")
print(f"   suggested_tier: {result.get('suggested_tier')}")
print(f"   confidence:     {result.get('confidence')}")

# 6. Check config timeout
from config import get_config
config = get_config()
print(f"\n6. Timeout config:")
print(f"   medium: {config.llm_timeout['medium']}")
print(f"   max:    {config.llm_timeout['max']}")

# Test dynamic_timeout
test_prompt_length = 10000
timeout = config.dynamic_timeout(test_prompt_length, "financial_analysis")
print(f"\n7. Dynamic timeout test:")
print(f"   Prompt length: {test_prompt_length}")
print(f"   Calculated timeout: {timeout}s")

print("\n" + "="*70)
