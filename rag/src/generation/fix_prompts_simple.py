"""
Simplify output schema - model can't handle complex nested JSON
"""
import shutil

# Backup original
shutil.copy('/home/rushi/dalal_street/rag/src/generation/prompts.py', 
            '/home/rushi/dalal_street/rag/src/generation/prompts.py.backup')

with open('/home/rushi/dalal_street/rag/src/generation/prompts.py', 'r') as f:
    src = f.read()

# Find get_output_schema function and simplify ALL query types
# Old schema asks for: answer, confidence, sources_used[], grounding_flags{}, etc.
# New schema: just answer + confidence

old_financial = '''    if query_type == "financial_analysis_why":
        return """'''

# Check if already simplified
if '"grounding_flags"' not in src:
    print("✓ Schema already simplified")
else:
    print("Simplifying output schemas...")
    
    # Replace complex schemas with simple ones
    # Look for the pattern and replace each query type
    
    # This is a bit hacky but works - replace the entire get_output_schema function
    start = src.find('def get_output_schema(')
    end = src.find('\ndef ', start + 1)
    
    if start == -1:
        print("✗ Could not find get_output_schema function")
    else:
        new_function = '''def get_output_schema(query_type: str) -> str:
    """
    SIMPLIFIED: Just answer + confidence
    Model was failing with complex nested JSON
    """
    return """{
  "answer": "Your response with [SOURCE X] citations inline",
  "confidence": "HIGH or MEDIUM or LOW"
}"""
'''
        
        new_src = src[:start] + new_function + src[end:]
        
        with open('/home/rushi/dalal_street/rag/src/generation/prompts.py', 'w') as f:
            f.write(new_src)
        
        print("✓ Simplified output schema to just {answer, confidence}")
        print("  Old: answer + confidence + sources_used[] + grounding_flags{}")
        print("  New: answer + confidence only")

print("\nBackup saved to: prompts.py.backup")
print("Test with: python test_minimal_llm.py")
