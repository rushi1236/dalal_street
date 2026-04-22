"""
LLM Client - Ollama Interface for dalal-street-llm

UPDATED: TIMEOUT_MAP for query_type-based timeout selection
Accepts query_type parameter to automatically select correct timeout
"""

import json
import re
import requests
from typing import Dict

from config import get_config


# Initialize config
config = get_config()

# ═══════════════════════════════════════════════════════════════════════
# TIMEOUT MAP - Maps query_type to appropriate timeout
# ═══════════════════════════════════════════════════════════════════════
# 6 active modules only -- phantom modules removed
# Timeout is now dynamic (config.dynamic_timeout) based on actual prompt length.
# TIMEOUT_MAP kept as the minimum floor for backwards compat.
TIMEOUT_MAP = {
    "factual_lookup":     config.llm_timeout["min"],     # 300s (no LLM)
    "screening":          config.llm_timeout["min"],     # 300s (no LLM)
    "tier_analysis":      config.llm_timeout["medium"],  # 450s floor
    "financial_analysis": config.llm_timeout["medium"],  # 450s floor
    "peer_comparison":    config.llm_timeout["medium"],  # 450s floor
    "decision_making":    config.llm_timeout["medium"],  # 450s floor
}


class LLMClient:
    """Ollama client for dalal-street-llm with tiered timeout support"""
    
    def __init__(self):
        """Initialize with config"""
        self.ollama_url = config.ollama_url
        self.model = config.primary_model
        self.default_timeout = config.llm_timeout["medium"]  # 450s default
        self.temperature = 0.1
        self.max_tokens = 600

    def _should_use_explicit_llama_prompt(self) -> bool:
        model_name = (self.model or "").lower()
        return "dalal-street-llm" in model_name or "llama" in model_name

    def _build_llama_prompt(self, system_prompt: str, user_prompt: str) -> str:
        return (
            "<|begin_of_text|>"
            "<|start_header_id|>system<|end_header_id|>\n\n"
            f"{system_prompt}<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n\n"
            f"{user_prompt}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
        )
    
    def call_qwen(self, system_prompt: str, user_prompt: str,
                  query_type: str = None, prompt_length: int = None) -> str:
        """
        Call dalal-street-llm via Ollama.

        Args:
            system_prompt:  System prompt with instructions
            user_prompt:    User prompt with context
            query_type:     Query type for timeout floor selection
            prompt_length:  Total chars of system+user prompt -- used for
                            dynamic timeout. If None, falls back to flat floor.

        Returns:
            Raw response string
        """
        # Dynamic timeout: based on actual prompt size if available,
        # otherwise use the static floor from TIMEOUT_MAP
        if prompt_length is not None:
            timeout = config.dynamic_timeout(prompt_length, query_type or "")
        elif query_type:
            timeout = TIMEOUT_MAP.get(query_type, self.default_timeout)
        else:
            timeout = self.default_timeout
        
        # Try with retries
        max_retries = 2  # 3x450s = 22min hang on slow hardware
        for attempt in range(max_retries):
            try:
                if self._should_use_explicit_llama_prompt():
                    payload = {
                        "model": self.model,
                        "prompt": self._build_llama_prompt(system_prompt, user_prompt),
                        "stream": False,
                        "raw": True,
                        "options": {
                            "temperature": self.temperature,
                            "num_predict": self.max_tokens,
                        },
                    }
                    response = requests.post(
                        f"{self.ollama_url}/api/generate",
                        json=payload,
                        timeout=timeout,
                    )
                else:
                    payload = {
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt}
                        ],
                        "stream": False,
                        "options": {
                            "temperature": self.temperature,
                            "num_predict": self.max_tokens
                        }
                    }
                    response = requests.post(
                        f"{self.ollama_url}/api/chat",
                        json=payload,
                        timeout=timeout,
                    )
                
                if response.status_code == 200:
                    result = response.json()
                    if self._should_use_explicit_llama_prompt():
                        return result.get("response", "")
                    return result["message"]["content"]
                else:
                    error_msg = f"Ollama error: {response.status_code}"
                    if attempt < max_retries - 1:
                        print(f"  Retry {attempt + 1}/{max_retries} after error: {error_msg}")
                        continue
                    else:
                        raise RuntimeError(error_msg)
            
            except requests.exceptions.Timeout:
                if attempt < max_retries - 1:
                    print(f"  Timeout on attempt {attempt + 1}/{max_retries}, retrying...")
                    continue
                else:
                    raise TimeoutError(f"Ollama timeout after {timeout}s")
            
            except requests.exceptions.ConnectionError:
                raise ConnectionError(
                    f"Cannot connect to Ollama at {self.ollama_url}. "
                    "Is Ollama running? Start with: ollama serve"
                )
        
        raise RuntimeError("Max retries exceeded")
    
    def parse_json_response(self, raw_response: str) -> Dict:
        """
        Parse LLM response to JSON
        
        3-step fallback:
        1. Direct JSON parse
        2. Strip markdown fences
        3. Regex extract JSON block
        """
        # Step 1: Direct parse
        try:
            return self._merge_trailing_citations(json.loads(raw_response), raw_response)
        except json.JSONDecodeError:
            pass
        
        # Step 2: Strip markdown fences
        cleaned = re.sub(r'```json\s*', '', raw_response)
        cleaned = re.sub(r'```\s*', '', cleaned)
        cleaned = cleaned.strip()

        # Step 2b: Strip "JSON RESPONSE:" prefix added by fine-tuned model
        cleaned = re.sub(r'(?i)json\s+response:\s*', '', cleaned).strip()
        # Strip trailing note after closing brace
        brace_end = cleaned.rfind('}')
        if brace_end != -1:
            cleaned = cleaned[:brace_end+1]
        
        try:
            return self._merge_trailing_citations(json.loads(cleaned), raw_response)
        except json.JSONDecodeError:
            pass
        
        # Step 2b: Strip "JSON RESPONSE:" prefix if present
        cleaned = re.sub(r'(?i)json\s+response:\s*', '', cleaned).strip()

        # Step 3: Extract JSON block
        match = re.search(r'\{.*\}', cleaned, re.DOTALL)
        if match:
            try:
                return self._merge_trailing_citations(json.loads(match.group(0)), raw_response)
            except json.JSONDecodeError:
                pass
        
        # Failed - return error object with fallback
        return {
            "error": "json_parse_failed",
            "fallback_answer": raw_response
        }

    def _merge_trailing_citations(self, parsed: Dict, raw_response: str) -> Dict:
        if not isinstance(parsed, dict):
            return parsed
        answer = parsed.get("answer")
        if not isinstance(answer, str):
            return parsed

        citations = re.findall(r'\[(?:Source:[^\]]+)\]', raw_response)
        if not citations:
            return parsed

        unique_citations = []
        for citation in citations:
            if citation not in unique_citations:
                unique_citations.append(citation)

        missing = [citation for citation in unique_citations if citation not in answer]
        if missing:
            parsed["answer"] = answer.rstrip() + " " + " ".join(missing)
        return parsed
    
    def call_with_json_output(
        self,
        system_prompt: str,
        user_prompt: str,
        query_type: str = None,
        prompt_length: int = None
    ) -> Dict:
        """
        Call Qwen and parse JSON response.

        Args:
            system_prompt:  System prompt
            user_prompt:    User prompt
            query_type:     Query type for timeout floor
            prompt_length:  Chars for dynamic timeout

        Returns:
            Parsed JSON dict
        """
        raw_response = self.call_qwen(system_prompt, user_prompt,
                                      query_type=query_type,
                                      prompt_length=prompt_length)
        return self.parse_json_response(raw_response)


# Convenience functions
def call_qwen(system_prompt: str, user_prompt: str, query_type: str = None) -> str:
    """Call dalal-street-llm - convenience wrapper"""
    client = LLMClient()
    return client.call_qwen(system_prompt, user_prompt, query_type)


def call_with_json_output(
    system_prompt: str,
    user_prompt: str,
    query_type: str = None
) -> Dict:
    """Call Qwen and parse JSON - convenience wrapper"""
    client = LLMClient()
    return client.call_with_json_output(system_prompt, user_prompt, query_type)


# Test
if __name__ == "__main__":
    print("=" * 70)
    print("LLM CLIENT TEST (With TIMEOUT_MAP)")
    print("=" * 70)
    print()
    
    print("Timeout Map:")
    for query_type, timeout in TIMEOUT_MAP.items():
        print(f"  {query_type:25s} → {timeout}s")
    print()
    
    print("Testing LLM call with query_type...")
    print()
    
    client = LLMClient()
    
    # Test simple call with timeout selection
    system_prompt = "You are a helpful assistant."
    user_prompt = "Say 'Hello' in one word."
    
    try:
        # Test with financial_analysis query_type (450s timeout)
        import time
        start = time.time()
        
        response = client.call_qwen(
            system_prompt,
            user_prompt,
            query_type="financial_analysis"  # Uses 450s timeout
        )
        
        elapsed = time.time() - start
        
        print(f"Response: {response.strip()}")
        print(f"Time: {elapsed:.1f}s")
        print(f"Timeout used: {TIMEOUT_MAP['financial_analysis']}s")
        print()
        print("✅ LLM client test complete")
    
    except Exception as e:
        print(f"❌ Error: {e}")
