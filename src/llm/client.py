"""
Abstract LLM client interface and concrete implementations.
"""

from typing import Protocol
import os
import logging

# TODO: Install requests library if not present: pip install requests
try:
    import requests
except ImportError:
    requests = None  # Fallback if not installed

# Import Google Generative AI
try:
    import google.generativeai as genai
except ImportError:
    genai = None  # Fallback if not installed


class LLMClient(Protocol):
    """
    Protocol for LLM client implementations.
    """
    def generate(self, prompt: str) -> str:
        """
        Generate a response from the LLM.
        
        Args:
            prompt: Input prompt
            
        Returns:
            Generated text
        """
        ...


class DummyLLMClient:
    """
    Dummy LLM client that simulates LLM calls using simple heuristics.
    
    TODO: Replace with actual local or remote LLM API calls.
    Options:
    - Local: Ollama, llama.cpp, transformers library
    - Remote: OpenAI, Anthropic, etc.
    """
    
    def __init__(self, model_name: str = "dummy-llm") -> None:
        """
        Initialize dummy LLM client.
        
        Args:
            model_name: Name of the model (not used in dummy mode)
        """
        self.model_name = model_name
    
    def generate(self, prompt: str) -> str:
        """
        Generate a dummy response based on simple heuristics.
        
        Uses simple rules to determine label:
        - If "support_score" appears in prompt with value > 0.6, pick "support"
        - If "contradiction_score" appears with value > 0.5, pick "contradict"
        - Otherwise, pick "uncertain"
        
        TODO: Replace with actual LLM API call:
        - For local: Use Ollama, llama.cpp, or transformers
        - For remote: Use OpenAI, Anthropic, etc.
        
        Args:
            prompt: Input prompt
            
        Returns:
            Dummy response string in format:
            "label: support|contradict|uncertain\nrationale: <explanation>"
        """
        # Simple heuristic: look for support_score in prompt
        label = "uncertain"  # default
        rationale = "This is a dummy rationale based on heuristic scores."
        
        import re
        
        # Try to extract support_score from prompt
        # Look for patterns like "support=0.750" or "support_score: 0.75"
        support_patterns = [
            r'support[=:]\s*([0-9.]+)',
            r'support[_\s]*score[=:]\s*([0-9.]+)',
            r'Heuristic scores: support=([0-9.]+)',
        ]
        
        support_val = None
        for pattern in support_patterns:
            support_match = re.search(pattern, prompt.lower())
            if support_match:
                try:
                    support_val = float(support_match.group(1))
                    break
                except (ValueError, IndexError):
                    continue
        
        # Check for contradiction_score
        contra_patterns = [
            r'contradiction[=:]\s*([0-9.]+)',
            r'contradiction[_\s]*score[=:]\s*([0-9.]+)',
        ]
        
        contra_val = None
        for pattern in contra_patterns:
            contra_match = re.search(pattern, prompt.lower())
            if contra_match:
                try:
                    contra_val = float(contra_match.group(1))
                    break
                except (ValueError, IndexError):
                    continue
        
        # Determine label based on scores
        if contra_val is not None and contra_val > 0.5:
            label = "contradict"
            rationale = f"The evidence contradicts the claim (contradiction_score={contra_val:.2f})."
        elif support_val is not None and support_val > 0.6:
            label = "support"
            rationale = f"The evidence supports the claim (support_score={support_val:.2f})."
        elif support_val is not None and support_val < 0.3:
            label = "uncertain"
            rationale = f"The evidence provides limited support (support_score={support_val:.2f})."
        elif support_val is not None:
            # Medium support score
            label = "uncertain"
            rationale = f"The evidence partially supports the claim (support_score={support_val:.2f})."
        
        # Format response
        response = f"label: {label}\nrationale: {rationale}"
        return response


class RealLLMClient:
    """
    Real LLM client that calls OpenAI-compatible API, Google Gemini, or local HTTP endpoint.
    """

    def __init__(self, provider: str, model_name: str, endpoint: str | None = None) -> None:
        """
        Initialize real LLM client.

        Args:
            provider: "openai", "google", or "local_http"
            model_name: Name of the model
            endpoint: URL for local_http provider
        """
        self.provider = provider
        self.model_name = model_name
        self.endpoint = endpoint
        self.logger = logging.getLogger(__name__)

        if provider not in ["openai", "google", "local_http"]:
            raise ValueError(f"Unsupported provider: {provider}")

        if provider == "local_http" and not endpoint:
            raise ValueError("endpoint must be provided for local_http provider")

        # Configure Google API if using Gemini
        if provider == "google":
            if genai is None:
                raise ImportError("google-generativeai library is required for Google provider")
            api_key = os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError("GOOGLE_API_KEY environment variable not set")
            genai.configure(api_key=api_key)

    def generate(self, prompt: str) -> str:
        """
        Generate response from real LLM.

        Args:
            prompt: Input prompt

        Returns:
            Response string in expected format
        """
        try:
            if self.provider == "openai":
                return self._call_openai_api(prompt)
            elif self.provider == "google":
                return self._call_google_api(prompt)
            elif self.provider == "local_http":
                return self._call_local_http(prompt)
        except Exception as e:
            self.logger.error(f"LLM API call failed: {e}")
            return "label: uncertain\nrationale: Fallback due to LLM error."
    
    def _call_openai_api(self, prompt: str) -> str:
        """
        Call OpenAI-compatible API.
        
        TODO: Implement actual OpenAI API call using requests.
        - Use environment variable OPENAI_API_KEY for authentication.
        - Handle API response and extract generated text.
        """
        if requests is None:
            raise ImportError("requests library is required for LLM API calls")
        
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set")
        
        # TODO: Implement the actual API call
        # Example sketch:
        # headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        # data = {"model": self.model_name, "messages": [{"role": "user", "content": prompt}]}
        # response = requests.post("https://api.openai.com/v1/chat/completions", headers=headers, json=data)
        # response.raise_for_status()
        # result = response.json()["choices"][0]["message"]["content"]
        # return result
        
        # For now, return a placeholder
        self.logger.warning("OpenAI API call not implemented yet")
        return "label: uncertain\nrationale: OpenAI API not implemented."
    
    def _call_google_api(self, prompt: str) -> str:
        """
        Call Google Gemini API.

        Uses google-generativeai library to call Gemini model.
        """
        if genai is None:
            raise ImportError("google-generativeai library is required for Google provider")

        try:
            model = genai.GenerativeModel(self.model_name)
            response = model.generate_content(prompt)
            return response.text
        except Exception as e:
            self.logger.error(f"Google Gemini API call failed: {e}")
            return "label: uncertain\nrationale: Google API error."

    def _call_local_http(self, prompt: str) -> str:
        """
        Call local HTTP endpoint.

        TODO: Implement actual HTTP call using requests.
        - Assume endpoint accepts JSON with {"model": ..., "prompt": ...}
        - Handle response and extract generated text.
        """
        if requests is None:
            raise ImportError("requests library is required for LLM API calls")

        # TODO: Implement the actual HTTP call
        # Example sketch:
        # data = {"model": self.model_name, "prompt": prompt}
        # response = requests.post(self.endpoint, json=data)
        # response.raise_for_status()
        # result = response.json().get("response", "")
        # return result

        # For now, return a placeholder
        self.logger.warning("Local HTTP call not implemented yet")
        return "label: uncertain\nrationale: Local HTTP not implemented."
