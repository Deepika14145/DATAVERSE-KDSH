"""
LLM-based Classifier for Novel-Backstory Consistency Detection.

This module provides an abstraction for LLM-powered classification that can be used
for both training-time scoring and inference. The classifier analyzes whether a
character's backstory is consistent with their novel's events.

Usage in Pipeline:
- Training: Use score_example() to get predictions for labeled data, compute loss
- Inference: Use score_example() to classify new examples and generate explanations
- The class is stateless and thread-safe for potential parallel processing
"""

import json
import random
import re
import os
import requests
from typing import Dict, Any, List, Set

# Optional ML model for local inference
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# Import LLM clients
from src.llm.client import RealLLMClient


class LLMConsistencyClassifier:
    """
    LLM-powered classifier for detecting backstory-novel consistency.

    This classifier uses a Large Language Model to analyze whether a character's
    backstory contradicts or aligns with events described in their novel.
    The class is designed to be stateless for easy parallelization.

    Attributes:
        model_name: Name/identifier of the LLM model to use
        temperature: Sampling temperature (0.0 = deterministic, higher = more random)
        prompt_template: Template string for LLM prompts
    """

    # Template prompt for consistency analysis
    PROMPT_TEMPLATE = """
You are an expert literary analyst. Analyze the following novel excerpt and character backstory for consistency.

NOVEL:
{text}

TASK: Determine if the backstory is CONSISTENT (0) or CONTRADICTORY (1) with the novel.
- CONSISTENT (0): The backstory aligns with and supports the novel's events and character development
- CONTRADICTORY (1): The backstory contradicts or conflicts with information in the novel

Provide your analysis in the following JSON format:
{{
    "label": 0 or 1,
    "probabilities": {{"0": <confidence_score>, "1": <confidence_score>}},
    "reason": "<brief explanation of your decision>"
}}

Requirements:
- Probabilities must sum to approximately 1.0
- Label should match the higher probability
- Reason should be 1-2 sentences explaining the key consistency/contradiction factors

JSON Response:
"""

    def __init__(self, model_name: str, temperature: float = 0.0):
        """
        Initialize the LLM classifier.

        Args:
            model_name: Identifier for the LLM model (e.g., "gpt-4", "claude-3")
            temperature: Sampling temperature for response generation (0.0 = deterministic)
        """
        self.model_name = model_name
        self.temperature = temperature

        # Initialize LLM client based on model name
        lowered = model_name.lower() if isinstance(model_name, str) else ""

        # Option: local sklearn model for robust offline predictions
        if lowered in ("ml", "sklearn", "logreg"):
            self.client = "ml"
            self.model = None
            self.scaler = None
            # Try to auto-train on corrected or original dataset if available
            dataset_path = None
            for candidate in ("data/raw/novel_backstories_corrected.jsonl", "data/raw/novel_backstories.jsonl"):
                if os.path.exists(candidate):
                    dataset_path = candidate
                    break
            if dataset_path:
                try:
                    self._train_ml_model(dataset_path)
                except Exception as e:
                    # training failure should not break usage; fallback to mock
                    print(f"ML training failed: {e}. Falling back to mock heuristics.")
                    self.client = None
        elif "deepseek" in lowered:
            deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
            if not deepseek_api_key:
                raise ValueError("DEEPSEEK_API_KEY environment variable not set")
            self.client = "deepseek"  # We'll use requests directly
            self.api_key = deepseek_api_key
        elif "gemini" in lowered:
            # Use RealLLMClient for Google Gemini (requires credentials set through RealLLMClient)
            from src.llm.client import RealLLMClient
            self.client = RealLLMClient("google", model_name)
        else:
            # TODO: Initialize other LLM clients here
            # Examples:
            # self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            # self.client = AzureOpenAI(api_key=os.getenv("AZURE_API_KEY"), azure_endpoint=os.getenv("AZURE_ENDPOINT"))
            # self.client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
            self.client = None  # Placeholder for other LLM clients

    def score_example(self, text: str) -> Dict[str, Any]:
        """
        Score a single novel-backstory example for consistency.

        Args:
            text: Combined text containing novel and backstory (formatted with markers)

        Returns:
            Dictionary with:
            - predicted_label: 0 (consistent) or 1 (contradictory)
            - probabilities: Dict with "0" and "1" keys, values summing ~1.0
            - reason: Natural language explanation of the decision
        """
        # Use ML or LLM client if initialized, otherwise fall back to mock
        if self.client is None:
            return self._mock_score_example(text)

        # ML local model path
        if self.client == "ml":
            try:
                return self._score_with_ml(text)
            except Exception as e:
                print(f"ML scoring failed: {e}. Falling back to mock implementation.")
                return self._mock_score_example(text)

        # LLM provider path
        try:
            return self._score_with_llm(text)
        except Exception as e:
            print(f"LLM call failed: {e}. Falling back to mock implementation.")
            return self._mock_score_example(text)

    def _score_with_llm(self, text: str) -> Dict[str, Any]:
        """
        Score example using actual LLM API call.

        Args:
            text: Combined text containing novel and backstory

        Returns:
            Dictionary with prediction results
        """
        # Format prompt
        prompt = self.PROMPT_TEMPLATE.format(text=text)

        # Call LLM
        response = self._call_llm(prompt)

        # Parse and validate response
        return self._parse_llm_response(response)

    def _mock_score_example(self, text: str) -> Dict[str, Any]:
        """
        Enhanced mock implementation with detailed content analysis.

        Analyzes actual novel and backstory content to provide meaningful
        explanations of consistency/contradiction rather than simple keywords.
        """
        # Parse the input text to separate novel and backstory
        parts = text.split('<BACKSTORY>')
        if len(parts) >= 2:
            novel_text = parts[0].replace('<NOVEL>', '').strip()
            backstory_text = parts[1].strip()
        else:
            # Fallback if parsing fails
            novel_text = text
            backstory_text = text

        # Analyze for specific contradiction patterns
        contradictions = self._analyze_contradictions(novel_text, backstory_text)

        if contradictions:
            # Found contradictions - inconsistent
            predicted_label = 1
            confidence = min(0.9, 0.6 + len(contradictions) * 0.1)  # Higher confidence with more contradictions
            probabilities = {"0": 1-confidence, "1": confidence}
            reason = f"Found {len(contradictions)} contradiction(s): " + "; ".join(contradictions[:2])  # Show first 2
        else:
            # No obvious contradictions - consistent
            predicted_label = 0
            probabilities = {"0": 0.75, "1": 0.25}  # Slightly uncertain
            reason = "No major contradictions detected between novel events and backstory details."

        return {
            "predicted_label": predicted_label,
            "probabilities": probabilities,
            "reason": reason
        }

    # ---------------- ML model helpers ----------------
    def _extract_features_from_text(self, novel: str, backstory: str) -> List[float]:
        """Extract numerical features from novel and backstory for ML model."""
        feats = []
        # binary features for contradictions
        feats.append(int(self._has_timeline_conflict(novel, backstory)))
        feats.append(int(self._has_career_conflict(novel, backstory)))
        feats.append(int(self._has_achievement_conflict(novel, backstory)))
        feats.append(int(self._has_personal_conflict(novel, backstory)))
        feats.append(int(self._has_impossible_event(novel, backstory)))

        # numeric features: career overlap, achievement overlap, year diff
        careers_novel = self._extract_careers(novel)
        careers_back = self._extract_careers(backstory)
        feats.append(len(careers_novel & careers_back))

        ach_novel = self._extract_achievements(novel)
        ach_back = self._extract_achievements(backstory)
        feats.append(len(ach_novel & ach_back))

        novel_years = self._extract_years(novel)
        back_years = self._extract_years(backstory)
        year_diff = 0
        if novel_years and back_years:
            year_diff = abs(min(novel_years) - min(back_years))
        feats.append(year_diff)

        return feats

    def _train_ml_model(self, jsonl_path: str) -> None:
        """Train a simple logistic regression on the provided JSONL dataset."""
        from src.data.json_dataset import load_novel_backstory_dataset

        dataset = load_novel_backstory_dataset(jsonl_path)
        X = []
        y = []
        for ex in dataset:
            novel = ex['novel']
            backstory = ex['backstory']
            feats = self._extract_features_from_text(novel, backstory)
            X.append(feats)
            y.append(int(ex['label']))

        X = np.array(X, dtype=float)
        y = np.array(y, dtype=int)

        # scale numeric features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model = LogisticRegression(max_iter=2000)
        model.fit(X_scaled, y)

        self.model = model
        self.scaler = scaler

    def _score_with_ml(self, text: str) -> Dict[str, Any]:
        """Score text using the trained ML model."""
        # parse novel/backstory
        parts = text.split('<BACKSTORY>')
        if len(parts) >= 2:
            novel_text = parts[0].replace('<NOVEL>', '').strip()
            backstory_text = parts[1].strip()
        else:
            novel_text = text
            backstory_text = text

        feats = self._extract_features_from_text(novel_text, backstory_text)
        X = np.array(feats, dtype=float).reshape(1, -1)
        if self.scaler is not None:
            Xs = self.scaler.transform(X)
        else:
            Xs = X

        proba = self.model.predict_proba(Xs)[0]
        # proba[0] = P(class 0 consistent), proba[1] = P(class 1 contradictory)
        predicted_label = int(np.argmax(proba))
        probabilities = {"0": float(proba[0]), "1": float(proba[1])}
        reason = "ML-based prediction using heuristic-derived features."

        # Add short natural language explanation based on top features
        reasons = []
        if feats[0]:
            reasons.append("timeline conflict")
        if feats[1]:
            reasons.append("career mismatch")
        if feats[2]:
            reasons.append("achievement mismatch")
        if feats[4]:
            reasons.append("impossible event")
        if reasons:
            reason = "Detected: " + ", ".join(reasons)

        return {
            "predicted_label": predicted_label,
            "probabilities": probabilities,
            "reason": reason
        }

    def _analyze_contradictions(self, novel: str, backstory: str) -> List[str]:
        """
        Analyze novel and backstory for specific contradiction patterns.

        Returns a list of specific contradictions found.
        """
        contradictions = []

        # Convert to lowercase for case-insensitive matching
        novel_lower = novel.lower()
        backstory_lower = backstory.lower()

        # Timeline contradictions
        if self._has_timeline_conflict(novel_lower, backstory_lower):
            contradictions.append("Timeline conflict (birth/death dates, career progression)")

        # Career/location contradictions
        if self._has_career_conflict(novel_lower, backstory_lower):
            contradictions.append("Career or location inconsistency")

        # Achievement contradictions
        if self._has_achievement_conflict(novel_lower, backstory_lower):
            contradictions.append("Achievement or accomplishment mismatch")

        # Personal details contradictions
        if self._has_personal_conflict(novel_lower, backstory_lower):
            contradictions.append("Personal background or family details conflict")

        # Impossible events
        if self._has_impossible_event(novel_lower, backstory_lower):
            contradictions.append("Impossible event (dead character alive, etc.)")

        return contradictions

    def _has_timeline_conflict(self, novel: str, backstory: str) -> bool:
        """Check for timeline contradictions (ages, dates, sequences)."""
        # Birth year conflicts
        novel_years = self._extract_years(novel)
        backstory_years = self._extract_years(backstory)

        if novel_years and backstory_years:
            # Check if birth years differ significantly (more than 2 years)
            novel_birth = min(novel_years)
            backstory_birth = min(backstory_years)
            if abs(novel_birth - backstory_birth) >= 2:  # Allow small differences
                return True

        # Age progression issues - look for "born in" followed by different years
        novel_match = re.search(r'born in (\d{4})', novel.lower())
        backstory_match = re.search(r'born in (\d{4})', backstory.lower())

        if novel_match and backstory_match:
            novel_year = int(novel_match.group(1))
            backstory_year = int(backstory_match.group(1))
            if abs(novel_year - backstory_year) >= 2:
                return True

        return False

    def _has_career_conflict(self, novel: str, backstory: str) -> bool:
        """Check for career or profession contradictions."""
        careers_novel = self._extract_careers(novel)
        careers_backstory = self._extract_careers(backstory)

        # If both specify careers and they're different
        if careers_novel and careers_backstory:
            # Check for incompatible careers
            incompatible_pairs = [
                ({"doctor", "physician"}, {"actor", "actress"}),
                ({"scientist", "researcher"}, {"businessman", "entrepreneur"}),
                ({"teacher", "professor"}, {"astronaut", "pilot"}),
                ({"writer", "author"}, {"musician", "artist"}),
            ]

            for career_set1, career_set2 in incompatible_pairs:
                if (any(c in careers_novel for c in career_set1) and
                    any(c in careers_backstory for c in career_set2)):
                    return True

        return False

    def _has_achievement_conflict(self, novel: str, backstory: str) -> bool:
        """Check for achievement or award contradictions."""
        novel_lower = novel.lower()
        backstory_lower = backstory.lower()

        # Nobel prize claims
        if "nobel" in novel_lower:
            if any(neg in backstory_lower for neg in ["never", "ordinary", "associate", "not particularly"]):
                return True

        # Oscar/Award claims
        if "oscar" in novel_lower and "never" in backstory_lower:
            return True

        # Invention claims
        if ("invented" in novel_lower or "invention" in novel_lower):
            if any(neg in backstory_lower for neg in ["never invented", "never invented", "ordinary engineer", "contributions"]):
                return True

        # Fame level contradictions
        famous_indicators = ["famous", "celebrity", "worldwide", "legendary", "iconic", "renowned"]
        struggling_indicators = ["struggled", "struggling", "financially", "never commercially", "modestly", "unknown"]

        novel_famous = any(indicator in novel_lower for indicator in famous_indicators)
        backstory_struggling = any(indicator in backstory_lower for indicator in struggling_indicators)

        if novel_famous and backstory_struggling:
            return True

        # Career success contradictions
        if ("bestselling" in novel_lower or "award" in novel_lower or "prize" in novel_lower):
            if any(neg in backstory_lower for neg in ["never", "controversial", "disproven", "not commercially"]):
                return True

        return False

    def _has_personal_conflict(self, novel: str, backstory: str) -> bool:
        """Check for personal background contradictions."""
        novel_lower = novel.lower()
        backstory_lower = backstory.lower()

        # Marriage/family status
        novel_married = any(word in novel_lower for word in ['husband', 'wife', 'married', 'marriage'])
        backstory_married = any(word in backstory_lower for word in ['husband', 'wife', 'married', 'marriage'])

        novel_children = any(word in novel_lower for word in ['children', 'child', 'son', 'daughter'])
        backstory_children = any(word in backstory_lower for word in ['children', 'child', 'son', 'daughter'])

        # Direct contradictions
        if (("never married" in novel_lower or "no children" in novel_lower) and
            (backstory_married or backstory_children)):
            return True

        if ((novel_married or novel_children) and
            ("never married" in backstory_lower or "no children" in backstory_lower)):
            return True

        # Education level conflicts
        if ("never went to college" in novel_lower and "graduated" in backstory_lower):
            return True

        if (("college" in novel_lower or "university" in novel_lower) and
            "never went to college" in backstory_lower):
            return True

        return False

    def _has_impossible_event(self, novel: str, backstory: str) -> bool:
        """Check for impossible events (dead person alive, etc.)."""
        novel_lower = novel.lower()
        backstory_lower = backstory.lower()

        # Death vs continued life - improved detection
        death_indicators = ['died', 'death', 'passed away', 'killed', 'dead', 'survived by']
        life_indicators = ['alive', 'working', 'career', 'continued', 'recovery', 'foundation', 'advocate', 'traveled']

        backstory_death = any(indicator in backstory_lower for indicator in death_indicators)
        novel_life = any(indicator in novel_lower for indicator in life_indicators)

        if backstory_death and novel_life:
            return True

        # Impossible achievements
        if ("mars" in novel_lower and "never went to mars" in backstory_lower):
            return True

        # Nobel prize claims
        if ("nobel" in novel_lower and any(neg in backstory_lower for neg in ["never", "ordinary", "associate"])):
            return True

        # Invention claims
        if (("invented" in novel_lower or "invention" in novel_lower) and
            any(neg in backstory_lower for neg in ["never invented", "ordinary engineer", "contributions"])):
            return True

        return False

    def _extract_years(self, text: str) -> List[int]:
        """Extract years from text."""
        import re
        years = re.findall(r'\b(19|20)\d{2}\b', text)
        return [int(year) for year in years]

    def _extract_careers(self, text: str) -> Set[str]:
        """Extract career keywords from text."""
        careers = set()
        career_keywords = {
            "doctor", "physician", "actor", "actress", "scientist", "researcher",
            "businessman", "entrepreneur", "teacher", "professor", "astronaut",
            "pilot", "writer", "author", "musician", "artist", "detective",
            "journalist", "engineer", "lawyer", "soldier", "coach"
        }

        text_lower = text.lower()
        for career in career_keywords:
            if career in text_lower:
                careers.add(career)

        return careers

    def _extract_achievements(self, text: str) -> Set[str]:
        """Extract achievement keywords from text."""
        achievements = set()
        achievement_keywords = {
            "nobel", "oscar", "pulitzer", "medal", "award", "prize", "championship",
            "gold medal", "invention", "discovery", "breakthrough", "patent"
        }

        text_lower = text.lower()
        for achievement in achievement_keywords:
            if achievement in text_lower:
                achievements.add(achievement)

        return achievements

    def _call_llm(self, prompt: str) -> str:
        """
        Call LLM API based on the configured client.

        Args:
            prompt: Formatted prompt to send to LLM

        Returns:
            Raw response string from LLM (expected to be JSON)
        """
        if self.client == "deepseek":
            return self._call_deepseek_api(prompt)
        elif isinstance(self.client, RealLLMClient):
            # Use the RealLLMClient for Google Gemini and other providers
            return self.client.generate(prompt)
        else:
            # Fallback to other providers (not implemented yet)
            raise NotImplementedError(f"LLM provider '{self.client}' not implemented yet. Use mock scoring for now.")

    def _call_deepseek_api(self, prompt: str) -> str:
        """
        Call DeepSeek API.

        Args:
            prompt: The prompt to send to DeepSeek

        Returns:
            JSON response string from DeepSeek API
        """
        url = "https://api.deepseek.com/v1/chat/completions"

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        data = {
            "model": self.model_name,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "temperature": self.temperature,
            "max_tokens": 1000
        }

        try:
            response = requests.post(url, headers=headers, json=data, timeout=30)
            response.raise_for_status()

            result = response.json()
            return result["choices"][0]["message"]["content"]

        except requests.exceptions.RequestException as e:
            raise Exception(f"DeepSeek API call failed: {e}")
        except (KeyError, IndexError) as e:
            raise Exception(f"Unexpected DeepSeek API response format: {e}")

    def _parse_llm_response(self, response: str) -> Dict[str, Any]:
        """
        Parse LLM response and validate format.

        Args:
            response: Raw JSON string from LLM

        Returns:
            Parsed and validated response dictionary

        Raises:
            ValueError: If response format is invalid
        """
        try:
            result = json.loads(response.strip())
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON response from LLM: {e}")

        # Validate required fields
        required_fields = ["label", "probabilities", "reason"]
        for field in required_fields:
            if field not in result:
                raise ValueError(f"Missing required field '{field}' in LLM response")

        # Validate label
        if result["label"] not in [0, 1]:
            raise ValueError(f"Invalid label {result['label']}, must be 0 or 1")

        # Validate probabilities
        probs = result["probabilities"]
        if not isinstance(probs, dict) or "0" not in probs or "1" not in probs:
            raise ValueError("Probabilities must be dict with '0' and '1' keys")

        prob_sum = probs["0"] + probs["1"]
        if not (0.95 <= prob_sum <= 1.05):  # Allow small floating point errors
            raise ValueError(f"Probabilities must sum to ~1.0, got {prob_sum}")

        return {
            "predicted_label": result["label"],
            "probabilities": probs,
            "reason": result["reason"]
        }
