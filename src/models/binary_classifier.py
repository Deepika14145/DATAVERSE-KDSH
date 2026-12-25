"""
Binary Classifier for Novel Consistency Classification.
Uses NLP and LLM features to train a binary classifier (0=consistent, 1=inconsistent).
"""

import pickle
from pathlib import Path
from typing import List, Dict, Any, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from src.nlp.rule_scoring import score_claim_with_snippets, ClaimEvidenceScore
from src.llm.client import DummyLLMClient, RealLLMClient
from src.claims.backstory_parser import parse_backstory_to_claims
from src.data.jsonl_dataset import get_novels_from_dataset, get_backstories_from_dataset


class BinaryClassifier:
    """Binary classifier for novel consistency."""

    def __init__(self, model_path: str = "models/binary_classifier.pkl"):
        self.model_path = Path(model_path)
        self.model_path.parent.mkdir(exist_ok=True)
        self.model = None
        self.llm_client = None

    def initialize_llm(self, models_config: Dict[str, Any]):
        """Initialize LLM client for feature extraction."""
        provider = models_config.get("llm_provider", "dummy")
        model_name = models_config.get("llm_model_name", "dummy-llm")
        endpoint = models_config.get("llm_endpoint")

        if provider == "dummy":
            self.llm_client = DummyLLMClient(model_name=model_name)
        else:
            self.llm_client = RealLLMClient(provider=provider, model_name=model_name, endpoint=endpoint)

    def extract_features(self, story: Dict[str, Any], novels_data: List[Dict[str, Any]],
                        backstories_data: List[Dict[str, Any]]) -> np.ndarray:
        """
        Extract features for a single story.

        Features:
        - Average contradiction score from rule-based scoring
        - Number of claims in backstory
        - LLM confidence score (simplified)

        Args:
            story: Story dict with novel, backstory, etc.
            novels_data: All novels data
            backstories_data: All backstories data

        Returns:
            Feature vector as numpy array
        """
        story_id = story["story_id"]

        # Get backstory claims
        backstory_text = story["backstory"]
        claims = parse_backstory_to_claims(backstory_text)

        # Get novel chunks (simplified - using first chunk)
        novel_chunks = [row for row in novels_data if row["story_id"] == story_id]
        if novel_chunks:
            novel_text = novel_chunks[0]["text"][:1000]  # First 1000 chars
        else:
            novel_text = ""

        # Rule-based scoring
        contradiction_scores = []
        for claim in claims[:3]:  # Limit to first 3 claims for speed
            try:
                scores = score_claim_with_snippets(claim, [novel_text])
                if scores:
                    contradiction_scores.append(scores[0].contradiction_score)
            except:
                continue

        avg_contradiction = np.mean(contradiction_scores) if contradiction_scores else 0.0
        num_claims = len(claims)

        # LLM feature (simplified confidence)
        llm_confidence = 0.5  # Placeholder - could use LLM for consistency check

        features = np.array([avg_contradiction, num_claims, llm_confidence])
        return features

    def train(self, dataset: List[Dict[str, Any]], models_config: Dict[str, Any]) -> Dict[str, float]:
        """
        Train the binary classifier.

        Args:
            dataset: List of story dicts
            models_config: Model configuration

        Returns:
            Training metrics
        """
        self.initialize_llm(models_config)

        # Prepare data
        novels_data = get_novels_from_dataset(dataset)
        backstories_data = get_backstories_from_dataset(dataset)

        X = []
        y = []

        for story in dataset:
            features = self.extract_features(story, novels_data, backstories_data)
            X.append(features)
            y.append(story["label"])

        X = np.array(X)
        y = np.array(y)

        # Split data
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

        # Train model
        self.model = LogisticRegression(random_state=42)
        self.model.fit(X_train, y_train)

        # Evaluate
        y_pred = self.model.predict(X_val)
        accuracy = accuracy_score(y_val, y_pred)

        # Save model
        with open(self.model_path, 'wb') as f:
            pickle.dump(self.model, f)

        return {"accuracy": accuracy}

    def predict(self, story: Dict[str, Any], novels_data: List[Dict[str, Any]],
               backstories_data: List[Dict[str, Any]]) -> Tuple[int, float, str]:
        """
        Predict consistency for a single story.

        Args:
            story: Story dict
            novels_data: All novels data
            backstories_data: All backstories data

        Returns:
            Tuple of (prediction, confidence, reason)
        """
        if self.model is None:
            if self.model_path.exists():
                with open(self.model_path, 'rb') as f:
                    self.model = pickle.load(f)
            else:
                raise ValueError("Model not trained and no saved model found")

        features = self.extract_features(story, novels_data, backstories_data)
        prediction = int(self.model.predict([features])[0])
        confidence = float(self.model.predict_proba([features])[0][prediction])

        # Generate reason
        if prediction == 1:
            reason = "High contradiction scores detected"
        else:
            reason = "Low contradiction scores, appears consistent"

        return prediction, confidence, reason

    def load_model(self):
        """Load trained model from disk."""
        if self.model_path.exists():
            with open(self.model_path, 'rb') as f:
                self.model = pickle.load(f)
        else:
            raise FileNotFoundError(f"Model file not found: {self.model_path}")