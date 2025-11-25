from __future__ import annotations

from typing import Dict, List

from .claim_extractor import ClaimExtractor
from .llm import GeminiComparator
from .retriever import WeaviateRetriever


class FactCheckPipeline:
    def __init__(
        self,
        extractor: ClaimExtractor,
        retriever: WeaviateRetriever,
        comparator: GeminiComparator,
    ) -> None:
        self.extractor = extractor
        self.retriever = retriever
        self.comparator = comparator

    def run(self, text: str, top_k: int = 4) -> List[Dict]:
        claims = self.extractor.extract(text)
        print(f"Extracted {len(claims)} claims from input text.")
        for c in claims:
            print(f"claim - {c}")
        outputs: List[Dict] = []
        for claim in claims:
            evidence, confidence = self.retriever.search(claim, top_k=top_k)
            verdict = self.comparator.compare(claim, evidence)
            outputs.append(
                {
                    "claim": claim,
                    "verdict": verdict.get("verdict"),
                    "reasoning": verdict.get("reasoning"),
                    "evidence": verdict.get("evidence"),
                    "confidence": confidence,
                }
            )
        return outputs