from __future__ import annotations

from typing import Dict, List, Optional,Tuple

import weaviate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_weaviate import WeaviateVectorStore
from langchain_community.retrievers import WeaviateHybridSearchRetriever
from langchain_core.documents import Document

from .config import EmbeddingConfig, WeaviateConfig


class WeaviateRetriever:
    def __init__(
        self,
        weaviate_config: Optional[WeaviateConfig] = None,
        embedding_config: Optional[EmbeddingConfig] = None,
    ) -> None:
        self.wcfg = weaviate_config or WeaviateConfig()
        self.ecfg = embedding_config or EmbeddingConfig()

        self.embeddings = HuggingFaceEmbeddings(model_name=self.ecfg.model_name)
        self.client = self._build_client()

        # 'text_key' tells LangChain which field holds the main content ("statement")
        self.vector_store = WeaviateVectorStore(
            client=self.client,
            index_name=self.wcfg.class_name,
            text_key="statement",
            embedding=self.embeddings,
            # We explicitly ask to retrieve these fields as metadata
            attributes=["source", "date", "tags"]
        )

    def _build_client(self) -> weaviate.WeaviateClient:
        """Initializes the Weaviate v4 Client."""
        
        auth = weaviate.auth.Auth.api_key(self.wcfg.weaviate_api_key) if self.wcfg.weaviate_api_key else None
        return weaviate.connect_to_weaviate_cloud(
                cluster_url=self.wcfg.weaviate_url,
                auth_credentials=auth
            )

    def search(self, claim: str, top_k: int = 4, alpha: float = 0.5) -> Tuple[List[Dict], float]:
        """
        Performs a Hybrid Search (Vector + Keyword).
        
        Args:
            claim: The query string.
            top_k: Number of results to return.
            alpha: Weighting for hybrid search. 
                    1.0 = Pure Vector, 0.0 = Pure Keyword (BM25), 0.5 = Balanced.
        """
        if not claim.strip():
            return []

        # 4. Create a Hybrid Retriever
        #retriever = WeaviateHybridSearchRetriever(
        #    client = self.client,
        #    index_name = self.wcfg.class_name,
        #   text_key="statement",
        #   k=top_k,
        #)

        # 4. Vector Search
        results_with_scores: List[Tuple[Document, float]] = self.vector_store.similarity_search_with_score(query=claim,k=top_k)
        print(f'type of results_with_scores: {type(results_with_scores)}')
        # 6. Parse back to Dictionary format
        results = []
        scores = []
        for doc, score in results_with_scores:
            print(f'{doc}')
            scores.append(score)
            results.append({
                "statement": doc.page_content,
                "source": doc.metadata.get("source"),
                "date": doc.metadata.get("date"),
                "tags": doc.metadata.get("tags", []),
                "score": score
            })
        
        print(f"Retrieved {len(results)} results for claim: {claim}")
        for res in results:
            print(f"- {res['statement']} (Source: {res['source']}, Date: {res['date']})")
        return results, max(scores) if scores else 0.0

    def close(self):
        """Clean up the client connection."""
        if self.client:
            self.client.close()