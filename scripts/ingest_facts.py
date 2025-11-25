from __future__ import annotations

import argparse
import uuid
from pathlib import Path
from typing import Dict, Iterable, List
import os

import pandas as pd
import weaviate
import weaviate.classes.config as wvc
from tqdm import tqdm

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_weaviate import WeaviateVectorStore
from langchain_core.documents import Document

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
print(f"Adding {BASE_DIR} to sys.path")
sys.path.append(str(BASE_DIR))

from src.fact_checker.config import EmbeddingConfig, WeaviateConfig


def build_client(cfg: WeaviateConfig) -> weaviate.WeaviateClient:
    """
    Builds a Weaviate v4 Client.
    """
    # Use weaviate.auth.ApiKey for v4 standard authentication
    auth = weaviate.auth.Auth.api_key(cfg.weaviate_api_key) if cfg.weaviate_api_key else None
    
    return weaviate.connect_to_weaviate_cloud(
            cluster_url=cfg.weaviate_url,
            auth_credentials=auth
        )


def recreate_collection(client: weaviate.WeaviateClient, class_name: str) -> None:
    """
    Recreates the collection using Weaviate v4 syntax.
    """
    if client.collections.exists(class_name):
        client.collections.delete(class_name)

    client.collections.create(
        name=class_name,
        description="Trusted fact statements ingested for fact checking.",
        properties=[
            wvc.Property(name="statement", data_type=wvc.DataType.TEXT),
            wvc.Property(name="source", data_type=wvc.DataType.TEXT),
            wvc.Property(name="date", data_type=wvc.DataType.TEXT),
            wvc.Property(name="tags", data_type=wvc.DataType.TEXT_ARRAY),
        ]
    )


def load_rows(path: Path) -> Iterable[Dict]:
    df = pd.read_csv(path)
    for _, row in df.iterrows():
        raw_tags = str(row.get("tags", ""))
        tags = [tag.strip() for tag in raw_tags.split(";") if tag.strip()]
        
        yield {
            "statement": row["statement"],
            "source": row.get("source", ""),
            "date": row.get("date", ""),
            "tags": tags,
        }


def ingest(data_file: Path) -> None:
    wcfg = WeaviateConfig()
    print(f"Weaviate Config: {wcfg}")
    ecfg = EmbeddingConfig()
    print(f"Embedding Config: {ecfg}")

    client = build_client(wcfg)
    
    try:
        recreate_collection(client, wcfg.class_name)

        # Initialize Embeddings with batch size optimization
        embeddings = HuggingFaceEmbeddings(
            model_name=ecfg.model_name,
            encode_kwargs={"batch_size": ecfg.batch_size}
        )

        # 

        rows = list(load_rows(data_file))
        documents: List[Document] = []

        # UPDATED: Direct 1-to-1 mapping (No chunking)
        for row in tqdm(rows, desc="Preparing documents"):
            doc = Document(
                page_content=str(row["statement"]), # Ensure it is a string
                metadata={
                    "source": row["source"],
                    "date": row["date"],
                    "tags": row["tags"],
                }
            )
            documents.append(doc)

        vector_store = WeaviateVectorStore(
            client=client,
            index_name=wcfg.class_name,
            text_key="statement",
            embedding=embeddings,
            attributes=["source", "date", "tags"]
        )

        print(f"Embedding and inserting {len(documents)} documents...")
        vector_store.add_documents(documents)

        print(f"Successfully ingested {len(rows)} base facts into '{wcfg.class_name}'.")

    finally:
        client.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Embed and upsert verified facts into Weaviate.")
    parser.add_argument("--data-file", type=Path, default=Path("data/verified_facts.csv"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ingest(args.data_file)