import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore, FastEmbedSparse, RetrievalMode
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    SparseVectorParams,
    SparseIndexParams,
    Filter,
    FieldCondition,
    MatchValue,
)

from src.hv_diagnose_demo.data_loader import erstelle_langchain_dokumente

load_dotenv()


def get_dense_embeddings(provider: str = "openai"):
    """Erstellt das Dense-Embedding-Modell passend zum gewählten Provider."""
    provider = provider.strip().lower()
    if provider == "openrouter":
        return OpenAIEmbeddings(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY"),
            model="openai/text-embedding-3-small",
        )
    return OpenAIEmbeddings(
        api_key=os.getenv("OPENAI_API_KEY"),
        model="text-embedding-3-small",
    )


class AutomotiveHybridRAG:
    """Qdrant Hybrid RAG (Dense Embeddings + Sparse BM25) mit Metadaten-Filter."""

    def __init__(self, daten_format: str = "csv", llm_provider: str = "openai"):
        self.daten_format = daten_format
        self.dense_embeddings = get_dense_embeddings(llm_provider)
        self.sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")

        self.client = QdrantClient(":memory:")
        self.collection_name = "hv_diagnose_hybrid"

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={"dense": VectorParams(size=1536, distance=Distance.COSINE)},
            sparse_vectors_config={
                "sparse": SparseVectorParams(index=SparseIndexParams(on_disk=False))
            },
        )

        self.vector_store = QdrantVectorStore(
            client=self.client,
            collection_name=self.collection_name,
            embedding=self.dense_embeddings,
            sparse_embedding=self.sparse_embeddings,
            retrieval_mode=RetrievalMode.HYBRID,
            vector_name="dense",
            sparse_vector_name="sparse",
        )

        dokumente = erstelle_langchain_dokumente(daten_format)
        self.vector_store.add_documents(dokumente)
        self.anzahl_dokumente = len(dokumente)

    def suche_wissen(self, suchanfrage: str, dtc_code: str | None = None, top_k: int = 4):
        """Führt eine Hybrid-Suche (Dense + Sparse) mit optionalem DTC-Filter durch."""
        qdrant_filter = None
        if dtc_code:
            qdrant_filter = Filter(
                must=[
                    FieldCondition(
                        key="metadata.dtc_code",
                        match=MatchValue(value=dtc_code),
                    )
                ]
            )

        return self.vector_store.similarity_search(
            query=suchanfrage,
            k=top_k,
            filter=qdrant_filter,
        )
