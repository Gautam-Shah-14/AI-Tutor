from __future__ import annotations

import os
from pathlib import Path
from typing import Any, List

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CHROMA_PATH = BASE_DIR / "outputs" / "chroma_db"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class VectorService:
    def __init__(self) -> None:
        self.client: Any | None = None
        self.embedder: SentenceTransformer | None = None
        chroma_path = os.getenv("CHROMA_PATH", str(DEFAULT_CHROMA_PATH))
        self.chroma_path = self._resolve_path(chroma_path)
        self.embedding_model = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        self.meta_collection: Any | None = None
        os.makedirs(self.chroma_path, exist_ok=True)

    def init(self) -> None:
        print("VectorService: initializing ChromaDB and embedding model")

        try:
            self.client = chromadb.PersistentClient(
                path=str(self.chroma_path),
                settings=Settings(anonymized_telemetry=False),
            )
            self.meta_collection = self.client.get_or_create_collection("session_meta")
            self.embedder = SentenceTransformer(self.embedding_model)
            print("VectorService: initialization complete")
        except Exception as exc:
            raise RuntimeError(f"Failed to initialize vector service: {exc}") from exc

    def _resolve_path(self, configured_path: str) -> Path:
        path = Path(configured_path)
        if path.is_absolute():
            return path
        return (BASE_DIR / path).resolve()

    def _require_ready(self) -> None:
        if self.client is None or self.embedder is None or self.meta_collection is None:
            raise RuntimeError("Vector service is not initialized. Call init() first.")

    def _get_collection(self, chat_id: str) -> Any:
        self._require_ready()
        collection_name = f"session-{chat_id.replace('-', '')[:40]}"
        return self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def store_chunks(self, chat_id: str, chunks: List[str], language: str) -> None:
        self._require_ready()
        print(f"VectorService: storing {len(chunks)} chunks for chat_id={chat_id}")

        try:
            self.meta_collection.upsert(
                ids=[chat_id],
                documents=[language],
                metadatas=[{"chat_id": chat_id, "language": language}],
            )

            if not chunks:
                print("VectorService: no chunks to embed, session metadata stored only")
                return

            embeddings_array = self.embedder.encode(chunks, show_progress_bar=True)
            embeddings = (
                embeddings_array.tolist()
                if hasattr(embeddings_array, "tolist")
                else embeddings_array
            )

            collection = self._get_collection(chat_id)
            collection.upsert(
                ids=[f"{chat_id}-chunk-{index}" for index in range(len(chunks))],
                documents=chunks,
                embeddings=embeddings,
                metadatas=[
                    {"chunk_index": index, "language": language}
                    for index in range(len(chunks))
                ],
            )
            print("VectorService: chunks stored successfully")
        except Exception as exc:
            raise RuntimeError(f"Failed to store chunks in vector database: {exc}") from exc

    def search(self, chat_id: str, query: str, top_k: int = 4) -> List[str]:
        self._require_ready()
        print(f"VectorService: searching top {top_k} chunks for chat_id={chat_id}")

        try:
            collection = self._get_collection(chat_id)
            query_embedding_array = self.embedder.encode([query], show_progress_bar=False)
            query_embedding = (
                query_embedding_array[0].tolist()
                if hasattr(query_embedding_array[0], "tolist")
                else query_embedding_array[0]
            )
            results = collection.query(query_embeddings=[query_embedding], n_results=top_k)
            documents = results.get("documents", [])
            return documents[0] if documents else []
        except Exception as exc:
            print(f"VectorService: search failed: {exc}")
            return []

    def session_exists(self, chat_id: str) -> bool:
        try:
            self._require_ready()
            result = self.meta_collection.get(ids=[chat_id], include=["metadatas"])
            ids = result.get("ids", [])
            return bool(ids)
        except Exception as exc:
            print(f"VectorService: session existence check failed: {exc}")
            return False

    def get_session_language(self, chat_id: str) -> str:
        try:
            self._require_ready()
            result = self.meta_collection.get(ids=[chat_id], include=["documents", "metadatas"])
            metadatas = result.get("metadatas", [])
            if metadatas and metadatas[0]:
                return str(metadatas[0].get("language", "en"))

            documents = result.get("documents", [])
            if documents and documents[0]:
                return str(documents[0])

            return "en"
        except Exception as exc:
            print(f"VectorService: failed to read session language: {exc}")
            return "en"
