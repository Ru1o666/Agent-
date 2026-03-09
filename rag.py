from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
from langchain_core.documents import Document


class SimpleKnowledgeBase:
    def __init__(self, knowledge_dir: str | Path) -> None:
        self.knowledge_dir = Path(knowledge_dir)
        self.documents = self._load_documents()
        self.vocabulary, self.doc_vectors = self._build_index(self.documents)

    def _load_documents(self) -> List[Document]:
        documents: List[Document] = []
        for path in sorted(self.knowledge_dir.glob("*.md")):
            content = path.read_text(encoding="utf-8")
            documents.append(Document(page_content=content, metadata={"source": str(path)}))
        return documents

    def _tokenize(self, text: str) -> list[str]:
        normalized = text.lower().replace("\n", " ")
        return [token for token in normalized.split(" ") if token.strip()]

    def _build_index(self, documents: List[Document]) -> tuple[list[str], np.ndarray]:
        vocabulary: list[str] = []
        for document in documents:
            for token in self._tokenize(document.page_content):
                if token not in vocabulary:
                    vocabulary.append(token)

        if not vocabulary:
            return [], np.empty((0, 0), dtype=float)

        vectors = []
        for document in documents:
            tokens = self._tokenize(document.page_content)
            vectors.append([tokens.count(word) for word in vocabulary])

        return vocabulary, np.array(vectors, dtype=float)

    def _vectorize(self, text: str) -> np.ndarray:
        tokens = self._tokenize(text)
        if not self.vocabulary:
            return np.empty((0,), dtype=float)
        return np.array([tokens.count(word) for word in self.vocabulary], dtype=float)

    def retrieve(self, query: str, top_k: int = 3) -> List[Document]:
        if not self.documents or self.doc_vectors.size == 0:
            return []

        query_vector = self._vectorize(query)
        if query_vector.size == 0 or np.allclose(query_vector, 0):
            return self.documents[:top_k]

        doc_norm = np.linalg.norm(self.doc_vectors, axis=1)
        query_norm = np.linalg.norm(query_vector)
        similarity = (self.doc_vectors @ query_vector) / (doc_norm * query_norm + 1e-8)
        top_indices = np.argsort(similarity)[::-1][:top_k]
        return [self.documents[index] for index in top_indices]

    def format_context(self, query: str, top_k: int = 3) -> str:
        docs = self.retrieve(query, top_k=top_k)
        if not docs:
            return "没有可用知识库内容。"

        chunks = []
        for idx, document in enumerate(docs, start=1):
            source = document.metadata.get("source", "unknown")
            chunks.append(f"[知识片段 {idx} | 来源: {source}]\n{document.page_content}")
        return "\n\n".join(chunks)
