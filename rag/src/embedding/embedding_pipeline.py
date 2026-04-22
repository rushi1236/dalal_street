#!/usr/bin/env python3
"""
Embedding Pipeline - Dalal Street RAG System

Embeds chunked narrative text into ChromaDB using Ollama's
`nomic-embed-text` model.

Default output namespace:
  data/processed/embeddings/six_new/
    chroma_db/
    embedding_report.json

Usage:
    python embedding_pipeline.py
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chromadb
from chromadb.config import Settings
import requests

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.file_helpers import safe_read_json
from utils.logging_config import LogProgress, get_logger

logger = get_logger()

OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "nomic-embed-text"
EXPECTED_EMBEDDING_DIM = 768
COLLECTION_SPECS = {
    "corporate_overview": {
        "description": "Corporate Overview - Chairman's Message, Strategic Initiatives",
        "priority": "high",
        "content_type": "explanation",
    },
    "operational_mda": {
        "description": "Operational MD&A - Business Performance, Market Analysis",
        "priority": "medium",
        "content_type": "factual",
    },
}


class EmbeddingPipeline:
    """Embed chunk files into a ChromaDB namespace."""

    def __init__(
        self,
        chunks_dir: Path,
        output_dir: Path,
        model: str = DEFAULT_MODEL,
        batch_size: int = 50,
        reset_db: bool = True,
        retry_failed_only: bool = False,
    ):
        self.chunks_dir = Path(chunks_dir)
        self.output_dir = Path(output_dir)
        self.chroma_path = self.output_dir / "chroma_db"
        self.model = model
        self.batch_size = batch_size
        self.reset_db = reset_db
        self.retry_failed_only = retry_failed_only

        self.stats = {
            "chunks_loaded": 0,
            "chunks_embedded": 0,
            "chunks_failed": 0,
            "batches_processed": 0,
            "collections": {},
        }

        self.client: Optional[chromadb.PersistentClient] = None
        self.collections: Dict[str, chromadb.Collection] = {}
        self.target_chunk_totals = {name: 0 for name in COLLECTION_SPECS}

    def run(self) -> int:
        """Execute the full embedding pipeline."""
        logger.info("=" * 70)
        logger.info("EMBEDDING PIPELINE")
        logger.info("=" * 70)
        logger.info(f"Output namespace: {self.output_dir}")
        logger.info("")

        logger.info("Step 1: Validating prerequisites...")
        if not self._validate_prerequisites():
            logger.error("Prerequisites validation failed!")
            return 1
        logger.info("  ✓ Prerequisites validated")
        logger.info("")

        logger.info("Step 2: Initializing ChromaDB...")
        self._initialize_chromadb()
        logger.info("  ✓ ChromaDB initialized")
        logger.info("")

        logger.info("Step 3: Loading chunks...")
        chunks_by_collection = self._load_chunks()
        logger.info(f"  ✓ Loaded {self.stats['chunks_loaded']} chunks")
        logger.info("")

        logger.info("Step 4: Embedding collections...")
        for collection_name, chunks in chunks_by_collection.items():
            logger.info(f"  Embedding {collection_name}...")
            self._embed_collection(collection_name, chunks)
            logger.info(
                "    ✓ %d/%d chunks embedded",
                self.stats["collections"][collection_name]["embedded"],
                self.stats["collections"][collection_name]["chunks"],
            )
        if self.retry_failed_only:
            self.stats["chunks_embedded"] = sum(
                collection_stats["embedded"]
                for collection_stats in self.stats["collections"].values()
            )
            self.stats["chunks_failed"] = sum(
                collection_stats["failed"]
                for collection_stats in self.stats["collections"].values()
            )
        logger.info("")

        logger.info("Step 5: Validating embeddings...")
        validation = self._validate_embeddings()
        logger.info("  ✓ Validation complete")
        logger.info("")

        logger.info("Step 6: Generating report...")
        self._generate_report(validation)
        logger.info("  ✓ Report saved")
        logger.info("")

        self._print_summary()
        return 0

    def _validate_prerequisites(self) -> bool:
        """Validate Ollama availability, model presence, and chunk inputs."""
        try:
            response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
            if response.status_code != 200:
                logger.error("Ollama is not responding. Start it with: ollama serve")
                return False
        except requests.exceptions.ConnectionError:
            logger.error("Cannot connect to Ollama. Start it with: ollama serve")
            return False

        try:
            models = response.json().get("models", [])
            model_names = [model.get("name", "").split(":")[0] for model in models]
            if self.model not in model_names:
                logger.error(
                    "Model '%s' not found. Pull it with: ollama pull %s",
                    self.model,
                    self.model,
                )
                return False
        except Exception as exc:
            logger.error(f"Error checking Ollama models: {exc}")
            return False

        if not self.chunks_dir.exists():
            logger.error(f"Chunks directory not found: {self.chunks_dir}")
            return False

        chunk_files = sorted(self.chunks_dir.rglob("*_chunks.json"))
        if not chunk_files:
            logger.error(f"No chunk files found in {self.chunks_dir}")
            return False

        logger.info(f"  ✓ Ollama running with model: {self.model}")
        logger.info(f"  ✓ Found {len(chunk_files)} chunk files")
        return True

    def _initialize_chromadb(self) -> None:
        """Initialize a persistent Chroma client and two collections."""
        self.chroma_path.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(self.chroma_path),
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True,
            ),
        )

        if self.reset_db:
            logger.info("  ⚠ Resetting namespace collections before embedding")
            for collection_name in COLLECTION_SPECS:
                try:
                    self.client.delete_collection(collection_name)
                except Exception:
                    pass

        for collection_name, spec in COLLECTION_SPECS.items():
            self.collections[collection_name] = self.client.get_or_create_collection(
                name=collection_name,
                metadata={
                    "description": spec["description"],
                    "hnsw:space": "cosine",
                    "priority": spec["priority"],
                    "content_type": spec["content_type"],
                },
            )

        logger.info(f"  ✓ Collections: {list(self.collections.keys())}")

    def _load_chunks(self) -> Dict[str, List[Dict]]:
        """Load all chunk files and group them by section/collection."""
        chunks_by_collection = {name: [] for name in COLLECTION_SPECS}

        for chunk_file in sorted(self.chunks_dir.rglob("*_chunks.json")):
            data = safe_read_json(chunk_file)
            if not data or "chunks" not in data:
                logger.warning(f"  ⚠ Invalid chunk file: {chunk_file}")
                continue

            section = data.get("metadata", {}).get("section")
            if section not in chunks_by_collection:
                logger.warning(f"  ⚠ Unknown section '{section}' in {chunk_file.name}")
                continue

            for chunk in data["chunks"]:
                if not all(key in chunk for key in ("chunk_id", "text", "metadata")):
                    logger.warning(f"  ⚠ Invalid chunk structure in {chunk_file.name}")
                    continue

                chunks_by_collection[section].append(chunk)

        for collection_name, chunks in chunks_by_collection.items():
            self.target_chunk_totals[collection_name] = len(chunks)

            if self.retry_failed_only:
                existing_ids = self._get_existing_ids(collection_name)
                if existing_ids:
                    missing_chunks = [
                        chunk for chunk in chunks
                        if chunk["chunk_id"] not in existing_ids
                    ]
                    already_embedded_count = len(chunks) - len(missing_chunks)
                    chunks_by_collection[collection_name] = missing_chunks
                    logger.info(
                        "  %s: %d already embedded, %d missing",
                        collection_name,
                        already_embedded_count,
                        len(missing_chunks),
                    )
                else:
                    logger.info(
                        "  %s: 0 already embedded, %d missing",
                        collection_name,
                        len(chunks),
                    )

            logger.info(
                "  %s: %d chunks queued for embedding",
                collection_name,
                len(chunks_by_collection[collection_name]),
            )

        self.stats["chunks_loaded"] = sum(
            len(chunks) for chunks in chunks_by_collection.values()
        )

        return chunks_by_collection

    def _embed_collection(self, collection_name: str, chunks: List[Dict]) -> None:
        """Embed one chunk collection into ChromaDB."""
        collection = self.collections[collection_name]
        collection_embedded = 0
        collection_failed = 0
        total_target_chunks = self.target_chunk_totals.get(collection_name, len(chunks))
        failed_chunks: List[Dict] = []
        total_batches = (len(chunks) + self.batch_size - 1) // self.batch_size if chunks else 0

        for batch_start in range(0, len(chunks), self.batch_size):
            batch = chunks[batch_start:batch_start + self.batch_size]
            batch_num = batch_start // self.batch_size + 1

            try:
                ids = [chunk["chunk_id"] for chunk in batch]
                texts = [chunk["text"] for chunk in batch]
                metadatas = [self._prepare_metadata(chunk["metadata"]) for chunk in batch]

                embeddings, failed_indices = self._embed_texts(texts, ids)

                if failed_indices:
                    failed_chunks.extend(batch[index] for index in failed_indices)
                    valid_indices = [index for index in range(len(batch)) if index not in failed_indices]
                    ids = [ids[index] for index in valid_indices]
                    texts = [texts[index] for index in valid_indices]
                    metadatas = [metadatas[index] for index in valid_indices]
                    embeddings = [embeddings[index] for index in valid_indices]

                    collection_failed += len(failed_indices)
                    self.stats["chunks_failed"] += len(failed_indices)

                if ids:
                    collection.upsert(
                        ids=ids,
                        embeddings=embeddings,
                        documents=texts,
                        metadatas=metadatas,
                    )
                    collection_embedded += len(ids)
                    self.stats["chunks_embedded"] += len(ids)

                self.stats["batches_processed"] += 1
                logger.info(
                    "    Batch %d/%d: %d embedded, %d failed",
                    batch_num,
                    total_batches,
                    len(ids),
                    len(failed_indices),
                )
            except Exception as exc:
                logger.error(f"    ✗ Batch {batch_num} failed: {exc}")
                failed_chunks.extend(batch)
                collection_failed += len(batch)
                self.stats["chunks_failed"] += len(batch)

        recovered_chunks = 0
        if failed_chunks:
            logger.info(
                "    Retrying %d failed chunks individually...",
                len(failed_chunks),
            )
            for index, chunk in enumerate(failed_chunks, start=1):
                chunk_id = chunk["chunk_id"]
                embeddings, failed_indices = self._embed_texts(
                    [chunk["text"]],
                    [chunk_id],
                )

                if not failed_indices and embeddings and embeddings[0] is not None:
                    collection.upsert(
                        ids=[chunk_id],
                        embeddings=[embeddings[0]],
                        documents=[chunk["text"]],
                        metadatas=[self._prepare_metadata(chunk["metadata"])],
                    )
                    recovered_chunks += 1
                    collection_embedded += 1
                    collection_failed -= 1
                    self.stats["chunks_embedded"] += 1
                    self.stats["chunks_failed"] -= 1

                if index < len(failed_chunks):
                    time.sleep(3)

            logger.info(
                "    Recovered %d/%d failed chunks on individual retry",
                recovered_chunks,
                len(failed_chunks),
            )

        if self.retry_failed_only:
            collection_embedded = collection.count()
            collection_failed = max(total_target_chunks - collection_embedded, 0)

        self.stats["collections"][collection_name] = {
            "chunks": total_target_chunks,
            "embedded": collection_embedded,
            "failed": collection_failed,
        }

    def _get_existing_ids(self, collection_name: str) -> set[str]:
        """Return existing chunk IDs for a collection from ChromaDB."""
        collection = self.collections[collection_name]
        existing_ids = set()
        offset = 0
        page_size = 1000

        while True:
            batch = collection.get(limit=page_size, offset=offset)
            ids = batch.get("ids", [])
            if not ids:
                break

            existing_ids.update(ids)
            if len(ids) < page_size:
                break

            offset += len(ids)

        return existing_ids

    def _embed_texts(
        self,
        texts: List[str],
        chunk_ids: List[str],
    ) -> Tuple[List[Optional[List[float]]], List[int]]:
        """Embed a batch of texts via Ollama and return failed indices if any."""
        for attempt in range(1, 4):
            try:
                response = requests.post(
                    f"{OLLAMA_URL}/api/embed",
                    json={"model": self.model, "input": texts},
                    timeout=180,
                )

                # Older Ollama builds expose only /api/embeddings. Fallback if needed.
                if response.status_code == 404:
                    return self._embed_texts_fallback(texts, chunk_ids)

                if response.status_code != 200:
                    logger.error(
                        "Batch embedding failed (attempt %d/3): HTTP %s",
                        attempt,
                        response.status_code,
                    )
                else:
                    payload = response.json()
                    batch_embeddings = payload.get("embeddings", [])
                    if len(batch_embeddings) != len(texts):
                        logger.error(
                            "Batch embedding count mismatch (attempt %d/3): expected %d, got %d",
                            attempt,
                            len(texts),
                            len(batch_embeddings),
                        )
                    else:
                        embeddings: List[Optional[List[float]]] = []
                        failed_indices: List[int] = []

                        for index, (embedding, chunk_id) in enumerate(zip(batch_embeddings, chunk_ids)):
                            if not embedding or len(embedding) != EXPECTED_EMBEDDING_DIM:
                                logger.error(
                                    "Invalid embedding for %s: expected %d dims, got %d",
                                    chunk_id,
                                    EXPECTED_EMBEDDING_DIM,
                                    len(embedding) if embedding else 0,
                                )
                                embeddings.append(None)
                                failed_indices.append(index)
                            else:
                                embeddings.append(embedding)

                        return embeddings, failed_indices

            except requests.exceptions.Timeout:
                logger.error(
                    "Batch embedding timeout for %d texts (attempt %d/3)",
                    len(texts),
                    attempt,
                )
            except Exception as exc:
                logger.error(f"Batch embedding error (attempt {attempt}/3): {exc}")

            if attempt < 3:
                time.sleep(5)

        return [None] * len(texts), list(range(len(texts)))

    def _embed_texts_fallback(
        self,
        texts: List[str],
        chunk_ids: List[str],
    ) -> Tuple[List[Optional[List[float]]], List[int]]:
        """Fallback for Ollama builds that only support /api/embeddings."""
        embeddings: List[Optional[List[float]]] = []
        failed_indices: List[int] = []

        for index, (text, chunk_id) in enumerate(zip(texts, chunk_ids)):
            embedding: Optional[List[float]] = None

            for attempt in range(1, 4):
                try:
                    response = requests.post(
                        f"{OLLAMA_URL}/api/embeddings",
                        json={"model": self.model, "prompt": text},
                        timeout=30,
                    )

                    if response.status_code != 200:
                        logger.error(
                            "Embedding failed for %s (attempt %d/3): HTTP %s",
                            chunk_id,
                            attempt,
                            response.status_code,
                        )
                    else:
                        embedding = response.json().get("embedding", [])
                        if not embedding or len(embedding) != EXPECTED_EMBEDDING_DIM:
                            logger.error(
                                "Invalid embedding for %s: expected %d dims, got %d",
                                chunk_id,
                                EXPECTED_EMBEDDING_DIM,
                                len(embedding) if embedding else 0,
                            )
                        else:
                            break
                except requests.exceptions.Timeout:
                    logger.error(
                        "Embedding timeout for %s (attempt %d/3)",
                        chunk_id,
                        attempt,
                    )
                except Exception as exc:
                    logger.error(
                        "Embedding error for %s (attempt %d/3): %s",
                        chunk_id,
                        attempt,
                        exc,
                    )

                if attempt < 3:
                    time.sleep(5)

            if embedding and len(embedding) == EXPECTED_EMBEDDING_DIM:
                embeddings.append(embedding)
            else:
                embeddings.append(None)
                failed_indices.append(index)

        return embeddings, failed_indices

    def _prepare_metadata(self, metadata: Dict) -> Dict:
        """Prepare JSON-serializable flat metadata for ChromaDB."""
        clean_metadata = {}

        for key, value in metadata.items():
            if value is None:
                continue

            if isinstance(value, list):
                if all(isinstance(item, int) for item in value):
                    clean_metadata[key] = ",".join(map(str, value))
                else:
                    clean_metadata[key] = json.dumps(value)
            elif isinstance(value, dict):
                clean_metadata[key] = json.dumps(value)
            elif isinstance(value, (str, int, float, bool)):
                clean_metadata[key] = value

        return clean_metadata

    def _validate_embeddings(self) -> Dict:
        """Run a lightweight internal validation over the embedded collections."""
        validation = {
            "timestamp": datetime.now().isoformat(),
            "collections": {},
            "issues": [],
            "status": "PASSED",
        }

        for collection_name, collection in self.collections.items():
            count = collection.count()
            sample = collection.get(limit=10, include=["embeddings", "documents", "metadatas"])
            expected = self.stats["collections"].get(collection_name, {}).get("embedded", 0)

            validation["collections"][collection_name] = {
                "count": count,
                "expected_count": expected,
                "sample_ids": sample.get("ids", [])[:5],
                "has_embeddings": bool(sample.get("embeddings")),
                "has_documents": bool(sample.get("documents")),
                "has_metadatas": bool(sample.get("metadatas")),
            }

            if count != expected:
                issue = f"{collection_name}: expected {expected} chunks, found {count}"
                validation["issues"].append(issue)
                logger.warning(f"  ⚠ {issue}")

        if validation["issues"]:
            validation["status"] = "FAILED"

        return validation

    def _generate_report(self, validation: Dict) -> None:
        """Persist embedding report JSON."""
        report = {
            "embedding_date": datetime.now().isoformat(),
            "output_dir": str(self.output_dir),
            "chroma_path": str(self.chroma_path),
            "model": self.model,
            "batch_size": self.batch_size,
            "statistics": self.stats,
            "validation": validation,
        }

        report_file = self.output_dir / "embedding_report.json"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with open(report_file, "w", encoding="utf-8") as file:
            json.dump(report, file, indent=2, ensure_ascii=False)

        logger.info(f"  Report: {report_file}")

    def _print_summary(self) -> None:
        """Print summary after embedding completes."""
        logger.info("=" * 70)
        logger.info("EMBEDDING SUMMARY")
        logger.info("=" * 70)
        logger.info(f"Chunks Loaded: {self.stats['chunks_loaded']}")
        logger.info(f"Chunks Embedded: {self.stats['chunks_embedded']}")
        logger.info(f"Chunks Failed: {self.stats['chunks_failed']}")
        logger.info(f"Batches Processed: {self.stats['batches_processed']}")
        logger.info("")

        logger.info("Collections:")
        for collection_name in COLLECTION_SPECS:
            count = self.collections[collection_name].count()
            logger.info(f"  {collection_name:25s} {count:4d} chunks")
        logger.info("")

        if self.stats["chunks_failed"] == 0:
            logger.info("✓ EMBEDDING COMPLETE - All chunks embedded successfully")
        else:
            logger.warning(
                "⚠ EMBEDDING COMPLETE - %d chunks failed",
                self.stats["chunks_failed"],
            )

        logger.info("=" * 70)


def main() -> int:
    """CLI entrypoint."""
    base_dir = Path(__file__).resolve().parent.parent.parent

    parser = argparse.ArgumentParser(description="Embed chunk files into ChromaDB")
    parser.add_argument(
        "--chunks-dir",
        type=Path,
        default=base_dir / "data" / "processed" / "chunks",
        help="Directory containing chunk JSON files",
    )
    parser.add_argument(
        "--embeddings-root",
        type=Path,
        default=base_dir / "data" / "processed" / "embeddings",
        help="Root directory for embedding outputs",
    )
    parser.add_argument(
        "--dataset-name",
        default="six_new",
        help="Subdirectory name under embeddings root for this embedding namespace",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Ollama embedding model name",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="Batch size for writing to ChromaDB",
    )
    parser.add_argument(
        "--no-reset-db",
        action="store_true",
        help="Do not reset collections inside the target namespace before embedding",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Only embed chunk IDs missing from the existing ChromaDB namespace",
    )

    args = parser.parse_args()

    if not args.chunks_dir.exists():
        logger.error(f"Chunks directory not found: {args.chunks_dir}")
        return 1

    output_dir = args.embeddings_root / args.dataset_name

    with LogProgress(logger, "Embedding pipeline"):
        pipeline = EmbeddingPipeline(
            chunks_dir=args.chunks_dir,
            output_dir=output_dir,
            model=args.model,
            batch_size=args.batch_size,
            reset_db=False if args.retry_failed else not args.no_reset_db,
            retry_failed_only=args.retry_failed,
        )
        return pipeline.run()


if __name__ == "__main__":
    sys.exit(main())
