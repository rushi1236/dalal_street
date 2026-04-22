#!/usr/bin/env python3
"""
Embedding Validation Script

Validates ChromaDB embeddings quality and retrieval for one embedding namespace.

Default target:
  data/processed/embeddings/six_new/

Usage:
    python validate_embeddings.py
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import chromadb
from chromadb.config import Settings
import requests

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.file_helpers import safe_read_json
from utils.logging_config import LogProgress, get_logger

logger = get_logger()

OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "nomic-embed-text"
EXPECTED_COLLECTIONS = ("corporate_overview", "operational_mda")
EXPECTED_EMBEDDING_DIM = 768


class EmbeddingValidator:
    """Validate one ChromaDB namespace created by the embedding pipeline."""

    def __init__(self, embeddings_dir: Path, chunks_dir: Path, model: str = DEFAULT_MODEL):
        self.embeddings_dir = Path(embeddings_dir)
        self.chunks_dir = Path(chunks_dir)
        self.chroma_path = self.embeddings_dir / "chroma_db"
        self.model = model
        self.client = None
        self.validation_results: Dict = {
            "embeddings_dir": str(self.embeddings_dir),
            "chroma_path": str(self.chroma_path),
            "model": model,
        }

    def run(self) -> int:
        """Execute validation."""
        logger.info("=" * 70)
        logger.info("EMBEDDING VALIDATION")
        logger.info("=" * 70)
        logger.info(f"Namespace: {self.embeddings_dir}")
        logger.info("")

        logger.info("Loading ChromaDB...")
        self._load_chromadb()
        logger.info("")

        logger.info("Validating embedding report...")
        self._validate_embedding_report()
        logger.info("")

        logger.info("Validating collections...")
        self._validate_collections()
        logger.info("")

        logger.info("Testing retrieval...")
        self._test_retrieval()
        logger.info("")

        self._print_summary()
        return 0

    def _load_chromadb(self) -> None:
        """Load persistent ChromaDB client."""
        if not self.chroma_path.exists():
            logger.error(f"ChromaDB not found: {self.chroma_path}")
            sys.exit(1)

        self.client = chromadb.PersistentClient(
            path=str(self.chroma_path),
            settings=Settings(anonymized_telemetry=False),
        )

        logger.info(f"  ✓ Loaded from: {self.chroma_path}")

    def _validate_embedding_report(self) -> None:
        """Validate that the embedding report is present and internally consistent."""
        report_file = self.embeddings_dir / "embedding_report.json"
        report = safe_read_json(report_file)

        if not report:
            logger.warning(f"  ⚠ Embedding report not found or invalid: {report_file}")
            self.validation_results["embedding_report"] = {
                "status": "MISSING",
                "path": str(report_file),
            }
            return

        stats = report.get("statistics", {})
        collections_stats = stats.get("collections", {})
        issues = []

        for collection_name, coll_stats in collections_stats.items():
            expected = coll_stats.get("chunks", 0)
            embedded = coll_stats.get("embedded", 0)
            failed = coll_stats.get("failed", 0)

            if embedded + failed != expected:
                issues.append(
                    f"{collection_name}: embedded+failed ({embedded + failed}) != expected ({expected})"
                )

        self.validation_results["embedding_report"] = {
            "status": "PASSED" if not issues else "WARNING",
            "path": str(report_file),
            "issues": issues,
            "collections": collections_stats,
        }

        if issues:
            logger.warning("  ⚠ Report stats issues found")
            for issue in issues:
                logger.warning(f"     {issue}")
        else:
            logger.info("  ✓ Embedding report validated")

    def _expected_counts_from_chunks(self) -> Dict[str, int]:
        """Calculate expected chunk counts directly from chunk JSON files."""
        counts = {collection: 0 for collection in EXPECTED_COLLECTIONS}

        for chunk_file in sorted(self.chunks_dir.rglob("*_chunks.json")):
            data = safe_read_json(chunk_file)
            if not data:
                continue

            section = data.get("metadata", {}).get("section")
            if section not in counts:
                continue

            counts[section] += len(data.get("chunks", []))

        return counts

    def _validate_collections(self) -> None:
        """Validate collection structure, counts, and sample content."""
        expected_counts = self._expected_counts_from_chunks()
        collection_results = {}

        for collection_name in EXPECTED_COLLECTIONS:
            logger.info(f"  Validating: {collection_name}")

            try:
                collection = self.client.get_collection(collection_name)
            except Exception:
                logger.error("    ✗ Collection not found")
                collection_results[collection_name] = {
                    "status": "MISSING",
                    "count": 0,
                    "issues": ["Collection not found"],
                }
                continue

            count = collection.count()
            sample = collection.get(limit=10, include=["embeddings", "documents", "metadatas"])
            result = {
                "status": "PASSED",
                "count": count,
                "expected_count": expected_counts.get(collection_name, 0),
                "has_documents": bool(sample.get("documents")),
                "has_metadatas": bool(sample.get("metadatas")),
                "has_embeddings": bool(sample.get("embeddings")),
                "issues": [],
            }

            if count == 0:
                result["issues"].append("Collection is empty")
                result["status"] = "FAILED"

            if count != result["expected_count"]:
                result["issues"].append(
                    f"Count mismatch: expected {result['expected_count']}, got {count}"
                )
                result["status"] = "FAILED"

            if not result["has_documents"]:
                result["issues"].append("Missing documents")
                result["status"] = "FAILED"

            if not result["has_metadatas"]:
                result["issues"].append("Missing metadata")
                result["status"] = "FAILED"

            if not result["has_embeddings"]:
                result["issues"].append("Missing embeddings")
                result["status"] = "FAILED"

            if result["has_embeddings"]:
                zero_vectors = []
                for index, embedding in enumerate(sample["embeddings"]):
                    if embedding and all(value == 0.0 for value in embedding):
                        zero_vectors.append(sample["ids"][index])

                    if embedding and len(embedding) != EXPECTED_EMBEDDING_DIM:
                        result["issues"].append(
                            f"Embedding dimension mismatch in sample: got {len(embedding)}"
                        )
                        result["status"] = "FAILED"
                        break

                if zero_vectors:
                    result["issues"].append(f"Zero vectors found: {zero_vectors}")
                    result["status"] = "FAILED"

            if result["has_metadatas"]:
                required_fields = ["company", "year", "section"]
                for metadata in sample["metadatas"]:
                    missing = [field for field in required_fields if field not in metadata]
                    if missing:
                        result["issues"].append(f"Missing metadata fields: {missing}")
                        result["status"] = "FAILED"
                        break

            collection_results[collection_name] = result

            if result["status"] == "PASSED":
                logger.info(
                    "    ✓ %d chunks, expected %d",
                    result["count"],
                    result["expected_count"],
                )
            else:
                logger.error(f"    ✗ {result['issues']}")

        self.validation_results["collections"] = collection_results

    def _test_retrieval(self) -> None:
        """Run simple retrieval smoke tests against both collections."""
        tests = [
            {
                "collection": "corporate_overview",
                "query": "What are the strategic initiatives?",
                "filter": None,
                "expected_similarity": 0.50,
            },
            {
                "collection": "operational_mda",
                "query": "How did revenue grow?",
                "filter": None,
                "expected_similarity": 0.50,
            },
            {
                "collection": "corporate_overview",
                "query": "margin compression challenges",
                "filter": {"year": "FY25"},
                "expected_similarity": 0.45,
            },
        ]

        results = []

        for test in tests:
            logger.info(f"  Testing: {test['query']}")

            try:
                collection = self.client.get_collection(test["collection"])
                response = requests.post(
                    f"{OLLAMA_URL}/api/embeddings",
                    json={"model": self.model, "prompt": test["query"]},
                    timeout=30,
                )

                if response.status_code != 200:
                    raise RuntimeError(f"Query embedding failed: HTTP {response.status_code}")

                query_embedding = response.json().get("embedding", [])
                if not query_embedding or len(query_embedding) != EXPECTED_EMBEDDING_DIM:
                    raise RuntimeError("Invalid query embedding dimension")

                query_result = collection.query(
                    query_embeddings=[query_embedding],
                    where=test["filter"],
                    n_results=5,
                )

                distances = query_result.get("distances", [[]])[0]
                similarities = [1 - distance for distance in distances] if distances else []
                avg_similarity = (
                    sum(similarities) / len(similarities) if similarities else 0.0
                )

                result = {
                    "query": test["query"],
                    "collection": test["collection"],
                    "results_count": len(query_result.get("ids", [[]])[0]),
                    "avg_similarity": avg_similarity,
                    "passed": avg_similarity >= test["expected_similarity"],
                }
                results.append(result)

                if result["passed"]:
                    logger.info(
                        "    ✓ %d results, avg similarity %.3f",
                        result["results_count"],
                        avg_similarity,
                    )
                else:
                    logger.warning(
                        "    ⚠ Low similarity %.3f (expected >= %.2f)",
                        avg_similarity,
                        test["expected_similarity"],
                    )
            except Exception as exc:
                logger.error(f"    ✗ Query failed: {exc}")
                results.append(
                    {
                        "query": test["query"],
                        "collection": test["collection"],
                        "error": str(exc),
                        "passed": False,
                    }
                )

        self.validation_results["retrieval_tests"] = results

    def _print_summary(self) -> None:
        """Print summary and save validation report."""
        logger.info("=" * 70)
        logger.info("VALIDATION SUMMARY")
        logger.info("=" * 70)

        all_passed = True
        collections = self.validation_results.get("collections", {})

        logger.info("Collections:")
        for collection_name, result in collections.items():
            status = result.get("status", "UNKNOWN")
            count = result.get("count", 0)

            if status == "PASSED":
                logger.info(f"  ✓ {collection_name:25s} {count:4d} chunks")
            else:
                logger.error(f"  ✗ {collection_name:25s} {status}")
                all_passed = False

        logger.info("")

        retrieval_tests = self.validation_results.get("retrieval_tests", [])
        passed_tests = sum(1 for test in retrieval_tests if test.get("passed"))
        logger.info(f"Retrieval Tests: {passed_tests}/{len(retrieval_tests)} passed")
        if passed_tests != len(retrieval_tests):
            all_passed = False

        logger.info("")

        if all_passed:
            logger.info("✓ VALIDATION PASSED - Embeddings are ready")
        else:
            logger.error("✗ VALIDATION FAILED - Review issues above")

        logger.info("=" * 70)

        report_file = self.embeddings_dir / "validation_report.json"
        self.embeddings_dir.mkdir(parents=True, exist_ok=True)
        with open(report_file, "w", encoding="utf-8") as file:
            json.dump(self.validation_results, file, indent=2, ensure_ascii=False)

        logger.info(f"Validation report saved: {report_file}")


def main() -> int:
    """CLI entrypoint."""
    base_dir = Path(__file__).resolve().parent.parent.parent

    parser = argparse.ArgumentParser(description="Validate one embedding namespace")
    parser.add_argument(
        "--embeddings-root",
        type=Path,
        default=base_dir / "data" / "processed" / "embeddings",
        help="Root directory containing embedding namespaces",
    )
    parser.add_argument(
        "--dataset-name",
        default="six_new",
        help="Embedding namespace subdirectory name",
    )
    parser.add_argument(
        "--chunks-dir",
        type=Path,
        default=base_dir / "data" / "processed" / "chunks",
        help="Chunk directory used to derive expected counts",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Ollama embedding model name",
    )

    args = parser.parse_args()

    embeddings_dir = args.embeddings_root / args.dataset_name

    if not embeddings_dir.exists():
        logger.error(f"Embeddings namespace not found: {embeddings_dir}")
        logger.info("Run embedding_pipeline.py first.")
        return 1

    if not args.chunks_dir.exists():
        logger.error(f"Chunks directory not found: {args.chunks_dir}")
        return 1

    with LogProgress(logger, "Embedding validation"):
        validator = EmbeddingValidator(
            embeddings_dir=embeddings_dir,
            chunks_dir=args.chunks_dir,
            model=args.model,
        )
        return validator.run()


if __name__ == "__main__":
    sys.exit(main())
