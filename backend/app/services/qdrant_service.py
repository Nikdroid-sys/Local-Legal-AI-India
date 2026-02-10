import logging
import os
import asyncio
from qdrant_client import QdrantClient, models
from typing import List, Dict, Any, Optional
from backend.app.schemas.legal_schemas import LegalChunk
from backend.app.services.embedding_service import get_embedding_service

logger = logging.getLogger(__name__)

class QdrantService:
    """
    Service for interacting with Qdrant, handling collection management,
    vector insertion, and search operations.
    Optimized for async and low-memory environments by using a sync client
    in a thread pool.
    """
    def __init__(self, host: str = "localhost", port: int = 6333):
        # Use the standard synchronous client, but increase the timeout
        self.client = QdrantClient(host=host, port=port, grpc_port=6334, prefer_grpc=True, timeout=60)
        self.vector_size: Optional[int] = None
        logger.info(f"QdrantService initialized with QdrantClient. Connecting to {host}:{port} using gRPC with a 60-second timeout.")

    async def _get_vector_size(self) -> int:
        """
        Determines the vector size from the embedding service.
        Caches the result for subsequent calls.
        """
        if self.vector_size is None:
            embedding_service = await get_embedding_service()
            dummy_embedding = await embedding_service.get_embeddings(["test"])
            self.vector_size = len(dummy_embedding[0])
            logger.info(f"Determined vector size from embedding service: {self.vector_size}")
        return self.vector_size

    async def create_collection_if_not_exists(self, collection_name: str):
        """
        Creates a Qdrant collection if it doesn't already exist.
        Now includes a full-text index on the 'content' field.
        """
        vector_size = await self._get_vector_size()

        try:
            # Use to_thread for the synchronous collection_exists call
            exists = await asyncio.to_thread(self.client.collection_exists, collection_name=collection_name)
            if not exists:
                logger.info(f"Collection '{collection_name}' not found. Creating a new one...")
                # Use to_thread for the synchronous create_collection call
                await asyncio.to_thread(
                    self.client.recreate_collection,
                    collection_name=collection_name,
                    vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
                    optimizers_config=models.OptimizersConfigDiff(
                        memmap_threshold=200,
                        indexing_threshold=10000,
                        flush_interval_sec=10,
                        max_optimization_threads=max(1, os.cpu_count() // 2)
                    ),
                    quantization_config=models.ScalarQuantization(
                        scalar=models.ScalarQuantizationConfig(
                            type=models.ScalarType.INT8,
                            quantile=0.99,
                            always_ram=False
                        ),
                    ),
                    hnsw_config=models.HnswConfigDiff(on_disk=True, m=0, payload_m=16)
                )

                # Create a full-text index on the 'content' field
                await asyncio.to_thread(
                    self.client.create_payload_index,
                    collection_name=collection_name,
                    field_name="content",
                    field_schema=models.TextIndexParams(
                        type="text",
                        tokenizer=models.TokenizerType.WORD,
                        min_token_len=2,
                        max_token_len=20,
                        lowercase=True
                    )
                )
                logger.info(f"Collection '{collection_name}' created with vector size {vector_size} and full-text index on 'content'.")
            else:
                logger.info(f"Collection '{collection_name}' already exists.")
        except Exception as e:
            logger.error(f"Failed to create or check collection '{collection_name}': {e}", exc_info=True)
            raise
    
    async def keyword_search_chunks(self, collection_name: str, query_text: str, limit: int = 5, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Performs a full-text (keyword) search on the 'content' field.
        """
        query_filter = None
        if filters:
            must_clauses = [
                models.FieldCondition(
                    key=f"metadata.{key}",
                    match=models.MatchValue(value=value)
                ) for key, value in filters.items()
            ]
            if must_clauses:
                query_filter = models.Filter(must=must_clauses)

        try:
            search_result = await asyncio.to_thread(
                self.client.query_points,
                collection_name=collection_name,
                query=models.FullTextQuery(
                    plain=query_text,
                    field="content"
                ),
                query_filter=query_filter,
                limit=limit,
            )
            logger.info(f"Found {len(search_result.points)} results from keyword search in '{collection_name}'.")
            return [hit.model_dump() for hit in search_result.points]
        except Exception as e:
            logger.error(f"Failed to perform keyword search on collection '{collection_name}': {e}", exc_info=True)
            raise

    async def create_all_collections(self):
        """
        Creates all predefined Qdrant collections if they don't already exist.
        This is typically called on application startup.
        """
        # In a real-world application, this list would come from a configuration file.
        predefined_collections = [
            "central_acts_vectors", 
            "constitution_vectors",
            "state_laws_vectors",
            "judgment_vectors"
        ]
        
        logger.info(f"Ensuring all predefined collections exist: {predefined_collections}")
        
        for name in predefined_collections:
            await self.create_collection_if_not_exists(name)
        
        logger.info("Finished checking/creating all predefined collections.")

    async def delete_collection(self, collection_name: str):
        """Deletes a Qdrant collection."""
        logger.warning(f"Deleting collection '{collection_name}'...")
        try:
            await asyncio.to_thread(
                self.client.delete_collection,
                collection_name=collection_name
            )
            logger.info(f"Collection '{collection_name}' deleted successfully.")
        except Exception as e:
            logger.error(f"Failed to delete collection '{collection_name}': {e}", exc_info=True)
            # Decide if we should raise or just log
            raise

    async def delete_all_collections(self):
        """Deletes all predefined Qdrant collections."""
        predefined_collections = [
            "central_acts_vectors", 
            "constitution_vectors",
            "state_laws_vectors",
            "judgment_vectors"
        ]
        logger.warning(f"Deleting all predefined collections: {predefined_collections}")
        tasks = [self.delete_collection(name) for name in predefined_collections]
        await asyncio.gather(*tasks)
        logger.info("Finished deleting all predefined collections.")

    async def upsert_chunks(self, collection_name: str, legal_chunks: List[LegalChunk], embeddings: List[List[float]]):
        """
        Inserts or updates legal chunks and their embeddings into Qdrant in batches.
        """
        if not legal_chunks:
            logger.info("No chunks to upsert.")
            return

        points = [
            models.PointStruct(
                id=chunk.chunk_id,
                vector=embeddings[i],
                payload=chunk.model_dump()
            ) for i, chunk in enumerate(legal_chunks)
        ]
        
        try:
            # Use to_thread for the synchronous upsert call
            await asyncio.to_thread(
                self.client.upsert,
                collection_name=collection_name,
                points=points,
                wait=True
            )
            logger.info(f"Upserted {len(points)} chunks into collection '{collection_name}'.")
        except Exception as e:
            logger.error(f"Failed to upsert chunks into '{collection_name}': {e}", exc_info=True)
            raise

    async def search_chunks(self, collection_name: str, query_embedding: List[float], limit: int = 5, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Searches for relevant legal chunks in Qdrant using the sync client in a thread.
        This version uses 'query_points' which is the correct method for recent client versions.
        """
        query_filter = None
        if filters:
            must_clauses = [
                models.FieldCondition(
                    key=f"metadata.{key}",
                    match=models.MatchValue(value=value)
                ) for key, value in filters.items()
            ]
            if must_clauses:
                query_filter = models.Filter(must=must_clauses)

        try:
            # Use to_thread and the 'query_points' method name
            search_result = await asyncio.to_thread(
                self.client.query_points,
                collection_name=collection_name,
                query=query_embedding,
                query_filter=query_filter,
                limit=limit,
            )
            logger.info(f"Found {len(search_result.points)} results in '{collection_name}'.")
            return [hit.model_dump() for hit in search_result.points]
        except Exception as e:
            logger.error(f"Failed to search collection '{collection_name}': {e}", exc_info=True)
            raise

_qdrant_service_instance: Optional[QdrantService] = None

async def get_qdrant_service() -> QdrantService:
    """
    Factory function to get a singleton instance of QdrantService.
    """
    global _qdrant_service_instance
    if _qdrant_service_instance is None:
        _qdrant_service_instance = QdrantService()
    return _qdrant_service_instance