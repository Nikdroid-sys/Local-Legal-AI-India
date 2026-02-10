import logging
import asyncio
from typing import List, Dict, Any, Optional
from backend.app.schemas.legal_schemas import LegalChunk, DocumentMetadata
from backend.app.services.embedding_service import EmbeddingService, get_embedding_service
from backend.app.services.qdrant_service import QdrantService, get_qdrant_service

logger = logging.getLogger(__name__)

class RetrievalService:
    """
    Service responsible for advanced hybrid retrieval of legal chunks, 
    combining vector search and full-text search using Reciprocal Rank Fusion (RRF).
    """
    def __init__(self, embedding_service: EmbeddingService, qdrant_service: QdrantService):
        self.embedding_service = embedding_service
        self.qdrant_service = qdrant_service
        # Define the collections to search across. This should be managed by a config.
        self.collections_to_search = ["central_acts_vectors", "constitution_vectors"]
        logger.info(f"RetrievalService initialized. Will search across: {self.collections_to_search}")

    async def retrieve_chunks(
        self,
        query_text: str,
        top_k: int = 20,
        metadata_filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Performs hybrid retrieval of legal chunks across multiple collections.

        Args:
            query_text (str): The user's query.
            top_k (int): The number of top results to retrieve from vector search before re-ranking.
            metadata_filters (Optional[Dict[str, Any]]): Filters for pre-filtering or Qdrant filtering.
                                                          Expected format: {"doc_type": "Act", "year": 2023}

        Returns:
            List[Dict[str, Any]]: A list of ranked legal chunks (payloads) with their scores.
        """
        logger.info(f"Starting hybrid retrieval for query: '{query_text}' with filters: {metadata_filters}")

        # Step 1: Robust keyword extraction from the query.
        stop_words = {'what', 'is', 'the', 'for', 'in', 'a', 'of', 'and', 'to', 'whoever', 'shall', 'it', 'with', 'which', 'article'}
        query_keywords = [word for word in query_text.lower().replace('?', '').split() if word not in stop_words]
        logger.info(f"Extracted keywords for filtering: {query_keywords}")

        # Step 2: Generate query embedding
        query_embedding = (await self.embedding_service.get_embeddings([query_text]))[0]
        
        qdrant_filters = {}
        if metadata_filters:
            for key, value in metadata_filters.items():
                if not key.startswith("metadata."):
                    qdrant_filters[f"metadata.{key}"] = value
                else:
                    qdrant_filters[key] = value
        
        # Step 3: Perform a broad vector search to get a candidate pool.
        candidate_pool = []
        for collection_name in self.collections_to_search:
            logger.debug(f"Broad searching in collection: {collection_name}")
            try:
                search_results_raw = await self.qdrant_service.search_chunks(
                    collection_name=collection_name,
                    query_embedding=query_embedding,
                    limit=50,  # Retrieve a large number of candidates
                    filters=qdrant_filters
                )
                candidate_pool.extend(search_results_raw)
            except Exception as e:
                logger.error(f"Failed to search collection '{collection_name}': {e}", exc_info=True)
                continue
        
        # De-duplicate candidates
        unique_results = {result['payload']['chunk_id']: result for result in candidate_pool}
        deduplicated_candidates = list(unique_results.values())
        logger.info(f"Retrieved {len(deduplicated_candidates)} unique candidate chunks.")

        # Step 4: Apply keyword boosting and rule-based re-ranking.
        boosted_and_reranked_results = self._apply_rule_based_re_ranking(deduplicated_candidates, query_keywords)
        
        # Step 5: Final sort by the re-ranked score.
        final_candidates = sorted(boosted_and_reranked_results, key=lambda x: x['re_rank_score'], reverse=True)

        # Limit the final output to the requested top_k
        ranked_results = final_candidates[:top_k]

        logger.info(f"Completed hybrid retrieval. Returning {len(ranked_results)} ranked chunks.")
        
        # Return the payload of the ranked results
        return [result['payload'] for result in ranked_results]

    def _apply_rule_based_re_ranking(self, search_results: List[Dict[str, Any]], query_keywords: List[str]) -> List[Dict[str, Any]]:
        """
        Applies rule-based re-ranking and keyword boosting to the search results.
        Rules:
        - Boosts for keyword matches.
        - Boosts for Ratio decidendi.
        - Boosts for Supreme Court > High Court.
        - Boosts for newer precedents.
        """
        logger.debug(f"Applying rule-based re-ranking to {len(search_results)} results.")

        # Define boosting factors
        KEYWORD_BOOST = 0.2
        BOOST_RATIO_DECIDENDI = 0.2
        BOOST_SUPREME_COURT = 0.1
        BOOST_NEWER_YEAR_FACTOR = 0.001

        for result in search_results:
            result['re_rank_score'] = result.get('score', 0.0)
            
            content = result['payload'].get('content', '').lower()
            metadata = result['payload'].get('metadata', {})
            chunk_role = metadata.get('chunk_role')
            court = metadata.get('court')
            year = metadata.get('year')

            # Rule 1: Boost for keyword matches
            if query_keywords and any(keyword in content for keyword in query_keywords):
                result['re_rank_score'] += KEYWORD_BOOST
                logger.debug(f"Boosted chunk for keyword match: {result['payload'].get('chunk_id')}")

            # Rule 2: Boost Ratio Decidendi
            if chunk_role == "Ratio Decidendi":
                result['re_rank_score'] += BOOST_RATIO_DECIDENDI
                logger.debug(f"Boosted Ratio Decidendi chunk: {result['payload'].get('chunk_id')}")

            # Rule 3: Boost Supreme Court judgments
            if court == "Supreme Court":
                result['re_rank_score'] += BOOST_SUPREME_COURT
                logger.debug(f"Boosted Supreme Court chunk: {result['payload'].get('chunk_id')}")

            # Rule 4: Boost Newer precedents
            if year and isinstance(year, int):
                current_year = 2026
                year_difference = current_year - year
                if year_difference >= 0:
                    result['re_rank_score'] += (current_year - year) * BOOST_NEWER_YEAR_FACTOR
                    logger.debug(f"Boosted newer precedent chunk: {result['payload'].get('chunk_id')} (Year: {year})")

        return search_results



# Singleton instance
_retrieval_service_instance: Optional[RetrievalService] = None

async def get_retrieval_service() -> RetrievalService:
    """
    Factory function to get a singleton instance of RetrievalService.
    Ensures dependent services are initialized.
    """
    global _retrieval_service_instance
    if _retrieval_service_instance is None:
        embedding_service = await get_embedding_service()
        qdrant_service = await get_qdrant_service()
        _retrieval_service_instance = RetrievalService(embedding_service, qdrant_service)
    return _retrieval_service_instance

# Example usage (for testing purposes)
if __name__ == "__main__":
    import asyncio

    async def main():
        # Ensure Qdrant is running and has some data
        retrieval_service = await get_retrieval_service()
        qdrant_service = await get_qdrant_service()
        embedding_service = await get_embedding_service()

        # Add some dummy data to Qdrant for testing retrieval
        test_metadata_act = DocumentMetadata(
            source="IPC", doc_type="Act", language="English", year=1860, citation="IPC Sec 302"
        )
        test_metadata_judgment_sc = DocumentMetadata(
            source="Supreme Court", doc_type="Judgment", language="English", year=2023, court="Supreme Court", citation="SC 2023"
        )
        test_metadata_judgment_hc = DocumentMetadata(
            source="Bombay High Court", doc_type="Judgment", language="English", year=2020, court="Bombay High Court", citation="HC 2020"
        )

        test_chunks = [
            LegalChunk(content="Section 302. Punishment for murder. Whoever commits murder shall be punished with death, or imprisonment for life.",
                       chunk_type="Section", chunk_id="IPC_S302", metadata=test_metadata_act, section_number="302"),
            LegalChunk(content="Ratio Decidendi: The intention to cause death is paramount for murder conviction.",
                       chunk_type="Ratio Decidendi", chunk_id="SC_2023_RATIO", metadata=test_metadata_judgment_sc),
            LegalChunk(content="Arguments presented by counsel regarding the mens rea.",
                       chunk_type="Arguments", chunk_id="SC_2023_ARG", metadata=test_metadata_judgment_sc),
            LegalChunk(content="Facts of the case where a person was acquitted due to lack of evidence.",
                       chunk_type="Facts", chunk_id="HC_2020_FACTS", metadata=test_metadata_judgment_hc),
        ]
        chunk_texts = [chunk.content for chunk in test_chunks]
        chunk_embeddings = await embedding_service.get_embeddings(chunk_texts)
        await qdrant_service.upsert_chunks(test_chunks, chunk_embeddings)
        print("Dummy data upserted for retrieval testing.")

        # Test 1: Simple query
        query_1 = "Punishment for causing death"
        print(f"\nRetrieving for: '{query_1}'")
        results_1 = await retrieval_service.retrieve_chunks(query_1)
        for r in results_1:
            print(f"  Score: {r['re_rank_score']:.4f}, Type: {r['payload']['chunk_type']}, Content: {r['payload']['content'][:70]}...")

        # Test 2: Query with metadata filter
        query_2 = "What were the facts of the case?"
        print(f"\nRetrieving for: '{query_2}' with filter doc_type='Judgment'")
        results_2 = await retrieval_service.retrieve_chunks(query_2, metadata_filters={"doc_type": "Judgment"})
        for r in results_2:
            print(f"  Score: {r['re_rank_score']:.4f}, Type: {r['payload']['chunk_type']}, Content: {r['payload']['content'][:70]}...")

        # Test 3: Query with filter and expected boost for Ratio Decidendi/SC
        query_3 = "intention in murder cases"
        print(f"\nRetrieving for: '{query_3}' - expecting Ratio Decidendi and SC boost")
        results_3 = await retrieval_service.retrieve_chunks(query_3, top_k=5)
        for r in results_3:
            print(f"  Score: {r['re_rank_score']:.4f}, Type: {r['payload']['chunk_type']}, Role: {r['payload']['metadata'].get('chunk_role')}, Court: {r['payload']['metadata'].get('court')}, Year: {r['payload']['metadata'].get('year')}, Content: {r['payload']['content'][:70]}...")

    asyncio.run(main())
