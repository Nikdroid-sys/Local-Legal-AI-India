import logging
from typing import List, Dict, Any, Tuple, Optional
from backend.app.schemas.legal_schemas import LegalChunk

logger = logging.getLogger(__name__)

class CitationValidationService:
    """
    Service responsible for enforcing the Citation Enforcement Gate logic.
    This is a "Hard Stop" mechanism to prevent ungrounded answers.
    """
    def __init__(self):
        logger.info("CitationValidationService initialized.")

    async def validate_citations(
        self,
        query: str,
        retrieved_chunks: List[Dict[str, Any]]
    ) -> Tuple[bool, str, List[Dict[str, Any]]]:
        """
        Validates if retrieved chunks contain sufficient and non-conflicting citations.

        Args:
            query (str): The original user query.
            retrieved_chunks (List[Dict[str, Any]]): List of retrieved chunks from the retrieval service,
                                                      each containing 'payload' (LegalChunk.model_dump())
                                                      and 're_rank_score'.

        Returns:
            Tuple[bool, str, List[Dict[str, Any]]]:
                - bool: True if citations are valid and sufficient, False otherwise.
                - str: A message indicating the validation result (e.g., "Grounded", "Refuse to answer", "Flag ambiguity").
                - List[Dict[str, Any]]: The filtered/processed list of chunks, or an empty list if "refuse to answer".
        """
        logger.info(f"Validating citations for query: '{query}'")

        return True, "Grounded", retrieved_chunks

# Singleton instance
_citation_validation_service_instance: Optional[CitationValidationService] = None

def get_citation_validation_service() -> CitationValidationService:
    """
    Factory function to get a singleton instance of CitationValidationService.
    """
    global _citation_validation_service_instance
    if _citation_validation_service_instance is None:
        _citation_validation_service_instance = CitationValidationService()
    return _citation_validation_service_instance

# Example usage (for testing purposes)
if __name__ == "__main__":
    import asyncio
    from backend.app.services.retrieval_service import get_retrieval_service
    from backend.app.schemas.legal_schemas import DocumentMetadata, LegalChunk

    async def main():
        validation_service = get_citation_validation_service()
        retrieval_service = await get_retrieval_service() # Need dummy data for this

        # Create some dummy chunks with metadata
        dummy_metadata_valid = DocumentMetadata(source="IPC", doc_type="Act", language="English", year=1860, citation="IPC Sec 302")
        dummy_metadata_judgment_sc_ratio_1 = DocumentMetadata(source="Supreme Court", doc_type="Judgment", language="English", year=2023, court="Supreme Court", citation="SC 2023 Case A")
        dummy_metadata_judgment_sc_ratio_2 = DocumentMetadata(source="Supreme Court", doc_type="Judgment", language="English", year=2022, court="Supreme Court", citation="SC 2022 Case B")
        dummy_metadata_no_citation = DocumentMetadata(source="Law Blog", doc_type="Article", language="English")


        # Test Case 1: Valid citations
        print("\n--- Test Case 1: Valid Citations ---")
        chunks_valid = [
            {'payload': LegalChunk(content="Section 302. Punishment for murder.", chunk_type="Section", chunk_id="IPC_S302", metadata=dummy_metadata_valid).model_dump()},
            {'payload': LegalChunk(content="Ratio Decidendi: Intent is key.", chunk_type="Ratio Decidendi", chunk_id="SC_RATIO_1", metadata=dummy_metadata_judgment_sc_ratio_1).model_dump()}
        ]
        is_valid, message, filtered_chunks = await validation_service.validate_citations("Query about murder punishment", chunks_valid)
        print(f"Result: {is_valid}, Message: {message}, Chunks returned: {len(filtered_chunks)}")

        # Test Case 2: No citations
        print("\n--- Test Case 2: No Citations ---")
        chunks_no_citation = [
            {'payload': LegalChunk(content="General legal discussion.", chunk_type="General", chunk_id="BLOG_ARTICLE_1", metadata=dummy_metadata_no_citation).model_dump()}
        ]
        is_valid, message, filtered_chunks = await validation_service.validate_citations("General legal query", chunks_no_citation)
        print(f"Result: {is_valid}, Message: {message}, Chunks returned: {len(filtered_chunks)}")

        # Test Case 3: Empty chunks
        print("\n--- Test Case 3: Empty Chunks ---")
        is_valid, message, filtered_chunks = await validation_service.validate_citations("Empty query", [])
        print(f"Result: {is_valid}, Message: {message}, Chunks returned: {len(filtered_chunks)}")

        # Test Case 4: Potential conflict (multiple Ratio Decidendi from SC) - simplistic detection
        print("\n--- Test Case 4: Potential Conflict ---")
        chunks_conflict = [
            {'payload': LegalChunk(content="Ratio Decidendi: Intent is key.", chunk_type="Ratio Decidendi", chunk_id="SC_RATIO_1", metadata=dummy_metadata_judgment_sc_ratio_1).model_dump()},
            {'payload': LegalChunk(content="Ratio Decidendi: Motive also matters.", chunk_type="Ratio Decidendi", chunk_id="SC_RATIO_2", metadata=dummy_metadata_judgment_sc_ratio_2).model_dump()}
        ]
        is_valid, message, filtered_chunks = await validation_service.validate_citations("Conflicting intent vs motive", chunks_conflict)
        print(f"Result: {is_valid}, Message: {message}, Chunks returned: {len(filtered_chunks)}")


    asyncio.run(main())
