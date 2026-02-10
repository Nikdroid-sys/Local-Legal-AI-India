import logging
import uuid
import re
from typing import List, Dict, Any, Optional, Tuple

from backend.app.schemas.legal_schemas import DocumentMetadata, LegalChunk, ChunkingResult

logger = logging.getLogger(__name__)

NAMESPACE_LEGAL = uuid.UUID('f3b4a5c6-7d8e-4f3a-9b8b-9c1d0e5f6a7b')

class LegalChunkingService:
    """
    Service responsible for hierarchical and legally-aware chunking of documents.
    This version focuses on creating a tree-like structure for better contextual understanding.
    """
    def __init__(self):
        logger.info("Hierarchical LegalChunkingService initialized.")

    async def chunk_document(self, document_id: str, raw_text: str, metadata: DocumentMetadata) -> ChunkingResult:
        """
        Main method to chunk a legal document based on its type using hierarchical strategies.
        """
        logger.info(f"Starting hierarchical chunking for doc: {document_id}, type: {metadata.doc_type}")
        chunks: List[LegalChunk] = []
        try:
            if metadata.doc_type == "Act":
                chunks = self._chunk_act_hierarchical(document_id, raw_text, metadata)
            elif metadata.doc_type == "Constitution":
                chunks = self._chunk_constitution_hierarchical(document_id, raw_text, metadata)
            else: # Fallback for other types like Judgments for now
                logger.warning(f"Using fallback chunking for doc_type: {metadata.doc_type}")
                chunks = self._fallback_chunking(document_id, raw_text, metadata)

            logger.info(f"Finished chunking for {document_id}. Created {len(chunks)} chunks.")
            return ChunkingResult(document_id=document_id, chunks=chunks, processing_status="success")

        except Exception as e:
            logger.error(f"Error during chunking for {document_id}: {e}", exc_info=True)
            return ChunkingResult(
                document_id=document_id,
                chunks=[],
                processing_status="failed",
                error_message=str(e)
            )

    def _create_chunk(self, content: str, chunk_type: str, doc_id: str, metadata: DocumentMetadata, level: int,
                      parent_id: Optional[str] = None, section_num: Optional[str] = None,
                      sub_section_num: Optional[str] = None, article_num: Optional[str] = None) -> LegalChunk:
        """Helper to create a LegalChunk instance with consistent ID generation."""
        unique_str = f"{doc_id}_{parent_id}_{chunk_type}_{section_num or article_num or ''}_{sub_section_num or ''}_{content[:50]}"
        chunk_id = str(uuid.uuid5(NAMESPACE_LEGAL, unique_str))
        
        return LegalChunk(
            content=content.strip(),
            chunk_type=chunk_type,
            chunk_id=chunk_id,
            parent_id=parent_id,
            level=level,
            metadata=metadata,
            section_number=section_num,
            sub_section_number=sub_section_num,
            article_number=article_num
        )

    def _chunk_act_hierarchical(self, doc_id: str, text: str, metadata: DocumentMetadata) -> List[LegalChunk]:
        """
        Hierarchically chunks an 'Act' document.
        Structure: Act -> Chapter -> Section -> Sub-section -> Clause
        """
        chunks = []
        
        # Level 0: The Act itself
        act_chunk = self._create_chunk(f"The {metadata.source}", "Act", doc_id, metadata, 0)
        chunks.append(act_chunk)
        
        # Regex for Chapters
        chapter_pattern = re.compile(r'CHAPTER\s+([IVXLCDM]+)\s*\n(.*?)\n(.*?)(?=CHAPTER\s+[IVXLCDM]+|\Z)', re.DOTALL | re.IGNORECASE)
        
        # Regex for Sections
        section_pattern = re.compile(r'(?:^|\n)\s*(\d+[A-Z]?)\.\s*(.*?)(?=\n\s*\d+[A-Z]?\.|\Z)', re.DOTALL)
        
        # Regex for Sub-sections like (1), (2)
        sub_section_pattern = re.compile(r'\((\d+)\)\s(.*?)(?=\s*\((\d+)\)|Explanation|\Z)', re.DOTALL)
        
        # Regex for Explanations
        explanation_pattern = re.compile(r'Explanation[.—\s](.*?)(?=\(|$)', re.DOTALL)

        last_pos = 0
        for chapter_match in chapter_pattern.finditer(text):
            # Preamble text before the first chapter
            if chapter_match.start() > last_pos:
                preamble_text = text[last_pos:chapter_match.start()].strip()
                if preamble_text:
                    chunks.append(self._create_chunk(preamble_text, "Preamble", doc_id, metadata, 1, act_chunk.chunk_id))

            chapter_num = chapter_match.group(1).strip()
            chapter_title = chapter_match.group(2).strip()
            chapter_content = chapter_match.group(3).strip()
            
            chapter_chunk = self._create_chunk(f"Chapter {chapter_num}: {chapter_title}", "Chapter", doc_id, metadata, 1, act_chunk.chunk_id)
            chunks.append(chapter_chunk)
            
            for section_match in section_pattern.finditer(chapter_content):
                section_num = section_match.group(1).strip()
                section_body = section_match.group(2).strip()
                
                section_chunk = self._create_chunk(f"Section {section_num}: {section_body}", "Section", doc_id, metadata, 2, chapter_chunk.chunk_id, section_num=section_num)
                chunks.append(section_chunk)
                
                # Further breakdown section_body into sub-sections and explanations
                for sub_section_match in sub_section_pattern.finditer(section_body):
                    sub_num = sub_section_match.group(1).strip()
                    sub_content = sub_section_match.group(2).strip()
                    sub_section_chunk = self._create_chunk(sub_content, "Sub-section", doc_id, metadata, 3, section_chunk.chunk_id, section_num=section_num, sub_section_num=sub_num)
                    chunks.append(sub_section_chunk)

                for exp_match in explanation_pattern.finditer(section_body):
                    exp_content = exp_match.group(1).strip()
                    exp_chunk = self._create_chunk(f"Explanation: {exp_content}", "Explanation", doc_id, metadata, 3, section_chunk.chunk_id, section_num=section_num)
                    chunks.append(exp_chunk)

            last_pos = chapter_match.end()
            
        # If no chapters, chunk by sections directly under the Act
        if not any(c.chunk_type == 'Chapter' for c in chunks):
             for section_match in section_pattern.finditer(text):
                section_num = section_match.group(1).strip()
                section_body = section_match.group(2).strip()
                
                section_chunk = self._create_chunk(f"Section {section_num}: {section_body}", "Section", doc_id, metadata, 1, act_chunk.chunk_id, section_num=section_num)
                chunks.append(section_chunk)
                
                for sub_section_match in sub_section_pattern.finditer(section_body):
                    sub_num = sub_section_match.group(1).strip()
                    sub_content = sub_section_match.group(2).strip()
                    sub_section_chunk = self._create_chunk(sub_content, "Sub-section", doc_id, metadata, 2, section_chunk.chunk_id, section_num=section_num, sub_section_num=sub_num)
                    chunks.append(sub_section_chunk)

        return chunks

    def _chunk_constitution_hierarchical(self, doc_id: str, text: str, metadata: DocumentMetadata) -> List[LegalChunk]:
        """
        Hierarchically chunks the Constitution.
        Structure: Constitution -> Part -> Chapter -> Article -> Clause
        """
        chunks = []
        
        # Level 0: The Constitution itself
        const_chunk = self._create_chunk("The Constitution of India", "Constitution", doc_id, metadata, 0)
        chunks.append(const_chunk)

        # Regex to find Parts
        part_pattern = re.compile(r'(?:^|\n)\s*PART\s+([IVXLCDM]+(?:-?[A-Z])?)\s*\n(.*?)(?=\n\s*PART\s+[IVXLCDM]|\Z)', re.DOTALL | re.IGNORECASE)
        
        # Regex to find Articles
        article_pattern = re.compile(r'(?:^|\n)\s*(\d+[A-Z]?)\.\s*(.*?)(?=(?:\n\s*\d+[A-Z]?\.)|\Z)', re.DOTALL)
        
        # Regex for Clauses like (1), (2)
        clause_pattern = re.compile(r'\((\d+|[a-z])\)\s(.*?)(?=\s*\((\d+|[a-z])\)|$)', re.DOTALL)

        last_pos = 0
        for part_match in part_pattern.finditer(text):
            if part_match.start() > last_pos:
                preamble_text = text[last_pos:part_match.start()].strip()
                if preamble_text:
                    chunks.append(self._create_chunk(preamble_text, "Preamble", doc_id, metadata, 1, const_chunk.chunk_id))
            
            part_id = part_match.group(1).strip()
            part_content = part_match.group(2).strip()
            
            part_chunk = self._create_chunk(f"Part {part_id}", "Part", doc_id, metadata, 1, const_chunk.chunk_id)
            chunks.append(part_chunk)
            
            for article_match in article_pattern.finditer(part_content):
                article_num = article_match.group(1).strip()
                article_title_and_body = article_match.group(2).strip()

                article_chunk = self._create_chunk(f"Article {article_num}. {article_title_and_body}", "Article", doc_id, metadata, 2, part_chunk.chunk_id, article_num=article_num)
                chunks.append(article_chunk)
                
                for clause_match in clause_pattern.finditer(article_title_and_body):
                    clause_num = clause_match.group(1).strip()
                    clause_content = clause_match.group(2).strip()
                    clause_chunk = self._create_chunk(clause_content, "Clause", doc_id, metadata, 3, article_chunk.chunk_id, article_num=article_num, sub_section_num=clause_num)
                    chunks.append(clause_chunk)
            
            last_pos = part_match.end()
            
        return chunks

    def _fallback_chunking(self, doc_id: str, text: str, metadata: DocumentMetadata) -> List[LegalChunk]:
        """A simple fallback chunking strategy splitting by paragraphs."""
        logger.info(f"Using fallback paragraph-based chunking for {doc_id}")
        raw_chunks = text.split('\n\n')
        chunks = []
        
        doc_chunk = self._create_chunk(metadata.source, metadata.doc_type, doc_id, metadata, 0)
        chunks.append(doc_chunk)

        for i, chunk_text in enumerate(raw_chunks):
            if chunk_text.strip():
                chunk = self._create_chunk(
                    content=chunk_text,
                    chunk_type="Paragraph",
                    doc_id=doc_id,
                    metadata=metadata,
                    level=1,
                    parent_id=doc_chunk.chunk_id
                )
                chunks.append(chunk)
        return chunks

# Singleton instance
_legal_chunking_service_instance: Optional[LegalChunkingService] = None

def get_legal_chunking_service() -> LegalChunkingService:
    """Factory function to get a singleton instance of LegalChunkingService."""
    global _legal_chunking_service_instance
    if _legal_chunking_service_instance is None:
        _legal_chunking_service_instance = LegalChunkingService()
    return _legal_chunking_service_instance