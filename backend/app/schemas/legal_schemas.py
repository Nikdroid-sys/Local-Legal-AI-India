from pydantic import BaseModel, Field
from typing import List, Optional

class DocumentMetadata(BaseModel):
    """
    Metadata associated with a legal document or chunk.
    """
    source: str = Field(..., description="Source of the document (e.g., 'IPC', 'Supreme Court Judgment').")
    doc_type: str = Field(..., description="Type of document (e.g., 'Act', 'Judgment', 'Rule', 'Constitution').")
    language: str = Field(..., description="Language of the document (e.g., 'English', 'Hindi', 'Marathi').")
    year: Optional[int] = Field(None, description="Year of enactment or judgment.")
    court: Optional[str] = Field(None, description="Court that issued the judgment (e.g., 'Supreme Court', 'Bombay High Court').")
    case_number: Optional[str] = Field(None, description="Case number for judgments.")
    citation: Optional[str] = Field(None, description="Legal citation for the document or judgment.")
    part: Optional[str] = Field(None, description="Part of the constitution if applicable.")
    chunk_role: Optional[str] = Field(None, description="The specific role of the chunk, e.g., 'Preamble', 'Enacting Formula', 'Main Content'.")

class LegalChunk(BaseModel):
    """
    Represents a structured legal chunk with its content and metadata.
    """
    content: str = Field(..., description="The textual content of the legal chunk.")
    chunk_type: str = Field(..., description="Type of the chunk (e.g., 'Act', 'Section', 'Sub-section', 'Ratio Decidendi', 'Facts', 'Article').")
    chunk_id: str = Field(..., description="Unique identifier for the chunk (e.g., 'IPC_S302_SS1', 'CONST_A19').")
    parent_id: Optional[str] = Field(None, description="The chunk_id of the parent chunk in the hierarchy.")
    level: int = Field(0, description="The depth of the chunk in the hierarchy (0 for root).")
    metadata: DocumentMetadata = Field(..., description="Metadata inherited or specific to this chunk.")
    section_number: Optional[str] = Field(None, description="Section number if applicable.")
    sub_section_number: Optional[str] = Field(None, description="Sub-section number if applicable.")
    article_number: Optional[str] = Field(None, description="Article number if applicable.")

class ChunkingResult(BaseModel):
    """
    Result of the chunking process for a single document.
    """
    document_id: str = Field(..., description="Unique ID for the original document.")
    chunks: List[LegalChunk] = Field(..., description="List of legal chunks extracted from the document.")
    processing_status: str = Field("success", description="Status of the chunking process.")
    error_message: Optional[str] = Field(None, description="Error message if chunking failed.")

class RagQueryRequest(BaseModel):
    query: str
    metadata_filters: Optional[dict] = None
    plan: Optional[str] = "Legal Reasoning"
    history: Optional[List[dict]] = None

class SearchRequest(BaseModel):
    query: str
    metadata_filters: Optional[dict] = None

class OcrRequest(BaseModel):
    metadata: DocumentMetadata

class SimpleQueryRequest(BaseModel):
    query: str
