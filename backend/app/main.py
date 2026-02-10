import logging
import time
import asyncio
from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, Form
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import os
from dotenv import load_dotenv
from typing import List, Dict, Any, Optional
import json
from pydantic import ValidationError

# Import services and pipelines
from backend.app.services.legal_chunking_service import get_legal_chunking_service
from backend.app.services.embedding_service import get_embedding_service
from backend.app.services.pdf_processing_service import get_pdf_processing_service, PDFProcessingService
from backend.app.services.qdrant_service import get_qdrant_service
from backend.app.services.retrieval_service import get_retrieval_service, RetrievalService
from backend.app.services.citation_validation_service import get_citation_validation_service
from backend.app.services.ollama_service import get_ollama_service, OllamaService
from backend.app.pipelines.rag_pipeline import legal_rag_pipeline_v2, LegalRAGState
from backend.app.pipelines.image_ingestion import run_image_ingestion_pipeline # Import the new pipeline
from backend.app.schemas.legal_schemas import DocumentMetadata, RagQueryRequest, SearchRequest, SimpleQueryRequest

# Load environment variables from .env file
load_dotenv()

# Configure logging to ensure INFO-level messages are captured.
# When running with uvicorn, use --log-level info to see these logs.
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Legal AI Backend",
    description="Privacy-First • CPU-Only • Grounded Legal RAG • Deterministic by Design",
    version="0.2.1",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def read_root():
    """Root endpoint for the API."""
    logger.info("Root endpoint accessed.")
    return {"message": "Welcome to the Legal AI Backend!"}

@app.post("/document/ingest")
async def ingest_document(
    file: UploadFile = File(...),
    metadata: str = Form('{}'),
    pdf_service: PDFProcessingService = Depends(get_pdf_processing_service)
):
    """
    Endpoint to ingest a document (PDF, TXT, or Image).
    It extracts text and enriches metadata.
    NOTE: The full ingestion pipeline (chunking, embedding) is temporarily bypassed in this endpoint
    to accommodate the new RAG v2 pipeline. A separate ingestion process should be used.
    """
    logger.info(f"Received file for ingestion: {file.filename}, content_type: {file.content_type}")
    
    try:
        file_bytes = await file.read()
        raw_text = ""
        
        # --- Text Extraction based on file type ---
        if file.content_type == "application/pdf":
            raw_text = pdf_service.extract_text_from_pdf_bytes(file_bytes)
        elif file.content_type.startswith("image/"):
            ingestion_result = await run_image_ingestion_pipeline(file_bytes)
            if ingestion_result["status"] == "failed":
                raise HTTPException(status_code=500, detail=ingestion_result.get("error", "Image ingestion pipeline failed."))
            raw_text = ingestion_result.get("cleaned_text", "")
        elif file.content_type == "text/plain":
            raw_text = file_bytes.decode('utf-8')
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {file.content_type}")

        if not raw_text.strip():
            raise HTTPException(status_code=400, detail="No text could be extracted from the file.")
            
        # --- Metadata Processing ---
        logger.info(f"Metadata received: {metadata}")
        
        # --- LangGraph Ingestion Pipeline (Temporarily Bypassed) ---
        # The new RAG v2 pipeline is query-focused. A separate script or endpoint
        # should handle the full text-to-vector-store ingestion process.
        logger.warning("Full document ingestion (chunking/embedding) is bypassed in this endpoint.")

        logger.info(f"Successfully extracted text from {file.filename}.")
        return JSONResponse(content={
            "filename": file.filename, 
            "status": "text_extracted", 
            "message": "Text extraction successful. Full ingestion is handled by a separate process."
        })

    except Exception as e:
        logger.error(f"Error during ingestion for {file.filename}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to process and ingest file: {e}")


@app.post("/rag-query")
async def perform_rag_query(
    query: str = Form(...),
    plan: str = Form("Legal Reasoning"),
    metadata_filters: str = Form("{}"),
    history: str = Form("[]"),
    file: Optional[UploadFile] = File(None),
    pdf_service: PDFProcessingService = Depends(get_pdf_processing_service)
):
    """
    Endpoint for RAG queries, with optional file attachments (PDF, Image, TXT).
    Uses the new, rebuilt RAG pipeline (v6).
    """
    start_time = time.time()
    if not query and not file:
        raise HTTPException(status_code=400, detail="Query text or a file is required.")
    
    logger.info(f"Received RAG query: '{query}' with plan: {plan}")

    try:
        parsed_history = json.loads(history)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON in history.")

    file_content = ""
    if file:
        logger.info(f"Processing attached file: {file.filename}")
        file_bytes = await file.read()
        if file.content_type == "application/pdf":
            file_content = pdf_service.extract_text_from_pdf_bytes(file_bytes)
        elif file.content_type.startswith("image/"):
            ingestion_result = await run_image_ingestion_pipeline(file_bytes)
            if ingestion_result.get("status") == "failed":
                logger.error(f"Image processing failed for RAG query: {ingestion_result.get('error')}")
                # Return a specific error if OCR fails
                raise HTTPException(status_code=500, detail=f"Image processing failed: {ingestion_result.get('error')}")
            file_content = ingestion_result.get("cleaned_text", "")
        else:
            file_content = file_bytes.decode('utf-8')
        
        query = f"Based on the content of the attached file, please answer the following query.\n\nFile Content:\n---\n{file_content}\n---\n\nQuery: {query}"

    try:
        # Initial state for the new intelligent RAG pipeline
        rag_state = LegalRAGState(
            query=query,
            history=parsed_history,
            metadata_filter=None, # The analysis node will populate this
            retrieved_chunks=[],
            answer="",
            citations=[],
            error_message=None,
            status="starting"
        )

        pipeline_start_time = time.time()
        final_state = await legal_rag_pipeline_v2.ainvoke(rag_state, config={"recursion_limit": 100})
        pipeline_end_time = time.time()
        logger.info(f"RAG pipeline execution took {pipeline_end_time - pipeline_start_time:.2f} seconds.")

        if final_state.get("status") == "failed" or final_state.get("error_message"):
            return JSONResponse(status_code=500, content={
                "status": "failed",
                "message": final_state.get("error_message", "Unknown error in pipeline."),
            })

        total_duration = time.time() - start_time
        logger.info(f"Total RAG query request processed in {total_duration:.2f} seconds.")

        return JSONResponse(content={
            "status": "success",
            "answer": final_state.get("answer"),
            "relevant_sources_used": final_state.get("citations", []),
            "execution_time_seconds": round(total_duration, 2),
        })

    except Exception as e:
        total_duration = time.time() - start_time
        logger.error(f"Error during RAG query for '{query}' after {total_duration:.2f} seconds: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to perform RAG query: {e}")



@app.post("/rag-query-streaming")
async def perform_rag_query_streaming(
    request: RagQueryRequest,
    ollama_service: OllamaService = Depends(get_ollama_service),
    retrieval_service: RetrievalService = Depends(get_retrieval_service)
):
    """
    Streaming endpoint for text-only RAG queries.
    """
    # This is a simplified version for streaming, does not include file handling for now.
    query_text = request.query
    logger.info(f"Received RAG streaming query: '{query_text}'")

    async def generate_stream():
        try:
            # 1. Retrieve Chunks
            retrieved_chunks = await retrieval_service.retrieve_chunks(query_text)
            context = "\n\n".join([chunk['payload']['content'] for chunk in retrieved_chunks])
            
            # 2. Generate Reasoning
            reasoning_prompt = f"Context:\n{context}\n\nQuery: {query_text}\n\nAnswer:"
            async for chunk in ollama_service.generate_streaming_response(
                prompt=reasoning_prompt,
                model_key="reasoning_default",
                system_message="You are a legal AI. Based on the context, answer the user's query."
            ):
                yield chunk
        except Exception as e:
            logger.error(f"Error during RAG streaming query: {e}", exc_info=True)
            yield json.dumps({"status": "failed", "message": str(e)})

    return StreamingResponse(generate_stream(), media_type="text/event-stream")


@app.post("/search")
async def search_documents(
    request: SearchRequest,
    retrieval_service: RetrievalService = Depends(get_retrieval_service)
):
    """Endpoint for direct vector search of documents."""
    logger.info(f"Received search query: '{request.query}'")
    try:
        results = await retrieval_service.retrieve_chunks(
            query_text=request.query, 
            top_k=20, 
            metadata_filters=request.metadata_filters
        )
        return JSONResponse(content={"query": request.query, "results": results})
    except Exception as e:
        logger.error(f"Error during document search: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.on_event("startup")
async def startup_event():
    """Startup tasks: check connections, configurations, and run initial ingestion."""
    logger.info("--- Application Startup ---")
    try:
        # Ensure Ollama is running
        await get_ollama_service()
        # Ensure Qdrant is running and collections are set up
        qdrant_service = await get_qdrant_service()
        await qdrant_service.create_all_collections()
        
        # Run initial document ingestion
        logger.info("Triggering startup ingestion process...")
        from backend.app.ingestion import main as run_ingestion
        asyncio.create_task(run_ingestion())
        
    except Exception as e:
        logger.error(f"A critical error occurred during startup: {e}", exc_info=True)
        # Depending on the severity, you might want to exit the application
        # raise RuntimeError("Failed to initialize critical services.") from e
    logger.info("--- Application Startup Complete ---")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)