import os
import asyncio
import logging
import time
import re
from typing import List, Dict, Any, Coroutine
from tqdm.asyncio import tqdm_asyncio
import aiofiles

# It's important to set the project root for module resolution
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from backend.app.services.embedding_service import get_embedding_service, EmbeddingService
from backend.app.services.pdf_processing_service import get_pdf_processing_service, PDFProcessingService
from backend.app.services.legal_chunking_service import get_legal_chunking_service, LegalChunkingService, ChunkingResult
from backend.app.services.qdrant_service import get_qdrant_service, QdrantService
from backend.app.services import file_tracker_service
from backend.app.schemas.legal_schemas import DocumentMetadata

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Define the root directory for data
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')

# Map directories to Qdrant collection names
COLLECTION_MAPPING = {
    "constitution": "constitution_vectors",
    "acts": "central_acts_vectors",
    "judgments": "judgment_vectors", # Corrected from supreme_court_vectors
}

def get_collection_name(file_path: str) -> str:
    """Determines the Qdrant collection name based on the file's parent directory."""
    parent_dir = os.path.basename(os.path.dirname(file_path))
    return COLLECTION_MAPPING.get(parent_dir, "default_vectors")

def get_document_metadata(pdf_file: str) -> DocumentMetadata:
    """
    Generates document metadata based on the file path and name, aligned with documentinfo.md.
    """
    file_name = os.path.basename(pdf_file)
    dir_name = os.path.basename(os.path.dirname(pdf_file))

    doc_type = "Unknown"
    if "constitution" in dir_name.lower():
        doc_type = "Constitution"
    elif "acts" in dir_name.lower():
        doc_type = "Act"
    elif "judgments" in dir_name.lower():
        doc_type = "Judgment"

    year_match = re.search(r'(\d{4})', file_name)
    year = int(year_match.group(1)) if year_match else None

    # This can be expanded to extract more specific metadata
    return DocumentMetadata(
        source=file_name,
        doc_type=doc_type,
        language="English",
        year=year
    )

async def process_file(
    pdf_file: str,
    pdf_service: PDFProcessingService,
    chunking_service: LegalChunkingService,
    embedding_service: EmbeddingService,
    qdrant_service: QdrantService,
    gpu_semaphore: asyncio.Semaphore
) -> bool:
    """
    Processes a single PDF file: extract, chunk, embed, and upsert.
    Returns True if successful, False otherwise.
    """
    file_name = os.path.basename(pdf_file)
    logger.info(f"Processing file: {file_name}")
    total_start_time = time.time()

    try:
        # 0. Read file
        read_start_time = time.time()
        async with aiofiles.open(pdf_file, "rb") as f:
            pdf_bytes = await f.read()
        logger.info(f"  - Read file in {time.time() - read_start_time:.2f}s")

        # 1. Extract text
        extract_start_time = time.time()
        raw_text = await pdf_service.extract_text_from_pdf(pdf_bytes)
        if not raw_text:
            logger.warning(f"  - No text extracted from {file_name}. Skipping.")
            return False
        logger.info(f"  - Extracted text in {time.time() - extract_start_time:.2f}s")

        # 2. Chunk document
        chunk_start_time = time.time()
        metadata = get_document_metadata(pdf_file)
        chunking_result = await chunking_service.chunk_document(
            document_id=file_name,
            raw_text=raw_text,
            metadata=metadata
        )
        if chunking_result.processing_status != "success" or not chunking_result.chunks:
            logger.error(f"  - Failed to chunk document {file_name}: {chunking_result.error_message}")
            return False
        logger.info(f"  - Chunked document into {len(chunking_result.chunks)} chunks in {time.time() - chunk_start_time:.2f}s")

        # 3. Create embeddings in batches
        chunk_contents = [chunk.content for chunk in chunking_result.chunks]
        all_embeddings = []
        
        processing_batch_size = embedding_service.batch_size
        
        async with gpu_semaphore:
            for i in range(0, len(chunk_contents), processing_batch_size):
                batch_texts = chunk_contents[i:i + processing_batch_size]
                batch_embeddings = await embedding_service.get_embeddings(batch_texts)
                all_embeddings.extend(batch_embeddings)
                # Small sleep to yield control and prevent event loop blocking on large files
                await asyncio.sleep(0.01)

        if len(all_embeddings) != len(chunk_contents):
            logger.error(f"  - Embedding generation failed for {file_name}. Expected {len(chunk_contents)} embeddings, but got {len(all_embeddings)}.")
            return False

        # 4. Upsert to Qdrant
        upsert_start_time = time.time()
        collection_name = get_collection_name(pdf_file)
        await qdrant_service.upsert_chunks(
            collection_name=collection_name,
            legal_chunks=chunking_result.chunks,
            embeddings=all_embeddings
        )
        logger.info(f"  - Upserted to Qdrant in {time.time() - upsert_start_time:.2f}s")

        # 5. Mark as processed
        file_tracker_service.mark_file_as_processed(pdf_file)
        total_time = time.time() - total_start_time
        logger.info(f"  - Successfully processed and ingested {file_name} into '{collection_name}' in {total_time:.2f}s.")
        return True

    except Exception as e:
        logger.error(f"Failed to process file {pdf_file}: {e}", exc_info=True)
        return False

async def main(force_reingest: bool = False):
    """
    Main function to run the enhanced ingestion pipeline.
    Args:
        force_reingest (bool): If True, ignores the manifest and re-processes all files.
    """
    start_time = time.time()
    logger.info("🚀 Starting ingestion process...")
    if force_reingest:
        logger.warning("🔥 Force re-ingestion is enabled. All existing files will be re-processed.")

    successful_ingestions = 0
    failed_ingestions = 0
    files_to_process = []
    
    # Semaphore to limit concurrent GPU tasks
    gpu_semaphore = asyncio.Semaphore(1)

    try:
        if not os.path.exists(DATA_DIR):
            logger.error(f"Data directory not found: {DATA_DIR}")
            return

        # 1. Get files to process
        if force_reingest:
            logger.info("Forcing re-ingestion of all PDF files found in data directory...")
            all_files = []
            for root, _, files in os.walk(DATA_DIR):
                for file in files:
                    if file.lower().endswith('.pdf'):
                        all_files.append(os.path.join(root, file))
            files_to_process = all_files
        else:
            logger.info("Scanning for new or modified PDF files...")
            files_to_process = file_tracker_service.get_unprocessed_files(DATA_DIR)

        if not files_to_process:
            logger.info("✅ All files are up-to-date. No new files to ingest.")
            return

        logger.info(f"Found {len(files_to_process)} files to process:")
        for f in files_to_process:
            logger.info(f"  - {os.path.basename(f)}")

        # 2. Initialize services
        pdf_service = get_pdf_processing_service()
        chunking_service = get_legal_chunking_service()
        embedding_service = await get_embedding_service()
        qdrant_service = await get_qdrant_service()
        
        # 3. Ensure all necessary collections exist in parallel
        collections_to_ensure = {get_collection_name(f) for f in files_to_process}
        logger.info(f"Ensuring Qdrant collections exist: {collections_to_ensure}")
        await asyncio.gather(*(qdrant_service.create_collection_if_not_exists(c) for c in collections_to_ensure))

        # 4. Process files in parallel with a progress bar
        tasks: List[Coroutine[Any, Any, bool]] = [
            process_file(pdf_file, pdf_service, chunking_service, embedding_service, qdrant_service, gpu_semaphore)
            for pdf_file in files_to_process
        ]

        logger.info("Processing files...")
        results = await tqdm_asyncio.gather(*tasks, desc="Ingesting Documents")
        
        successful_ingestions = sum(1 for r in results if r)
        failed_ingestions = len(results) - successful_ingestions

    except Exception as e:
        logger.error(f"An unexpected error occurred during the ingestion process: {e}", exc_info=True)
        failed_ingestions = len(files_to_process) - successful_ingestions

    finally:
        # 5. Log summary
        end_time = time.time()
        total_time = end_time - start_time
        
        logger.info("🏁 Ingestion process finished.")
        logger.info(f"   - Total time taken: {total_time:.2f} seconds")
        if files_to_process:
            logger.info(f"   - Successfully ingested: {successful_ingestions} files")
            if failed_ingestions > 0:
                logger.warning(f"   - Failed to ingest: {failed_ingestions} files. Check logs for details.")
        
        logger.info("Ingestion service shutting down.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run the legal document ingestion pipeline.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="If set, forces re-ingestion of all documents, ignoring the tracking manifest."
    )
    args = parser.parse_args()
    
    asyncio.run(main(force_reingest=args.force))