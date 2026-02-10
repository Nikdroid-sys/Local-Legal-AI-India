import asyncio
import logging
from backend.app.services.qdrant_service import get_qdrant_service

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

async def main():
    """
    Main function to reset the Qdrant vector store.
    It deletes all predefined collections and then recreates them with the latest configuration.
    """
    logging.info("--- Starting Vector Store Reset ---")
    
    try:
        qdrant_service = await get_qdrant_service()
        
        logging.info("Step 1: Deleting all existing collections...")
        await qdrant_service.delete_all_collections()
        logging.info("All existing collections have been deleted.")
        
        logging.info("Step 2: Recreating all collections with the new schema (including full-text index)...")
        await qdrant_service.create_all_collections()
        logging.info("All collections have been successfully recreated.")
        
        logging.info("--- Vector Store Reset Complete ---")
        logging.info("You may now re-ingest your documents.")
        
    except Exception as e:
        logging.error(f"An error occurred during the vector store reset process: {e}", exc_info=True)

if __name__ == "__main__":
    asyncio.run(main())