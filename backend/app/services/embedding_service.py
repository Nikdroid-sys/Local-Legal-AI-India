import logging
import os
import time
import torch
from sentence_transformers import SentenceTransformer
from typing import List, Optional
import multiprocessing
import warnings

# Suppress the specific FutureWarning from huggingface_hub
warnings.filterwarnings("ignore", category=FutureWarning, module='huggingface_hub.file_download')

logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
MODEL_CACHE_DIR = os.path.join(PROJECT_ROOT, 'backend', 'models')

class EmbeddingService:
    def __init__(self):
        self.model: Optional[SentenceTransformer] = None
        self.model_name: str
        self.batch_size: int
        self.device: str
        self.num_workers: int

        self.device = os.getenv("EMBEDDING_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

        try:
            self.batch_size = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
        except ValueError:
            logger.warning("Invalid EMBEDDING_BATCH_SIZE. Defaulting to 32.")
            self.batch_size = 32

        if self.device == 'cpu':
            # Set number of workers for CPU. Leave one core free for other tasks.
            self.num_workers = max(1, multiprocessing.cpu_count() - 1)
        else:
            self.num_workers = 0 # Not used for GPU

        os.makedirs(MODEL_CACHE_DIR, exist_ok=True)
        logger.info(
            f"EmbeddingService initialized. "
            f"Device: {self.device.upper()}. "
            f"Model: {self.model_name}. "
            f"Batch Size: {self.batch_size}. "
            f"CPU Workers: {self.num_workers if self.device == 'cpu' else 'N/A'}."
        )
        if self.device == 'cpu':
            logger.warning("Running on CPU. Using multi-core processing for acceleration.")

    async def load_model(self):
        if self.model is None:
            logger.info(f"Loading embedding model: {self.model_name}...")
            try:
                self.model = SentenceTransformer(
                    self.model_name,
                    device=self.device,
                    cache_folder=MODEL_CACHE_DIR
                )
                logger.info(f"Embedding model loaded successfully on {self.device.upper()}.")
            except Exception as e:
                logger.error(f"Failed to load embedding model {self.model_name}: {e}")
                raise RuntimeError(f"Could not load embedding model: {self.model_name}") from e

    async def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        if not self.model:
            await self.load_model()

        if not texts:
            return []

        logger.info(f"Generating embeddings for {len(texts)} texts using model {self.model_name}...")
        start_time = time.time()
        
        try:
            processed_texts = [str(t) if t is not None else "" for t in texts]

            # The encode method is highly optimized for both CPU and GPU.
            # On CPU, PyTorch will automatically leverage multiple cores.
            # Forcing multi-process encoding can sometimes be less efficient.
            embeddings = self.model.encode(
                processed_texts,
                batch_size=self.batch_size,
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=True # Normalizing is often good for retrieval
            )
            
            end_time = time.time()
            logger.info(f"Generated {len(embeddings)} embeddings in {end_time - start_time:.2f} seconds.")
            return embeddings.tolist()
        except torch.cuda.OutOfMemoryError as e:
            logger.error(f"CUDA Out of Memory during embedding generation: {e}", exc_info=True)
            logger.error("Consider reducing EMBEDDING_BATCH_SIZE.")
            raise RuntimeError("CUDA Out of Memory. Failed to generate embeddings.") from e
        except Exception as e:
            logger.error(f"Failed to generate embeddings: {e}", exc_info=True)
            raise RuntimeError("Failed to generate embeddings.") from e
        finally:
            if self.device == "cuda":
                torch.cuda.empty_cache()
                logger.info("Cleared CUDA cache.")

# Singleton instance
_embedding_service_instance: Optional[EmbeddingService] = None

async def get_embedding_service() -> EmbeddingService:
    global _embedding_service_instance
    if _embedding_service_instance is None:
        _embedding_service_instance = EmbeddingService()
        await _embedding_service_instance.load_model()
    return _embedding_service_instance