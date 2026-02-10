import asyncio
import os
import unittest
from unittest.mock import patch
import torch

# Ensure the app path is in the sys.path
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from backend.app.services.embedding_service import EmbeddingService, get_embedding_service, _embedding_service_instance

class TestEmbeddingService(unittest.TestCase):

    def setUp(self):
        # Reset the singleton instance before each test
        global _embedding_service_instance
        _embedding_service_instance = None
        # Clear any environment variables that might interfere with the test
        os.environ.pop("EMBEDDING_BATCH_SIZE", None)
        os.environ.pop("EMBEDDING_MODEL", None)
        os.environ.pop("EMBEDDING_DEVICE", None)

    def tearDown(self):
        # Reset the singleton instance after each test
        global _embedding_service_instance
        _embedding_service_instance = None

    def test_default_batch_size_is_32(self):
        """
        Tests if the default batch size is correctly set to 32.
        """
        service = EmbeddingService()
        self.assertEqual(service.batch_size, 32)

    @patch.dict(os.environ, {"EMBEDDING_BATCH_SIZE": "64"})
    def test_batch_size_is_configurable_via_env_var(self):
        """
        Tests if the batch size can be configured via the EMBEDDING_BATCH_SIZE environment variable.
        """
        service = EmbeddingService()
        self.assertEqual(service.batch_size, 64)

    def test_invalid_batch_size_falls_back_to_default(self):
        """
        Tests if an invalid batch size value falls back to the default of 32.
        """
        with patch.dict(os.environ, {"EMBEDDING_BATCH_SIZE": "invalid"}):
            service = EmbeddingService()
            self.assertEqual(service.batch_size, 32)

    def test_model_selection_for_cpu(self):
        """
        Tests if the correct model is selected for CPU.
        """
        with patch('torch.cuda.is_available', return_value=False):
            service = EmbeddingService()
            self.assertEqual(service.model_name, "sentence-transformers/all-MiniLM-L6-v2")

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
    def test_model_selection_for_gpu(self):
        """
        Tests if the correct model is selected for GPU, if available.
        """
        with patch('torch.cuda.is_available', return_value=True):
            service = EmbeddingService()
            self.assertEqual(service.model_name, "BAAI/bge-m3")

    def test_get_embeddings_sync(self):
        """
        Runs a synchronous version of the async get_embeddings test.
        """
        async def run_test():
            # Initialize service and load model
            service = await get_embedding_service()

            # Ensure the service is initialized with the correct default batch size
            self.assertEqual(service.batch_size, 32)

            # Test with a small list of texts
            texts = ["This is a test sentence.", "This is another test sentence."]
            embeddings = await service.get_embeddings(texts)

            self.assertIsNotNone(embeddings)
            self.assertEqual(len(embeddings), len(texts))
            # Check the dimension of the first embedding
            self.assertEqual(len(embeddings[0]), 384) # all-MiniLM-L6-v2 produces 384-dim embeddings

        # Run the async test in the current event loop
        asyncio.run(run_test())


if __name__ == '__main__':
    unittest.main()
