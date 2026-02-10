import logging
import ollama
import asyncio
from typing import Dict, Any, Optional
import base64

logger = logging.getLogger(__name__)

# Define model names as per user's environment and README
OLLAMA_MODELS = {
    "reasoning_default": "qwen3:4b-instruct-2507-q4_K_M",
    "reasoning_heavy": "qwen:7b-chat-q4_K_M", # Assuming this might be a larger model user has
    "drafting": "gemma:2b-instruct-q4_K_M",
    "ocr_cleanup": "gemma:2b-instruct-q4_K_M",
    "vision_default": "qwen3-vl:2b"
}

class OllamaService:
    """
    Service for managing and interacting with Ollama models.
    Models are loaded on-demand and unloaded immediately after use to conserve memory.
    """
    def __init__(self, host: str = "http://127.0.0.1:11434"):
        self.host = host
        self.client = ollama.AsyncClient(host=self.host, timeout=90.0)
        logger.info(f"OllamaService initialized with AsyncClient (timeout=90s). Connecting to {self.host}")

    async def _pull_model_if_not_exists(self, model_name: str):
        """Pulls the model from Ollama if it's not available locally."""
        try:
            response = await self.client.list()
            models_list = response.get('models', [])
            
            model_names = [model.get('name', '').strip() for model in models_list if model.get('name')]
            logger.info(f"Available Ollama models from API: {model_names}")
            
            if model_name.strip() not in model_names:
                logger.info(f"Model '{model_name}' not found locally. Pulling...")
                # Use a non-async pull in a thread to avoid blocking, as client.pull is not async
                await asyncio.to_thread(ollama.pull, model_name)
                logger.info(f"Model '{model_name}' pulled successfully.")
            else:
                logger.debug(f"Model '{model_name}' already available locally.")
        except Exception as e:
            logger.error(f"Failed to pull or check model '{model_name}': {e}")
            raise

    async def generate_response_from_image(
        self,
        prompt: str,
        image_bytes: bytes,
        model_key: str = "vision_default",
        temperature: float = 0.2,
    ) -> str:
        """
        Generates a response from a multimodal model by consuming the stream
        with an overall timeout.
        """
        model_name = OLLAMA_MODELS.get(model_key)
        if not model_name:
            raise ValueError(f"Invalid model_key: {model_key}. Choose from {list(OLLAMA_MODELS.keys())}")

        try:
            logger.info(f"Generating image-based response by streaming from model '{model_name}' with 90s timeout...")
            
            async def _consume_stream():
                response_chunks = []
                async for chunk in self.generate_streaming_response_from_image(
                    prompt=prompt,
                    image_bytes=image_bytes,
                    model_key=model_key,
                    temperature=temperature
                ):
                    response_chunks.append(chunk)
                return "".join(response_chunks)

            # Wrap the stream consumption in a timeout
            generated_content = await asyncio.wait_for(_consume_stream(), timeout=90.0)
            
            logger.info(f"Image-based response generated successfully from model '{model_name}'.")
            return generated_content
            
        except asyncio.TimeoutError:
            logger.error(f"Overall timeout (90s) reached while streaming response from model '{model_name}'.")
            raise RuntimeError(f"Model '{model_name}' took too long to generate a complete response.")
        except Exception as e:
            logger.error(f"Error generating image-based response with model '{model_name}': {e}", exc_info=True)
            raise

    async def generate_streaming_response_from_image(
        self,
        prompt: str,
        image_bytes: bytes,
        model_key: str = "vision_default",
        temperature: float = 0.2,
    ):
        """
        Generates a streaming response from a multimodal model given a prompt and an image.
        """
        model_name = OLLAMA_MODELS.get(model_key)
        if not model_name:
            raise ValueError(f"Invalid model_key: {model_key}. Choose from {list(OLLAMA_MODELS.keys())}")

        try:
            await self._pull_model_if_not_exists(model_name)
            
            encoded_image = base64.b64encode(image_bytes).decode('utf-8')
            
            messages = [{
                'role': 'user',
                'content': prompt,
                'images': [encoded_image]
            }]

            logger.info(f"Initiating stream from model '{model_name}'...")
            async for chunk in await self.client.chat(
                model=model_name,
                messages=messages,
                stream=True,
                options={'temperature': temperature},
                keep_alive=-1
            ):
                yield chunk['message']['content']
            logger.info(f"Stream from model '{model_name}' complete.")
        except Exception as e:
            logger.error(f"Error during streaming from model '{model_name}': {e}", exc_info=True)
            raise

    async def generate_response(
        self,
        prompt: str,
        model_key: str = "reasoning_default",
        system_message: Optional[str] = None
    ) -> str:
        """
        Generates a response from the specified Ollama model by streaming.
        The model is unloaded after the generation is complete.
        """
        model_name = OLLAMA_MODELS.get(model_key)
        if not model_name:
            raise ValueError(f"Invalid model_key: {model_key}. Choose from {list(OLLAMA_MODELS.keys())}")

        try:
            logger.info(f"Generating response by streaming from model '{model_name}'...")
            
            response_chunks = []
            async for chunk in self.generate_streaming_response(
                prompt=prompt,
                model_key=model_key,
                system_message=system_message
            ):
                response_chunks.append(chunk)
            
            generated_content = "".join(response_chunks)
            
            logger.info(f"Response generated successfully. Model '{model_name}' will be kept alive for 5 minutes.")
            return generated_content
        except Exception as e:
            logger.error(f"Error generating response with model '{model_name}': {e}", exc_info=True)
            raise

    async def generate_streaming_response(
        self,
        prompt: str,
        model_key: str = "reasoning_default",
        system_message: Optional[str] = None
    ):
        """
        Generates a streaming response from the specified Ollama model.
        The model is unloaded after the stream is complete.
        """
        model_name = OLLAMA_MODELS.get(model_key)
        if not model_name:
            raise ValueError(f"Invalid model_key: {model_key}. Choose from {list(OLLAMA_MODELS.keys())}")

        try:
            await self._pull_model_if_not_exists(model_name)
            
            messages = []
            if system_message:
                messages.append({'role': 'system', 'content': system_message})
            messages.append({'role': 'user', 'content': prompt})

            logger.info(f"Generating streaming response using model '{model_name}'...")
            async for chunk in await self.client.chat(
                model=model_name,
                messages=messages,
                stream=True,
                options={
                    'temperature': 0.5,
                    'keep_alive': -1  # Keep model loaded indefinitely
                }
            ):
                yield chunk['message']['content']
            logger.info(f"Streaming response complete. Model '{model_name}' will be kept alive for 5 minutes.")
        except Exception as e:
            logger.error(f"Error generating streaming response with model '{model_name}': {e}", exc_info=True)
            raise


# Singleton instance
_ollama_service_instance: Optional[OllamaService] = None

async def get_ollama_service() -> OllamaService:
    """
    Factory function to get a singleton instance of OllamaService.
    Performs an async connection check on first creation.
    """
    global _ollama_service_instance
    if _ollama_service_instance is None:
        service = OllamaService()
        try:
            # Perform async connection check
            await service.client.list() 
            logger.info("Successfully connected to Ollama server.")
            _ollama_service_instance = service
        except Exception as e:
            logger.error(f"Failed to connect to Ollama server at {service.host}. Please ensure Ollama is running: {e}")
            raise RuntimeError("Ollama server not reachable.") from e
    return _ollama_service_instance

if __name__ == "__main__":
    import asyncio

    async def test_ollama_service():
        try:
            ollama_service = await get_ollama_service()

            print("\n--- Test 1: Default Reasoning Model ---")
            reasoning_prompt = "Explain 'mens rea' in Indian criminal law in one sentence."
            response_reasoning = await ollama_service.generate_response(reasoning_prompt, model_key="reasoning_default")
            print(f"Reasoning Response: {response_reasoning}")

            print("\n--- Test 2: Vision Model ---")
            try:
                with open("fc920fa0-1214-454e-b947-5d160ed79099.jpg", "rb") as f:
                    image_bytes = f.read()
                
                vision_prompt = "Extract all the text from the image."
                
                print("\n--- Vision Model (Full Response) ---")
                response_vision = await ollama_service.generate_response_from_image(vision_prompt, image_bytes)
                print(f"Vision Response: {response_vision}")

                print("\n--- Vision Model (Streaming Response) ---")
                async for chunk in ollama_service.generate_streaming_response_from_image(vision_prompt, image_bytes):
                    print(chunk, end="", flush=True)
                print()

            except FileNotFoundError:
                print("Skipping vision model test: fc920fa0-1214-454e-b947-5d160ed79099.jpg not found.")

        except RuntimeError as re:
            print(f"Ollama Service Test failed due to runtime error: {re}")
        except Exception as e:
            print(f"An unexpected error occurred during Ollama service test: {e}", exc_info=True)

    asyncio.run(test_ollama_service())