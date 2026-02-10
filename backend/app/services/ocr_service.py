import logging
import asyncio
from backend.app.services.ollama_service import get_ollama_service, OllamaService
from PIL import Image
import io

logger = logging.getLogger(__name__)

class OCRService:
    """
    Service to extract text from an image.
    This implementation uses a multimodal LLM via OllamaService.
    """
    def __init__(self):
        """
        Initializes the OCRService.
        """
        self.ollama_service: OllamaService | None = None
        # Max dimension for the vision model. Larger images will be downscaled.
        self.MAX_IMAGE_DIMENSION = 1344
        logger.info(f"OCRService (Ollama backend) initialized. Max image dimension set to {self.MAX_IMAGE_DIMENSION}px.")

    async def _ensure_ollama_service(self):
        if self.ollama_service is None:
            self.ollama_service = await get_ollama_service()

    def _resize_image(self, image_bytes: bytes) -> bytes:
        """
        Resizes an image to a maximum dimension while maintaining aspect ratio.
        This is crucial for performance with vision models.
        """
        try:
            image = Image.open(io.BytesIO(image_bytes))
            
            # If the image has an alpha channel, convert it to RGB
            if image.mode == 'RGBA':
                image = image.convert('RGB')
            
            if max(image.width, image.height) > self.MAX_IMAGE_DIMENSION:
                image.thumbnail((self.MAX_IMAGE_DIMENSION, self.MAX_IMAGE_DIMENSION), Image.Resampling.LANCZOS)
                logger.info(f"Image resized to {image.size} to fit max dimension of {self.MAX_IMAGE_DIMENSION}px.")

            output_buffer = io.BytesIO()
            # Save as JPEG for efficiency, as it's a good format for natural images and photos.
            image.save(output_buffer, format="JPEG")
            return output_buffer.getvalue()
        except Exception as e:
            logger.error(f"Failed to resize image: {e}", exc_info=True)
            # Return original bytes if resizing fails
            return image_bytes

    async def extract_text_from_image(self, image_bytes: bytes) -> str:
        """
        Extracts text from an image using an Ollama multimodal model.
        The image is resized for performance before being sent.
        Returns the extracted text as a single string.
        """
        await self._ensure_ollama_service()
        
        # --- OPTIMIZATION: Resize image before sending to the model ---
        logger.info(f"Original image size: {len(image_bytes) / 1024:.2f} KB")
        resized_image_bytes = self._resize_image(image_bytes)
        logger.info(f"Resized image size: {len(resized_image_bytes) / 1024:.2f} KB")
        
        prompt = "Instantly extract all text from this legal document image. Preserve original line breaks and formatting. Output only the raw, transcribed text. Do not include any explanations or apologies."

        logger.info("Extracting text from resized image using Ollama vision model...")
        
        try:
            extracted_text = await self.ollama_service.generate_response_from_image(
                prompt=prompt,
                image_bytes=resized_image_bytes,
                model_key="vision_default"
            )
            logger.info("Successfully extracted text from image using Ollama.")
            return extracted_text
        except Exception as e:
            logger.error(f"Failed to extract text from image using Ollama: {e}", exc_info=True)
            return ""

# --- Service Singleton ---
ocr_service_instance = None

def get_ocr_service():
    """
    Factory function to get a singleton instance of the OCRService.
    """
    global ocr_service_instance
    if ocr_service_instance is None:
        ocr_service_instance = OCRService()
    return ocr_service_instance
