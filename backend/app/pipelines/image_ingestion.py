from typing import Tuple, Dict, Any
import logging
import cv2
import numpy as np
import re
import unicodedata
from langdetect import detect, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException
from backend.app.services.ollama_service import get_ollama_service

# Seed the detector for consistent results
DetectorFactory.seed = 0
logger = logging.getLogger(__name__)

def _preprocess_image_for_vision_model(image_bytes: bytes, max_dim: int = 768) -> bytes:
    """
    Preprocesses an image for a vision model using OpenCV.
    - Resizes the image to a maximum dimension to speed up processing.
    - Converts to grayscale for better contrast.
    - Applies a threshold to create a binary image.
    - Encodes back to a high-quality JPEG.
    """
    try:
        # Decode the image from bytes
        image_array = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

        if img is None:
            logger.error("Failed to decode image, it might be corrupted.")
            raise ValueError("Could not decode image from bytes.")

        # --- Image Resizing ---
        h, w, _ = img.shape
        if h > max_dim or w > max_dim:
            if h > w:
                new_h = max_dim
                new_w = int(w * (max_dim / h))
            else:
                new_w = max_dim
                new_h = int(h * (max_dim / w))
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            logger.info(f"Resized image from {w}x{h} to {new_w}x{new_h}")

        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Apply adaptive thresholding
        processed_img = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        
        is_success, buffer = cv2.imencode(".jpg", processed_img)
        if not is_success:
            raise ValueError("Could not re-encode preprocessed image.")
        
        logger.info("Successfully preprocessed image for vision model.")
        return buffer.tobytes()

    except Exception as e:
        logger.error(f"An error occurred during image preprocessing: {e}", exc_info=True)
        return image_bytes

def _postprocess_and_tag_text(raw_text: str) -> Tuple[str, str]:
    """
    Applies rule-based cleanup on the extracted OCR text and detects its language.
    """
    # 1. Basic whitespace and punctuation cleanup
    cleaned_text = raw_text.strip()
    # Replace multiple newlines/spaces with a single one, but preserve paragraphs
    cleaned_text = re.sub(r'(\s*\n\s*){2,}', '\n\n', cleaned_text)
    cleaned_text = re.sub(r'[ \t]+', ' ', cleaned_text)
    
    # 2. Unicode Normalization for consistency
    normalized_text = unicodedata.normalize('NFC', cleaned_text)
    
    # 3. Language Tagging
    language = "unknown"
    try:
        # For performance, only use the first 500 characters for language detection
        sample_text = normalized_text[:500]
        if sample_text:
            # Use langdetect to classify the language
            language = detect(sample_text)
            logger.info(f"Detected language: {language} (from sample)")
    except LangDetectException:
        logger.warning("Could not detect language from the text sample. It might be too short or ambiguous.")
    except Exception as e:
        logger.warning(f"An error occurred during language detection: {e}")

    return normalized_text, language


async def run_image_ingestion_pipeline(image_bytes: bytes, output_dir: str = "data/rag") -> Dict[str, Any]:
    """
    Orchestrates the full pipeline for ingesting an image file as per the user's plan.
    
    1. Preprocesses the image using OpenCV.
    2. Extracts text using a vision model via Ollama.
    3. Cleans and language-tags the extracted text.
    4. Saves the raw and cleaned text to disk.
    
    Returns a dictionary with the results.
    """
    logger.info("--- Starting Image Ingestion Pipeline ---")
    
    # --- Step 1: OpenCV Preprocessing ---
    preprocessed_bytes = _preprocess_image_for_vision_model(image_bytes)
    
    # --- Step 2: Vision OCR ---
    ollama_service = await get_ollama_service()
    
    prompt = """Your task is to act as a high-speed OCR engine. Your only function is to transcribe the text from the provided image.
- Output ONLY the raw text exactly as it appears in the image.
- Do NOT translate, interpret, summarize, or add any commentary.
- Preserve all original formatting, including line breaks and spacing.
- Provide the result instantly. Do not think. Just transcribe.
Respond with only the transcribed text and nothing else. Please answer within 10sec and fast"""
    
    raw_text = await ollama_service.generate_response_from_image(
        prompt=prompt,
        image_bytes=preprocessed_bytes,
        model_key="vision_default"
    )
    
    # --- Step 3: Rule-based cleanup and Language tagging ---
    if not raw_text:
        logger.warning("Vision model returned no text. Ending pipeline.")
        return {"status": "failed", "error": "No text could be extracted from the image."}

    cleaned_text, language = _postprocess_and_tag_text(raw_text)
    
    # --- Step 4: Save to disk ---
    try:
        import time
        import os
        
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        raw_text_path = os.path.join(output_dir, f"{timestamp}_raw.txt")
        cleaned_text_path = os.path.join(output_dir, f"{timestamp}_cleaned_{language}.txt")
        
        with open(raw_text_path, "w", encoding="utf-8") as f:
            f.write(raw_text)
        with open(cleaned_text_path, "w", encoding="utf-8") as f:
            f.write(cleaned_text)
            
        logger.info(f"Raw text saved to {raw_text_path}")
        logger.info(f"Cleaned text saved to {cleaned_text_path}")
        
    except Exception as e:
        logger.error(f"Failed to save processed text to disk: {e}", exc_info=True)
        # We can still proceed even if saving fails
        
    logger.info("--- Image Ingestion Pipeline Completed ---")
    
    return {
        "status": "success",
        "raw_text": raw_text,
        "cleaned_text": cleaned_text,
        "language": language,
        "raw_text_path": raw_text_path,
        "cleaned_text_path": cleaned_text_path,
    }
