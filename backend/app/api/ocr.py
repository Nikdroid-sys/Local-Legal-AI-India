
from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from pydantic import BaseModel
from typing import List, Tuple, Any

from ..services.ocr_service import get_ocr_service

# Create a new router for OCR endpoints
router = APIRouter(
    prefix="/api/v1/ocr",
    tags=["OCR"],
)

# --- Pydantic Models for OCR Response ---
class OCRExtraction(BaseModel):
    bounding_box: List[List[int]]
    text: str
    confidence: float

class OCRResponse(BaseModel):
    detections: List[OCRExtraction]
    language: str

# --- API Endpoint for Text Extraction ---
@router.post("/extract-text", response_model=OCRResponse)
async def extract_text_from_image(
    lang: str = Query('en', enum=['en', 'hi', 'mr'], description="Language for OCR processing."),
    file: UploadFile = File(..., description="Image file to process for text extraction.")
):
    """
    Extracts text from an uploaded image file using the OCR service.

    - **Supported Languages**: English (`en`), Hindi (`hi`), Marathi (`mr`).
    - **Image Formats**: Supports common formats like PNG, JPG, etc.
    """
    # Ensure the uploaded file is an image
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File provided is not an image.")
    
    try:
        # Get the OCR service instance for the requested language
        ocr_service = get_ocr_service(lang=lang)
        
        # Read the image content as bytes
        image_bytes = await file.read()
        
        # Perform text extraction
        # Result format: [[box, (text, confidence)], ...]
        extraction_results = ocr_service.extract_text_from_image(image_bytes)

        # Format the raw results into the Pydantic response model
        formatted_detections = []
        if extraction_results:
            for box, (text, confidence) in extraction_results:
                # Convert numpy types to standard Python types for JSON serialization
                formatted_box = [[int(p[0]), int(p[1])] for p in box]
                formatted_detections.append(OCRExtraction(
                    bounding_box=formatted_box,
                    text=str(text),
                    confidence=float(confidence)
                ))
        
        return OCRResponse(detections=formatted_detections, language=lang)

    except FileNotFoundError:
        # This can happen if PaddleOCR model files are missing
        raise HTTPException(
            status_code=500,
            detail="OCR model file not found. Please ensure models are downloaded correctly."
        )
    except Exception as e:
        # General exception for any other errors during OCR processing
        raise HTTPException(
            status_code=500,
            detail=f"An unexpected error occurred during OCR processing: {e}"
        )
