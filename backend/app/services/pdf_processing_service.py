import logging
import pypdfium2 as pdfium
from typing import List, Tuple, Optional
import io

logger = logging.getLogger(__name__)

class PDFProcessingService:
    """
    Service for processing PDF documents, specifically converting pages to images.
    """
    def __init__(self):
        logger.info("PDFProcessingService initialized.")

    async def convert_pdf_to_images(
        self,
        pdf_bytes: bytes,
        scale: float = 2.0,  # Scale factor for rendering (2.0 means 2x resolution)
        rotation: int = 0,   # Rotation in degrees (0, 90, 180, 270)
        format: str = "jpeg", # Output image format (e.g., "jpeg", "png")
        jpeg_quality: int = 95 # JPEG quality if format is jpeg
    ) -> List[bytes]:
        """
        Converts each page of a PDF document into an image (as bytes).

        Args:
            pdf_bytes (bytes): The content of the PDF file as bytes.
            scale (float): Scaling factor for rendering. Higher values result in higher resolution images.
            rotation (int): Rotation in degrees (0, 90, 180, 270).
            format (str): The output image format ('jpeg' or 'png').
            jpeg_quality (int): Quality for JPEG compression (1-100).

        Returns:
            List[bytes]: A list of image bytes, one for each page of the PDF.
        """
        logger.info("Converting PDF to images...")
        image_bytes_list: List[bytes] = []

        try:
            pdf_document = pdfium.PdfDocument(pdf_bytes)
            n_pages = len(pdf_document)
            logger.info(f"PDF has {n_pages} pages.")

            for i in range(n_pages):
                page = pdf_document.get_page(i)
                # Render page to a PIL image
                pil_image = page.render(
                    scale=scale,
                    rotation=rotation,
                ).to_pil()

                # Save PIL image to bytes
                img_byte_arr = io.BytesIO()
                pil_image.save(img_byte_arr, format=format, quality=jpeg_quality if format == "jpeg" else None)
                image_bytes_list.append(img_byte_arr.getvalue())
                logger.debug(f"Converted page {i+1}/{n_pages} to image.")

            pdf_document.close()
            logger.info(f"Successfully converted {n_pages} PDF pages to images.")
            return image_bytes_list
        except Exception as e:
            logger.error(f"Error converting PDF to images: {e}", exc_info=True)
            raise RuntimeError(f"Failed to convert PDF to images: {e}") from e

    async def extract_text_from_pdf(self, pdf_bytes: bytes) -> str:
        """
        Extracts all text from a PDF document.

        Args:
            pdf_bytes (bytes): The content of the PDF file as bytes.

        Returns:
            str: The concatenated text from all pages of the PDF.
        """
        logger.info("Extracting text from PDF...")
        full_text = ""
        try:
            pdf_document = pdfium.PdfDocument(pdf_bytes)
            n_pages = len(pdf_document)
            logger.info(f"PDF has {n_pages} pages.")

            for i in range(n_pages):
                page = pdf_document.get_page(i)
                text_page = page.get_textpage()
                full_text += text_page.get_text_range() + "\n"
                logger.debug(f"Extracted text from page {i+1}/{n_pages}.")

            pdf_document.close()
            logger.info(f"Successfully extracted text from {n_pages} PDF pages.")
            return full_text
        except Exception as e:
            logger.error(f"Error extracting text from PDF: {e}", exc_info=True)
            raise RuntimeError(f"Failed to extract text from PDF: {e}") from e

# Singleton instance
_pdf_processing_service_instance: Optional[PDFProcessingService] = None

def get_pdf_processing_service() -> PDFProcessingService:
    """
    Factory function to get a singleton instance of PDFProcessingService.
    """
    global _pdf_processing_service_instance
    if _pdf_processing_service_instance is None:
        _pdf_processing_service_instance = PDFProcessingService()
    return _pdf_processing_service_instance

if __name__ == "__main__":
    import asyncio
    # Create a dummy PDF for testing
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import letter

    async def generate_dummy_pdf():
        c = canvas.Canvas("dummy.pdf", pagesize=letter)
        c.drawString(100, 750, "Hello, this is page 1 of a test PDF.")
        c.showPage()
        c.drawString(100, 750, "This is page 2.")
        c.save()
        with open("dummy.pdf", "rb") as f:
            return f.read()

    async def main():
        service = get_pdf_processing_service()
        try:
            dummy_pdf_bytes = await generate_dummy_pdf()
            image_list = await service.convert_pdf_to_images(dummy_pdf_bytes)
            print(f"Generated {len(image_list)} images from dummy PDF.")
            # Save first image to verify
            if image_list:
                with open("output_page_1.jpeg", "wb") as f:
                    f.write(image_list[0])
                print("Saved output_page_1.jpeg for verification.")
            
        except Exception as e:
            print(f"An error occurred during PDF processing test: {e}")

    asyncio.run(main())
