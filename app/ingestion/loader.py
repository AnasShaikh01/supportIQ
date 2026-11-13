import hashlib
import io
import os
from typing import Dict, Any, List
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from app.core.config import settings

class DocumentExtractionError(Exception):
    pass

def calculate_sha256(file_content: bytes) -> str:
    return hashlib.sha256(file_content).hexdigest()

def validate_file(filename: str, file_bytes: bytes) -> str:
    ext = os.path.splitext(filename)[1].lower()
    if ext not in settings.SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported format '{ext}'. Allowed: {settings.SUPPORTED_EXTENSIONS}")
    if len(file_bytes) > settings.MAX_FILE_BYTES:
        raise ValueError(f"File size exceeds limit of {settings.MAX_FILE_SIZE_MB}MB.")
    if len(file_bytes) == 0:
        raise ValueError("Cannot ingest an empty file.")
    
    if ext == ".pdf" and not file_bytes.startswith(b"%PDF"):
        raise ValueError("Invalid file signature: Not a valid PDF file.")
        
    return ext

def extract_text(filename: str, file_bytes: bytes) -> Dict[str, Any]:
    ext = validate_file(filename, file_bytes)
    file_hash = calculate_sha256(file_bytes)
    pages_data: List[Dict[str, Any]] = []

    try:
        if ext == ".pdf":
            try:
                reader = PdfReader(io.BytesIO(file_bytes))
                if reader.is_encrypted:
                    # Attempt decryption with an empty password before rejecting
                    decrypted = False
                    try:
                        if reader.decrypt("") != 0:
                            decrypted = True
                    except Exception:
                        pass
                    if not decrypted:
                        raise DocumentExtractionError("Cannot extract text from an encrypted PDF.")
                
                for page_num, page in enumerate(reader.pages, start=1):
                    extracted = page.extract_text() or ""
                    if extracted.strip():
                        pages_data.append({
                            "page_number": page_num,
                            "text": extracted
                        })
            except PdfReadError as e:
                raise DocumentExtractionError(f"Invalid or corrupted PDF file: {str(e)}")
                
        elif ext in [".md", ".txt"]:
            try:
                text_content = file_bytes.decode("utf-8")
            except UnicodeDecodeError:
                raise DocumentExtractionError("Text file is not valid UTF-8.")
            if text_content.strip():
                pages_data.append({
                    "page_number": 1,
                    "text": text_content
                })

        if not pages_data:
            raise DocumentExtractionError(f"No usable text content extracted from '{filename}'.")

        return {
            "filename": filename,
            "file_ext": ext.lstrip("."),
            "file_hash": file_hash,
            "pages": pages_data
        }

    except Exception as e:
        if isinstance(e, DocumentExtractionError):
            raise e
        raise DocumentExtractionError(f"Failed to extract '{filename}': {str(e)}")