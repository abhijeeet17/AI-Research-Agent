import os
import tempfile
from typing import Dict, Any
from langchain_core.tools import tool
from utils.logger import get_logger

logger = get_logger(__name__)


@tool("pdf_loader")
def pdf_loader(source: str) -> Dict[str, Any]:
    """Load a PDF from a local path or a remote URL and return extracted text with page count."""
    try:
        from pypdf import PdfReader
    except ImportError:
        logger.error("pypdf is not installed")
        return {"text": "", "num_pages": 0, "source": source}

    local_path = source
    temp_file = None

    if source.startswith("http://") or source.startswith("https://"):
        try:
            import requests
            response = requests.get(source, timeout=30)
            response.raise_for_status()
            temp_file = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
            temp_file.write(response.content)
            temp_file.close()
            local_path = temp_file.name
        except Exception as exc:
            logger.error(f"Failed to download PDF from {source}: {exc}")
            return {"text": "", "num_pages": 0, "source": source}

    try:
        reader = PdfReader(local_path)
        pages_text = []
        for page in reader.pages:
            pages_text.append(page.extract_text() or "")
        full_text = "\n".join(pages_text)
        return {"text": full_text, "num_pages": len(reader.pages), "source": source}
    except Exception as exc:
        logger.error(f"Failed to extract PDF text from {source}: {exc}")
        return {"text": "", "num_pages": 0, "source": source}
    finally:
        if temp_file is not None and os.path.exists(temp_file.name):
            os.remove(temp_file.name)
