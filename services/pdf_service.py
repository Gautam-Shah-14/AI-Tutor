from typing import List

import fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter


class PDFService:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 100) -> None:
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", "!", "?", " "],
        )

    def extract_text(self, pdf_bytes: bytes) -> str:
        print("PDFService: extracting text from PDF bytes")
        document = None

        try:
            document = fitz.open(stream=pdf_bytes, filetype="pdf")
            pages: List[str] = []

            for page_number, page in enumerate(document, start=1):
                page_text = page.get_text("text") or ""
                pages.append(f"[Page {page_number}]\n{page_text.strip()}")

            return "\n\n".join(pages).strip()
        except Exception as exc:
            raise RuntimeError(f"Failed to extract text from PDF: {exc}") from exc
        finally:
            if document is not None:
                try:
                    document.close()
                except Exception:
                    print("PDFService: warning - failed to close PDF document cleanly")

    def chunk_text(self, text: str) -> List[str]:
        print("PDFService: chunking extracted text")

        try:
            chunks = self.splitter.split_text(text)
            filtered_chunks = [chunk.strip() for chunk in chunks if len(chunk.strip()) >= 50]
            print(f"PDFService: created {len(filtered_chunks)} chunks")
            return filtered_chunks
        except Exception as exc:
            raise RuntimeError(f"Failed to chunk PDF text: {exc}") from exc
