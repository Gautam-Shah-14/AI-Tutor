import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

from services.language_service import LanguageDetector
from services.llm_service import LLMService
from services.pdf_service import PDFService
from services.translation_service import TranslationService
from services.tts_service import TTSService
from services.vector_service import VectorService


class UploadResponse(BaseModel):
    chat_id: str
    filename: str
    chunks_stored: int
    detected_language: str
    message: str


class ChatRequest(BaseModel):
    chat_id: str
    user_message: str
    selected_language: str | None = None


class ChatResponse(BaseModel):
    chat_id: str
    user_message: str
    story_response: str
    response_language: str
    audio_file_url: str | None = None


pdf_service = PDFService()
vector_service = VectorService()
llm_service = LLMService()
translation_service = TranslationService()
tts_service = TTSService()
lang_detector = LanguageDetector()


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("AI Tutor API: starting up services")
    vector_service.init()
    tts_service.init()
    yield
    print("AI Tutor API: shutdown complete")


app = FastAPI(
    title="AI Tutor API",
    description="Offline multilingual PDF tutor with storytelling and TTS",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/upload-pdf", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)) -> UploadResponse:
    filename = file.filename or "uploaded.pdf"

    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")

    chat_id = str(uuid.uuid4())

    try:
        pdf_bytes = await file.read()
        raw_text = pdf_service.extract_text(pdf_bytes)

        if not raw_text.strip():
            raise HTTPException(
                status_code=422,
                detail="The uploaded PDF does not contain extractable text.",
            )

        detected_language = lang_detector.detect(raw_text)
        chunks = pdf_service.chunk_text(raw_text)
        vector_service.store_chunks(chat_id, chunks, detected_language)

        return UploadResponse(
            chat_id=chat_id,
            filename=filename,
            chunks_stored=len(chunks),
            detected_language=detected_language,
            message="PDF uploaded and processed successfully.",
        )
    except HTTPException:
        raise
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {exc}") from exc


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    try:
        if not vector_service.session_exists(request.chat_id):
            raise HTTPException(status_code=404, detail="Chat session not found.")

        pdf_language = vector_service.get_session_language(request.chat_id).lower()
        selected_language = (
            request.selected_language.strip().lower()
            if request.selected_language is not None
            else ""
        )
        response_language = selected_language or pdf_language

        relevant_chunks = vector_service.search(request.chat_id, request.user_message, top_k=4)
        if not relevant_chunks:
            raise HTTPException(status_code=404, detail="No relevant PDF content found.")

        context = "\n\n".join(relevant_chunks)
        story_response = llm_service.generate_story_response(
            context,
            request.user_message,
            pdf_language,
        )

        final_text = story_response
        if response_language != pdf_language:
            final_text = translation_service.translate(
                story_response,
                pdf_language,
                response_language,
            )

        # Audio generation starts only after the final response text is ready.
        audio_path = tts_service.synthesize(final_text, response_language, request.chat_id)
        audio_file_url = f"/audio/{os.path.basename(audio_path)}" if audio_path else None

        return ChatResponse(
            chat_id=request.chat_id,
            user_message=request.user_message,
            story_response=final_text,
            response_language=response_language,
            audio_file_url=audio_file_url,
        )
    except HTTPException:
        raise
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to process chat request: {exc}") from exc


@app.get("/audio/{filename}")
def get_audio(filename: str):
    audio_path = tts_service.audio_output_path / filename
    if not audio_path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found.")

    media_type = "audio/mpeg" if audio_path.suffix.lower() == ".mp3" else "audio/wav"
    return FileResponse(path=str(audio_path), media_type=media_type, filename=filename)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "message": "AI Tutor is running fully offline"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8500)
