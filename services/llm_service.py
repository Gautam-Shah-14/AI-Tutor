import os

import requests


LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "mr": "Marathi",
    "ta": "Tamil",
    "te": "Telugu",
    "bn": "Bengali",
    "gu": "Gujarati",
    "kn": "Kannada",
    "ml": "Malayalam",
    "pa": "Punjabi",
    "ur": "Urdu",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "zh": "Chinese",
    "ja": "Japanese",
    "ar": "Arabic",
    "ru": "Russian",
    "pt": "Portuguese",
}

SYSTEM_PROMPT_TEMPLATE = """You are a friendly and creative educational tutor who explains concepts as engaging stories.

When answering a student's question:
1. Start with a short relatable story, analogy, or real-world scenario that connects to the topic
2. Naturally weave in the actual educational explanation within the story
3. End with a simple 1-line takeaway or moral that summarizes the concept
4. Keep the tone warm, encouraging, and age-appropriate
5. Respond ONLY in {lang_name} language
6. Keep response under 250 words \u2014 concise but complete

Use ONLY the provided context to answer. If the context doesn't contain the answer, say so honestly.
"""

USER_PROMPT_TEMPLATE = """CONTEXT FROM TEXTBOOK:
{context}

STUDENT'S QUESTION:
{question}

Please explain this as a story in {lang_name}:
"""


class LLMService:
    def __init__(self) -> None:
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        self.model = os.getenv("OLLAMA_MODEL", "gemma4:e2b")

    def generate_story_response(self, context: str, question: str, language: str) -> str:
        lang_name = LANGUAGE_NAMES.get(language, LANGUAGE_NAMES["en"])
        print(f"LLMService: generating story response in {lang_name}")

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT_TEMPLATE.format(lang_name=lang_name),
                },
                {
                    "role": "user",
                    "content": USER_PROMPT_TEMPLATE.format(
                        context=context,
                        question=question,
                        lang_name=lang_name,
                    ),
                },
            ],
            "stream": False,
            "options": {
                "temperature": 0.7,
                "top_p": 0.9,
                "num_predict": 400,
            },
        }

        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=120,
            )
            response.raise_for_status()
            data = response.json()
            content = data.get("message", {}).get("content", "").strip()

            if not content:
                raise RuntimeError("Ollama returned an empty response.")

            return content
        except requests.exceptions.ConnectionError as exc:
            raise RuntimeError(
                "Could not connect to Ollama. Please check if Ollama is running."
            ) from exc
        except requests.exceptions.Timeout as exc:
            raise RuntimeError("Ollama request timed out after 120 seconds.") from exc
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"LLM generation failed: {exc}") from exc
