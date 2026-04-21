from langdetect import detect
from langdetect.lang_detect_exception import LangDetectException


SUPPORTED_LANGUAGES = {
    "en",
    "hi",
    "mr",
    "ta",
    "te",
    "bn",
    "gu",
    "kn",
    "ml",
    "pa",
    "ur",
    "fr",
    "de",
    "es",
    "zh",
    "ja",
    "ar",
    "ru",
    "pt",
}

LANG_NORMALIZE_MAP = {
    "zh-cn": "zh",
    "zh-tw": "zh",
    "iw": "he",
}


class LanguageDetector:
    def detect(self, text: str) -> str:
        print("LanguageDetector: detecting PDF language")

        try:
            detected_language = detect(text[:2000])
            normalized_language = LANG_NORMALIZE_MAP.get(
                detected_language.lower(),
                detected_language.lower(),
            )

            if normalized_language not in SUPPORTED_LANGUAGES:
                print(
                    f"LanguageDetector: unsupported language '{normalized_language}', "
                    "defaulting to English"
                )
                return "en"

            return normalized_language
        except LangDetectException:
            print("LanguageDetector: detection failed, defaulting to English")
            return "en"
        except Exception as exc:
            print(f"LanguageDetector: unexpected detection error: {exc}")
            return "en"
