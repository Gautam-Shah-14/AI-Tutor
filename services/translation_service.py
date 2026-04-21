import os

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline


NLLB_LANG_MAP = {
    "en": "eng_Latn",
    "hi": "hin_Deva",
    "mr": "mar_Deva",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "bn": "ben_Beng",
    "gu": "guj_Gujr",
    "kn": "kan_Knda",
    "ml": "mal_Mlym",
    "pa": "pan_Guru",
    "ur": "urd_Arab",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "es": "spa_Latn",
    "zh": "zho_Hans",
    "ja": "jpn_Jpan",
    "ar": "arb_Arab",
    "ru": "rus_Cyrl",
    "pt": "por_Latn",
}


class TranslationService:
    def __init__(self) -> None:
        self.model_name = os.getenv("NLLB_MODEL", "facebook/nllb-200-distilled-600M")
        self.translator = None
        self.tokenizer = None
        self.model = None
        self.device = 0 if torch.cuda.is_available() else -1

    def _load_model(self) -> None:
        if self.translator is not None:
            return

        print(f"TranslationService: loading translation model {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        self.translator = pipeline(
            "translation",
            model=self.model,
            tokenizer=self.tokenizer,
            device=self.device,
        )
        print("TranslationService: translation model loaded")

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        if source_lang == target_lang:
            return text

        source_code = NLLB_LANG_MAP.get(source_lang)
        target_code = NLLB_LANG_MAP.get(target_lang)

        if not source_code or not target_code:
            print(
                "TranslationService: unsupported language code for translation, "
                "returning original text"
            )
            return text

        try:
            self._load_model()
            self.tokenizer.src_lang = source_code

            try:
                result = self.translator(
                    text,
                    max_length=512,
                    src_lang=source_code,
                    tgt_lang=target_code,
                )
            except TypeError:
                forced_bos_token_id = None
                if hasattr(self.tokenizer, "lang_code_to_id"):
                    forced_bos_token_id = self.tokenizer.lang_code_to_id.get(target_code)

                result = self.translator(
                    text,
                    max_length=512,
                    generate_kwargs={"forced_bos_token_id": forced_bos_token_id},
                )

            translated_text = result[0].get("translation_text", "").strip() if result else ""
            return translated_text or text
        except Exception as exc:
            print(f"TranslationService: warning - translation failed, using original text: {exc}")
            return text
