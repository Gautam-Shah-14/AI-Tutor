from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pyttsx3
import soundfile as sf
import torch


KOKORO_VOICE_MAP = {
    "en": "af_heart",
    "hi": "hf_alpha",
    "fr": "ff_siwis",
    "es": "ef_dora",
    "ja": "jf_alpha",
    "zh": "zf_xiaobei",
    "pt": "pf_dora",
}

KOKORO_LANG_CODE_MAP = {
    "en": "a",
    "hi": "h",
    "fr": "f",
    "es": "e",
    "ja": "j",
    "zh": "z",
    "pt": "p",
}

PYTTSX3_LANG_MAP = {
    "mr": "mr_IN",
    "ta": "ta_IN",
    "te": "te_IN",
    "bn": "bn_IN",
    "gu": "gu_IN",
    "kn": "kn_IN",
    "ml": "ml_IN",
    "pa": "pa_IN",
    "ur": "ur_PK",
    "de": "de_DE",
    "ar": "ar_SA",
    "ru": "ru_RU",
}

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_AUDIO_OUTPUT_PATH = BASE_DIR / "outputs" / "audio"


class TTSService:
    def __init__(self) -> None:
        configured_path = os.getenv("AUDIO_OUTPUT_PATH", str(DEFAULT_AUDIO_OUTPUT_PATH))
        self.audio_output_path = self._resolve_path(configured_path)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.ffmpeg_binary = shutil.which(os.getenv("FFMPEG_BINARY", "ffmpeg"))
        self.kokoro_repo_id = os.getenv("KOKORO_REPO_ID", "hexgrad/Kokoro-82M")
        self.kokoro_pipelines: dict[str, Any] = {}
        os.makedirs(self.audio_output_path, exist_ok=True)

    def init(self) -> None:
        os.makedirs(self.audio_output_path, exist_ok=True)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.ffmpeg_binary = shutil.which(os.getenv("FFMPEG_BINARY", "ffmpeg"))
        print(f"TTSService: initialized with audio output path {self.audio_output_path}")

    def _resolve_path(self, configured_path: str) -> Path:
        path = Path(configured_path)
        if path.is_absolute():
            return path
        return (BASE_DIR / path).resolve()

    def synthesize(self, text: str, language: str, chat_id: str) -> str | None:
        print(f"TTSService: synthesizing audio for chat_id={chat_id} in language={language}")

        if not text.strip():
            print("TTSService: empty text received, skipping synthesis")
            return None

        file_stem = f"{chat_id}-{uuid4().hex[:8]}"
        temp_wav_path = self.audio_output_path / f"{file_stem}.wav"
        output_path = self.audio_output_path / f"{file_stem}.mp3"

        try:
            wav_ready = False
            if language in KOKORO_VOICE_MAP:
                wav_ready = self._synthesize_with_kokoro(text, language, temp_wav_path)

            if not wav_ready:
                wav_ready = self._synthesize_with_pyttsx3(text, language, temp_wav_path)

            if not wav_ready:
                print("TTSService: all TTS engines failed")
                return None

            if not self._convert_wav_to_mp3(temp_wav_path, output_path):
                return None

            return str(output_path)
        except Exception as exc:
            print(f"TTSService: warning - synthesis failed: {exc}")
            return None
        finally:
            self._safe_unlink(temp_wav_path)

    def _synthesize_with_kokoro(self, text: str, language: str, output_path: Path) -> bool:
        if language not in KOKORO_VOICE_MAP or language not in KOKORO_LANG_CODE_MAP:
            return False

        print("TTSService: attempting Kokoro synthesis")

        try:
            from kokoro import KPipeline

            lang_code = KOKORO_LANG_CODE_MAP[language]
            voice = KOKORO_VOICE_MAP[language]
            pipeline = self._get_kokoro_pipeline(KPipeline, lang_code)

            audio_segments: list[np.ndarray] = []
            generator = pipeline(text, voice=voice, speed=0.95)

            for chunk in generator:
                audio_chunk = self._extract_audio_chunk(chunk)
                if audio_chunk is not None and audio_chunk.size > 0:
                    audio_segments.append(audio_chunk.astype(np.float32))

            if not audio_segments:
                print("TTSService: Kokoro returned no audio segments")
                return False

            audio = np.concatenate(audio_segments)
            sf.write(str(output_path), audio, 24000)
            return self._wait_for_valid_audio_file(output_path)
        except Exception as exc:
            print(f"TTSService: Kokoro synthesis failed: {exc}")
            return False

    def _get_kokoro_pipeline(self, pipeline_class: Any, lang_code: str) -> Any:
        pipeline = self.kokoro_pipelines.get(lang_code)
        if pipeline is not None:
            return pipeline

        try:
            pipeline = pipeline_class(
                lang_code=lang_code,
                repo_id=self.kokoro_repo_id,
                device=self.device,
            )
        except TypeError:
            pipeline = pipeline_class(
                lang_code=lang_code,
                repo_id=self.kokoro_repo_id,
            )

        self.kokoro_pipelines[lang_code] = pipeline
        return pipeline

    def _extract_audio_chunk(self, chunk: Any) -> np.ndarray | None:
        if chunk is None:
            return None

        direct_audio = getattr(chunk, "audio", None)
        if direct_audio is not None and direct_audio is not chunk:
            nested_audio = self._extract_audio_chunk(direct_audio)
            if nested_audio is not None:
                return nested_audio

        if isinstance(chunk, np.ndarray):
            return np.asarray(chunk, dtype=np.float32)

        if torch.is_tensor(chunk):
            tensor = chunk.detach().cpu().float()
            return tensor.numpy()

        if isinstance(chunk, dict):
            for key in ("audio", "waveform", "samples"):
                value = chunk.get(key)
                if value is not None:
                    nested_audio = self._extract_audio_chunk(value)
                    if nested_audio is not None:
                        return nested_audio
            return None

        if isinstance(chunk, (list, tuple)):
            for item in reversed(chunk):
                nested_audio = self._extract_audio_chunk(item)
                if nested_audio is not None:
                    return nested_audio

        return None

    def _synthesize_with_pyttsx3(self, text: str, language: str, output_path: Path) -> bool:
        print("TTSService: attempting pyttsx3 synthesis")
        engine = None
        save_completed = False

        try:
            engine = pyttsx3.init()
            voice_id = self._find_matching_voice(engine, language)
            if voice_id:
                engine.setProperty("voice", voice_id)

            engine.setProperty("rate", 150)
            engine.setProperty("volume", 0.9)
            engine.save_to_file(text, str(output_path))
            engine.runAndWait()
            save_completed = True
            return self._wait_for_valid_audio_file(output_path)
        except Exception as exc:
            print(f"TTSService: pyttsx3 synthesis failed: {exc}")
            return False
        finally:
            if engine is not None and not save_completed:
                try:
                    engine.stop()
                except Exception:
                    print("TTSService: warning - failed to stop pyttsx3 cleanly")

    def _wait_for_valid_audio_file(
        self,
        file_path: Path,
        timeout_seconds: float = 10.0,
        poll_interval_seconds: float = 0.2,
    ) -> bool:
        deadline = time.time() + timeout_seconds

        while time.time() < deadline:
            if self._audio_file_has_content(file_path):
                return True
            time.sleep(poll_interval_seconds)

        if file_path.exists():
            print(
                "TTSService: audio file did not become valid before timeout "
                f"({file_path.name})"
            )
        return False

    def _audio_file_has_content(self, file_path: Path) -> bool:
        if not file_path.exists():
            return False

        try:
            if file_path.stat().st_size <= 1024:
                return False

            info = sf.info(str(file_path))
            return bool(info.frames and info.samplerate and info.duration > 0)
        except Exception:
            return False

    def _convert_wav_to_mp3(self, source_path: Path, target_path: Path) -> bool:
        if not self._audio_file_has_content(source_path):
            print("TTSService: WAV output is empty or invalid, skipping MP3 conversion")
            return False

        if self.ffmpeg_binary is None:
            print("TTSService: ffmpeg is not available, cannot create MP3 output")
            return False

        command = [
            self.ffmpeg_binary,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(source_path),
            "-codec:a",
            "libmp3lame",
            "-q:a",
            "2",
            str(target_path),
        ]

        try:
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=60,
            )
        except Exception as exc:
            print(f"TTSService: ffmpeg conversion failed: {exc}")
            return False

        if completed.returncode != 0:
            stderr = completed.stderr.strip()
            print(f"TTSService: ffmpeg conversion failed: {stderr or 'unknown error'}")
            return False

        if not target_path.exists() or target_path.stat().st_size <= 1024:
            print("TTSService: MP3 output is missing or unexpectedly small")
            return False

        return True

    def _safe_unlink(self, file_path: Path) -> None:
        try:
            if file_path.exists():
                file_path.unlink()
        except Exception as exc:
            print(f"TTSService: warning - failed to clean up {file_path.name}: {exc}")

    def _find_matching_voice(self, engine: pyttsx3.Engine, language: str) -> str | None:
        desired_locale = PYTTSX3_LANG_MAP.get(language, language)
        desired_locale_normalized = desired_locale.lower().replace("-", "_")
        language_normalized = language.lower()

        try:
            voices = engine.getProperty("voices")
        except Exception as exc:
            print(f"TTSService: unable to read system voices: {exc}")
            return None

        for voice in voices:
            descriptors = self._voice_descriptors(voice)
            normalized_descriptors = [value.lower().replace("-", "_") for value in descriptors]

            if any(
                desired_locale_normalized in value or language_normalized in value
                for value in normalized_descriptors
            ):
                return str(voice.id)

        return None

    def _voice_descriptors(self, voice: Any) -> list[str]:
        descriptors = [str(getattr(voice, "id", "")), str(getattr(voice, "name", ""))]

        for language_value in getattr(voice, "languages", []) or []:
            if isinstance(language_value, bytes):
                try:
                    descriptors.append(language_value.decode("utf-8", errors="ignore"))
                except Exception:
                    continue
            else:
                descriptors.append(str(language_value))

        return [value for value in descriptors if value]
