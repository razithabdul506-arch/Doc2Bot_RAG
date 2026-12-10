from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Dict, List

from google import genai
from google.genai import types
from PIL import Image

from app.config import settings

logger = logging.getLogger("ogmp_rag.gemini")


class GeminiKeyRotator:
    """
    Wrapper around google-genai supporting multi-key fallback rotation on
    429/quota errors plus a persistent SHA-256 disk cache for image descriptions.
    """

    def __init__(
        self,
        api_keys: List[str] | None = None,
        model: str | None = None,
        cache_path: Path | None = None,
    ) -> None:
        self.api_keys = [
            k for k in (api_keys if api_keys is not None else settings.gemini_api_keys)
            if k and not k.startswith("your_key_")
        ]
        self.model = model or settings.gemini_model
        self._key_idx = 0
        self.cache_path = cache_path or (settings.normalized_dir / "vlm_cache.json")
        self._cache: Dict[str, str] = self._load_cache()

    @property
    def has_valid_keys(self) -> bool:
        return len(self.api_keys) > 0

    def _load_cache(self) -> Dict[str, str]:
        if self.cache_path.exists():
            try:
                return json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self._cache, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def _is_quota_error(self, exc: Exception) -> bool:
        msg = str(exc).lower()
        return any(
            tok in msg
            for tok in (
                "429", "503", "resource_exhausted", "unavailable",
                "overloaded", "quota", "rate limit", "too many requests",
                "10053", "10054", "connection",
            )
        )

    def _call_with_rotation(self, fn):
        if not self.api_keys:
            raise RuntimeError(
                "No valid GEMINI_API_KEYS configured in .env (replace your_key_1 placeholders)."
            )

        last_exc: Exception | None = None
        total_attempts = len(self.api_keys) * 2

        for attempt in range(total_attempts):
            key = self.api_keys[self._key_idx % len(self.api_keys)]
            client = genai.Client(api_key=key)
            try:
                return fn(client)
            except Exception as exc:
                last_exc = exc
                if self._is_quota_error(exc):
                    old_idx = self._key_idx % len(self.api_keys)
                    self._key_idx = (self._key_idx + 1) % len(self.api_keys)
                    wait_s = 2.0 * (attempt // len(self.api_keys) + 1)
                    logger.warning(
                        "Gemini key #%d hit rate limit; rotating to key #%d (wait %.1fs)",
                        old_idx + 1,
                        self._key_idx + 1,
                        wait_s,
                    )
                    time.sleep(wait_s)
                    continue
                raise

        raise RuntimeError(f"All Gemini API keys exhausted: {last_exc}") from last_exc

    def generate_text(
        self,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float = 0.1,
    ) -> str:
        config = types.GenerateContentConfig(
            temperature=temperature,
            system_instruction=system_instruction,
        )

        def _invoke(client: genai.Client) -> str:
            resp = client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )
            return (resp.text or "").strip()

        return self._call_with_rotation(_invoke)

    def describe_image(self, image_path: Path, caption: str | None = None) -> str:
        """Describe an engineering diagram, photo exhibit, or transcribe an equation."""
        img_bytes = image_path.read_bytes()
        img_hash = hashlib.sha256(img_bytes).hexdigest()[:16]

        if img_hash in self._cache:
            return self._cache[img_hash]

        caption_hint = f"Caption: {caption}\n" if caption else ""
        prompt = (
            "You are a technical oil-and-gas engineer indexing a document figure for semantic search.\n"
            f"{caption_hint}"
            "In 2 to 4 concise, factual sentences:\n"
            "1. State what equipment, process flow, or photo exhibit is shown.\n"
            "2. List key labeled components, arrows, pressures, or units visible in the image.\n"
            "3. If the image contains a mathematical equation, transcribe the exact formula clearly.\n"
            "Do not invent details not visible in the image."
        )

        with Image.open(image_path) as img:
            img_copy = img.convert("RGB")

        def _invoke(client: genai.Client) -> str:
            resp = client.models.generate_content(
                model=self.model,
                contents=[prompt, img_copy],
                config=types.GenerateContentConfig(temperature=0.1),
            )
            return (resp.text or "").strip()

        description = self._call_with_rotation(_invoke)
        self._cache[img_hash] = description
        self._save_cache()
        return description