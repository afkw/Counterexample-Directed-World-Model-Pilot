import json
import os
from typing import Any

from dotenv import load_dotenv
from google import genai

load_dotenv()


class GeminiClient:
    def __init__(self) -> None:
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY is missing from .env")

        self.model = os.getenv("GEMINI_MODEL")
        if not self.model:
            raise RuntimeError("GEMINI_MODEL is missing from .env")

        self.client = genai.Client(api_key=api_key)

    def generate_json(self, prompt: str) -> dict[str, Any]:
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
        )

        text = response.text.strip()

        if text.startswith("```json"):
            text = text.removeprefix("```json").removesuffix("```").strip()
        elif text.startswith("```"):
            text = text.removeprefix("```").removesuffix("```").strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Model did not return valid JSON:\n{text}"
            ) from exc