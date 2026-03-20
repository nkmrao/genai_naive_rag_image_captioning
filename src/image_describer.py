"""
Image description pipeline.

Generates:
  - Short descriptive caption
  - 3-5 keyword tags
  - Detailed scene description

Supports all LLM providers that have vision capability.
Falls back gracefully when vision is unavailable.
"""

from __future__ import annotations
import os
import re
from pathlib import Path
from typing import Optional

from .llm_providers import LLMProvider


IMAGE_PROMPT = """Analyze this image carefully and provide:

1. **Caption**: A one-sentence description of the main subject/scene (max 20 words).
2. **Tags**: 3-5 relevant keyword tags, comma-separated.
3. **Description**: A detailed 2-3 sentence description covering objects, colors, layout, and any text visible.

Format your response exactly as:
CAPTION: <caption here>
TAGS: <tag1>, <tag2>, <tag3>
DESCRIPTION: <detailed description here>"""


class ImageDescriber:
    def __init__(self, llm: LLMProvider):
        self.llm = llm

    def describe(self, image_path: str) -> dict:
        """
        Returns dict with keys: caption, tags, description, raw_response, error
        """
        image_path = str(image_path)
        if not Path(image_path).exists():
            return {"error": f"Image not found: {image_path}"}

        supported_exts = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
        if Path(image_path).suffix.lower() not in supported_exts:
            return {"error": f"Unsupported image format: {Path(image_path).suffix}"}

        try:
            raw = self.llm.describe_image(image_path, prompt=IMAGE_PROMPT)
            print(raw)
            return self._parse_response(raw, image_path)
        except Exception as e:
            return {
                "error": str(e),
                "caption": "Unable to describe image",
                "tags": [],
                "description": f"Error during image analysis: {e}",
                "raw_response": "",
            }

    def _parse_response(self, raw: str, image_path: str) -> dict:
        """
        Parse structured response into components.
        Handles all common LLM formatting variants:
          - CAPTION: ...  /  **CAPTION:** ...  /  **Caption:** ...
          - 1. **Caption**: ...  /  - Caption: ...
          - Multi-line DESCRIPTION continuations
        """
        print(f"[ImageDescriber] Raw LLM response:\n{raw}\n---")

        result = {
            "caption": "",
            "tags": [],
            "description": "",
            "raw_response": raw,
            "source": Path(image_path).name,
            "error": None,
        }

        # Strip markdown bold markers from the whole text first
        cleaned = re.sub(r"\*\*", "", raw).strip()

        # Regex patterns — case-insensitive, tolerates leading numbers/bullets/bold
        caption_re     = re.compile(r"(?:^|\n)\s*(?:\d+\.\s*|-\s*)?caption\s*[:\-]\s*(.+)", re.IGNORECASE)
        tags_re        = re.compile(r"(?:^|\n)\s*(?:\d+\.\s*|-\s*)?tags?\s*[:\-]\s*(.+)", re.IGNORECASE)
        description_re = re.compile(r"(?:^|\n)\s*(?:\d+\.\s*|-\s*)?description\s*[:\-]\s*([\s\S]+?)(?=\n\s*(?:\d+\.\s*|-\s*)?\w+\s*[:\-]|$)", re.IGNORECASE)

        m = caption_re.search(cleaned)
        if m:
            result["caption"] = m.group(1).strip()

        m = tags_re.search(cleaned)
        if m:
            tags_raw = m.group(1).strip()
            result["tags"] = [
                t.strip().lstrip("#").strip()
                for t in re.split(r"[,;]", tags_raw)
                if t.strip()
            ]

        m = description_re.search(cleaned)
        if m:
            result["description"] = " ".join(m.group(1).split()).strip()

        # Fallback: nothing parsed at all → dump raw text
        if not result["caption"] and not result["description"]:
            result["description"] = raw.strip()
            result["caption"] = raw.strip()[:120] + ("..." if len(raw) > 120 else "")

        return result

    def format_response(self, result: dict) -> str:
        """Format the parsed result for display."""
        if result.get("error") and not result.get("caption"):
            return f"Error: {result['error']}"

        sections = []
        if result.get("caption"):
            sections.append(f"Caption:\n{result['caption']}")
        if result.get("tags"):
            tag_str = ", ".join(result["tags"])
            sections.append(f"Tags:\n{tag_str}")
        if result.get("description"):
            sections.append(f"Description:\n{result['description']}")

        return "\n\n".join(sections) if sections else result.get("raw_response", "No description available.")
