"""Gemini visual verification for a segmented ISL sign."""

from __future__ import annotations

import base64
import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

DEFAULT_MODEL = "gemini-3.5-flash-lite"
MAX_FRAMES = 8
MAX_FRAME_BYTES = 200_000


class VisionError(RuntimeError):
    pass


def vision_settings() -> dict[str, str]:
    return {
        "api_key": os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", ""),
        "model": os.getenv("GEMINI_MODEL", DEFAULT_MODEL),
    }


def _image_parts(frames: list[str]) -> list[dict]:
    if not 2 <= len(frames) <= MAX_FRAMES:
        raise VisionError(f"Expected 2-{MAX_FRAMES} sign frames")

    parts = []
    for frame in frames:
        if not isinstance(frame, str):
            raise VisionError("Invalid image frame")
        encoded = frame.removeprefix("data:image/jpeg;base64,")
        try:
            image = base64.b64decode(encoded, validate=True)
        except Exception as exc:
            raise VisionError("Invalid base64 image frame") from exc
        if len(image) > MAX_FRAME_BYTES:
            raise VisionError("Image frame is too large")
        if not image.startswith(b"\xff\xd8"):
            raise VisionError("Frames must be JPEG images")
        parts.append({"inlineData": {"mimeType": "image/jpeg", "data": encoded}})
    return parts


def recognize_sign(
    frames: list[str],
    labels: list[str],
    candidates: list[str] | None = None,
    timeout: float = 12.0,
) -> dict:
    """Return one vocabulary label from ordered frames; never store the frames."""
    settings = vision_settings()
    if not settings["api_key"]:
        raise VisionError("Gemini vision is not configured; set GEMINI_API_KEY")
    if (
        not labels
        or len(labels) > 100
        or any(not isinstance(label, str) or not label.strip() or label == "Unknown" for label in labels)
        or len(set(labels)) != len(labels)
    ):
        raise VisionError("Invalid sign vocabulary")

    images = _image_parts(frames)
    choices = [*labels, "Unknown"]
    hints = [label for label in (candidates or []) if label in labels][:3]
    prompt = (
        "Classify the one Indian Sign Language (ISL) sign shown in these frames, "
        "which are in chronological order. Focus on the hand shape, orientation, "
        "position, and movement; ignore the room and clothing. The local model's "
        f"candidate guesses (which may be wrong) are: {', '.join(hints) or 'none'}. "
        "Choose exactly one allowed label. Use Unknown if the sign is unclear or "
        "outside the vocabulary. Return a confidence from 0 to 1."
    )
    schema = {
        "type": "OBJECT",
        "properties": {
            "label": {"type": "STRING", "enum": choices},
            "confidence": {"type": "NUMBER"},
        },
        "required": ["label", "confidence"],
    }
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}, *images]}],
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": 100,
            "responseMimeType": "application/json",
            "responseSchema": schema,
        },
    }
    model = settings["model"]
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{quote(model, safe='')}:generateContent"
    )
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": settings["api_key"],
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")[:300]
        raise VisionError(f"Gemini API returned HTTP {exc.code}: {details}") from exc
    except (URLError, TimeoutError) as exc:
        raise VisionError(f"Gemini request failed: {exc}") from exc
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise VisionError("Gemini returned an invalid response") from exc

    try:
        text = result["candidates"][0]["content"]["parts"][0]["text"]
        prediction = json.loads(text)
        label = prediction["label"]
        confidence = float(prediction["confidence"])
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise VisionError("Gemini returned an invalid sign prediction") from exc
    if label not in choices or not 0.0 <= confidence <= 1.0:
        raise VisionError("Gemini returned a label or confidence outside the allowed range")
    return {"label": label, "confidence": confidence, "model": model}
