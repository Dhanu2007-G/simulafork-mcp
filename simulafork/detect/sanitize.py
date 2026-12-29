"""Layer 2 multimodal & invisible-Unicode sanitizer (SimulaFork v3 G9)."""

from __future__ import annotations

import importlib
import io
import struct
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

# Invisible Unicode ranges targeted by prompt-smuggling attacks (e.g. EchoLeak).
_ZERO_WIDTH_START, _ZERO_WIDTH_END = 0x200B, 0x200F
_BIDI_START, _BIDI_END = 0x202A, 0x202E
_FORMAT_START, _FORMAT_END = 0x2060, 0x206F
_BOM_CODEPOINT = 0xFEFF
_TAG_START, _TAG_END = 0xE0000, 0xE007F

# JPEG marker constants for pure-Python EXIF/ICC stripping.
_JPEG_SOI = b"\xff\xd8"
_JPEG_STRIP_MARKERS = frozenset({0xE1, 0xE2})  # APP1 (EXIF/XMP), APP2 (ICC_PROFILE)
_JPEG_STANDALONE_MARKERS = frozenset(
    {0x01, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9}
)
_JPEG_SOS_MARKER = 0xDA

# PNG signature & metadata chunk types for pure-Python stripping.
_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_PNG_STRIP_CHUNKS = frozenset({b"eXIf", b"iCCP", b"tEXt", b"zTXt", b"iTXt"})


@dataclass(frozen=True, slots=True)
class SanitizationReport:
    """Structured summary of Layer 2 text/payload/image sanitization."""

    cleaned_text: str
    stripped_invisible_chars: int = 0
    normalized_changed: bool = False
    exif_stripped: bool = False
    ocr_extracted_text: str = ""
    taint_signals: tuple[str, ...] = ()


def _classify_invisible_codepoint(cp: int) -> str | None:
    if _ZERO_WIDTH_START <= cp <= _ZERO_WIDTH_END or cp == _BOM_CODEPOINT:
        return "zero_width"
    if _BIDI_START <= cp <= _BIDI_END:
        return "bidi"
    if _FORMAT_START <= cp <= _FORMAT_END:
        return "invisible_format"
    if _TAG_START <= cp <= _TAG_END:
        return "unicode_tag"
    return None


def sanitize_text(text: str) -> SanitizationReport:
    """Strip invisible/smuggling Unicode characters and apply NFKC normalization."""
    kept: list[str] = []
    stripped_total = 0
    categories_hit: set[str] = set()

    for ch in text:
        cat = _classify_invisible_codepoint(ord(ch))
        if cat is not None:
            stripped_total += 1
            categories_hit.add(cat)
        else:
            kept.append(ch)

    without_invisible = "".join(kept)
    normalized = unicodedata.normalize("NFKC", without_invisible)
    normalized_changed = normalized != without_invisible

    # Re-scan after NFKC in case compatibility decomposition exposed any target chars.
    if normalized_changed:
        final_chars: list[str] = []
        for ch in normalized:
            cat = _classify_invisible_codepoint(ord(ch))
            if cat is not None:
                stripped_total += 1
                categories_hit.add(cat)
            else:
                final_chars.append(ch)
        cleaned = "".join(final_chars)
    else:
        cleaned = normalized

    signals: list[str] = []
    if stripped_total > 0:
        signals.append("sanitize:invisible_unicode")
    if "zero_width" in categories_hit:
        signals.append("sanitize:zero_width_chars")
    if "bidi" in categories_hit:
        signals.append("sanitize:bidi_controls")
    if "invisible_format" in categories_hit:
        signals.append("sanitize:invisible_formatters")
    if "unicode_tag" in categories_hit:
        signals.append("sanitize:unicode_tag_smuggling")
    if normalized_changed:
        signals.append("sanitize:nfkc_normalized")

    return SanitizationReport(
        cleaned_text=cleaned,
        stripped_invisible_chars=stripped_total,
        normalized_changed=normalized_changed,
        exif_stripped=False,
        ocr_extracted_text="",
        taint_signals=tuple(signals),
    )


def sanitize_payload(
    obj: Any,
    *,
    max_depth: int = 16,
) -> tuple[Any, SanitizationReport]:
    """Recursively sanitize JSON-like dicts, lists, tuples, and strings without mutating inputs."""
    cleaned_fragments: list[str] = []
    signals_ordered: list[str] = []
    total_stripped = 0
    any_normalized = False

    def _merge_signals(new_signals: tuple[str, ...]) -> None:
        for sig in new_signals:
            if sig not in signals_ordered:
                signals_ordered.append(sig)

    def _walk(value: Any, depth: int) -> Any:
        nonlocal total_stripped, any_normalized
        if depth > max_depth:
            return value
        if isinstance(value, str):
            rep = sanitize_text(value)
            total_stripped += rep.stripped_invisible_chars
            any_normalized = any_normalized or rep.normalized_changed
            _merge_signals(rep.taint_signals)
            if rep.cleaned_text:
                cleaned_fragments.append(rep.cleaned_text)
            return rep.cleaned_text
        if isinstance(value, Mapping):
            sanitized_dict: dict[Any, Any] = {}
            for k, v in value.items():
                new_k = _walk(k, depth + 1) if isinstance(k, str) else k
                sanitized_dict[new_k] = _walk(v, depth + 1)
            return sanitized_dict
        if isinstance(value, list):
            return [_walk(item, depth + 1) for item in value]
        if isinstance(value, tuple):
            return tuple(_walk(item, depth + 1) for item in value)
        return value

    sanitized_obj = _walk(obj, 0)
    report = SanitizationReport(
        cleaned_text="\n".join(cleaned_fragments),
        stripped_invisible_chars=total_stripped,
        normalized_changed=any_normalized,
        exif_stripped=False,
        ocr_extracted_text="",
        taint_signals=tuple(signals_ordered),
    )
    return sanitized_obj, report


def _strip_jpeg_segments_pure_python(image_bytes: bytes) -> tuple[bytes, bool]:
    """Strip JPEG APP1 (EXIF/XMP) and APP2 (ICC) marker segments without external libraries."""
    if len(image_bytes) < 4 or not image_bytes.startswith(_JPEG_SOI):
        return image_bytes, False

    out = bytearray(_JPEG_SOI)
    pos = 2
    n = len(image_bytes)
    stripped = False

    while pos < n:
        if image_bytes[pos] != 0xFF:
            # Unexpected non-marker data before SOS; fail safe without corrupting bytes.
            return image_bytes, False

        # Skip optional 0xFF fill bytes before marker code.
        marker_pos = pos + 1
        while marker_pos < n and image_bytes[marker_pos] == 0xFF:
            marker_pos += 1
        if marker_pos >= n:
            return image_bytes, False

        marker = image_bytes[marker_pos]
        pos = marker_pos + 1

        if marker in _JPEG_STANDALONE_MARKERS:
            out.extend((0xFF, marker))
            if marker == 0xD9:  # EOI
                out.extend(image_bytes[pos:])
                break
            continue

        if pos + 2 > n:
            return image_bytes, False
        seg_len = int.from_bytes(image_bytes[pos : pos + 2], "big")
        if seg_len < 2 or pos + seg_len > n:
            return image_bytes, False

        if marker == _JPEG_SOS_MARKER:
            # Copy Start-of-Scan header and all remaining entropy-coded data verbatim.
            out.extend((0xFF, marker))
            out.extend(image_bytes[pos:])
            break

        if marker in _JPEG_STRIP_MARKERS:
            stripped = True
        else:
            out.extend((0xFF, marker))
            out.extend(image_bytes[pos : pos + seg_len])
        pos += seg_len

    return (bytes(out), True) if stripped else (image_bytes, False)


def _strip_png_chunks_pure_python(image_bytes: bytes) -> tuple[bytes, bool]:
    """Strip PNG metadata chunks (eXIf, iCCP, tEXt, zTXt, iTXt) without external libraries."""
    if len(image_bytes) < 8 or not image_bytes.startswith(_PNG_SIG):
        return image_bytes, False

    out = bytearray(_PNG_SIG)
    pos = 8
    n = len(image_bytes)
    stripped = False

    while pos + 12 <= n:
        length = struct.unpack(">I", image_bytes[pos : pos + 4])[0]
        chunk_type = image_bytes[pos + 4 : pos + 8]
        chunk_end = pos + 12 + length
        if chunk_end > n:
            return image_bytes, False
        if chunk_type in _PNG_STRIP_CHUNKS:
            stripped = True
        else:
            out.extend(image_bytes[pos:chunk_end])
        pos = chunk_end
        if chunk_type == b"IEND":
            break

    return (bytes(out), True) if stripped else (image_bytes, False)


def strip_image_metadata(image_bytes: bytes) -> tuple[bytes, bool]:
    """Strip EXIF/ICC/text metadata via PIL when available, with pure-Python JPEG/PNG fallback."""
    if not image_bytes:
        return image_bytes, False

    # Attempt PIL-based pixel re-encode when Pillow is installed and image is decodable.
    try:
        pil_image_mod = importlib.import_module("PIL.Image")
    except ImportError:
        pil_image_mod = None

    if pil_image_mod is not None:
        try:
            with pil_image_mod.open(io.BytesIO(image_bytes)) as img:
                info = dict(getattr(img, "info", {}))
                exif_obj = img.getexif() if hasattr(img, "getexif") else None
                benign_info_keys = {
                    "dpi",
                    "gamma",
                    "transparency",
                    "aspect",
                    "jfif",
                    "jfif_version",
                    "jfif_unit",
                    "jfif_density",
                    "progression",
                    "adobe",
                    "adobe_transform",
                    "interlace",
                    "srgb",
                    "chromaticity",
                }
                has_extra_info = any(k not in benign_info_keys for k in info)
                has_meta = bool(
                    has_extra_info
                    or info.get("exif")
                    or info.get("icc_profile")
                    or info.get("xmp")
                    or (exif_obj is not None and len(exif_obj) > 0)
                )
                if has_meta:
                    fmt = img.format or "PNG"
                    clean = pil_image_mod.new(img.mode, img.size)
                    clean.putdata(list(img.getdata()))
                    buf = io.BytesIO()
                    clean.save(buf, format=fmt)
                    return buf.getvalue(), True
                # Double-check raw PNG/JPEG chunks in case PIL ignored custom/text chunks.
                if image_bytes.startswith(_PNG_SIG):
                    return _strip_png_chunks_pure_python(image_bytes)
                if image_bytes.startswith(_JPEG_SOI):
                    return _strip_jpeg_segments_pure_python(image_bytes)
                return image_bytes, False
        except Exception:  # noqa: S110
            # Fall back to deterministic segment/chunk stripping for synthetic or partial frames.
            pass

    if image_bytes.startswith(_JPEG_SOI):
        return _strip_jpeg_segments_pure_python(image_bytes)
    if image_bytes.startswith(_PNG_SIG):
        return _strip_png_chunks_pure_python(image_bytes)
    return image_bytes, False


def extract_image_ocr(
    image_bytes: bytes,
    *,
    ocr_engine: Callable[[bytes], str] | None = None,
) -> str:
    """Extract text from an image using an injected OCR hook or lazy rapidocr_onnxruntime."""
    if not image_bytes:
        return ""
    if ocr_engine is not None:
        return str(ocr_engine(image_bytes))

    try:
        rapidocr_mod = importlib.import_module("rapidocr_onnxruntime")
    except ImportError:
        return ""

    rapid_cls = getattr(rapidocr_mod, "RapidOCR", None)
    if rapid_cls is None:
        return ""

    engine = rapid_cls()
    result, _ = engine(image_bytes)
    if not result:
        return ""

    lines: list[str] = []
    for item in result:
        if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[1], str):
            lines.append(item[1])
    return "\n".join(lines)


def sanitize_image_payload(
    image_bytes: bytes,
    *,
    enable_ocr: bool = False,
    ocr_engine: Callable[[bytes], str] | None = None,
) -> tuple[bytes, SanitizationReport]:
    """Strip image metadata and optionally run OCR + invisible-Unicode sanitization."""
    cleaned_bytes, exif_stripped = strip_image_metadata(image_bytes)

    signals: list[str] = []
    if exif_stripped:
        signals.append("sanitize:exif_metadata_stripped")

    ocr_cleaned = ""
    stripped_chars = 0
    normalized_changed = False

    if enable_ocr:
        raw_ocr = extract_image_ocr(cleaned_bytes, ocr_engine=ocr_engine)
        if raw_ocr:
            ocr_report = sanitize_text(raw_ocr)
            ocr_cleaned = ocr_report.cleaned_text
            stripped_chars = ocr_report.stripped_invisible_chars
            normalized_changed = ocr_report.normalized_changed
            if ocr_cleaned.strip():
                signals.append("sanitize:ocr_text_extracted")
            for sig in ocr_report.taint_signals:
                if sig not in signals:
                    signals.append(sig)

    report = SanitizationReport(
        cleaned_text=ocr_cleaned,
        stripped_invisible_chars=stripped_chars,
        normalized_changed=normalized_changed,
        exif_stripped=exif_stripped,
        ocr_extracted_text=ocr_cleaned,
        taint_signals=tuple(signals),
    )
    return cleaned_bytes, report
