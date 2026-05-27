"""
Text cleaning dan normalisasi dokumen.
"""

import re
import unicodedata


def normalize_unicode(text: str) -> str:
    """Normalisasi unicode (NFC) dan hapus karakter kontrol."""
    text = unicodedata.normalize("NFC", text)
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C" or ch in "\n\t")
    return text


def remove_noise(text: str) -> str:
    """Hapus noise umum: baris navigasi GitHub, link bare, dsb."""
    lines = text.splitlines()
    cleaned = []
    skip_patterns = [
        re.compile(r"^\s*Skip to content", re.I),
        re.compile(r"^\s*Toggle navigation", re.I),
        re.compile(r"^\s*Sign in", re.I),
        re.compile(r"^\s*You signed (in|out)", re.I),
        re.compile(r"^\s*©\s*\d{4}", re.I),
        re.compile(r"^\s*\[\s*\]\s*$"),   # baris kosong hanya bracket
        re.compile(r"^https?://\S+$"),    # baris URL belaka
    ]
    for line in lines:
        if any(p.match(line) for p in skip_patterns):
            continue
        cleaned.append(line)
    return "\n".join(cleaned)


def normalize_whitespace(text: str) -> str:
    """Normalisasi spasi: hapus trailing space, compress blank lines."""
    lines = [line.rstrip() for line in text.splitlines()]
    result = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    return result.strip()


def clean_text(text: str) -> str:
    """Pipeline cleaning lengkap."""
    text = normalize_unicode(text)
    text = remove_noise(text)
    text = normalize_whitespace(text)
    return text


if __name__ == "__main__":
    sample = "  Hello   World!!\n\n\n\nSign in\nToggle navigation\nFoo bar.\n"
    print(repr(clean_text(sample)))
