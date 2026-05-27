"""
Pra-pipeline (one-time): Unduh HTML modul praktikum Alpro dari GitHub,
bersihkan, dan ekspor sebagai:
  - data/processed/txt/<modul>.txt  (satu file per modul)
  - data/processed/documents.jsonl  (knowledge base terstruktur)

Format output ini (TXT + JSONL) adalah format yang diizinkan oleh tugas.
HTML tidak pernah digunakan oleh komponen RAG selanjutnya.
"""

import json
import os
import re
import time

import requests
from bs4 import BeautifulSoup

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
TXT_DIR = os.path.join(BASE_DIR, "data", "processed", "txt")
JSONL_PATH = os.path.join(BASE_DIR, "data", "processed", "documents.jsonl")

REPO_OWNER = "AnandaBintang"
REPO_NAME = "modul-praktikum-alpro-if-telkom-university"

# Folder modul di repo beserta judul deskriptif
MODULES = [
    ("modul-1", "Modul 1 - Pengenalan Go dan Struktur Program"),
    ("modul-2-3", "Modul 2-3 - Tipe Data dan Instruksi Dasar"),
    ("modul-4", "Modul 4 - Struktur Kontrol Percabangan"),
    ("modul-5", "Modul 5 - Struktur Kontrol Perulangan"),
    ("modul-7", "Modul 7 - Prosedur dan Fungsi"),
    ("modul-10-11", "Modul 10-11 - Array dan Matriks"),
    ("modul-12", "Modul 12 - Rekursi"),
    ("modul-13", "Modul 13 - Pencarian (Searching)"),
    ("modul-14", "Modul 14 - Pengurutan (Sorting)"),
    ("asesmen-final", "Asesmen Final Praktikum Alpro"),
]

GITHUB_RAW_BASE = f"https://raw.githubusercontent.com/{REPO_OWNER}/{REPO_NAME}/main"
GITHUB_HTML_BASE = f"https://github.com/{REPO_OWNER}/{REPO_NAME}/blob/main"


def fetch_readme_text(folder: str) -> str:
    """
    Coba ambil README.md dari raw GitHub (teks murni).
    Fallback ke rendered HTML jika raw 404.
    """
    raw_url = f"{GITHUB_RAW_BASE}/{folder}/README.md"
    try:
        resp = requests.get(raw_url, timeout=15)
        if resp.status_code == 200:
            return resp.text
    except requests.RequestException:
        pass

    # Fallback: rendered HTML
    html_url = f"{GITHUB_HTML_BASE}/{folder}/README.md"
    try:
        resp = requests.get(html_url, timeout=15)
        if resp.status_code == 200:
            soup = BeautifulSoup(resp.text, "html.parser")
            article = soup.find("article", {"class": re.compile(r"markdown-body")})
            if article:
                return article.get_text(separator="\n")
    except requests.RequestException:
        pass

    return ""


def fetch_folder_html_files(folder: str) -> list[tuple[str, str]]:
    """
    Listing folder di GitHub API untuk temukan file HTML/htm/md di luar README.
    Return list of (filename, raw_text).
    """
    api_url = f"https://api.github.com/repos/{REPO_OWNER}/{REPO_NAME}/contents/{folder}"
    results = []
    try:
        resp = requests.get(api_url, timeout=15)
        if resp.status_code != 200:
            return results
        items = resp.json()
        for item in items:
            if item["type"] == "file" and item["name"].lower().endswith((".html", ".htm")):
                raw_resp = requests.get(item["download_url"], timeout=15)
                if raw_resp.status_code == 200:
                    soup = BeautifulSoup(raw_resp.text, "html.parser")
                    text = soup.get_text(separator="\n")
                    results.append((item["name"], text))
                time.sleep(0.3)
    except (requests.RequestException, ValueError):
        pass
    return results


def clean_markdown_text(text: str) -> str:
    """Bersihkan teks dari Markdown/HTML noise ringan."""
    text = re.sub(r"```[^`]*```", "", text, flags=re.DOTALL)  # code blocks
    text = re.sub(r"`[^`]+`", lambda m: m.group().strip("`"), text)  # inline code
    text = re.sub(r"#{1,6}\s*", "", text)  # headers
    text = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", text)  # bold/italic
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)  # links
    text = re.sub(r"!\[[^\]]*\]\([^\)]+\)", "", text)  # images
    text = re.sub(r"^\s*[\-\*]\s+", "", text, flags=re.MULTILINE)  # list markers
    text = re.sub(r"^\s*\d+\.\s+", "", text, flags=re.MULTILINE)  # ordered list
    text = re.sub(r"\n{3,}", "\n\n", text)  # triple+ newlines
    text = re.sub(r"[ \t]+", " ", text)  # multiple spaces/tabs
    return text.strip()


def module_to_txt_and_records(folder: str, title: str) -> tuple[str, list[dict]]:
    """
    Ambil semua teks dari satu folder modul, kembalikan:
      - full_text: gabungan teks bersih
      - records: list dict untuk JSONL (satu per bagian bermakna)
    """
    print(f"  Fetching {folder}...")
    records = []

    readme_raw = fetch_readme_text(folder)
    if readme_raw:
        readme_clean = clean_markdown_text(readme_raw)
        if len(readme_clean) > 100:
            records.append({
                "title": title,
                "source": f"{folder}/README.md",
                "content": readme_clean,
            })

    html_files = fetch_folder_html_files(folder)
    for fname, html_text in html_files:
        clean = clean_markdown_text(html_text)
        if len(clean) > 100:
            records.append({
                "title": f"{title} — {fname}",
                "source": f"{folder}/{fname}",
                "content": clean,
            })
        time.sleep(0.2)

    full_text = f"=== {title} ===\n\n"
    for r in records:
        full_text += r["content"] + "\n\n"

    return full_text.strip(), records


def save_raw_html(folder: str, content: str):
    os.makedirs(RAW_DIR, exist_ok=True)
    raw_path = os.path.join(RAW_DIR, f"{folder}.md")
    with open(raw_path, "w", encoding="utf-8") as f:
        f.write(content)


def main():
    os.makedirs(TXT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(JSONL_PATH), exist_ok=True)

    all_records = []

    for folder, title in MODULES:
        print(f"\n[{folder}] {title}")
        full_text, records = module_to_txt_and_records(folder, title)

        if not records:
            print(f"  SKIP: tidak ada konten ditemukan")
            continue

        # Simpan TXT per modul
        txt_path = os.path.join(TXT_DIR, f"{folder}.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(full_text)
        print(f"  -> {txt_path} ({len(full_text):,} chars)")

        # Simpan raw sumber untuk dokumentasi
        save_raw_html(folder, full_text)

        all_records.extend(records)
        time.sleep(0.5)

    # Simpan JSONL
    with open(JSONL_PATH, "w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\n{'='*60}")
    print(f"Selesai! Total records JSONL: {len(all_records)}")
    print(f"JSONL: {JSONL_PATH}")
    print(f"TXT : {TXT_DIR}/")


if __name__ == "__main__":
    main()
