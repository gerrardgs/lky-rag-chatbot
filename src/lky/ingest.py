"""Download speech PDFs from the National Archives of Singapore and extract their text.

The text is subject to NAS terms ("use and reproduction require written permission from
copyright owner"), so everything produced here stays local: data/raw, data/docs.jsonl and
data/index are gitignored. The repo only publishes the manifest of source URLs.
"""
from __future__ import annotations

import csv
import io
import json
import re
import time
from pathlib import Path

import requests
from pypdf import PdfReader


def read_manifest(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def robots_allows(url: str, user_agent: str, log=print) -> bool:
    """Respect the archive's robots.txt. If it cannot be read, Python's parser allows by default; we log that."""
    from urllib.parse import urlsplit
    from urllib.robotparser import RobotFileParser

    parts = urlsplit(url)
    rp = RobotFileParser(f"{parts.scheme}://{parts.netloc}/robots.txt")
    try:
        rp.read()
    except Exception as exc:  # network problem reading robots.txt
        log(f"robots.txt not readable ({exc}); continuing politely with a delay between requests")
        return True
    return rp.can_fetch(user_agent, url)


def download(rows: list[dict], raw_dir: Path, delay: float, user_agent: str, log=print) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    if rows and not robots_allows(rows[0]["url"], user_agent, log):
        raise SystemExit("robots.txt disallows these URLs; stopping without downloading.")
    for r in rows:
        dest = raw_dir / f"{r['doc_id']}.pdf"
        if dest.exists() and dest.stat().st_size > 0:
            continue
        try:
            resp = requests.get(r["url"], headers={"User-Agent": user_agent}, timeout=60)
            if resp.status_code == 200 and resp.content[:4] == b"%PDF":
                dest.write_bytes(resp.content)
                log(f"downloaded {r['doc_id']}")
            else:
                log(f"skip {r['doc_id']}: HTTP {resp.status_code}, not a PDF")
        except requests.RequestException as exc:
            log(f"skip {r['doc_id']}: {exc}")
        time.sleep(delay)


def clean_text(text: str) -> str:
    text = text.replace("­", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # re-join hyphenated line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]*\n+", "\n\n", text)             # keep paragraph breaks
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)            # unwrap single line breaks
    return text.strip()


def guess_title(text: str, fallback: str) -> str:
    head = text[:400]
    m = re.search(r"((?:TRANSCRIPT OF )?(?:SPEECH|ADDRESS|STATEMENT|MESSAGE|BROADCAST|INTERVIEW)[^.\n]{10,220})", head, re.I)
    return " ".join(m.group(1).split()) if m else fallback


def extract(rows: list[dict], raw_dir: Path, out_jsonl: Path, min_chars: int, log=print) -> dict:
    stats = {"ok": 0, "missing": 0, "no_text_layer": 0}
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as out:
        for r in rows:
            pdf = raw_dir / f"{r['doc_id']}.pdf"
            if not pdf.exists():
                stats["missing"] += 1
                continue
            reader = PdfReader(io.BytesIO(pdf.read_bytes()))
            text = clean_text("\n\n".join((pg.extract_text() or "") for pg in reader.pages))
            if len(text) < min_chars:
                text = clean_text(ocr_pdf(pdf, log))
                if len(text) >= min_chars:
                    stats["ocr"] = stats.get("ocr", 0) + 1
            if len(text) < min_chars:
                stats["no_text_layer"] += 1
                log(f"no usable text in {r['doc_id']} (probably a scanned page)")
                continue
            doc = {"doc_id": r["doc_id"], "url": r["url"], "year": int(r["year"]),
                   "title": guess_title(text, r["title_hint"]), "title_hint": r["title_hint"], "text": text}
            out.write(json.dumps(doc, ensure_ascii=False) + "\n")
            stats["ok"] += 1
    return stats


def ocr_pdf(pdf: Path, log=print) -> str:
    """Optional OCR for scanned PDFs. Needs `pip install pdf2image pytesseract` plus the tesseract
    and poppler programs (macOS: brew install tesseract poppler). Returns "" when unavailable."""
    try:
        import pytesseract
        from pdf2image import convert_from_path
    except ImportError:
        return ""
    try:
        return "\n\n".join(pytesseract.image_to_string(img) for img in convert_from_path(str(pdf), dpi=200))
    except Exception as exc:
        log(f"OCR failed for {pdf.name}: {exc}")
        return ""


def load_docs(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
