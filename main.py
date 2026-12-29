"""
main.py — PDF Tools Web Service
Çalıştır: python3 -m uvicorn main:app --reload --port 8000
"""

import asyncio
import csv
import email
import email.policy
import functools
import html
import io
import itertools
import json
import logging
import math
import os
import re
import shutil
import subprocess
import time
import unicodedata
import zipfile
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote
from typing import List

import fitz  # PyMuPDF
import tempfile

try:
    import extract_msg
except ImportError:
    extract_msg = None
from fastapi import FastAPI, File, Form, Request, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    JSONResponse, Response,
    StreamingResponse,
)

from ocr_engine import (FITZ_LOCK, pdf_ara, active_engine, tess_lang, text_layer_garbled,
                        render_for_ocr, read_text_lines)

logging.basicConfig(level=logging.INFO)
# Gizlilik: dosya adı, arama terimi veya belge içeriği LOGLANMAZ (sitede böyle söz veriyoruz).
log = logging.getLogger("pdf-tools")

app = FastAPI(title="PDF Tools API", version="3.0.0")

# Sayfalar Cloudflare Pages'te, API ayrı adreste (Cloud Run) çalışır. Başka siteler
# ücretsiz kotayı tüketmesin diye yalnızca kendi alan adlarımıza izin verilir.
# Önizleme adresleri için: ALLOWED_ORIGIN_REGEX=https://([a-z0-9-]+\.)?PROJE\.pages\.dev
_MAX_UPLOAD_MB = 150  # bir istekteki dosyaların toplamı; yüklenen dosya sunucuda bellekte durur


@app.middleware("http")
async def _limit_upload(request: Request, call_next):
    """Çok büyük isteği, içeriğini hiç okumadan geri çevirir."""
    length = request.headers.get("content-length", "")
    if length.isdigit() and int(length) > (_MAX_UPLOAD_MB + 1) * 1024 * 1024:
        return await _http_error(
            request, HTTPException(413, f"Dosyaların toplamı {_MAX_UPLOAD_MB} MB sınırını aşıyor."))
    return await call_next(request)


# En son eklenen en dışta çalışır: yukarıdaki yanıt da CORS başlığını alır.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://www.pdfeveryday.com", "https://pdfeveryday.com"],
    allow_origin_regex=os.environ.get("ALLOWED_ORIGIN_REGEX") or None,
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
    expose_headers=["X-Unsearched-Pages", "X-Unread-Images", "X-Recovered-Pages"],
)

# ── Yardımcı Fonksiyonlar ─────────────────────────────────────────────────────

def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _parse_pages(pages_str: str, total: int) -> list:
    """'1-3,5,7-10' → sıralı, benzersiz 0-indexed sayfa listesi."""
    result = set()
    for part in pages_str.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            try:
                result.update(range(max(1, int(a)) - 1, min(total, int(b))))
            except ValueError:
                pass
        else:
            try:
                p = int(part)
                if 1 <= p <= total:
                    result.add(p - 1)
            except ValueError:
                pass
    return sorted(result)


def _attachment(filename: str) -> str:
    """Content-Disposition değeri. HTTP başlıkları yalnızca Latin-1 taşır; ş, ğ, ı, İ gibi
    harfler RFC 5987 (filename*) ile gönderilir, eski istemciler ASCII yedeği görür."""
    ascii_name = re.sub(r'[^A-Za-z0-9 ._()-]', "_", filename)
    return f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(filename, safe='')}"


def _pdf_job(fn):
    """PDF işleyen endpoint'ler için: iş parçacığında ve sırayla çalıştırır.

    Endpoint `def` olduğundan FastAPI onu iş parçacığına alır, sunucu bu sırada diğer
    isteklere yanıt verir. PyMuPDF aynı anda birden çok iş parçacığından kullanılamaz;
    kilit bunun içindir.
    """
    @functools.wraps(fn)
    def run(*args, **kwargs):
        with FITZ_LOCK:
            try:
                return fn(*args, **kwargs)
            except HTTPException:
                raise
            except Exception:
                # Yakalanmayan hata CORS başlığı olmadan 500 döner ve kullanıcı bunu
                # "bağlantı hatası" sanır; onun yerine dosyanın sorunlu olduğunu söyle.
                log.exception(f"{fn.__name__} başarısız")
                raise HTTPException(422, "Dosya işlenemedi, bozuk olabilir.")
    return run


def _pdf_response(doc: fitz.Document, filename: str) -> Response:
    """PyMuPDF dökümanını optimize edilmiş PDF Response olarak döndürür."""
    data = doc.tobytes(
        garbage=4, deflate=True, deflate_images=True,
        deflate_fonts=True, clean=True
    )
    doc.close()
    return Response(
        content=data,
        media_type="application/pdf",
        headers={"Content-Disposition": _attachment(filename)},
    )


_PAGE_MAX_PIXELS = 25_000_000    # 200 DPI'da A2 sayfa; üstü 2 GB belleği zorlar
_EXPORT_MAX_PIXELS = 60_000_000  # 300 DPI'da A1 sayfaya yakın
_MAX_RESULT_MB = 400


def _page_pixmap(page: fitz.Page, dpi: float, colorspace=fitz.csRGB, clip=None,
                 max_pixels: int = _PAGE_MAX_PIXELS) -> tuple:
    """Sayfayı resme çevirir, (resim, kullanılan dpi) döndürür.

    PDF'te sayfa 5 metreye kadar çıkabilir: çok büyük sayfanın çözünürlüğü düşürülür.
    """
    area = page.rect if clip is None else clip
    pixels = area.width * area.height * (dpi / 72) ** 2
    if pixels > max_pixels:
        dpi *= math.sqrt(max_pixels / pixels)
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    return page.get_pixmap(matrix=mat, colorspace=colorspace, clip=clip), dpi


def _small_image(pix: fitz.Pixmap) -> bytes:
    """Resmi küçük olan biçimde kodlar: yazı ve çizimde PNG, taramada JPEG."""
    png = pix.tobytes("png")
    if len(png) < 300_000:
        return png
    jpg = pix.tobytes("jpg", jpg_quality=85)
    return jpg if len(jpg) < len(png) * 0.7 else png


def _put_page_image(doc: fitz.Document, page: fitz.Page, pix: fitz.Pixmap) -> None:
    """Resmi sayfanın tamamına koyar; uzun belgede bellek dolmasın diye hemen sıkıştırır."""
    xref = page.insert_image(page.rect, stream=_small_image(pix))
    if doc.xref_get_key(xref, "Filter")[0] == "null":
        doc.update_stream(xref, doc.xref_stream_raw(xref))


def _check_total(files: List[UploadFile]) -> None:
    if sum(f.size or 0 for f in files) > _MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"Dosyaların toplamı {_MAX_UPLOAD_MB} MB sınırını aşıyor.")


def _check_result_size(size: int) -> None:
    if size > _MAX_RESULT_MB * 1024 * 1024:
        raise HTTPException(413, "Sonuç çok büyük. Daha az sayfa veya daha düşük DPI seçin.")


def _story_pdf_bytes(body_html: str, margin: int = 54) -> bytes:
    """Bir HTML gövdesini Unicode-güvenli, otomatik sayfalanan A4 PDF'e çevirir.

    PyMuPDF Story + DocumentWriter kullanır. Yerleşik 'helv'/'hebo' fontları
    yalnızca Latin-1 destekler ve Türkçe karakterleri (ı, İ, ş, ğ) bozar;
    Story ise gömülü Unicode fontlarla doğru render eder ve uzun içeriği
    birden çok sayfaya kendiliğinden böler.
    """
    full_html = (
        "<html><head><meta charset='utf-8'><style>"
        "*{font-family:sans-serif;}"
        "body{font-size:11px;line-height:1.5;color:#111827;}"
        "h1{font-size:16px;margin:0 0 10px;}"
        ".hdr{font-size:10px;color:#374151;margin:2px 0;}"
        ".hdr b{color:#111827;}"
        ".att{font-size:9.5px;color:#6b7280;font-style:italic;margin-top:6px;}"
        "hr{border:none;border-top:1px solid #d1d5db;margin:12px 0;}"
        "pre{font-family:monospace;white-space:pre-wrap;word-wrap:break-word;"
        "margin:0;font-size:10px;}"
        ".body{white-space:pre-wrap;word-wrap:break-word;}"
        "</style></head><body>" + body_html + "</body></html>"
    )
    buf = io.BytesIO()
    story = fitz.Story(html=full_html)
    writer = fitz.DocumentWriter(buf)
    media = fitz.paper_rect("a4")
    where = media + (margin, margin, -margin, -margin)
    more = 1
    guard = 0
    while more and guard < 5000:
        dev = writer.begin_page(media)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
        guard += 1
    writer.close()
    buf.seek(0)
    return buf.read()


def _validate_pdf(content: bytes, max_mb: int = 50, allow_locked: bool = False) -> fitz.Document:
    """PDF boyutunu kontrol edip dökümanı açar. Açılış parolası isteyen dosyada 423 döner."""
    if len(content) > max_mb * 1024 * 1024:
        raise HTTPException(413, f"Dosya {max_mb} MB sınırını aşıyor.")
    try:
        doc = fitz.open(stream=content, filetype="pdf")
    except Exception:
        raise HTTPException(400, "Geçersiz veya bozuk PDF dosyası.")
    if doc.needs_pass and not allow_locked:
        doc.close()
        raise HTTPException(423, "Bu PDF şifreli. Önce Şifre Kaldır aracıyla şifresini kaldırın.")
    return doc


def _parse_page_order(pages_str: str, total: int) -> list:
    """'3,1,2,5' → [2, 0, 1, 4] — sırayı korur, tekrarları dahil eder (0-indexed)."""
    result = []
    for part in pages_str.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            p = int(part)
            if 1 <= p <= total:
                result.append(p - 1)
        except ValueError:
            pass
    return result


# ── OCR Arama Endpoint (SSE Akışı) ───────────────────────────────────────────

_MAX_TERMS = 500


@app.post("/ara")
async def ara(
    pdf: UploadFile = File(...),
    kodlar: str = Form(...),
    lang: str = Form("en"),      # sayfanın dili: OCR'ın hangi yazıyı okuyacağını belirler
):
    """PDF içinde kod/metin arar — canlı SSE akışıyla sonuç gönderir."""
    if not pdf.filename or not pdf.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Sadece PDF dosyası yükleyebilirsiniz.")

    icerik = await pdf.read()
    if len(icerik) > 50 * 1024 * 1024:
        raise HTTPException(413, "Dosya 50 MB sınırını aşıyor.")

    def _kontrol():
        with FITZ_LOCK:
            _validate_pdf(icerik).close()
    await asyncio.to_thread(_kontrol)

    # Tek satırda terimler boşlukla ayrılır. Birden çok satır (Excel'den yapıştırılmış liste)
    # varsa her satır tek terimdir, içindeki boşluklar kodun parçasıdır.
    satirlar = [k for k in re.split(r"[\r\n\t]+", kodlar) if k.strip()]
    parcalar = satirlar if len(satirlar) > 1 else kodlar.split()
    kod_listesi = list(dict.fromkeys(k for k in (k.strip(" ,;，、；") for k in parcalar) if k))
    if not kod_listesi:
        raise HTTPException(400, "En az bir arama kodu giriniz.")
    if len(kod_listesi) > _MAX_TERMS:
        raise HTTPException(400, f"En fazla {_MAX_TERMS} kod aranabilir.")

    dosya_adi = pdf.filename
    log.info(f"Arama | {len(kod_listesi)} terim")

    async def generate():
        loop  = asyncio.get_event_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def progress_cb(taranmis: int, toplam: int):
            loop.call_soon_threadsafe(
                queue.put_nowait,
                {"type": "progress", "taranmis": taranmis, "toplam": toplam},
            )

        def found_cb(kod: str, bulunan: str, sayfa: int):
            loop.call_soon_threadsafe(
                queue.put_nowait,
                {"type": "found", "kod": kod, "bulunan": bulunan, "sayfa": sayfa},
            )

        future = loop.run_in_executor(
            None, pdf_ara, icerik, kod_listesi, progress_cb, found_cb, lang
        )

        while not future.done():
            try:
                msg = await asyncio.wait_for(queue.get(), timeout=0.15)
                yield sse(msg.get("type", "progress"), msg)
            except asyncio.TimeoutError:
                pass

        while not queue.empty():
            msg = queue.get_nowait()
            yield sse(msg.get("type", "progress"), msg)

        try:
            sonuc = await future
            yield sse("result", {
                "dosya_adi": dosya_adi,
                "toplam_sayfa": sonuc["toplam_sayfa"],
                "ocr_aktif": sonuc.get("ocr_aktif", False),
                "sonuclar": sonuc["sonuclar"],
                "sira": sonuc.get("sira", []),
            })
        except Exception as e:
            log.error(f"OCR hatası: {e}", exc_info=True)
            yield sse("error", {"detail": f"PDF işlenirken hata oluştu: {type(e).__name__}"})

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/tools/mark-pdf")
@_pdf_job
def mark_pdf(
    pdf: UploadFile = File(...),
    marks: str = Form(...),  # JSON: [[sayfa, x1, y1, … x4, y4], …], yerler /ara yanıtındaki "yer" değerleri
):
    """Aramada bulunan yerleri sarı vurguyla işaretler."""
    try:
        places = [(int(m[0]), [float(v) for v in m[1:]]) for m in json.loads(marks)]
        valid = 0 < len(places) <= 20000 and all(
            page >= 1 and len(v) == 8 and all(0 <= x <= 1 for x in v) for page, v in places)
    except (ValueError, TypeError, IndexError, KeyError):
        valid = False
    if not valid:
        raise HTTPException(400, "İşaretlenecek yer bilgisi geçersiz.")
    doc = _validate_pdf(pdf.file.read())
    by_page = {}
    for number, v in places:
        by_page.setdefault(number, []).append(v)
    for number, quads in by_page.items():
        if number > len(doc):
            continue
        page = doc[number - 1]
        w, h = page.rect.width, page.rect.height
        for v in quads:
            tl, tr, br, bl = (fitz.Point(x * w, y * h) * page.derotation_matrix for x, y in zip(v[::2], v[1::2]))
            annot = page.add_highlight_annot(fitz.Quad(tl, tr, bl, br))
            annot.set_colors(stroke=(1, 0.86, 0))
            annot.update()
    log.info(f"İşaretli PDF | {len(places)} yer")
    data = doc.tobytes(garbage=1, deflate=True)
    doc.close()
    return Response(content=data, media_type="application/pdf",
                    headers={"Content-Disposition": _attachment("marked.pdf")})


# ── PDF Araçları ──────────────────────────────────────────────────────────────

@app.post("/tools/merge")
@_pdf_job
def merge_pdfs(files: List[UploadFile] = File(...)):
    """Birden fazla PDF'i tek dosyada birleştirir."""
    if len(files) < 2:
        raise HTTPException(400, "En az 2 PDF dosyası gereklidir.")
    _check_total(files)
    result = fitz.open()
    for f in files:
        doc = _validate_pdf(f.file.read())
        result.insert_pdf(doc)
        doc.close()
    log.info(f"Merge | {len(files)} dosya")
    return _pdf_response(result, "merged.pdf")


@app.post("/tools/split")
@_pdf_job
def split_pdf(
    pdf: UploadFile = File(...),
    pages: str = Form(...),
):
    """Belirtilen sayfaları çıkarır. Örn: '1-3, 5, 7-10'"""
    content   = pdf.file.read()
    doc       = _validate_pdf(content)
    page_list = _parse_pages(pages, len(doc))
    if not page_list:
        doc.close()
        raise HTTPException(400, "Geçerli bir sayfa aralığı giriniz.")
    result = fitz.open()
    for p in page_list:
        result.insert_pdf(doc, from_page=p, to_page=p)
    doc.close()
    log.info(f"Split | {len(page_list)} sayfa")
    return _pdf_response(result, "split.pdf")


@app.post("/tools/split-ranges")
@_pdf_job
def split_pdf_ranges(
    pdf: UploadFile = File(...),
    ranges: str = Form(...),
):
    """Her aralık için ayrı PDF üretir; ZIP döndürür."""
    content = pdf.file.read()
    doc     = _validate_pdf(content)
    total   = len(doc)

    try:
        range_list = json.loads(ranges)
        if not isinstance(range_list, list) or len(range_list) == 0:
            raise ValueError("empty")
    except Exception:
        doc.close()
        raise HTTPException(400, "Geçersiz aralık formatı.")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, r in enumerate(range_list):
            fr = max(1, int(r.get("from", 1))) - 1
            to = min(total, int(r.get("to", total))) - 1
            if fr > to:
                fr, to = to, fr
            part = fitz.open()
            for p in range(fr, to + 1):
                part.insert_pdf(doc, from_page=p, to_page=p)
            pdf_data = part.tobytes(garbage=4, deflate=True, deflate_images=True, deflate_fonts=True)
            part.close()
            zf.writestr(f"range_{i + 1:02d}.pdf", pdf_data)
    doc.close()
    buf.seek(0)
    log.info(f"SplitRanges | {len(range_list)} aralık")
    return Response(
        content=buf.read(),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="split_ranges.zip"'},
    )


@app.post("/tools/organize")
@_pdf_job
def organize_pdf(
    pdf: UploadFile = File(...),
    pages: str = Form(...),
):
    """Sayfaları kullanıcı sırasına göre yeniden düzenler / siler.
    pages = '3,1,2,5' — sıra korunur, tekrar edilebilir, silinen sayfalar hariç."""
    content    = pdf.file.read()
    doc        = _validate_pdf(content)
    page_order = _parse_page_order(pages, len(doc))
    if not page_order:
        doc.close()
        raise HTTPException(400, "Geçerli bir sayfa listesi giriniz.")
    result = fitz.open()
    for p in page_order:
        result.insert_pdf(doc, from_page=p, to_page=p)
    doc.close()
    log.info(f"Organize | {len(page_order)} sayfa")
    return _pdf_response(result, "organized.pdf")


def _is_ocr_layer(pages) -> bool:
    """Sayfalardaki metnin neredeyse tamamı, OCR'ın taramanın altına yazdığı görünmez katman mı?"""
    hidden = visible = 0
    for page in pages:
        for span in page.get_texttrace():
            if span["type"] == 3:
                hidden += len(span["chars"])
            else:
                visible += len(span["chars"])
    return hidden > visible * 20


def _ocr_paragraphs(page: fitz.Page) -> list:
    """OCR katmanındaki satırları paragraflara toplar: [(metin, başlık mı)].

    OCR bir satırı birkaç parçaya bölebilir; aynı hizadaki parçalar birleştirilir.
    """
    rows = []  # [kutu, metin]
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"])
            text = re.sub(r"[\x00-\x1f\ufffe\uffff]", " ", text).strip()
            if not text:
                continue
            box = fitz.Rect(line["bbox"]) * page.rotation_matrix
            if rows:
                last = rows[-1][0]
                overlap = min(last.y1, box.y1) - max(last.y0, box.y0)
                if overlap > 0.5 * min(last.height, box.height) and box.x0 >= last.x1 - 2:
                    rows[-1] = [last | box, rows[-1][1] + " " + text]
                    continue
            rows.append([box, text])
    if not rows:
        return []
    height = sorted(box.height for box, _ in rows)[len(rows) // 2]
    paragraphs = []
    prev = None
    for box, text in rows:
        heading = box.height > 1.4 * height and len(text) < 120
        # Bir satır, sağında sonraki satırın ilk kelimesine yer varken bitmişse paragraf bitmiştir
        joined = (
            prev is not None and not heading and not paragraphs[-1][1]
            and -height < box.y0 - prev.y1 < 0.7 * height
            and abs(box.x0 - prev.x0) < 3 * height
            and prev.x1 + len(text.split()[0]) * 0.6 * height > box.x1 - 2 * height
        )
        if joined:
            before = paragraphs[-1][0]
            if len(before) > 1 and before[-1] == "-" and before[-2].isalpha() and text[0].islower():
                before, sep = before[:-1], ""
            else:
                # Çince ve Japonca satır sonunda boşluk kullanmaz
                sep = "" if before[-1] > "\u2e80" and not "\uac00" <= before[-1] <= "\ud7a3" else " "
            paragraphs[-1] = (before + sep + text, False)
        else:
            paragraphs.append((text, heading))
        prev = box
    return paragraphs


def _ocr_to_docx(doc: fitz.Document) -> bytes:
    """OCR'lı taramayı düzenlenebilir paragraflara çevirir; sayfa düzeni korunmaz.

    pdf2docx bu dosyalarda metnin çoğunu atar: OCR'ın ölçüleri satırdan satıra değişir.
    """
    from docx import Document
    word = Document()
    for i, page in enumerate(doc):
        if i:
            word.add_page_break()
        for text, heading in _ocr_paragraphs(page):
            word.add_heading(text, level=2) if heading else word.add_paragraph(text)
    out = io.BytesIO()
    word.save(out)
    return out.getvalue()


def _add_ocr_page(word, page: fitz.Page) -> None:
    """pdf2docx'in oluşturduğu belgeye, OCR'lı bir taramanın metnini ayrı sayfa olarak ekler."""
    from docx.enum.section import WD_SECTION
    from docx.oxml.ns import qn
    from docx.shared import Pt
    started = len(word.element.body) > 1  # boş belgede yalnızca bölüm ayarı vardır
    section = word.add_section(WD_SECTION.NEW_PAGE) if started else word.sections[0]
    for cols in section._sectPr.findall(qn("w:cols")):
        # Önceki sayfanın sütun düzeni sürmesin; öğenin kendisi pdf2docx'e gerekir
        for col in list(cols):
            cols.remove(col)
        cols.attrib.clear()
    section.page_width, section.page_height = Pt(page.rect.width), Pt(page.rect.height)
    section.left_margin = section.right_margin = section.top_margin = section.bottom_margin = Pt(56)
    for text, heading in _ocr_paragraphs(page):
        word.add_heading(text, level=2) if heading else word.add_paragraph(text)


def _pdf2docx(content: bytes, doc: fitz.Document) -> bytes:
    from docx import Document
    from pdf2docx import Converter
    ocr_pages = {page.number for page in doc if _is_ocr_layer([page])}
    with tempfile.TemporaryDirectory() as d:
        src, out = os.path.join(d, "in.pdf"), os.path.join(d, "out.docx")
        with open(src, "wb") as f:
            f.write(content)
        cv = Converter(src)
        try:
            if ocr_pages:
                # pdf2docx görünmez metni atar; bu sayfaların metnini kendimiz ekleriz
                cv.parse(pages=[i for i in range(len(doc)) if i not in ocr_pages], **cv.default_settings)
                word = Document()
                for i, converted in enumerate(cv._pages):
                    if i in ocr_pages:
                        _add_ocr_page(word, doc[i])
                    elif converted.finalized:
                        converted.make_docx(word)
                word.save(out)
            else:
                cv.convert(out, start=0, end=None)
        finally:
            cv.close()
        with open(out, "rb") as f:
            return f.read()


@app.post("/tools/pdf-to-word")
@_pdf_job
def pdf_to_word(pdf: UploadFile = File(...)):
    """PDF dosyasını Word (.docx) belgesine dönüştürür."""
    content = pdf.file.read()
    doc = _validate_pdf(content)
    docx_data = _ocr_to_docx(doc) if _is_ocr_layer(doc) else _pdf2docx(content, doc)
    doc.close()
    stem = Path(pdf.filename).stem if pdf.filename else "document"
    log.info("PDF→Word")
    return Response(
        content=docx_data,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": _attachment(f"{stem}.docx")},
    )


@app.post("/tools/extract-text")
@_pdf_job
def extract_text(pdf: UploadFile = File(...)):
    """PDF içindeki tüm metni .txt olarak döndürür."""
    doc = _validate_pdf(pdf.file.read())
    lines = []
    for i, page in enumerate(doc):
        text = page.get_text("text").strip()
        if text:
            lines.append(f"--- Page {i + 1} ---\n{text}")
    doc.close()
    result = "\n\n".join(lines) if lines else "(No text found in this PDF)"
    stem = Path(pdf.filename).stem if pdf.filename else "extracted"
    log.info("ExtractText")
    return Response(
        content=result.encode("utf-8"),
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": _attachment(f"{stem}.txt")},
    )


@app.post("/tools/extract-images")
@_pdf_job
def extract_images(pdf: UploadFile = File(...)):
    """PDF içindeki gömülü görselleri ZIP olarak döndürür."""
    doc = _validate_pdf(pdf.file.read())
    buf = io.BytesIO()
    count = 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for page_num, page in enumerate(doc):
            for img_index, img in enumerate(page.get_images(full=True)):
                xref = img[0]
                try:
                    base = doc.extract_image(xref)
                    img_bytes = base["image"]
                    ext = base["ext"]
                    zf.writestr(f"page{page_num + 1:03d}_img{img_index + 1:02d}.{ext}", img_bytes)
                    count += 1
                except Exception:
                    pass
    doc.close()
    if count == 0:
        raise HTTPException(400, "Bu PDF'de gömülü görsel bulunamadı.")
    buf.seek(0)
    log.info(f"ExtractImages | {count} görsel")
    return Response(
        content=buf.read(),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="extracted_images.zip"'},
    )


@app.post("/tools/pdf-to-html")
@_pdf_job
def pdf_to_html(pdf: UploadFile = File(...)):
    """PDF'i HTML belgesine dönüştürür (metin + konumlama korunur)."""
    doc = _validate_pdf(pdf.file.read())
    stem = Path(pdf.filename).stem if pdf.filename else "document"
    parts = []
    for i, page in enumerate(doc):
        parts.append(f"<!-- Page {i + 1} -->\n" + page.get_text("html"))
    doc.close()
    html = (
        "<!DOCTYPE html>\n<html>\n<head>\n<meta charset=\"utf-8\"/>\n"
        f"<title>{stem}</title>\n</head>\n<body>\n"
        + "\n<hr style=\"margin:24px 0\"/>\n".join(parts)
        + "\n</body>\n</html>"
    )
    log.info("PDF→HTML")
    return Response(
        content=html.encode("utf-8"),
        media_type="text/html; charset=utf-8",
        headers={"Content-Disposition": _attachment(f"{stem}.html")},
    )


# UTF-8 olmayan metin dosyalarında sayfanın diline göre denenecek yaygın kodlama
_LEGACY_ENCODINGS = {"tr": "cp1254", "ja": "cp932", "ko": "cp949", "zh": "gb18030", "zh-tw": "cp950"}


def _decode_text(content: bytes, lang: str) -> str:
    if content.startswith((b"\xff\xfe", b"\xfe\xff")):
        return content.decode("utf-16", errors="replace")
    for enc in ("utf-8-sig", _LEGACY_ENCODINGS.get(lang)):
        if enc:
            try:
                return content.decode(enc)
            except UnicodeDecodeError:
                pass
    return content.decode("cp1252", errors="replace")


@app.post("/tools/text-to-pdf")
@_pdf_job
def text_to_pdf(txt: UploadFile = File(...), lang: str = Form("en")):
    """Düz metin (.txt) dosyasını sayfalanmış A4 PDF'e dönüştürür."""
    content = txt.file.read()
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(413, "Metin dosyası 10 MB sınırını aşıyor.")
    text = _decode_text(content, lang)
    if not text.strip():
        raise HTTPException(400, "Dosya boş veya okunamadı.")

    # Unicode-güvenli render (Türkçe vb. karakterleri doğru basar, otomatik sayfalar)
    body_html = "<pre>" + html.escape(text) + "</pre>"
    pdf_bytes = _story_pdf_bytes(body_html)

    stem = Path(txt.filename).stem if txt.filename else "text"
    log.info("Text→PDF")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": _attachment(f"{stem}.pdf")},
    )


# PDF okuyucuların yerleşik Çince/Japonca/Korece yazı tipleri (dosyaya gömülmez)
_CID_FONTS = {"ja": "japan", "ko": "korea", "zh": "china-s", "zh-tw": "china-t"}


def _add_cjk_text_layer(page, data: dict, scale: float, lang: str) -> None:
    """Tesseract kelimelerini satır satır görünmez metin olarak sayfaya yazar.

    Tesseract'ın kendi PDF çıktısı bu dillerde karakterlerin arasına boşluk koyar;
    PDF okuyucuda "契約書" araması bu yüzden sonuç vermez.
    """
    lines: dict = {}
    for k, word in enumerate(data["text"]):
        if word.strip() and float(data["conf"][k]) >= 0:
            key = (data["block_num"][k], data["par_num"][k], data["line_num"][k])
            lines.setdefault(key, []).append(
                (data["left"][k], data["top"][k], data["width"][k], data["height"][k], word.strip()))
    for words in lines.values():
        size = max(max(w[3] for w in words) * scale, 4)
        bottom = max(w[1] + w[3] for w in words) * scale
        for k, (left, _, width, _, word) in enumerate(words):
            # Her kelime görüntüdeki yerine yazılır ve bir sonrakinin başına kadar uzatılır:
            # arada boşluk kalmadığı için PDF okuyucu satırı bölmeden arar ve kopyalar.
            x0, x1, text = left, left + width, word
            if k + 1 < len(words):
                following = words[k + 1]
                gap = (following[0] - x1) * scale
                # Korece kelimeleri boşlukla ayırır; gerçek boşluk harf arasından geniştir
                if (word.isascii() and following[4].isascii()) or (lang == "ko" and gap > size * 0.3):
                    text += " "
                if gap < size * 2:
                    x1 = following[0]
            fontname = "helv" if word.isascii() else _CID_FONTS[lang]
            natural = fitz.Font(fontname).text_length(text, fontsize=size)
            if natural <= 0 or x1 <= x0:
                continue
            # Koordinatlar görünen sayfaya göredir; döndürülmüş sayfada ters çevrilir
            origin = fitz.Point(x0 * scale, bottom - size * 0.12) * page.derotation_matrix
            stretch = _line_stretch((x1 - x0) * scale / natural, page.rotation)
            page.insert_text(origin, text, fontname=fontname, fontsize=size,
                             render_mode=3, rotate=page.rotation, morph=(origin, stretch))


def _line_stretch(ratio: float, rotation: int):
    """Satırı yazı yönünde, görüntüdeki genişliğine uyacak şekilde ölçekler."""
    return fitz.Matrix(1, ratio) if rotation in (90, 270) else fitz.Matrix(ratio, 1)


_OCR_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ocr-letters")

# Görünmez metin katmanının yazı tipi: Türkçe ve Avrupa dillerinin harflerini taşır
_LAYER_FONT_FILE = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
_LAYER_FONT = fitz.Font(fontfile=_LAYER_FONT_FILE) if os.path.exists(_LAYER_FONT_FILE) else None


# Aramanın okuyucusu özel harfleri düz yazar (ş -> s, ß -> B); harfler Tesseract'tan alınır
_PLAIN_LETTERS = str.maketrans({"ß": "B", "ı": "i", "İ": "I", "ø": "o", "Ø": "O", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE"})


def _plain(word: str) -> str:
    """Kelimenin özel harfsiz, küçük harfli hali: iki okumanın aynı kelime olup olmadığına bakmak için."""
    word = unicodedata.normalize("NFKD", word.translate(_PLAIN_LETTERS))
    return "".join(ch for ch in word if not unicodedata.combining(ch)).casefold()


def _tess_words(gray, lang: str) -> list:
    """Tesseract'ın kelimeleri: [(orta x, orta y, kelime)], sayfanın eni ve boyu 1 sayılarak."""
    import pytesseract
    from PIL import Image as PILImage
    try:
        data = pytesseract.image_to_data(PILImage.fromarray(gray), lang=tess_lang(lang), timeout=60,
                                         output_type=pytesseract.Output.DICT)
    except Exception as e:
        log.debug(f"Tesseract kelimeleri okunamadı: {e}")
        return []
    height, width = gray.shape[:2]
    return [((left + w / 2) / width, (top + h / 2) / height, word.strip())
            for left, top, w, h, word in zip(*(data[k] for k in ("left", "top", "width", "height", "text")))
            if word.strip()]


def _restore_letters(lines: list, words: list) -> list:
    """Satırları Tesseract'ın aynı yerdeki kelimeleriyle düzeltir: özel harfler ve kelime aralıkları.

    Aramanın okuyucusu ş yerine s yazar ve bazen kelimeleri bitişik okur ("noticeperiod"). Bir kelime
    yalnızca harfleri ve rakamları aynı kalıyorsa değişir: rakamlar ve kodlar olduğu gibi kalır.
    """
    if not words:
        return lines
    out = []
    for text, corners in lines:
        (x0, y0), (x1, y1b), _, (_, y1) = corners
        # Yalnızca düz duran satırlar: Tesseract sayfayı döndürmeden okur
        if x1 - x0 <= 0 or y1 - y0 <= 0 or abs(y1b - y0) > 0.3 * (y1 - y0):
            out.append((text, corners))
            continue
        near = [w for w in words if y0 <= w[1] <= y1 and x0 - 0.01 <= w[0] <= x1 + 0.01]
        step = (x1 - x0) / max(len(text), 1)

        def swap(found):
            lead, core, tail = re.match(r"^(\W*)(.*?)(\W*)$", found.group(), re.S).groups()
            left, right = x0 + (found.start() - 1) * step, x0 + (found.end() + 1) * step
            inside = sorted(w for w in near if left <= w[0] <= right)
            for _, _, word in inside:
                inner = word.strip(".,;:!?()[]{}\"'«»“”‘’")
                if not inner.isascii() and _plain(inner) in (_plain(core), _plain(core).replace("ss", "b")):
                    return lead + inner + tail
            # Bitişik okunan kelimeler ("noticeperiod"): Tesseract aynı yerde art arda iki kelimeyi aynı
            # harflerle okuduysa aralarına boşluk konur. Yalnızca en az üç harfli, rakamsız kelimeler
            # sayılır: kodlar bölünmez, harfler aramanın okuduğu gibi kalır.
            token = found.group()
            flat, at = "", []
            for k, ch in enumerate(token):
                piece = re.sub(r"[\W_]", "", _plain(ch))
                flat += piece
                at += [k] * len(piece)
            breaks, cursor, last_end = set(), 0, None
            for _, _, word in inside:
                part = re.sub(r"[\W_]", "", _plain(word))
                if len(part) < 3 or not part.isalpha():
                    last_end = None
                    continue
                where = flat.find(part, cursor)
                if where < 0:
                    last_end = None
                    continue
                if where == last_end and token[at[where] - 1] != " ":
                    breaks.add(at[where])
                cursor = last_end = where + len(part)
            return "".join((" " if k in breaks else "") + ch for k, ch in enumerate(token))

        out.append((re.sub(r"\S+", swap, text) if near else text, corners))
    return out


def _add_line_text_layer(page: fitz.Page, lines: list) -> None:
    """Okunan satırları, görüntüdeki yerlerine ve yönlerine görünmez metin olarak yazar."""
    width, height = page.rect.width, page.rect.height
    page.insert_font(fontname="ocrtext", fontfile=_LAYER_FONT_FILE)
    # Okuma sırası: yukarıdan aşağı, aynı hizadakiler soldan sağa (kopyalama ve Word'e çevirme için)
    rows = []
    for line in sorted(lines, key=lambda line: line[1][0][1]):
        top, tall = line[1][0][1], abs(line[1][3][1] - line[1][0][1])
        if rows and top - rows[-1][0] < 0.5 * max(tall, rows[-1][1]):
            rows[-1][2].append(line)
        else:
            rows.append([top, tall, [line]])
    lines = [line for row in rows for line in sorted(row[2], key=lambda line: line[1][0][0])]
    for text, corners in lines:
        # Köşeler görünen sayfaya göredir; yazı döndürülmemiş sayfanın koordinatlarında eklenir
        tl, tr, _, bl = (fitz.Point(x * width, y * height) * page.derotation_matrix for x, y in corners)
        along, down = tr - tl, bl - tl
        text = "".join(ch if _LAYER_FONT.has_glyph(ord(ch)) else " " for ch in text).strip()
        size = abs(down) * 0.8
        if not text or abs(along) < 1 or size < 2:
            continue
        natural = _LAYER_FONT.text_length(text, fontsize=size)
        if natural <= 0:
            continue
        origin = bl - down * 0.22   # taban çizgisi, kutunun altından biraz yukarıda
        turn = fitz.Matrix(-math.degrees(math.atan2(along.y, along.x)))
        page.insert_text(origin, text, fontname="ocrtext", fontsize=size, render_mode=3,
                         morph=(origin, fitz.Matrix(abs(along) / natural, 1) * turn))


@app.post("/tools/ocr-pdf")
def ocr_pdf_searchable(pdf: UploadFile = File(...), lang: str = Form("en")):
    """Taranmış PDF'e görünmez OCR metin katmanı ekler → aranabilir/seçilebilir PDF.

    Metin katmanı zaten olan sayfalar olduğu gibi kopyalanır; yalnızca görüntü
    sayfaları okunur. Sayfa, aramanın okuduğu gibi okunur ve satırlar sayfanın
    kendisine görünmez metin olarak eklenir; Çince, Japonca, Korece ve bu okumanın
    sonuç vermediği sayfalar Tesseract ile okunur.
    """
    import pytesseract
    from PIL import Image as PILImage

    # Kilit yalnızca PyMuPDF adımlarında tutulur; uzun süren Tesseract kilitsiz çalışır.
    with FITZ_LOCK:
        doc = _validate_pdf(pdf.file.read())
        n = len(doc)
        if n > 60:
            doc.close()
            raise HTTPException(400, "OCR için en fazla 60 sayfa desteklenir.")
        result = fitz.open()

    ocr_count = 0
    try:
        for i in range(n):
            with FITZ_LOCK:
                page = doc[i]
                if len(page.get_text().strip()) >= 30 and not text_layer_garbled(page, lang):
                    # Zaten gerçek metin katmanı var — dokunma
                    result.insert_pdf(doc, from_page=i, to_page=i)
                    continue
                had_text = bool(page.get_text().strip())
                gray = render_for_ocr(page) if _LAYER_FONT and lang not in _CID_FONTS else None
            # Önce aramanın okuduğu gibi okunur: lekeli, çizgili ve eğik taramalarda Tesseract'tan iyidir
            lines = None
            if gray is not None:
                # Tesseract ayrı bir süreçtir: iki okuma aynı anda çalışır
                letters = _OCR_POOL.submit(_tess_words, gray, lang)
                lines = read_text_lines(gray, lang)
                if letters is not None:
                    words = letters.result()
                    lines = _restore_letters(lines, words) if lines else None
            if lines:
                with FITZ_LOCK:
                    if had_text:
                        # Bozuk metin katmanı sayfada kalmasın: sayfa resim olarak yeniden kurulur
                        pix, _ = _page_pixmap(page, 200)
                        new = result.new_page(width=page.rect.width, height=page.rect.height)
                        _put_page_image(result, new, pix)
                    else:
                        result.insert_pdf(doc, from_page=i, to_page=i)
                    _add_line_text_layer(result[-1], lines)
                ocr_count += 1
                continue
            with FITZ_LOCK:
                pix, dpi = _page_pixmap(page, 200)
                img = PILImage.frombytes("RGB", (pix.width, pix.height), pix.samples)
            if lang in _CID_FONTS:
                data = pytesseract.image_to_data(img, lang=tess_lang(lang), config=f"--dpi {dpi:.0f}",
                                                 output_type=pytesseract.Output.DICT)
                with FITZ_LOCK:
                    result.insert_pdf(doc, from_page=i, to_page=i)
                    _add_cjk_text_layer(result[-1], data, 72 / dpi, lang)
            else:
                page_pdf = pytesseract.image_to_pdf_or_hocr(img, extension="pdf",
                                                            lang=tess_lang(lang),
                                                            config=f"--dpi {dpi:.0f}")
                with FITZ_LOCK:
                    one = fitz.open("pdf", page_pdf)
                    if dpi < 200:  # tam sayıya yuvarlanan dpi sayfa boyutunu kaydırır
                        new = result.new_page(width=page.rect.width, height=page.rect.height)
                        new.show_pdf_page(new.rect, one, 0)
                    else:
                        result.insert_pdf(one)
                    one.close()
            ocr_count += 1
    except Exception as e:
        log.warning(f"OCR-PDF hatası: {e}")
        raise HTTPException(422, "OCR işlemi başarısız oldu. Dosya bozuk olabilir.")
    finally:
        with FITZ_LOCK:
            doc.close()
    stem = Path(pdf.filename).stem if pdf.filename else "document"
    log.info(f"OCR→PDF | {n} sayfa, {ocr_count} OCR'landı")
    with FITZ_LOCK:
        try:
            result.subset_fonts()   # yazı tipinin yalnızca kullanılan harfleri dosyada kalır
        except Exception as e:
            log.debug(f"Yazı tipi küçültülemedi: {e}")
        return _pdf_response(result, f"{stem}_searchable.pdf")


@app.post("/tools/html-to-pdf")
@_pdf_job
def html_file_to_pdf(file: UploadFile = File(...), lang: str = Form("en")):
    """Bir HTML dosyasını PDF'e dönüştürür (Story — temel HTML/inline CSS)."""
    name = (file.filename or "").lower()
    if not (name.endswith(".html") or name.endswith(".htm")):
        raise HTTPException(400, "Lütfen bir .html dosyası yükleyin.")
    content = file.file.read()
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(413, "Dosya 10 MB sınırını aşıyor.")
    text = _decode_text(content, lang)
    if not text.strip():
        raise HTTPException(400, "Dosya boş veya okunamadı.")
    # script blokları render edilmez; Story'ye temiz içerik ver
    text = re.sub(r"<script\b.*?</script>", "", text, flags=re.S | re.I)
    try:
        buf = io.BytesIO()
        story = fitz.Story(html=text)
        writer = fitz.DocumentWriter(buf)
        media = fitz.paper_rect("a4")
        where = media + (36, 36, -36, -36)
        more, guard = 1, 0
        links = []  # (sayfa, konum, adres)

        def collect_link(pos):
            if pos.open_close & 1 and re.match(r"(https?|mailto):", pos.href or "", re.I):
                link = (guard, tuple(pos.rect), pos.href)
                if link not in links:
                    links.append(link)

        while more and guard < 5000:
            dev = writer.begin_page(media)
            more, _ = story.place(where)
            story.element_positions(collect_link)
            story.draw(dev)
            writer.end_page()
            guard += 1
        writer.close()
        buf.seek(0)
        pdf_bytes = buf.read()
        if links:  # Story bağlantıları yalnızca mavi yazar; tıklanabilir hâle getir
            doc = fitz.open("pdf", pdf_bytes)
            for number, rect, uri in links:
                doc[number].insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(rect), "uri": uri})
            pdf_bytes = doc.tobytes(garbage=3, deflate=True)
            doc.close()
    except Exception:
        raise HTTPException(422, "HTML dönüştürülemedi. Dosya bozuk olabilir.")
    stem = Path(file.filename).stem if file.filename else "webpage"
    log.info(f"HTML→PDF | {len(pdf_bytes)} bayt")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": _attachment(f"{stem}.pdf")},
    )


@app.post("/tools/epub-to-pdf")
@_pdf_job
def epub_to_pdf(epub: UploadFile = File(...)):
    """EPUB e-kitabını PDF'e dönüştürür."""
    content = epub.file.read()
    if len(content) > 50 * 1024 * 1024:
        raise HTTPException(413, "Dosya 50 MB sınırını aşıyor.")
    try:
        # fitz türü içerikten de tanır; PDF ya da Word dosyasını EPUB diye kabul etme
        src = fitz.open(stream=content, filetype="epub")
        if not (src.metadata.get("format") or "").startswith("EPUB"):
            raise ValueError("EPUB değil")
        pdf_bytes = src.convert_to_pdf()
        src.close()
    except Exception:
        raise HTTPException(400, "Geçersiz veya bozuk EPUB dosyası.")
    result = fitz.open("pdf", pdf_bytes)
    stem = Path(epub.filename).stem if epub.filename else "ebook"
    log.info(f"EPUB→PDF | {len(result)} sayfa")
    return _pdf_response(result, f"{stem}.pdf")


# ── Office → PDF (LibreOffice headless) ──────────────────────────────────────
_SOFFICE_BIN = shutil.which("soffice") or shutil.which("libreoffice")
_FONTS_CONF = str(Path(__file__).with_name("fonts.conf"))
_OFFICE_EXTS = {
    ".docx", ".doc", ".odt", ".rtf",
    ".xlsx", ".xls", ".ods", ".csv",
    ".pptx", ".ppt", ".odp",
}


def _csv_filter(text: str) -> str:
    """LibreOffice'e CSV'nin ayracını söyler; söylenmezse yalnızca virgülü ayraç sayar.

    Bütün sütunlar metin olarak alınır, "1.250,00" ve "007" dosyada yazıldığı gibi kalır.
    """
    def columns(sep):
        rows = [len(row) for row in itertools.islice(csv.reader(io.StringIO(text), delimiter=sep), 50) if row]
        usual = max(set(rows), key=rows.count, default=1)
        return (rows.count(usual) if usual > 1 else 0), usual

    sep = max(",;\t|", key=columns)
    count = min(max(map(len, csv.reader(io.StringIO(text), delimiter=sep)), default=1), 1024)
    return f"CSV:{ord(sep)},34,76,1," + "/".join(f"{i}/2" for i in range(1, count + 1))


def _soffice_to_pdf(content: bytes, suffix: str, stem: str = "", lang: str = "en") -> bytes:
    """LibreOffice headless ile bir Office belgesini PDF'e dönüştürür."""
    if not _SOFFICE_BIN:
        raise HTTPException(503, "Office dönüştürme şu an kullanılamıyor.")
    # CSV'de dosya adı sayfa adı olur ve PDF'in üst bilgisine yazılır
    name = re.sub(r"[^\w -]", "", stem)[:31].strip(" -") or "document"
    options = []
    if suffix == ".csv":
        text = _decode_text(content, lang)
        content = text.encode("utf-8")
        try:
            options = ["--infilter=" + _csv_filter(text)]
        except csv.Error:
            pass  # biçimi tanınmayan dosyayı LibreOffice kendi bildiği gibi açar
    # soffice nadiren hiçbir dosya üretmeden çıkar; aynı belge ikinci seferde dönüşür
    for attempt in (1, 2):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, name + suffix)
            with open(src, "wb") as f:
                f.write(content)
            # soffice yazılabilir bir HOME profili ister; geçici dizini kullan
            env = {**os.environ, "HOME": d, "LC_ALL": "C.UTF-8", "FONTCONFIG_FILE": _FONTS_CONF}
            try:
                run = subprocess.run(
                    [_SOFFICE_BIN, "--headless", "--norestore", "--nologo", *options,
                     "--convert-to", "pdf", "--outdir", d, src],
                    capture_output=True, timeout=120, env=env, check=False,
                )
            except subprocess.TimeoutExpired:
                raise HTTPException(504, "Dönüştürme zaman aşımına uğradı.")
            out = os.path.join(d, name + ".pdf")
            if os.path.exists(out) and os.path.getsize(out) > 0:
                with open(out, "rb") as f:
                    return f.read()
            log.warning(f"soffice PDF üretmedi | deneme {attempt} | çıkış kodu {run.returncode}")
    raise HTTPException(422, "Belge PDF'e dönüştürülemedi. Dosya bozuk olabilir.")


@app.post("/tools/office-to-pdf")
async def office_to_pdf(file: UploadFile = File(...), lang: str = Form("en")):
    """Word / Excel / PowerPoint (ve ODF/RTF/CSV) belgelerini PDF'e dönüştürür."""
    name = (file.filename or "").lower()
    ext = os.path.splitext(name)[1]
    if ext not in _OFFICE_EXTS:
        raise HTTPException(400, "Desteklenmeyen dosya türü. Word, Excel veya PowerPoint yükleyin.")
    content = await file.read()
    if len(content) > 50 * 1024 * 1024:
        raise HTTPException(413, "Dosya 50 MB sınırını aşıyor.")
    stem = Path(file.filename).stem
    pdf_bytes = await asyncio.to_thread(_soffice_to_pdf, content, ext, stem, lang)
    log.info(f"Office→PDF | {len(pdf_bytes)} bayt")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": _attachment(f"{stem}.pdf")},
    )


@app.post("/tools/pdf-to-pptx")
@_pdf_job
def pdf_to_pptx(pdf: UploadFile = File(...)):
    """Her PDF sayfasını bir slayta görsel olarak yerleştirerek PPTX üretir."""
    from pptx import Presentation
    from pptx.util import Emu

    doc = _validate_pdf(pdf.file.read())
    prs = Presentation()
    # Slayt boyutunu ilk sayfanın oranına ayarla (pt → EMU: 1pt = 12700 EMU)
    first = doc[0].rect
    # PowerPoint'te slayt kenarı 1 ile 56 inç arasında olabilir (72 ile 4032 pt)
    fit = min(1, 4032 / max(first.width, first.height))
    prs.slide_width = Emu(int(max(first.width * fit, 72) * 12700))
    prs.slide_height = Emu(int(max(first.height * fit, 72) * 12700))
    blank = prs.slide_layouts[6]
    for page in doc:
        img = io.BytesIO(_small_image(_page_pixmap(page, 150)[0]))
        slide = prs.slides.add_slide(blank)
        slide.shapes.add_picture(img, 0, 0, width=prs.slide_width, height=prs.slide_height)
    n = len(doc)
    doc.close()
    buf = io.BytesIO()
    prs.save(buf)
    buf.seek(0)
    stem = Path(pdf.filename).stem if pdf.filename else "slides"
    log.info(f"PDF→PPTX | {n} slayt")
    return Response(
        content=buf.read(),
        media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        headers={"Content-Disposition": _attachment(f"{stem}.pptx")},
    )


class _HTMLTextExtractor(HTMLParser):
    """E-posta HTML gövdelerini düz metne çeviren minimal parser (script/style atlanır).

    Tablo satırındaki hücreler " | " ile ayrılır; yoksa adet ve fiyat tek sayı gibi okunur.
    """

    _BLOCK_TAGS = {"br", "p", "div", "li", "h1", "h2", "h3", "h4"}

    def __init__(self):
        super().__init__()
        self._buffers: List[List[str]] = [[]]  # en içteki açık hücrenin metni sondadır
        self._tables: List[dict] = []
        self._skip = False
        self._pre = False

    def _close_cell(self):
        table = self._tables[-1]
        if table["open"]:
            table["open"] = False
            lines = [ln.strip() for ln in "".join(self._buffers.pop()).splitlines()]
            table["row"].append([ln for ln in lines if ln])

    def _close_row(self):
        self._close_cell()
        table = self._tables[-1]
        cells, table["row"] = [c for c in table["row"] if c], []
        # Uzun metinli hücreler sayfa düzeni içindir; alt alta bırakılır
        short = all(len(c) <= 3 and sum(map(len, c)) <= 120 for c in cells)
        text = " | ".join(" ".join(c) for c in cells) if short and len(cells) > 1 else "\n".join(map("\n".join, cells))
        self._buffers[-1].append(f"\n{text}\n")

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip = True
        elif tag == "table":
            self._tables.append({"row": [], "open": False})
        elif tag == "tr" and self._tables:
            self._close_row()
        elif tag in ("td", "th") and self._tables:
            self._close_cell()
            self._tables[-1]["open"] = True
            self._buffers.append([])
        elif tag in self._BLOCK_TAGS or tag == "pre":
            self._buffers[-1].append("\n")
        if tag == "pre":
            self._pre = True

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self._skip = False
        elif tag == "pre":
            self._pre = False
        elif tag in ("td", "th") and self._tables:
            self._close_cell()
        elif tag == "tr" and self._tables:
            self._close_row()
        elif tag == "table" and self._tables:
            self._close_row()
            self._tables.pop()

    def handle_data(self, data):
        if not self._skip:
            # Kaynak koddaki satır sonları metnin parçası değildir (<pre> dışında)
            self._buffers[-1].append(data if self._pre else re.sub(r"[ \t\r\n]+", " ", data))

    def get_text(self) -> str:
        while self._tables:
            self._close_row()
            self._tables.pop()
        return html.unescape("".join(self._buffers[0]))


def _html_body_to_text(html_content: str) -> str:
    if not html_content:
        return ""
    parser = _HTMLTextExtractor()
    parser.feed(html_content)
    lines = [ln.strip() for ln in parser.get_text().splitlines()]
    return "\n".join(ln for ln in lines if ln).strip()


def _parse_eml(content: bytes) -> dict:
    msg = email.message_from_bytes(content, policy=email.policy.default)
    body_text, body_html = "", ""
    attachments = []
    parts = msg.walk() if msg.is_multipart() else [msg]
    for part in parts:
        if part.get_content_disposition() == "attachment":
            name = part.get_filename()
            if name:
                attachments.append(name)
            continue
        ctype = part.get_content_type()
        try:
            if ctype == "text/plain" and not body_text:
                body_text = part.get_content()
            elif ctype == "text/html" and not body_html:
                body_html = part.get_content()
        except Exception:
            continue
    body = body_text.strip() if body_text.strip() else _html_body_to_text(body_html)
    return {
        "subject": str(msg.get("Subject", "") or ""),
        "from": str(msg.get("From", "") or ""),
        "to": str(msg.get("To", "") or ""),
        "cc": str(msg.get("Cc", "") or ""),
        "date": str(msg.get("Date", "") or ""),
        "body": body,
        "attachments": attachments,
    }


def _safe_attr(obj, name: str) -> str:
    """extract_msg özelliklerine savunmacı erişim — hata olursa boş string döner."""
    try:
        val = getattr(obj, name, None)
        if val is None:
            return ""
        if isinstance(val, bytes):
            return val.decode("utf-8", errors="replace")
        return str(val)
    except Exception:
        return ""


def _msg_date(msg) -> str:
    """Tarihi "14 March 2026, 08:12 UTC" biçiminde yazar."""
    date = getattr(msg, "date", None)
    if not hasattr(date, "strftime"):
        return _safe_attr(msg, "date")
    return f"{date.day} {date.strftime('%B %Y, %H:%M %Z')}".strip()


def _parse_msg(content: bytes) -> dict:
    if extract_msg is None:
        raise HTTPException(500, "Sunucuda MSG desteği kurulu değil.")
    with tempfile.NamedTemporaryFile(suffix=".msg") as tmp:
        tmp.write(content)
        tmp.flush()
        try:
            msg = extract_msg.openMsg(tmp.name)
        except Exception:
            raise HTTPException(400, "Geçersiz veya bozuk MSG dosyası.")
        try:
            # Gövde: önce düz metin, yoksa HTML, yoksa RTF — her biri savunmacı
            body = _safe_attr(msg, "body").strip()
            if not body:
                html_body = _safe_attr(msg, "htmlBody")
                body = _html_body_to_text(html_body)
            if not body:
                rtf = _safe_attr(msg, "rtfBody")
                # RTF kontrol karakterlerini kabaca temizle
                if rtf:
                    body = _html_body_to_text(rtf)

            attachments = []
            try:
                for a in (getattr(msg, "attachments", None) or []):
                    fn = getattr(a, "longFilename", None) or getattr(a, "shortFilename", None)
                    if fn:
                        attachments.append(str(fn))
            except Exception:
                pass

            return {
                "subject": _safe_attr(msg, "subject"),
                "from": _safe_attr(msg, "sender"),
                "to": _safe_attr(msg, "to"),
                "cc": _safe_attr(msg, "cc"),
                "date": _msg_date(msg),
                "body": body,
                "attachments": attachments,
            }
        finally:
            try:
                msg.close()
            except Exception:
                pass


def _email_data_to_html(data: dict) -> str:
    """Ayrıştırılmış e-posta verisini Story için güvenli HTML gövdesine çevirir."""
    esc = html.escape
    parts = [f"<h1>{esc(data['subject'] or '(No subject)')}</h1>"]
    for label, value in (("From", data["from"]), ("To", data["to"]), ("Cc", data["cc"]), ("Date", data["date"])):
        if value:
            parts.append(f"<div class='hdr'><b>{label}:</b> {esc(str(value))}</div>")
    if data["attachments"]:
        atts = ", ".join(esc(a) for a in data["attachments"])
        parts.append(f"<div class='att'>Attachments: {atts}</div>")
    parts.append("<hr/>")
    body = esc(data["body"] or "(No body content)").replace("\n", "<br/>")
    parts.append(f"<div class='body'>{body}</div>")
    return "".join(parts)


@app.post("/tools/email-to-pdf")
@_pdf_job
def email_to_pdf(email_file: UploadFile = File(...)):
    """.eml veya .msg e-posta dosyasını okunaklı bir PDF'e dönüştürür."""
    content = email_file.file.read()
    if len(content) > 25 * 1024 * 1024:
        raise HTTPException(413, "Dosya 25 MB sınırını aşıyor.")

    name = (email_file.filename or "").lower()
    is_msg = name.endswith(".msg") or content[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
    try:
        data = _parse_msg(content) if is_msg else _parse_eml(content)
    except HTTPException:
        raise
    except Exception as e:
        log.warning(f"Email parse hatası: {type(e).__name__}")
        raise HTTPException(400, "E-posta dosyası okunamadı veya desteklenmiyor.")

    if not any([data["subject"], data["from"], data["body"]]):
        raise HTTPException(400, "E-posta içeriği okunamadı veya boş.")

    # Unicode-güvenli render — Türkçe karakterleri doğru basar, otomatik sayfalar
    pdf_bytes = _story_pdf_bytes(_email_data_to_html(data))

    stem = Path(email_file.filename).stem if email_file.filename else "email"
    log.info("Email→PDF")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": _attachment(f"{stem}.pdf")},
    )


@app.post("/tools/grayscale")
@_pdf_job
def grayscale_pdf(pdf: UploadFile = File(...)):
    """PDF'i siyah-beyaza (grayscale) dönüştürür."""
    doc = _validate_pdf(pdf.file.read())
    result = fitz.open()
    for page in doc:
        pix, _ = _page_pixmap(page, 150, fitz.csGRAY)
        new_page = result.new_page(width=page.rect.width, height=page.rect.height)
        _put_page_image(result, new_page, pix)
    doc.close()
    log.info("Grayscale")
    return _pdf_response(result, "grayscale.pdf")


def _drop_missing_refs(doc: fitz.Document) -> bool:
    """Dosyada artık olmayan nesnelere giden bağlantıları siler; bulduysa True döndürür.

    Kalırlarsa kopyalanan sayfada başka nesnelere denk gelir ve sayfalar üst üste biner.
    """
    count = doc.xref_length()
    exists = [False] * count
    objects = {}
    for xref in range(1, count):
        try:
            obj = doc.xref_object(xref, compressed=True)
        except Exception:
            continue
        exists[xref] = obj != "null"
        objects[xref] = obj
    found = False

    def keep(m):
        nonlocal found
        if int(m[1]) < count and exists[int(m[1])]:
            return m[0]
        found = True
        return "null"

    for xref, obj in objects.items():
        new = re.sub(r"(?<![\d.])(\d+) \d+ R\b", keep, obj)
        if new != obj:
            doc.update_object(xref, new)
    return found


def _salvage_pages(doc: fitz.Document) -> fitz.Document:
    """Yarım kalmış dosyadan, içeriği hâlâ dosyada olan sayfaları yeni bir belgeye alır."""
    saved = fitz.open()
    for i in range(len(doc)):
        try:
            page = doc[i]
            streams = [x for x in page.get_contents() if x > 0 and doc.xref_is_stream(x)]
            if not streams:
                continue
            doc.xref_set_key(page.xref, "Contents", "[" + " ".join(f"{x} 0 R" for x in streams) + "]")
            page = doc.reload_page(page)
            if not (page.get_text().strip() or page.get_images() or page.get_drawings()):
                continue
            saved.insert_pdf(doc, from_page=i, to_page=i)
        except Exception:
            continue
    return saved


@app.post("/tools/repair")
@_pdf_job
def repair_pdf(pdf: UploadFile = File(...)):
    """Bozuk veya sorunlu PDF'i onarır ve optimize eder."""
    content = pdf.file.read()
    try:
        doc = fitz.open(stream=content, filetype="pdf")
    except Exception:
        raise HTTPException(400, "PDF açılamadı veya çok fazla hasar görmüş.")
    if doc.is_encrypted:
        raise HTTPException(423, "Şifreli PDF onarılamaz. Önce şifreyi kaldırın.")
    total = recovered = len(doc)
    data = b""
    if not (doc.is_repaired and _drop_missing_refs(doc)):
        try:
            data = doc.tobytes(garbage=4, deflate=True, deflate_images=True,
                               deflate_fonts=True, clean=True)
        except Exception:
            pass
    if not data:
        saved = _salvage_pages(doc)
        recovered = len(saved)
        if not recovered:
            raise HTTPException(400, "PDF açılamadı veya çok fazla hasar görmüş.")
        data = saved.tobytes(garbage=4, deflate=True, deflate_fonts=True)
        saved.close()
    doc.close()
    log.info("Repair")
    return Response(
        content=data,
        media_type="application/pdf",
        headers={
            "Content-Disposition": 'attachment; filename="repaired.pdf"',
            # Site, eksik sayfa varsa kullanıcıyı uyarır
            "X-Recovered-Pages": f"{recovered}/{total}",
        },
    )


@app.post("/tools/crop")
@_pdf_job
def crop_pdf(
    pdf: UploadFile = File(...),
    top: float    = Form(0),
    bottom: float = Form(0),
    left: float   = Form(0),
    right: float  = Form(0),
):
    """Her sayfanın kenarlarından belirtilen mm miktarı kadar kırpar."""
    MM_TO_PT = 2.8346
    doc = _validate_pdf(pdf.file.read())
    for page in doc:
        r = page.rect
        t_pt = top    * MM_TO_PT
        b_pt = bottom * MM_TO_PT
        l_pt = left   * MM_TO_PT
        ri_pt = right * MM_TO_PT
        new_rect = fitz.Rect(
            r.x0 + l_pt,
            r.y0 + t_pt,
            r.x1 - ri_pt,
            r.y1 - b_pt,
        )
        if new_rect.is_empty or new_rect.is_infinite:
            raise HTTPException(400, "Kırpma değerleri sayfa boyutunu aşıyor.")
        # Kutu, döndürülmemiş sayfaya ve varsa önceki kırpmaya göre verilir
        page.set_cropbox(new_rect * page.derotation_matrix + fitz.Rect(page.cropbox.tl, page.cropbox.tl))
    log.info(f"Crop | T{top} B{bottom} L{left} R{right}mm")
    return _pdf_response(doc, "cropped.pdf")


_IMG_TARGET_DPI = 150       # ekran ve normal baskı için yeterli
_IMG_JPEG_QUALITY = 75
_IMG_MAX_PIXELS = 60_000_000  # daha büyük görsel belleği (2 GB) zorlar


def _shrink_images(doc: fitz.Document) -> int:
    """Görselleri 150 DPI'a indirip JPEG olarak yeniden kodlar; küçülen görsel sayısını döndürür.

    Saydam, maskeli ve siyah-beyaz (1 bit) görsellere dokunulmaz: JPEG'e çevrilince
    bozulur veya büyürler.
    """
    from PIL import Image as PILImage

    # Aynı görsel birden çok yerde kullanılabilir: en büyük basıldığı boyut esas alınır.
    drawn: dict = {}
    for page in doc:
        for info in page.get_image_info(xrefs=True):
            xref = info["xref"]
            if xref <= 0:
                continue
            a, b, c, d = info["transform"][:4]
            w_pt, h_pt = math.hypot(a, b), math.hypot(c, d)
            old_w, old_h = drawn.get(xref, (0, 0))
            drawn[xref] = (max(old_w, w_pt), max(old_h, h_pt))

    changed = 0
    for xref, (w_pt, h_pt) in drawn.items():
        try:
            def key(name):
                return doc.xref_get_key(xref, name)
            if any(key(k)[0] != "null" for k in ("SMask", "Mask", "Decode")):
                continue
            if key("ImageMask")[1] == "true" or key("BitsPerComponent")[1] == "1":
                continue
            width, height = int(key("Width")[1]), int(key("Height")[1])
            old_size = len(doc.xref_stream_raw(xref))
            if width * height > _IMG_MAX_PIXELS or old_size < 20_000:
                continue
            pix = fitz.Pixmap(doc, xref)
            if pix.alpha or pix.colorspace is None:
                continue
            gray = pix.colorspace.n == 1
            if pix.colorspace.name not in ("DeviceGray", "DeviceRGB"):
                pix = fitz.Pixmap(fitz.csGRAY if gray else fitz.csRGB, pix)
            img = PILImage.frombytes("L" if gray else "RGB", (pix.width, pix.height), pix.samples)
            scale = max(w_pt / 72 * _IMG_TARGET_DPI / width, h_pt / 72 * _IMG_TARGET_DPI / height)
            if scale < 0.9:
                img = img.resize((max(1, round(width * scale)), max(1, round(height * scale))),
                                 PILImage.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=_IMG_JPEG_QUALITY, optimize=True)
            if buf.tell() > old_size * 0.9:
                continue
            doc.update_stream(xref, buf.getvalue(), compress=False)
            for name, value in (
                ("Filter", "/DCTDecode"), ("DecodeParms", "null"),
                ("Width", str(img.width)), ("Height", str(img.height)),
                ("BitsPerComponent", "8"),
                ("ColorSpace", "/DeviceGray" if gray else "/DeviceRGB"),
            ):
                doc.xref_set_key(xref, name, value)
            changed += 1
        except Exception as e:
            log.warning(f"Görsel küçültülemedi: {type(e).__name__}")
    return changed


@app.post("/tools/compress")
@_pdf_job
def compress_pdf(pdf: UploadFile = File(...)):
    """PDF dosya boyutunu küçültür. Sonuç küçülmediyse özgün dosyayı döndürür."""
    content = pdf.file.read()
    doc = _validate_pdf(content)
    _shrink_images(doc)
    log.info("Compress")
    response = _pdf_response(doc, "compressed.pdf")
    if len(response.body) >= len(content):
        return Response(content=content, media_type="application/pdf",
                        headers={"Content-Disposition": _attachment("compressed.pdf")})
    return response


@app.post("/tools/rotate")
@_pdf_job
def rotate_pdf(
    pdf: UploadFile = File(...),
    degrees: int = Form(90),
    rotations: str = Form(""),
):
    """Sayfaları döndürür.

    - rotations verilirse: sayfa-bazlı JSON {"1":90,"3":270} (1-indexed, eklenecek açı).
    - verilmezse: tüm sayfalara `degrees` uygulanır (geriye dönük uyumlu).
    """
    doc = _validate_pdf(pdf.file.read())
    per_page = None
    if rotations.strip():
        try:
            per_page = {int(k): int(v) % 360 for k, v in json.loads(rotations).items()}
        except Exception:
            per_page = None

    if per_page is not None:
        for i, page in enumerate(doc):
            d = per_page.get(i + 1, 0)
            if d:
                page.set_rotation((page.rotation + d) % 360)
        log.info(f"Rotate | sayfa-bazlı {len(per_page)} sayfa")
    else:
        if degrees not in (90, 180, 270):
            raise HTTPException(400, "Geçerli açı: 90, 180 veya 270.")
        for page in doc:
            page.set_rotation((page.rotation + degrees) % 360)
        log.info(f"Rotate | {degrees}° tümü")
    return _pdf_response(doc, "rotated.pdf")


@app.post("/tools/pdf-to-images")
@_pdf_job
def pdf_to_images(
    pdf: UploadFile = File(...),
    fmt: str = Form("jpg"),
    dpi: int = Form(150),
    pages: str = Form(""),
):
    """Sayfaları görsel olarak dışa aktarır, ZIP döndürür.

    pages verilirse (örn. '1,3,5-7') yalnızca o sayfalar; verilmezse tümü.
    """
    fmt   = fmt if fmt in ("jpg", "png") else "jpg"
    dpi   = min(max(dpi, 72), 300)
    doc   = _validate_pdf(pdf.file.read())

    idxs = _parse_pages(pages, len(doc)) if pages.strip() else list(range(len(doc)))
    if not idxs:
        doc.close()
        raise HTTPException(400, "Geçerli sayfa seçilmedi.")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for i in idxs:
            pix, used = _page_pixmap(doc[i], dpi, max_pixels=_EXPORT_MAX_PIXELS)
            pix.set_dpi(round(used), round(used))  # yoksa dosyada 96 yazar ve çıktı yanlış boyda basılır
            zf.writestr(f"page_{i + 1:03d}.{fmt}", pix.tobytes(output=fmt, jpg_quality=85))
            _check_result_size(buf.tell())
    doc.close()
    buf.seek(0)
    log.info(f"PDF→Images | {fmt} {dpi}dpi")
    return Response(
        content=buf.read(),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="images.zip"'},
    )


@app.post("/tools/images-to-pdf")
@_pdf_job
def images_to_pdf(files: List[UploadFile] = File(...)):
    """Görselleri tek PDF'e birleştirir."""
    if not files:
        raise HTTPException(400, "En az bir görsel gereklidir.")
    _check_total(files)
    result = fitz.open()
    for f in files:
        content = f.file.read()
        try:
            img_doc = fitz.open(stream=content, filetype=None)
            if img_doc.is_pdf:
                result.insert_pdf(img_doc)
            else:
                pdf_doc = fitz.open("pdf", img_doc.convert_to_pdf())
                result.insert_pdf(pdf_doc)
                pdf_doc.close()
            img_doc.close()
        except Exception:
            raise HTTPException(400, f"'{f.filename}' okunamadı.")
    log.info(f"Images→PDF | {len(files)} dosya")
    return _pdf_response(result, "images.pdf")


@app.post("/tools/watermark")
@_pdf_job
def add_watermark(
    pdf: UploadFile = File(...),
    text: str = Form(...),
    opacity: float = Form(0.25),
):
    """PDF sayfalarına köşegen (45°) metin filigranı ekler.

    insert_text'in rotate değeri yalnızca 0/90/180/270 olabildiğinden 45°'lik köşegen
    için morph (rotasyon matrisi) kullanılır. Unicode font (figbo)
    sayesinde Türkçe karakterler (İ, ş, ğ, ı) doğru render edilir.
    """
    if not text.strip():
        raise HTTPException(400, "Filigran metni boş olamaz.")
    opacity = min(max(float(opacity), 0.05), 0.8)
    doc = _validate_pdf(pdf.file.read())
    try:
        font = fitz.Font("figbo")          # pymupdf-fonts — geniş Unicode kapsamı
    except Exception:
        font = fitz.Font("helv")           # güvenli yedek
    for page in doc:
        page.wrap_contents()  # bazı dosyalar koordinat sistemini ters çevrilmiş bırakır
        r = page.rect * page.derotation_matrix  # döndürülmemiş sayfa; yazı buna göre konur
        fontsize = min(60, max(16, int(page.rect.width / 11)))
        text_w = font.text_length(text, fontsize=fontsize)
        pivot = fitz.Point(r.width / 2, r.height / 2)
        # Metni köşegen boyunca ortala
        start = fitz.Point(max(20, r.width / 2 - text_w / 2), r.height / 2 + fontsize / 3)
        page.insert_font(fontname="wmark", fontbuffer=font.buffer)
        page.insert_text(start, text, fontname="wmark", fontsize=fontsize,
                         color=(0.55, 0.55, 0.55), fill_opacity=opacity, overlay=True,
                         morph=(pivot, fitz.Matrix(45 + page.rotation)))
    log.info("Watermark")
    return _pdf_response(doc, "watermarked.pdf")


@app.post("/tools/page-numbers")
@_pdf_job
def add_page_numbers(
    pdf: UploadFile = File(...),
    start_from: int = Form(1),
):
    """Her sayfanın altına ortalanmış sayfa numarası ekler."""
    doc = _validate_pdf(pdf.file.read())
    for i, page in enumerate(doc):
        page.wrap_contents()  # bazı dosyalar koordinat sistemini ters çevrilmiş bırakır
        r   = page.rect
        num = str(i + max(1, start_from))
        w   = fitz.get_text_length(num, fontname="helv", fontsize=10)
        page.insert_text(
            fitz.Point(r.width / 2 - w / 2, r.height - 18) * page.derotation_matrix,
            num,
            rotate=page.rotation,
            fontname="helv",
            fontsize=10,
            color=(0.3, 0.3, 0.3),
            overlay=True,
        )
    log.info(f"PageNumbers | start={start_from}")
    return _pdf_response(doc, "numbered.pdf")


@app.post("/tools/protect")
@_pdf_job
def protect_pdf(
    pdf: UploadFile = File(...),
    password: str = Form(...),
):
    """PDF'e AES-256 şifre koruma ekler."""
    if not password.strip():
        raise HTTPException(400, "Şifre boş olamaz.")
    doc  = _validate_pdf(pdf.file.read())
    data = doc.tobytes(
        encryption=fitz.PDF_ENCRYPT_AES_256,
        user_pw=password,
        owner_pw=password + "_o",
        permissions=fitz.PDF_PERM_PRINT | fitz.PDF_PERM_COPY,
        garbage=4, deflate=True,
    )
    doc.close()
    log.info("Protect")
    return Response(
        content=data,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="protected.pdf"'},
    )


@app.post("/tools/unlock")
@_pdf_job
def unlock_pdf(
    pdf: UploadFile = File(...),
    password: str = Form(""),
):
    """PDF kısıtlamalarını/şifresini parola sormadan kaldırır (iLovePDF tarzı).

    Çoğu kilitli PDF yalnızca 'sahip (owner) parolası' ile korunur: dosya açılır
    ama kopyalama/yazdırma/düzenleme engellidir. Bunları parola olmadan kaldırırız.
    Yalnızca dosyayı açmak için 'kullanıcı (user) parolası' gerçekten gerekiyorsa
    ve elimizde yoksa, o zaman kullanıcıdan parola isteriz.
    """
    doc = _validate_pdf(pdf.file.read(), allow_locked=True)

    # Açılış parolası gerekiyorsa: önce boş, sonra (varsa) verilen parolayı dene.
    if doc.needs_pass:
        if not doc.authenticate(""):
            if not (password and doc.authenticate(password)):
                doc.close()
                raise HTTPException(
                    400,
                    "Bu PDF açmak için bir parola gerektiriyor. Parolayı biliyorsanız "
                    "isteğe bağlı alana girip tekrar deneyin.",
                )

    # Şifrelemeyi/kısıtlamaları tamamen kaldırarak yeniden kaydet.
    out = doc.tobytes(garbage=4, deflate=True, encryption=fitz.PDF_ENCRYPT_NONE)
    doc.close()
    log.info("Unlock")
    return Response(
        content=out,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="unlocked.pdf"'},
    )


@app.post("/tools/sign-pdf")
@_pdf_job
def sign_pdf(
    pdf: UploadFile = File(...),
    signature: UploadFile = File(...),
    page: int = Form(-1),          # -1 = son sayfa, 0-tabanlı; 1-tabanlı da kabul
    position: str = Form("bottom-right"),
    scale: float = Form(0.25),     # imza genişliği / sayfa genişliği
):
    """Bir imza görselini (PNG/JPG) PDF'in belirtilen sayfa ve köşesine yerleştirir."""
    doc = _validate_pdf(pdf.file.read())
    sig_bytes = signature.file.read()
    if len(sig_bytes) > 10 * 1024 * 1024:
        doc.close()
        raise HTTPException(413, "İmza görseli 10 MB sınırını aşıyor.")
    try:
        sig_img = fitz.open(stream=sig_bytes, filetype=None)
        sig_pdf_bytes = sig_img.convert_to_pdf()
        sig_img.close()
        sig_doc = fitz.open("pdf", sig_pdf_bytes)
        sig_rect = sig_doc[0].rect
        sig_ratio = sig_rect.height / sig_rect.width if sig_rect.width else 0.4
        sig_doc.close()
    except Exception:
        doc.close()
        raise HTTPException(400, "Geçersiz imza görseli.")

    total = len(doc)
    if page == -1:
        idx = total - 1
    else:
        idx = page - 1 if page >= 1 else page
    if idx < 0 or idx >= total:
        idx = total - 1

    scale = min(max(float(scale), 0.05), 0.8)
    pg = doc[idx]
    pg.wrap_contents()  # bazı dosyalar koordinat sistemini ters çevrilmiş bırakır
    pr = pg.rect
    w = pr.width * scale
    h = w * sig_ratio
    margin = min(pr.width, pr.height) * 0.04
    if "left" in position:
        x0 = margin
    elif "center" in position:
        x0 = (pr.width - w) / 2
    else:
        x0 = pr.width - w - margin
    if "top" in position:
        y0 = margin
    elif position == "center":
        y0 = (pr.height - h) / 2
    else:
        y0 = pr.height - h - margin
    # insert_image kırpılmış ve döndürülmüş sayfada yanlış yere koyuyor; önce düz çevir
    rotation, area = pg.rotation, fitz.Rect(x0, y0, x0 + w, y0 + h) * pg.derotation_matrix
    pg.set_rotation(0)
    pg.insert_image(area, stream=sig_bytes, rotate=rotation, overlay=True)
    pg.set_rotation(rotation)
    log.info(f"Sign | sayfa {idx+1} {position}")
    return _pdf_response(doc, "signed.pdf")


def _is_scanned(page: fitz.Page) -> bool:
    """Sayfanın büyük bölümü, üzerinde okunabilir metin olmayan bir görsel mi?"""
    for info in page.get_image_info():
        area = fitz.Rect(info["bbox"]) & page.rect
        if area.is_empty or area.get_area() < 0.4 * page.rect.get_area():
            continue
        if len(page.get_text("words", clip=area)) < 5:
            return True
    return False


def _find_quads(page: fitz.Page, term: str, case_sensitive: bool) -> list:
    """Terimin sayfadaki yerleri. search_for harf büyüklüğüne bakmaz; istenirse burada elenir.

    Yalnızca harf büyüklüğü farklı olduğu kesin olan eşleşme atılır. Emin olunamayan
    eşleşme listede kalır, çünkü gizli bir metni açıkta bırakmak daha kötüdür.
    """
    quads = page.search_for(term, quads=True)
    if not case_sensitive or not quads:
        return quads
    chars = [c for block in page.get_text("rawdict")["blocks"] for line in block.get("lines", [])
             for span in line["spans"] for c in span["chars"]]
    wanted = "".join(term.split())

    def only_case_differs(quad):
        found = "".join(c["c"] for c in chars
                        if (fitz.Rect(c["bbox"]).tl + fitz.Rect(c["bbox"]).br) / 2 in quad.rect)
        found = "".join(found.split())
        return found not in wanted and found.casefold() in wanted.casefold()

    return [q for q in quads if not only_case_differs(q)]


def _ocr_image_areas(page: fitz.Page, lang: str, cache: dict, deadline: float) -> tuple:
    """Sayfadaki resimlerin görünen halini OCR'dan geçirir: ([(OCR belgesi, sayfaya çeviren matris)], hepsi okundu mu).

    Yan duran resim hem göründüğü yönde hem de kendi yönünde okunur.
    """
    import pytesseract
    from PIL import Image as PILImage

    areas, complete = [], True
    for info in page.get_image_info(xrefs=True):
        area = (fitz.Rect(info["bbox"]) * page.rotation_matrix) & page.rect
        # Çizgi ve simge boyutundaki resimlerde okunacak yazı olmaz
        if area.is_empty or area.width < 24 or area.height < 6:
            continue
        clip = (area + (-6, -6, 6, 6)) & page.rect
        # Her sayfada yinelenen logo bir kez okunur
        place = [round(v, 1) for v in (*info["transform"][:4], clip.width, clip.height)]
        key = (info["xref"], page.rotation, *place) if info["xref"] else None
        docs = cache.get(key) if key else None
        if docs is None:
            pix, _ = _page_pixmap(page, 250, clip=clip)
            img = PILImage.frombytes("RGB", (pix.width, pix.height), pix.samples)
            m = fitz.Matrix(info["transform"]) * page.rotation_matrix
            turned = round(math.degrees(math.atan2(m.b, m.a)) / 90) * 90 % 360
            docs, failed = [], False
            for angle in {0, turned}:
                left = deadline - time.monotonic()
                if left <= 0:
                    return areas, False
                # Yazısız, karmaşık bir fotoğraf bütün süreyi harcamasın
                try:
                    data = pytesseract.image_to_pdf_or_hocr(
                        img.rotate(angle, expand=True), extension="pdf", lang=tess_lang(lang),
                        config="--dpi 250 --psm 11", timeout=min(left, 8))
                except Exception as e:
                    log.warning(f"Karartma: sayfa {page.number + 1} resim OCR hatası: {e}")
                    complete, failed = False, True
                    continue
                docs.append((angle, fitz.open("pdf", data)))
            if key and not failed:
                cache[key] = docs
        for angle, doc in docs:
            w, h = clip.width, clip.height
            back = {0: fitz.Matrix(1, 1), 90: fitz.Matrix(0, 1, -1, 0, w, 0),
                    180: fitz.Matrix(-1, 0, 0, -1, w, h), 270: fitz.Matrix(0, -1, 1, 0, 0, h)}[angle]
            scale = (h if angle % 180 else w) / doc[0].rect.width
            areas.append((doc, fitz.Matrix(scale, scale) * back
                          * fitz.Matrix(1, 0, 0, 1, clip.x0, clip.y0) * page.derotation_matrix))
    return areas, complete


@app.post("/tools/redact-pdf")
@_pdf_job
def redact_pdf(
    pdf: UploadFile = File(...),
    terms: str = Form(...),        # virgülle ayrılmış kelimeler/ifadeler
    case_sensitive: bool = Form(False),
    lang: str = Form("en"),
):
    """Belirtilen metinlerin tüm geçişlerini PDF'ten kalıcı olarak karartır/siler."""
    term_list = [t.strip() for t in terms.split(",") if t.strip()]
    if not term_list:
        raise HTTPException(400, "En az bir karartılacak metin girin.")
    doc = _validate_pdf(pdf.file.read())
    total_hits = 0
    unsearched = [pg.number + 1 for pg in doc if _is_scanned(pg)]
    unread_images = []
    image_ocr, deadline = {}, time.monotonic() + 25
    for pg in doc:
        # Tesseract'ın görünmez metni görüntüdeki kelimeden bir harf kadar kısadır;
        # genişletilmezse son harf açıkta kalır.
        ocr_layer = any("GlyphLess" in f[3] for f in pg.get_fonts())
        # Çince/Japonca/Korece katmanda harf yerleri yaklaşıktır; iki yandan pay bırakılır
        cjk_layer = not ocr_layer and any(t["type"] == 3 for t in pg.get_texttrace())
        for term in term_list:
            quads = _find_quads(pg, term, case_sensitive)
            for q in quads:
                if ocr_layer:
                    r = q.rect
                    q = r + (0, 0, r.width / max(len(term) - 1, 1), 0)
                elif cjk_layer:
                    r = q.rect
                    pad = 0.35 * r.width / len(term)
                    q = r + (-pad, 0, pad, 0)
                pg.add_redact_annot(q, fill=(0, 0, 0))
                total_hits += 1
        # Metin sayfasındaki resimlerde (ekran görüntüsü, kaşe, kartvizit) de yazı olabilir
        if not ocr_layer and pg.number + 1 not in unsearched:
            areas, complete = _ocr_image_areas(pg, lang, image_ocr, deadline)
            if not complete:
                unread_images.append(pg.number + 1)
            for ocr_doc, to_page in areas:
                for term in term_list:
                    for q in _find_quads(ocr_doc[0], term, case_sensitive):
                        # OCR kutusu dardır: son harf ve satırın altına inen kuyruklar için pay bırakılır
                        pad = 0.2 * q.rect.height
                        r = (q.rect + (-pad, -pad, 4 * pad, pad)) * to_page
                        pg.add_redact_annot(r, fill=(0, 0, 0))
                        total_hits += 1
        if total_hits:
            # PIXELS: metin bir görselin üstündeyse (OCR'lı tarama) görüntüdeki yazı da silinir
            pg.apply_redactions(images=fitz.PDF_REDACT_IMAGE_PIXELS)
    if not total_hits:
        doc.close()
        raise HTTPException(409, "Aranan metin bulunamadı, hiçbir şey karartılmadı. "
                                 "Taranmış PDF'lerde önce OCR PDF aracını kullanın.")
    log.info(f"Redact | {total_hits} eşleşme | {len(term_list)} terim")
    response = _pdf_response(doc, "redacted.pdf")
    if unsearched:
        # Bu sayfalarda arama yapılamadı; site kullanıcıyı uyarır.
        response.headers["X-Unsearched-Pages"] = ",".join(map(str, unsearched))
    if unread_images:
        response.headers["X-Unread-Images"] = ",".join(map(str, unread_images))
    return response


@app.post("/tools/compare-pdf")
@_pdf_job
def compare_pdf(
    pdf1: UploadFile = File(...),
    pdf2: UploadFile = File(...),
):
    """İki PDF'i sayfa sayfa görsel olarak karşılaştırır; farkları kırmızı vurgular."""
    import numpy as np

    a = _validate_pdf(pdf1.file.read())
    b = _validate_pdf(pdf2.file.read())
    out = fitz.open()
    n = max(len(a), len(b))

    def _banner(page_w, msg, color):
        pg = out.new_page(width=page_w, height=60)
        pg.insert_text(fitz.Point(20, 36), msg, fontname="hebo", fontsize=14, color=color)

    for i in range(n):
        in_a = i < len(a)
        in_b = i < len(b)
        if in_a and in_b:
            pa, dpi_a = _page_pixmap(a[i], 130)
            pb, dpi_b = _page_pixmap(b[i], 130)
            if dpi_a != dpi_b:  # büyük sayfa küçültüldüyse ikisi aynı ölçekte olmalı
                pa, _ = _page_pixmap(a[i], min(dpi_a, dpi_b))
                pb, _ = _page_pixmap(b[i], min(dpi_a, dpi_b))
            arr_a = np.frombuffer(pa.samples, dtype=np.uint8).reshape(pa.height, pa.width, 3)
            arr_b = np.frombuffer(pb.samples, dtype=np.uint8).reshape(pb.height, pb.width, 3)
            h = min(arr_a.shape[0], arr_b.shape[0])
            w = min(arr_a.shape[1], arr_b.shape[1])
            ca, cb = arr_a[:h, :w], arr_b[:h, :w]
            diff = (np.maximum(ca, cb) - np.minimum(ca, cb)).sum(axis=2, dtype=np.uint16) > 60
            result = cb.copy()
            # farklı pikselleri kırmızıya boya (yarı saydam etki için karıştır)
            result[diff] = (0.4 * cb[diff] + 0.6 * np.array([255, 60, 60])).astype(np.uint8)
            changed = int(diff.sum())
            marked = fitz.Pixmap(fitz.csRGB, w, h, result.tobytes(), False)
            page_pt_w = a[i].rect.width
            pgr = out.new_page(width=page_pt_w, height=page_pt_w * h / w)
            _put_page_image(out, pgr, marked)
            label = f"Page {i+1}: {'identical' if changed == 0 else str(changed) + ' pixels differ'}"
            pgr.insert_text(fitz.Point(6, 16), label, fontname="hebo", fontsize=9,
                            color=(0, 0.4, 0) if changed == 0 else (0.8, 0, 0))
        elif in_b:
            _banner(b[i].rect.width, f"Page {i+1}: only in second PDF (added)", (0, 0, 0.8))
        else:
            _banner(a[i].rect.width, f"Page {i+1}: only in first PDF (removed)", (0.8, 0, 0))
    a.close(); b.close()
    log.info(f"Compare | {n} sayfa")
    return _pdf_response(out, "comparison.pdf")


@app.post("/tools/qr")
async def make_qr(
    text: str = Form(...),
    size: int = Form(10),
):
    """Metin/URL'den QR kod üretir, PNG döndürür."""
    import qrcode
    content = (text or "").strip()
    if not content:
        raise HTTPException(400, "QR içeriği boş olamaz.")
    if len(content) > 2000:
        raise HTTPException(400, "İçerik çok uzun (maks. 2000 karakter).")
    box = min(max(int(size), 4), 20)
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=box,
        border=4,
    )
    qr.add_data(content)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    log.info(f"QR | {len(content)} karakter")
    return Response(
        content=buf.read(),
        media_type="image/png",
        headers={"Content-Disposition": 'attachment; filename="qrcode.png"'},
    )


@app.post("/feedback")
async def feedback(
    message: str = Form(...),
    email: str = Form(""),
    kind: str = Form("suggestion"),
    page: str = Form(""),
):
    """Kullanıcı geri bildirimi/önerisi alır. Loga yazar ve
    e-posta olarak iletir."""
    msg = (message or "").strip()
    if not msg:
        raise HTTPException(400, "Mesaj boş olamaz.")
    if len(msg) > 4000:
        msg = msg[:4000]
    email = (email or "").strip()[:200]
    kind = (kind or "suggestion").strip()[:30]
    page = (page or "").strip()[:300]

    from datetime import datetime, timezone
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    # Loglarda kolay bulunması için belirgin prefix
    log.info(f"📨 FEEDBACK | {ts} | tür={kind} | email={email or '-'} | sayfa={page} | mesaj: {msg}")

    # E-posta olarak ilet — FormSubmit (SMTP/şifre gerektirmez).
    await _forward_feedback_email(kind, email, page, msg, ts)

    return {"ok": True}


_FEEDBACK_EMAIL = "contact@pdfeveryday.com"

async def _forward_feedback_email(kind, email, page, msg, ts):
    """Geri bildirimi FormSubmit üzerinden e-posta olarak gönderir.
    Hata olursa sessizce geçer — kullanıcının gönderimi yine başarılı sayılır."""
    import json as _json
    import urllib.request

    payload = {
        "_subject": f"PDF Everyday — Yeni geri bildirim ({kind})",
        "Tür": kind,
        "Gönderen e-posta": email or "(belirtilmedi)",
        "Sayfa": page or "-",
        "Zaman": ts,
        "Mesaj": msg,
        "_template": "table",
    }

    def _send():
        try:
            req = urllib.request.Request(
                f"https://formsubmit.co/ajax/{_FEEDBACK_EMAIL}",
                data=_json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    # FormSubmit gerçek bir kaynak (Origin/Referer) bekler;
                    # bunlar olmadan isteği reddeder ("open through a web server").
                    "Origin": "https://www.pdfeveryday.com",
                    "Referer": "https://www.pdfeveryday.com/",
                    "User-Agent": "Mozilla/5.0 (PDF Everyday feedback)",
                },
                method="POST",
            )
            resp = urllib.request.urlopen(req, timeout=10).read().decode("utf-8", "ignore")
            log.info(f"FormSubmit yanıtı: {resp[:200]}")
        except Exception as e:
            log.warning(f"FormSubmit iletimi başarısız: {e}")

    try:
        await asyncio.to_thread(_send)
    except Exception:
        pass


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


@app.get("/ocr-engine")
async def ocr_engine_status():
    """Aktif OCR motorunu bildirir — deploy doğrulaması için."""
    return active_engine()


# ── Hata mesajları ────────────────────────────────────────────────────────────
# Mesajlar kodda Türkçe yazılır; tarayıcı dili Türkçe olmayanlara İngilizcesi gider.
_ERRORS_EN = {
    "Bu PDF'de gömülü görsel bulunamadı.":
        "No embedded images were found in this PDF.",
    "Desteklenmeyen dosya türü. Word, Excel veya PowerPoint yükleyin.":
        "Unsupported file type. Upload a Word, Excel or PowerPoint file.",
    "Dosya boş veya okunamadı.":
        "The file is empty or could not be read.",
    "E-posta dosyası okunamadı veya desteklenmiyor.":
        "The email file could not be read or is not supported.",
    "E-posta içeriği okunamadı veya boş.":
        "The email is empty or could not be read.",
    "En az 2 PDF dosyası gereklidir.":
        "At least 2 PDF files are required.",
    "En az bir arama kodu giriniz.":
        "Enter at least one search term.",
    "En az bir görsel gereklidir.":
        "At least one image is required.",
    "En az bir karartılacak metin girin.":
        "Enter at least one word or phrase to redact.",
    "En fazla 500 kod aranabilir.":
        "You can search for up to 500 terms.",
    "İşaretlenecek yer bilgisi geçersiz.":
        "The places to mark are not valid.",
    "Filigran metni boş olamaz.":
        "The watermark text cannot be empty.",
    "Geçerli açı: 90, 180 veya 270.":
        "Valid angles are 90, 180 or 270.",
    "Geçerli bir sayfa aralığı giriniz.":
        "Enter a valid page range.",
    "Geçerli bir sayfa listesi giriniz.":
        "Enter a valid list of pages.",
    "Geçerli sayfa seçilmedi.":
        "No valid page was selected.",
    "Geçersiz aralık formatı.":
        "Invalid range format.",
    "Geçersiz imza görseli.":
        "Invalid signature image.",
    "Geçersiz veya bozuk EPUB dosyası.":
        "Invalid or corrupted EPUB file.",
    "Geçersiz veya bozuk MSG dosyası.":
        "Invalid or corrupted MSG file.",
    "Geçersiz veya bozuk PDF dosyası.":
        "Invalid or corrupted PDF file.",
    "Kırpma değerleri sayfa boyutunu aşıyor.":
        "The crop values are larger than the page.",
    "Lütfen bir .html dosyası yükleyin.":
        "Please upload an .html file.",
    "Mesaj boş olamaz.":
        "The message cannot be empty.",
    "OCR için en fazla 60 sayfa desteklenir.":
        "OCR supports up to 60 pages.",
    "PDF açılamadı veya çok fazla hasar görmüş.":
        "The PDF could not be opened or is too damaged.",
    "QR içeriği boş olamaz.":
        "The QR content cannot be empty.",
    "Sadece PDF dosyası yükleyebilirsiniz.":
        "Only PDF files can be uploaded.",
    "İçerik çok uzun (maks. 2000 karakter).":
        "The content is too long (max. 2000 characters).",
    "Şifre boş olamaz.":
        "The password cannot be empty.",
    "Bu PDF açmak için bir parola gerektiriyor. Parolayı biliyorsanız isteğe bağlı alana girip tekrar deneyin.":
        "This PDF needs a password to open. If you know it, enter it in the optional field and try again.",
    "Dosyaların toplamı 150 MB sınırını aşıyor.":
        "The files together exceed the 150 MB limit.",
    "Sonuç çok büyük. Daha az sayfa veya daha düşük DPI seçin.":
        "The result is too large. Choose fewer pages or a lower DPI.",
    "Dosya 10 MB sınırını aşıyor.":
        "The file exceeds the 10 MB limit.",
    "Dosya 25 MB sınırını aşıyor.":
        "The file exceeds the 25 MB limit.",
    "Dosya 50 MB sınırını aşıyor.":
        "The file exceeds the 50 MB limit.",
    "Metin dosyası 10 MB sınırını aşıyor.":
        "The text file exceeds the 10 MB limit.",
    "İmza görseli 10 MB sınırını aşıyor.":
        "The signature image exceeds the 10 MB limit.",
    "Belge PDF'e dönüştürülemedi. Dosya bozuk olabilir.":
        "The document could not be converted to PDF. It may be corrupted.",
    "HTML dönüştürülemedi. Dosya bozuk olabilir.":
        "The HTML could not be converted. The file may be corrupted.",
    "OCR işlemi başarısız oldu. Dosya bozuk olabilir.":
        "OCR failed. The file may be corrupted.",
    "Sunucuda MSG desteği kurulu değil.":
        "MSG files are not supported on this server.",
    "Office dönüştürme şu an kullanılamıyor.":
        "Office conversion is currently unavailable.",
    "Dosya işlenemedi, bozuk olabilir.":
        "The file could not be processed. It may be corrupted.",
    "Dönüştürme zaman aşımına uğradı.":
        "The conversion timed out.",
}


@app.exception_handler(HTTPException)
async def _http_error(request: Request, exc: HTTPException):
    detail = exc.detail
    if not request.headers.get("accept-language", "").lower().startswith("tr"):
        detail = _ERRORS_EN.get(detail, detail)
    return JSONResponse({"detail": detail}, status_code=exc.status_code)
