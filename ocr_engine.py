"""
ocr_engine.py — PDF OCR ve Arama Motoru (v5 — Cache + Hibrit)

Hız optimizasyonları:
  1. OCR sonuç önbelleği (LRU) — aynı PDF tekrar arandığında OCR atlanır, anında sonuç
  2. Hibrit mod — sayfada zengin metin katmanı varsa OCR atlanır (dijital PDF'ler ışık hızında)
  3. Paralel sayfa işleme (ThreadPoolExecutor, max 3 eşzamanlı)
  4. Sayfa başına Tesseract timeout (bozuk sayfa tüm aramayı asamaz)
  5. Erken çıkış (tüm kodlar bulununca kalan sayfalar atlanır)
"""

import re
import hashlib
import logging
import threading
import unicodedata
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Callable, Optional

import fitz  # PyMuPDF
import numpy as np

log = logging.getLogger("pdf-tools")

# PyMuPDF iş parçacığı güvenli değildir: her kullanım bu kilitle sıraya girer (main.py dahil).
FITZ_LOCK = threading.RLock()

# ── OCR Sonuç Önbelleği ───────────────────────────────────────────────────────
# Anahtar: (pdf_sha256, page_idx, dil) → List[str] (sayfanın çıkarılmış satırları)
# Aynı PDF farklı kodlarla tekrar arandığında OCR tamamen atlanır.
_CACHE_MAX_PAGES = 500   # ~500 sayfa metni bellekte tutulur (birkaç MB)
_page_cache: "OrderedDict[tuple, List[str]]" = OrderedDict()
_cache_lock = threading.Lock()

def _cache_get(key: tuple):
    with _cache_lock:
        if key in _page_cache:
            _page_cache.move_to_end(key)
            return _page_cache[key]
    return None

def _cache_put(key: tuple, lines: List[str]):
    with _cache_lock:
        _page_cache[key] = lines
        _page_cache.move_to_end(key)
        while len(_page_cache) > _CACHE_MAX_PAGES:
            _page_cache.popitem(last=False)

# Sayfa metin katmanı bu uzunluğu aşıyorsa dijital sayfa kabul edilir → OCR atlanır
_TEXT_LAYER_THRESHOLD = 80

# Tek sayfa OCR'si bu süreyi aşarsa iptal edilir (saniye)
_OCR_PAGE_TIMEOUT = 25

# onnxruntime'ı 2 vCPU ile sınırla — aşırı thread açıp CPU'yu boğmasın
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

# ── RapidOCR (birincil motor — PP-OCR modelleri, ONNX ile hafif) ──────────────
# onnxruntime intra-op thread'lerini 2'ye sabitle. Sayfalar
# tek worker'da sıralı işlenir; her sayfa 2 çekirdeği tam kullanır → çakışma yok.
_rapid_engine = None
_RAPID_OK = False
try:
    from rapidocr_onnxruntime import RapidOCR
    try:
        _rapid_engine = RapidOCR(intra_op_num_threads=2)
    except TypeError:
        _rapid_engine = RapidOCR()  # eski sürüm: parametre desteklemiyor
    _RAPID_OK = True
    log.info("RapidOCR hazır (birincil motor).")
except Exception as e:
    log.warning(f"RapidOCR yüklenemedi, Tesseract'a düşülecek: {e}")

# ── Tesseract (yedek motor) ───────────────────────────────────────────────────
try:
    import pytesseract
    from PIL import Image, ImageFilter, ImageEnhance
    pytesseract.get_tesseract_version()
    _TESSERACT_OK = True
    log.info("Tesseract OCR hazır (yedek motor).")
except Exception as e:
    _TESSERACT_OK = False
    log.warning(f"Tesseract bulunamadı: {e}")

# Sayfa dili (sitedeki dil kodu) → Tesseract dil paketleri. Paketler Dockerfile'da kurulur.
DEFAULT_TESS_LANG = "eng+tur"
TESS_LANGS = {
    "de": "deu+eng", "fr": "fra+eng", "es": "spa+eng", "pt": "por+eng",
    "it": "ita+eng", "id": "ind+eng", "ja": "jpn+eng", "ko": "kor+eng",
    "zh": "chi_sim+eng", "zh-tw": "chi_tra+eng",
}
# RapidOCR'ın modeli Çince (basitleştirilmiş) ve Latin harflidir; kana, hangul ve bazı
# geleneksel karakterleri okuyamaz. Bu dillerde aramada doğrudan Tesseract kullanılır.
_TESS_FIRST = {"ja", "ko", "zh-tw"}


def tess_lang(lang: str) -> str:
    return TESS_LANGS.get(lang, DEFAULT_TESS_LANG)


# En az bir OCR motoru var mı?
_OCR_OK = _RAPID_OK or _TESSERACT_OK

# RapidOCR aktifken paralel worker YOK — onnxruntime zaten her sayfada 2 çekirdeği
# kullanıyor; paralel worker eklemek 2 vCPU'da çakışmaya yol açıp YAVAŞLATIR.
# Tesseract yedeğindeyse (hafif, CPU-bağlı) paralel worker hızlandırır.
_MAX_WORKERS = 1 if _RAPID_OK else 3


# ── Normalizasyon ─────────────────────────────────────────────────────────────

# OCR karışıklık katlaması — Tesseract'ın sık karıştırdığı karakterleri
# ortak bir sınıfa indirger. HEM arama terimine HEM sayfa metnine aynı şekilde
# uygulandığı için simetriktir: gerçek karakter ne olursa olsun (G mı 6 mı,
# O mu 0 mı) ikisi de aynı sınıfa düşer → eşleşme tutar.
#   O,Q → 0 | I,L → 1 | Z → 2 | S → 5 | B → 8 | G → 6
_OCR_FOLD = str.maketrans("OQILZSBG", "00112586")

# Çince/Japonca yazılar ve hangul: OCR bu karakterlerin arasına gelişigüzel boşluk koyar
_CJK = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7a3"
_CJK_GAP = re.compile(rf"(?<=[{_CJK}])\s+(?=[{_CJK}A-Za-z0-9])|(?<=[A-Za-z0-9])\s+(?=[{_CJK}])")
_LATIN_ACCENTED = re.compile("[\u00c0-\u024f]")


def _normalize(text: str, fold: bool = True) -> str:
    """
    Türkçe karakter + noktalama toleransı + (opsiyonel) OCR karışıklık katlaması.

    Örnek: "0.450.906.508.HWS" → "0450906508HW5" (S→5 katlaması simetrik)
    """
    tr_map = str.maketrans("ıİğĞüÜşŞöÖçÇ", "iIgGuUssoOcC")
    # Tam genişlikte yazılmış harf ve rakamlar (ＩＮＶ－１２３) normal biçimine döner
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(tr_map)
    # OCR aksanları (à, é, ñ) sık kaçırır; Latin harflerinde yok sayılır
    text = _LATIN_ACCENTED.sub(lambda m: unicodedata.normalize("NFD", m.group())[0], text)
    text = _CJK_GAP.sub("", text)
    text = re.sub(
        r"(?<=[A-Za-z0-9])[\s.\-/\\,_:()\[\]{}|#@!?'\"]+(?=[A-Za-z0-9])",
        "",
        text
    )
    text = text.upper()
    if fold:
        text = text.translate(_OCR_FOLD)
    return text


# ── Görüntü işleme ────────────────────────────────────────────────────────────

def _render_page(page, scale: float = 2.0) -> np.ndarray:
    """
    RapidOCR için RGB render. 2.0x ≈ 144 DPI — yerel Apple Vision da 2x kullanıyor
    ve PP-OCR modeli görüntüyü kendi içinde ölçekler/normalize eder.
    """
    mat = fitz.Matrix(scale, scale)
    pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)


def _ocr_rapid_items(img_rgb: np.ndarray) -> List[dict]:
    """RapidOCR ile tanıma. Her satır için metin + kutu MERKEZİ (cx, cy) döndürür.
    Merkez, aynı konumdaki çift tespitleri (PP-OCR'ın bazen ürettiği üst üste binen
    kutular) ayıklamak için kullanılır."""
    try:
        result, _ = _rapid_engine(img_rgb)
        if not result:
            return []
        items = []
        for it in result:
            if len(it) >= 2 and it[1]:
                cx = cy = None
                bbox = None
                try:
                    box = it[0]  # 4 nokta [[x,y],...]
                    xs = [float(p[0]) for p in box]
                    ys = [float(p[1]) for p in box]
                    cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
                    bbox = (min(xs), min(ys), max(xs), max(ys))
                except Exception:
                    pass
                items.append({"text": it[1], "cx": cx, "cy": cy, "box": bbox})
        return items
    except Exception as e:
        log.debug(f"RapidOCR hatası: {e}")
        return []


def _ocr_tess(img_rgb: np.ndarray, lang: str = "eng") -> str:
    """Tesseract yedeği — RGB'yi griye çevirip kontrast/keskinleştirme uygular."""
    if not _TESSERACT_OK:
        return ""
    try:
        img = Image.fromarray(img_rgb).convert("L")
        img = ImageEnhance.Contrast(img).enhance(2.2)
        img = img.filter(ImageFilter.SHARPEN)
        return pytesseract.image_to_string(
            img, lang=lang, config="--oem 1 --psm 3", timeout=_OCR_PAGE_TIMEOUT,
        )
    except RuntimeError:
        log.warning("Sayfa OCR timeout — atlandı.")
        return ""
    except Exception as e:
        log.debug(f"Tesseract hatası: {e}")
        return ""


def _ocr_page_items(img_rgb: np.ndarray, lang: str = "en") -> List[dict]:
    """Birincil RapidOCR (konumlu), başarısız/yoksa Tesseract yedeği (konumsuz)."""
    if _RAPID_OK and not (_TESSERACT_OK and lang in _TESS_FIRST):
        items = _ocr_rapid_items(img_rgb)
        if items:
            return items
    txt = _ocr_tess(img_rgb, TESS_LANGS.get(lang, "eng"))
    return [{"text": ln, "cx": None, "cy": None, "box": None}
            for ln in txt.splitlines() if ln.strip()]


def _line_items_from_words(page) -> List[dict]:
    """PyMuPDF metin katmanını SATIR öğelerine çevirir; her satır kutusuyla (box).

    get_text("words") kelime kutuları verir; aynı (block, line) içindeki kelimeleri
    birleştirip satırın birleşik kutusunu hesaplarız. Böylece dijital sayfalarda da
    konum bilgisi olur ve örtüşen/yinelenen (ör. gizli OCR katmanı) satırlar
    kutu örtüşmesiyle tekilleştirilebilir.
    """
    try:
        words = page.get_text("words")  # (x0,y0,x1,y1,word,block,line,word_no)
    except Exception:
        words = []
    lines: Dict[tuple, dict] = {}
    for w in words:
        if len(w) < 8:
            continue
        x0, y0, x1, y1, word = w[0], w[1], w[2], w[3], w[4]
        if not str(word).strip():
            continue
        key = (w[5], w[6])
        d = lines.get(key)
        if d is None:
            lines[key] = {"words": [word], "x0": x0, "y0": y0, "x1": x1, "y1": y1}
        else:
            d["words"].append(word)
            d["x0"] = min(d["x0"], x0); d["y0"] = min(d["y0"], y0)
            d["x1"] = max(d["x1"], x1); d["y1"] = max(d["y1"], y1)
    out: List[dict] = []
    for d in lines.values():
        out.append({
            "text": " ".join(d["words"]),
            "cx": (d["x0"] + d["x1"]) / 2, "cy": (d["y0"] + d["y1"]) / 2,
            "box": (d["x0"], d["y0"], d["x1"], d["y1"]),
        })
    return out


# ── Token eşleştirme ──────────────────────────────────────────────────────────

def _find_all_matches(aranan_norm: str, items: List[dict]) -> List[dict]:
    """Sayfadaki TÜM geçişleri döndürür — her geçiş {rep, cx, cy}.

    Sayım satır bazında, normalize edilmiş metinde örtüşmeyen (non-overlapping)
    geçiş sayısıyla yapılır. Her geçiş için ham temsil metni + kutu merkezi döner.
    Konum (cx,cy) sonradan aynı satırdaki çift tespitleri ayıklamak için kullanılır.
    """
    found: List[dict] = []
    for it in items:
        line = it.get("text", "")
        if not line.strip():
            continue
        nline = _normalize(line)
        cnt = nline.count(aranan_norm) if aranan_norm else 0
        if cnt <= 0:
            continue
        # Kodu içeren temiz token'ları temsilci olarak topla
        rep_tokens = [tok for tok in line.split()
                      if len(tok) >= 3 and aranan_norm in _normalize(tok)]
        for i in range(cnt):
            found.append({
                "rep": rep_tokens[i] if i < len(rep_tokens) else line.strip()[:80],
                "cx": it.get("cx"), "cy": it.get("cy"), "box": it.get("box"),
            })
    return found


def _boxes_overlap(a, b) -> bool:
    """İki kutu aynı fiziksel yeri mi gösteriyor? (küçük kutunun >%50'si örtüşüyorsa).

    Üst üste binen/iç içe geçen tespitler (PP-OCR'ın yinelenen kutuları ya da gizli
    metin katmanının kopyaları) → True. Yan yana farklı hücreler (aynı satır, farklı
    sütun) yatayda az örtüştüğü için → False, yani gerçek tekrarlar korunur.
    """
    if not a or not b:
        return False
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = ix1 - ix0, iy1 - iy0
    if iw <= 0 or ih <= 0:
        return False
    inter = iw * ih
    smaller = min((ax1 - ax0) * (ay1 - ay0), (bx1 - bx0) * (by1 - by0)) or 1.0
    return inter / smaller > 0.5


# ── Paralel sayfa işleyici ────────────────────────────────────────────────────

def _process_page(
    pdf_bytes: bytes,
    pdf_hash: str,
    page_idx: int,
    norm_terms: Dict[str, str],
    aranan_kodlar: List[str],
    stop_event: threading.Event,
    lang: str = "en",
) -> tuple:
    """
    Tek sayfayı işler. ThreadPoolExecutor worker'ı olarak çalışır.

    Hız stratejisi (sırayla):
      a) Önbellekte varsa → OCR tamamen atlanır (tekrar aramalar anında)
      b) Zengin metin katmanı varsa → dijital sayfa, yalnızca metin katmanı
      c) Yoksa → taranmış sayfa, yalnızca OCR (RapidOCR/Tesseract)
    Not: (b) ve (c) asla karıştırılmaz — aksi halde aynı kod iki kez sayılır.

    Returns: (page_num, items, matches)
    """
    # Erken çıkış — tüm kodlar zaten bulunduysa bu sayfayı atla
    if stop_event.is_set():
        return page_idx + 1, [], []

    page_num = page_idx + 1
    cache_key = (pdf_hash, page_idx, lang)

    # a) Önbellek kontrolü — aynı PDF daha önce tarandıysa anında dön
    cached = _cache_get(cache_key)
    if cached is not None:
        items = cached
    else:
        # Kilit OCR sırasında tutulmaz; yalnızca okuma ve çizim için alınır.
        with FITZ_LOCK:
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            page = doc[page_idx]
            # Sayfa başına TEK kaynak kullan — metin katmanı VE OCR'ı karıştırma.
            # (Karıştırmak aynı kodu iki kez saydırıyordu: 1 metin + 1-2 OCR kutusu.)
            items = _line_items_from_words(page)
            image = None
            # Zengin metin katmanı varsa dijital sayfadır, OCR atlanır.
            if sum(len(it["text"]) for it in items) < _TEXT_LAYER_THRESHOLD and _OCR_OK:
                try:
                    image = _render_page(page).copy()
                except Exception as ex:
                    log.debug(f"Sayfa {page_num} render hatası: {ex}")
            doc.close()
        if image is not None:
            try:
                items = _ocr_page_items(image, lang)
            except Exception as ex:
                log.debug(f"Sayfa {page_num} OCR hatası: {ex}")
        _cache_put(cache_key, items)

    # Eşleşme kontrolü — her kodun TÜM geçişlerini topla, AYNI satırdaki çift
    # tespitleri (RapidOCR'ın üst üste binen kutuları) konuma göre ayıkla.
    matches = []
    for kod in aranan_kodlar:
        norm_kod = norm_terms.get(kod, "")
        if not norm_kod:
            continue
        kept = []
        for o in _find_all_matches(norm_kod, items):
            box = o.get("box")
            # Aynı sayfada bu koda ait önceki bir geçişle kutusu örtüşüyorsa (aynı yer)
            # atla → çift/iç içe kutu sayımı önlenir; farklı yerdeki gerçek tekrarlar korunur.
            if box is not None and any(_boxes_overlap(box, k.get("box")) for k in kept):
                continue
            kept.append(o)
            matches.append((kod, o["rep"]))

    return page_num, items, matches


# ── Ana arama fonksiyonu ──────────────────────────────────────────────────────

def pdf_ara(
    pdf_bytes: bytes,
    aranan_kodlar: List[str],
    progress_cb: Optional[Callable[[int, int], None]] = None,
    found_cb: Optional[Callable[[str, str, int], None]] = None,
    lang: str = "en",
) -> Dict:
    """
    PDF içinde paralel OCR ile kod/metin arar.

    Hız: ~3x daha hızlı (paralel sayfa işleme).
    Erken çıkış: tüm kodlar bulununca kalan sayfalar atlanır.

    Returns:
        {"toplam_sayfa": int, "ocr_aktif": bool,
         "sonuclar": {"KOD": [{"sayfa": N, "bulunan": str}]}}
    """
    lang = lang if lang in TESS_LANGS else "en"
    with FITZ_LOCK:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        toplam = len(doc)
        doc.close()  # Ana thread sadece sayfa sayısı için açtı

    pdf_hash = hashlib.sha256(pdf_bytes).hexdigest()[:16]

    norm_terms   = {k: _normalize(k) for k in aranan_kodlar}
    sonuclar     = {k: [] for k in aranan_kodlar}
    progress_done = 0
    lock = threading.Lock()

    # Her geçiş ayrı sayılacağı için erken çıkış YOK — tüm sayfalar taranır.
    # (Önbellek sayesinde aynı PDF'te tekrar arama yine hızlıdır.)
    stop_event = threading.Event()  # asla set edilmez; imza uyumu için

    _motor = "RapidOCR" if _RAPID_OK and lang not in _TESS_FIRST else ("Tesseract" if _TESSERACT_OK else "yok")
    log.info(f"Tarama başladı | {toplam} sayfa | motor={_motor} | paralel={_MAX_WORKERS}")

    with ThreadPoolExecutor(max_workers=_MAX_WORKERS) as executor:
        futures = {
            executor.submit(
                _process_page, pdf_bytes, pdf_hash, idx, norm_terms, aranan_kodlar, stop_event, lang
            ): idx
            for idx in range(toplam)
        }

        for future in as_completed(futures):
            try:
                page_num, _, matches = future.result()
            except Exception as ex:
                log.warning(f"Worker hatası: {ex}")
                continue

            with lock:
                progress_done += 1

                # Her geçişi ayrı kaydet — aynı sayfada birden fazla geçiş olabilir
                for kod, bulunan in matches:
                    sonuclar[kod].append({"sayfa": page_num, "bulunan": bulunan})
                    if found_cb:
                        found_cb(kod, bulunan, page_num)

                current = progress_done

            if progress_cb:
                progress_cb(current, toplam)

    # Sonuçları sayfa numarasına göre sırala (aynı sayfadaki geçiş sırası korunur)
    for kod in aranan_kodlar:
        sonuclar[kod].sort(key=lambda x: x["sayfa"])

    bulunan_sayisi = sum(len(v) for v in sonuclar.values())
    log.info(f"Tarama tamamlandı | {bulunan_sayisi} eşleşme")

    return {
        "toplam_sayfa": toplam,
        "ocr_aktif": _OCR_OK,
        "sonuclar": sonuclar,
        # Kullanıcının yazdığı sıra (tekrarsız, ilk görülme sırasıyla) — JS'in
        # sayısal anahtarları yeniden sıralamasını önlemek için ayrı tutulur.
        "sira": list(dict.fromkeys(aranan_kodlar)),
    }


def active_engine() -> dict:
    """Hangi OCR motorunun aktif olduğunu bildirir (tanı/doğrulama için)."""
    return {
        "primary": "RapidOCR" if _RAPID_OK else ("Tesseract" if _TESSERACT_OK else "none"),
        "rapidocr": _RAPID_OK,
        "tesseract": _TESSERACT_OK,
    }
