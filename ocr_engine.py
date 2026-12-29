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
import time
import unicodedata
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Callable, Optional

import cv2
import fitz  # PyMuPDF
import numpy as np

log = logging.getLogger("pdf-tools")

# PyMuPDF iş parçacığı güvenli değildir: her kullanım bu kilitle sıraya girer (main.py dahil).
FITZ_LOCK = threading.RLock()

# ── OCR Sonuç Önbelleği ───────────────────────────────────────────────────────
# Anahtar: (pdf_sha256, page_idx, dil) → sayfanın okunmuş satırları
# Aynı PDF farklı kodlarla tekrar arandığında OCR tamamen atlanır.
_CACHE_MAX_PAGES = 500   # ~500 sayfa metni bellekte tutulur (birkaç MB)
# Metinler okunduktan _CACHE_SECONDS sonra bellekten silinir; tekrar arama süreyi uzatmaz.
_CACHE_SECONDS = 600
_page_cache: "OrderedDict[tuple, tuple]" = OrderedDict()  # anahtar → (okunma zamanı, satırlar)
_cache_lock = threading.Lock()


def _cache_purge() -> None:
    """Süresi dolan metinleri siler (_cache_lock tutulurken çağrılır)."""
    limit = time.monotonic() - _CACHE_SECONDS
    for key in [k for k, (read_at, _) in _page_cache.items() if read_at <= limit]:
        del _page_cache[key]


def _cache_cleaner() -> None:
    while True:
        time.sleep(30)
        with _cache_lock:
            _cache_purge()


threading.Thread(target=_cache_cleaner, daemon=True, name="ocr-cache-cleaner").start()


def _cache_get(key: tuple):
    with _cache_lock:
        _cache_purge()
        if key in _page_cache:
            _page_cache.move_to_end(key)
            return _page_cache[key][1]
    return None


def _cache_put(key: tuple, lines: List[dict]):
    with _cache_lock:
        _cache_purge()
        _page_cache[key] = (time.monotonic(), lines)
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
class _Text(str):
    """OCR'ın okuduğu metin ve harflerinin yeri."""
    steps = None  # tanıyıcının her harfi gördüğü adım; bir adım, _STEP satır yüksekliği genişliğindedir
    pos = None    # her harfin ortası, satırın soluna uzaklığı / satırın genişliği
    box = None    # metin satırın kutusundan farklı bir yerden okunduysa o yerin kutusu


_STEP = 8 / 48  # tanıyıcı satırı 48 piksel yüksekliğe getirir, her 8 pikselde bir karar verir


def _set_places(text: str, width: float, height: float) -> None:
    if getattr(text, "steps", None) is not None:
        text.pos = [min(float(k + 0.5) * _STEP * height / max(width, 1), 1.0) for k in text.steps]


_rapid_engine = None
_RAPID_OK = False
try:
    from rapidocr_onnxruntime import RapidOCR
    from rapidocr_onnxruntime.ch_ppocr_rec.utils import CTCLabelDecode

    class _DecodeWithPlaces(CTCLabelDecode):
        """Okunan metinle birlikte her harfin görüntüdeki yerini de verir (_Text.steps)."""

        def __call__(self, preds):
            results = []
            for ids, probs in zip(preds.argmax(axis=2), preds.max(axis=2)):
                steps = np.flatnonzero((ids != 0) & np.r_[True, ids[1:] != ids[:-1]])
                text = _Text("".join(self.character[i] for i in ids[steps]))
                text.steps = steps
                results.append((text, float(probs[steps].mean()) if len(steps) else 0.0))
            return results

    try:
        _rapid_engine = RapidOCR(intra_op_num_threads=2)
    except TypeError:
        _rapid_engine = RapidOCR()  # eski sürüm: parametre desteklemiyor
    # Varsayılan eşikler silik ve bulanık harfleri kutunun dışında bırakıyor
    _det_post = _rapid_engine.text_det.postprocess_op
    _det_post.thresh, _det_post.box_thresh, _det_post.unclip_ratio = 0.2, 0.35, 1.9
    _rapid_engine.text_rec.postprocess_op.__class__ = _DecodeWithPlaces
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

# Uzun kenar sınırları (piksel). Yazının yeri küçük görüntüde aranır: bellek ve sürenin
# çoğu oraya gider. Satırlar büyük görüntüden kesilip okunur, küçük harfler net kalır.
_RENDER_SIDE = 2600
_RENDER_SIDE_MIN = 1700
_DETECT_SIDE = 1500
# Bir sayfada en çok bu kadar satır ikinci kez okunur
_MAX_REREAD = 40
# Sayfa en çok bu kadar eğikse düzeltilir (derece)
_MAX_SKEW = 28
# Kenar keskinliği bunun altındaki sayfa bulanıktır, okunmadan önce netleştirilir
_BLUR_LIMIT = 0.27


def _render_page(page) -> np.ndarray:
    """OCR için gri tonlu render; taramanın kendi çözünürlüğü yetiyorsa büyütmez."""
    long_side = max(page.rect.width, page.rect.height, 1)
    native = max((max(im["width"], im["height"]) for im in page.get_image_info()), default=0)
    side = min(max(native, _RENDER_SIDE_MIN), _RENDER_SIDE)
    scale = side / long_side
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), colorspace=fitz.csGRAY)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)


def _shrink(img: np.ndarray, side: int) -> np.ndarray:
    ratio = side / max(img.shape[:2])
    return cv2.resize(img, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA) if ratio < 1 else img


def _skew_angle(gray: np.ndarray) -> float:
    """Sayfanın eğikliği (derece): satırların en keskin ayrıldığı açı."""
    small = _shrink(gray, 800)
    ink = 255 - small
    ink = cv2.subtract(ink, cv2.blur(ink, (31, 31)))  # leke ve zemin tonu etkilemesin
    h, w = ink.shape

    def sharpness(angle):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        rows = cv2.warpAffine(ink, m, (w, h)).sum(axis=1, dtype=np.float64)
        return float(((rows[1:] - rows[:-1]) ** 2).sum())

    best = max(np.arange(-_MAX_SKEW, _MAX_SKEW + 0.1, 1.0), key=sharpness)
    best = max(np.arange(best - 0.8, best + 0.81, 0.2), key=sharpness)
    return float(best) if sharpness(best) > 1.15 * sharpness(0) else 0.0


def _rotate(gray: np.ndarray, angle: float) -> tuple:
    """(döndürülmüş görüntü, eski noktaları yeni yerine taşıyan matris)"""
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += (nw - w) / 2
    m[1, 2] += (nh - h) / 2
    return cv2.warpAffine(gray, m, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=255), m


def _remove_speckles(gray: np.ndarray) -> np.ndarray:
    """Sayfanın her yanına dağılmış benekleri siler; temiz sayfaya dokunmaz."""
    h, w = gray.shape
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 25)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(ink, connectivity=8)
    small = stats[:, cv2.CC_STAT_AREA] <= (max(h, w) / 600) ** 2
    small[0] = False
    # Nokta vuruşlu yazının noktaları da küçüktür, ama yalnızca satırlarda bulunur
    cells = (centers[small] * (32 / w, 32 / h)).astype(int)
    if len(np.unique(cells[:, 0] * 32 + cells[:, 1])) < 0.7 * 32 * 32:
        return gray
    mask = cv2.dilate(small[labels].astype(np.uint8), np.ones((3, 3), np.uint8))
    return np.where(mask > 0, np.uint8(np.median(gray)), gray)


def _remove_rules(gray: np.ndarray) -> np.ndarray:
    """Tablo çizgilerini siler. Çizgi, metin bulucunun satırı parçalara bölmesine yol açar."""
    h, w = gray.shape
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 12)
    length, thick = max(h, w) // 20, max(h, w) // 250
    rules = np.zeros_like(ink)
    for size, grow in (((length, 1), (1, 3)), ((1, length), (3, 1))):
        lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones(size[::-1], np.uint8))
        # Kalın alanlar (siyah şerit, fotoğraf) çizgi değildir
        solid = cv2.morphologyEx(lines, cv2.MORPH_OPEN, np.ones((thick, thick), np.uint8))
        lines[solid > 0] = 0
        rules |= cv2.dilate(lines, np.ones(grow[::-1], np.uint8))
    if not rules.any():
        return gray
    # Çizginin yerine, hemen yanındaki zemin gelir; üstünden geçen harf gövdesi korunur
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((2 * thick + 1, 2 * thick + 1), np.uint8))
    return np.where(rules > 0, paper, gray)


def _merge_fragments(boxes: np.ndarray) -> List[np.ndarray]:
    """Aynı satırda yan yana duran parçaları tek kutuda toplar.

    Metin bulucu bir kodu ortasından bölebilir ("92.815" + "159.01"), aradaki bir iki
    harfi atlayabilir. Parçalar ayrı ayrı okunursa kod bulunamaz. Sütunların arası
    genellikle bir harf yüksekliğinden geniştir, birleşmez.
    """
    rects = sorted([*b.min(axis=0), *b.max(axis=0)] for b in boxes)
    lines: List[list] = []
    for r in rects:
        size = r[3] - r[1]
        for ln in lines:
            ln_size = ln[3] - ln[1]
            overlap = min(ln[3], r[3]) - max(ln[1], r[1])
            gap = r[0] - ln[2]
            similar = max(size, ln_size) < 2.5 * min(size, ln_size)
            if similar and overlap > 0.7 * min(size, ln_size) and gap < 0.9 * max(size, ln_size):
                ln[:] = [min(ln[0], r[0]), min(ln[1], r[1]), max(ln[2], r[2]), max(ln[3], r[3])]
                break
        else:
            lines.append(list(r))
    return [np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32) for x0, y0, x1, y1 in lines]


def _detect(gray: np.ndarray) -> np.ndarray:
    small = _shrink(gray, _DETECT_SIDE)
    boxes, _ = _rapid_engine.text_det(cv2.cvtColor(small, cv2.COLOR_GRAY2BGR))
    if boxes is None or not len(boxes):
        return np.empty((0, 4, 2), np.float32)
    return boxes * np.float32(gray.shape[1] / small.shape[1])


def _find_lines(gray: np.ndarray) -> List[tuple]:
    """Metin satırlarını bulur: [(görüntü, kutular, sayfa kaç çeyrek döndürüldü)].

    Satırları iki yönde olan sayfa (kenarına yan yazı yazılmış çizim) iki kez döner.
    """
    boxes = _detect(gray)
    sides = np.ptp(boxes, axis=1)
    tall, wide = sides[:, 1] > 1.5 * sides[:, 0], sides[:, 0] > 1.5 * sides[:, 1]
    turn = int(np.count_nonzero(tall) > np.count_nonzero(wide))
    if turn:
        # Yan taranmış sayfa: çevrilince satırlar daha eksiksiz bulunur. Ters durursa
        # satır okunurken düzeltilir.
        gray = np.ascontiguousarray(np.rot90(gray))
        boxes = _detect(gray)
        sides = np.ptp(boxes, axis=1)
    # Tek harf ve rakamlar da dardır; en az üç dört karakterlik yan yazılar ayrılır
    across = sides[:, 1] > 2.5 * sides[:, 0]
    views = [(gray, _merge_fragments(boxes[~across]), turn)]
    if across.any():
        width = gray.shape[1]
        turned = np.ascontiguousarray(np.rot90(gray))
        # Yan yazıların çevrilmiş görüntüdeki yeri: (x, y) → (y, genişlik - x)
        places = [(b[:, 1].min(), width - b[:, 0].max(), b[:, 1].max(), width - b[:, 0].min()) for b in boxes[across]]
        found = [b for b in _detect(turned)
                 if np.ptp(b[:, 0]) > np.ptp(b[:, 1])
                 and any(_boxes_overlap((*b.min(axis=0), *b.max(axis=0)), p) for p in places)]
        if found:
            views.append((turned, _merge_fragments(np.array(found)), turn + 1))
    return views


def _read_lines(gray: np.ndarray, boxes: List[np.ndarray]) -> tuple:
    """Kutulardaki satırları okur: ([(metin, güven)], sayfa ters mi)."""
    if not boxes:
        return [], False
    crops = _rapid_engine.get_crop_img_list(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), boxes)
    _, angles, _ = _rapid_engine.text_cls(list(crops))
    flipped = sum(label == "180" for label, _ in angles) > len(angles) / 2

    def turn(img):
        return np.ascontiguousarray(np.rot90(img, 2))

    # Kısa satırların yönü tek başına yanlış anlaşılabilir, sayfanın yönü esas alınır.
    # Sayfaya uymadığı kesin görünen satırlar öbür yönde de okunur.
    odd = [i for i, (label, score) in enumerate(angles) if (label == "180") != flipped and float(score) > 0.9]
    images = [turn(c) for c in crops] if flipped else crops
    texts = _rapid_engine.text_rec(images + [turn(images[i]) for i in odd])[0]
    for i, other in zip(odd, texts[len(crops):]):
        if float(other[1]) > float(texts[i][1]) + 0.1:
            texts[i] = (str(other[0]), other[1])  # satıra göre ters okundu, harf yerleri kullanılamaz
    return texts[:len(crops)], flipped


def _read_crop(crop: np.ndarray) -> Optional[str]:
    """Düz duran tek satırlık görüntüyü okur."""
    text, score = _rapid_engine.text_rec([cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)])[0][0]
    _set_places(text, crop.shape[1], crop.shape[0])
    return text if text and float(score) >= 0.5 else None


def _find_frames(gray: np.ndarray) -> List[tuple]:
    """İçinde bir karakter duran küçük çerçeveler: [(x0, y0, x1, y1, çerçeve maskesi)].

    Konteyner numarasının son rakamı çoğu belgede böyle basılır; metin bulucu onu atlar.
    """
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 12)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    side = max(gray.shape)
    w, h, area = stats[:, 2], stats[:, 3], stats[:, 4]
    fits = (h > side / 120) & (h < side / 25) & (w > 0.6 * h) & (w < 1.6 * h) & (area < 0.5 * w * h)
    frames = []
    for i in np.flatnonzero(fits):
        x, y, w, h = (int(v) for v in stats[i, :4])
        mask = labels[y:y + h, x:x + w] == i
        t = h // 6 + 1
        edges = (mask[:t].any(0), mask[-t:].any(0), mask[:, :t].any(1), mask[:, -t:].any(1))
        inner = (slice(h // 5, h - h // 5), slice(w // 5, w - w // 5))
        # Dört kenarı da düz, içi kendisine değmeyen bir karakterle dolu
        if min(e.mean() for e in edges) > 0.9 and not mask[inner].any() and ink[y:y + h, x:x + w][inner].any():
            frames.append((x, y, x + w, y + h, mask))
    return frames


def _read_framed(gray: np.ndarray, items: List[dict]) -> None:
    """Satırın hemen ardındaki çerçeveli karakteri satırla birlikte okur, sonucu "framed"e yazar."""
    frames = _find_frames(gray) if items else []
    for fx0, fy0, fx1, fy1, mask in frames:
        for it in items:
            x0, y0, x1, y1 = it["box"]
            size = y1 - y0
            gap = fx0 - x1
            if abs((fy0 + fy1) / 2 - it["cy"]) > 0.4 * size or not -1.2 * size < gap < 1.2 * size:
                continue
            top, bottom = int(max(min(y0, fy0), 0)), int(max(y1, fy1))
            clean = gray[top:bottom, :fx1].copy()
            frame = np.zeros(clean.shape, np.uint8)
            frame[fy0 - top:fy1 - top, fx0:fx1] = mask
            paper = np.uint8(np.median(clean[:, int(max(x0, 0)):]))
            clean[cv2.dilate(frame, np.ones((5, 5), np.uint8)) > 0] = paper
            line, char = clean[:, int(max(x0, 0)):int(min(x1, fx0))], clean[:, fx0:fx1]
            # Karakter satıra yakın durursa daha güvenli okunur; aradaki boşlukla da denenir
            ink = np.flatnonzero((char < paper - 0.3 * (paper - float(char.min()))).any(axis=0))
            tight = np.hstack([line, char[:, max(ink[0] - 3, 0):ink[-1] + 4],
                               np.full((len(clean), 8), paper, np.uint8)]) if len(ink) else None
            for crop in (clean[:, int(max(x0, 0)):], tight):
                text = _read_crop(np.ascontiguousarray(crop)) if crop is not None else None
                if text:
                    text.box = (x0, min(y0, fy0), fx1, max(y1, fy1))
                    it.setdefault("framed", []).append(text)
            break


def _deblur(gray: np.ndarray) -> np.ndarray:
    """Bulanık sayfayı netleştirir (Wiener süzgeci); net sayfaya dokunmaz."""
    low, high = np.percentile(gray, (1, 95))
    edges = np.percentile(np.abs(cv2.Laplacian(gray, cv2.CV_32F)), 99.5)
    if edges >= _BLUR_LIMIT * max(high - low, 1):
        return gray
    h, w = gray.shape
    pad = 16  # kenarlarda oluşan çizgiler sayfanın dışında kalsın
    img = cv2.copyMakeBorder(gray, pad, pad + h % 2, pad, pad + w % 2, cv2.BORDER_REPLICATE).astype(np.float32)
    fy, fx = np.fft.fftfreq(img.shape[0])[:, None], np.fft.rfftfreq(img.shape[1])[None]
    blur = np.exp(-2 * (np.pi * 2.5) ** 2 * (fx ** 2 + fy ** 2)).astype(np.float32)  # sigma 2,5 piksel
    sharp = np.fft.irfft2(np.fft.rfft2(img) * (blur / (blur ** 2 + 0.01)), s=img.shape)
    return np.clip(sharp[pad:pad + h, pad:pad + w], 0, 255).astype(np.uint8)


def _straighten(gray: np.ndarray) -> tuple:
    """(düzeltilmiş görüntü, düzeltilmiş noktaları gelen görüntüye geri taşıyan 3x3 matris)"""
    angle, back = _skew_angle(gray), np.eye(3)
    if angle:
        gray, m = _rotate(gray, angle)
        back[:2] = cv2.invertAffineTransform(m)
    return _remove_rules(_remove_speckles(gray)), back


def _unturn(shape: tuple, turn: int) -> np.ndarray:
    """np.rot90(görüntü, turn) üstündeki noktaları görüntünün kendisine geri taşıyan 3x3 matris."""
    h, w = shape[:2]
    return np.float64({
        0: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        1: [[0, -1, w], [1, 0, 0], [0, 0, 1]],
        2: [[-1, 0, w], [0, -1, h], [0, 0, 1]],
        3: [[0, 1, 0], [-1, 0, h], [0, 0, 1]],
    }[turn % 4])


def _is_near(text: str, term: str, limit: int) -> bool:
    """Terim, metnin bir parçasından en çok limit karakter farklı mı?"""
    # limit + 1 parçadan en az biri bozulmamış olmalı; uzak satırlar uzun hesap yapılmadan elenir
    n = limit + 1
    cuts = [len(term) * i // n for i in range(n + 1)]
    return any(term[a:b] in text for a, b in zip(cuts, cuts[1:])) and _edit_distance(text, term) <= limit


def _edit_distance(a: str, b: str) -> int:
    """b'nin, a'nın içindeki en benzer parçaya uzaklığı (ekleme, silme, değiştirme)."""
    row = [0] * (len(a) + 1)
    for i, cb in enumerate(b, 1):
        prev, row[0] = row[0], i
        for j, ca in enumerate(a, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return min(row)


def _reread(gray: np.ndarray, items: List[dict]) -> None:
    """Okunması zor satırları birkaç farklı işlemle yeniden okur, sonuçları "alts"a yazar."""
    gray, _ = _straighten(gray)
    for turn in {it["turn"] for it in items}:
        _reread_view(np.rot90(gray, turn), [it for it in items if it["turn"] == turn])


def _reread_view(gray: np.ndarray, items: List[dict]) -> None:
    h, w = gray.shape
    for it in items:
        x0, y0, x1, y1 = it["box"]
        size = min(x1 - x0, y1 - y0)
        pad = 0.1 * size
        x0, y0, x1, y1 = max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, w - 1), min(y1 + pad, h - 1)
        crop = gray[int(y0):int(y1) + 1, int(x0):int(x1) + 1]
        lo, hi = np.percentile(crop, (1, 90))
        contrast = np.clip((crop - lo) * (255.0 / max(hi - lo, 1)), 0, 255).astype(np.uint8)
        k = max(int(size / 12), 1) | 1
        variants = [
            crop,
            contrast,
            cv2.GaussianBlur(contrast, (0, 0), size / 25),  # kopuk noktaları birleştirir
            cv2.medianBlur(contrast, max(k, 3)),            # benekleri siler
            cv2.erode(contrast, np.ones((k, k), np.uint8)),  # silik çizgileri kalınlaştırır
        ]
        it["alts"] = [text for text in map(_read_crop, map(np.ascontiguousarray, variants)) if text]


def _read_items(gray: np.ndarray, boxes: List[np.ndarray], turn: int) -> List[dict]:
    texts, flipped = _read_lines(gray, boxes)
    if flipped:
        # Satırların sırası da doğru olsun: sayfa ve kutular düz duruma çevrilir
        turn += 2
        gray = np.ascontiguousarray(np.rot90(gray, 2))
        corner = np.float32([gray.shape[1], gray.shape[0]])
        boxes = [corner - np.roll(b, 2, axis=0) for b in boxes]
    items = []
    for box, (text, score) in zip(boxes, texts):
        if text and float(score) >= 0.5:
            x0, y0, x1, y1 = (float(v) for v in (*box[0], *box[2]))
            _set_places(text, x1 - x0, y1 - y0)
            items.append({"text": text, "cx": (x0 + x1) / 2, "cy": (y0 + y1) / 2,
                          "box": (x0, y0, x1, y1), "turn": turn})
    _read_framed(gray, items)
    return items


def _to_page(shape: tuple) -> np.ndarray:
    """Piksel → sayfadaki yer (0 ile 1 arasında)."""
    return np.diag([1 / shape[1], 1 / shape[0], 1.0])


def _ocr_rapid_items(gray: np.ndarray) -> List[dict]:
    """RapidOCR ile okur. Her satır için metin, kutu ve kutunun ait olduğu dönüş (turn) döner."""
    try:
        straight, back = _straighten(_deblur(gray))
        items = [it for view in _find_lines(straight) for it in _read_items(*view)]
        for turn in {it["turn"] for it in items}:
            to_page = _to_page(gray.shape) @ back @ _unturn(straight.shape, turn)
            for it in items:
                if it["turn"] == turn:
                    it["to_page"] = to_page
        return items
    except Exception as e:
        log.warning(f"RapidOCR hatası: {e}")
        return []


def render_for_ocr(page) -> np.ndarray:
    """Sayfanın OCR için gri resmi (FITZ_LOCK altında çağrılır)."""
    return _render_page(page).copy()


def read_text_lines(gray: np.ndarray, lang: str = "en") -> Optional[List[tuple]]:
    """render_for_ocr resmini aramanın okuduğu gibi okur: [(metin, dört köşe)].

    Köşeler sayfanın göründüğü halde 0 ile 1 arasındadır (sol üst, sağ üst, sağ alt, sol alt;
    yazı yönüne göre). Bu dilde arama RapidOCR kullanmıyorsa ya da hiçbir şey okunamadıysa None.
    """
    if not _RAPID_OK or (_TESSERACT_OK and lang in _TESS_FIRST):
        return None
    lines = []
    for item in _ocr_rapid_items(gray):
        x0, y0, x1, y1 = item["box"]
        corners = (item["to_page"] @ np.float64([[x0, x1, x1, x0], [y0, y0, y1, y1], [1, 1, 1, 1]]))[:2].T
        lines.append((str(item["text"]), [(float(x), float(y)) for x, y in corners]))
    return lines or None


def _ocr_tess(gray: np.ndarray, lang: str = "eng") -> List[dict]:
    """Tesseract yedeği — kontrast ve keskinleştirme uygular, satırları kelime yerleriyle verir."""
    if not _TESSERACT_OK:
        return []
    try:
        img = Image.fromarray(gray)
        img = ImageEnhance.Contrast(img).enhance(2.2)
        img = img.filter(ImageFilter.SHARPEN)
        data = pytesseract.image_to_data(
            img, lang=lang, config="--oem 1 --psm 3", timeout=_OCR_PAGE_TIMEOUT,
            output_type=pytesseract.Output.DICT,
        )
    except RuntimeError:
        log.warning("Sayfa OCR timeout — atlandı.")
        return []
    except Exception as e:
        log.debug(f"Tesseract hatası: {e}")
        return []
    words = [
        (x, y, x + w, y + h, text, (block, par), line)
        for x, y, w, h, text, block, par, line in zip(*(data[k] for k in (
            "left", "top", "width", "height", "text", "block_num", "par_num", "line_num")))
    ]
    return _items_from_words(words, _to_page(gray.shape))


def _ocr_page_items(gray: np.ndarray, lang: str = "en") -> List[dict]:
    """Birincil RapidOCR (konumlu), başarısız/yoksa Tesseract yedeği."""
    if _RAPID_OK and not (_TESSERACT_OK and lang in _TESS_FIRST):
        items = _ocr_rapid_items(gray)
        if items:
            return items
    return _ocr_tess(gray, TESS_LANGS.get(lang, "eng"))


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
    m = page.rotation_matrix
    turned = np.float64([[m.a, m.c, m.e], [m.b, m.d, m.f], [0, 0, 1]])
    return _items_from_words(words, _to_page((page.rect.height, page.rect.width)) @ turned)


def _items_from_words(words: list, to_page: np.ndarray) -> List[dict]:
    """(x0, y0, x1, y1, kelime, blok, satır, …) listesini satır öğelerine çevirir."""
    lines: Dict[tuple, list] = {}
    for w in words:
        if str(w[4]).strip():
            lines.setdefault((w[5], w[6]), []).append((str(w[4]), tuple(w[:4])))
    out: List[dict] = []
    for ws in lines.values():
        x0, y0, x1, y1 = _union([box for _, box in ws])
        out.append({
            "text": " ".join(word for word, _ in ws), "words": ws,
            "cx": (x0 + x1) / 2, "cy": (y0 + y1) / 2, "box": (x0, y0, x1, y1), "to_page": to_page,
        })
    return out


def _union(boxes: list) -> tuple:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def _looks_garbled(text: str) -> bool:
    """Metin katmanı anlamsız görünüyor mu? Kesin değildir, _layer_matches ile doğrulanır."""
    broken = sum(1 for c in text if c == "\ufffd" or "\ue000" <= c <= "\uf8ff" or (c < " " and c not in "\t\n\r"))
    if broken > 0.03 * len(text):
        return True
    letters = re.findall("[A-Za-z]", text)
    if len(letters) < 80:
        return False
    vowels = sum(c in "aeiouyAEIOUY" for c in letters) / len(letters)
    return not 0.2 < vowels < 0.65


def _layer_matches(layer: str, ocr_items: List[dict]) -> bool:
    """Metin katmanındaki kelimeler sayfada gerçekten görünüyor mu?"""
    seen = _normalize(" ".join(it["text"] for it in ocr_items))
    words = {w for w in (_normalize(w) for w in layer.split()) if len(w) >= 4}
    if len(seen) < 20 or not words:
        return True  # karşılaştıracak bir şey yok, katmana güven
    return sum(w in seen for w in words) >= 0.3 * len(words)


def text_layer_garbled(page, lang: str = "en") -> bool:
    """Sayfa düzgün görünüyor ama metin katmanı bozuk mu? (Eksik ya da yanlış karakter tablosu.)

    Kopyalanan metin "&XVWRPHU" gibi çıkar; böyle sayfada metin katmanında arama sonuç vermez.
    """
    text = page.get_text()
    if not _OCR_OK or not _looks_garbled(text):
        return False
    return not _layer_matches(text, _ocr_page_items(_render_page(page), lang))


# ── Token eşleştirme ──────────────────────────────────────────────────────────

def _spans(term: str, line: str) -> List[tuple]:
    """Terimin satırdaki geçişleri: [(ilk harfin sırası, son harfin sırası + 1)]."""
    chars = [(c, i) for i, raw in enumerate(line) for c in _normalize(raw) if c.isalnum()]
    text, wanted = "".join(c for c, _ in chars), "".join(c for c in term if c.isalnum())
    spans, at = [], text.find(wanted) if wanted else -1
    while at >= 0:
        start, end = chars[at][1], chars[at + len(wanted) - 1][1] + 1
        ok = term in _normalize(line[start:end])
        if ok:
            spans.append((start, end))
        at = text.find(wanted, at + (len(wanted) if ok else 1))
    return spans


def _span_box(item: dict, line: str, span: Optional[tuple]) -> Optional[tuple]:
    """Satırın bir parçasının kutusu. Harflerin yeri bilinmiyorsa satırın kutusu."""
    box = getattr(line, "box", None) or item.get("box")
    if not box or not span:
        return box
    if "words" in item:
        boxes, at = [], 0
        for word, (x0, y0, x1, y1) in item["words"]:
            first, last = max(span[0] - at, 0), min(span[1] - at, len(word))
            if first < last:
                # Yatay kelimenin yalnızca bir bölümü aranıyorsa harf sayısıyla orantılı kısmı alınır
                step = (x1 - x0) / len(word) if x1 - x0 > y1 - y0 else 0
                boxes.append((x0 + first * step, y0, x1 - (len(word) - last) * step, y1))
            at += len(word) + 1
        return _union(boxes) if boxes else box
    pos = getattr(line, "pos", None)
    if not pos or len(pos) != len(line):
        return box
    # Sınır, komşu harfle aradaki orta noktadır; boşluk varsa en çok yarım harf boyu taşar
    x0, y0, x1, y1 = box
    reach = 0.45 * (y1 - y0) / max(x1 - x0, 1)
    left, right = pos[span[0]], pos[span[1] - 1]
    left = max(left - reach, (left + pos[span[0] - 1]) / 2 if span[0] else 0)
    right = min(right + reach, (right + pos[span[1]]) / 2 if span[1] < len(pos) else 1)
    return (x0 + left * (x1 - x0), y0, x0 + right * (x1 - x0), y1)


def _place(box: Optional[tuple], to_page: Optional[np.ndarray]) -> Optional[List[float]]:
    """Kutunun, sayfanın göründüğü haldeki dört köşesi: [x, y] × 4, sayfanın eni ve boyu 1 sayılarak."""
    if not box or to_page is None:
        return None
    x0, y0, x1, y1 = box
    corners = (to_page @ np.float64([[x0, x1, x1, x0], [y0, y0, y1, y1], [1, 1, 1, 1]]))[:2].T
    return [round(float(v), 4) for v in np.clip(corners, 0, 1).ravel()]


def _outvoted(term: str, readings: List[str]) -> bool:
    """Aynı satırın okumalarında, terime benzeyen başka bir kod en az terim kadar çok mu çıktı?

    Silik bir satır farklı işlemlerle birkaç kez okunur. "65" basılı yerde okumalardan biri "66"
    verirse, 66 araması bunu bulmuş saymamalı: çoğunluğun okuduğu kod geçerlidir.
    """
    votes = sum(term in text for text in readings)
    rivals: dict = {}
    for text in readings:
        if term in text or len(text) < len(term):
            continue
        windows = (text[i:i + len(term)] for i in range(len(text) - len(term) + 1))
        diff, rival = min((sum(a != b for a, b in zip(w, term)), w) for w in windows)
        if diff <= 2:
            rivals[rival] = rivals.get(rival, 0) + 1
    return max(rivals.values(), default=0) >= votes


def _find_all_matches(aranan_norm: str, items: List[dict], norm: Callable[[str], str] = _normalize) -> List[dict]:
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
        cnt = norm(line).count(aranan_norm) if aranan_norm else 0
        if cnt <= 0:
            # İkinci okumalardan biri kodu görmüşse onu kullan
            line = next((a for a in it.get("framed", ()) if aranan_norm in norm(a)), "")
            if not line:
                line = next((a for a in it.get("alts", ()) if aranan_norm in norm(a)), "")
                if line and _outvoted(aranan_norm, [norm(a) for a in (it["text"], *it["alts"])]):
                    line = ""
            cnt = 1 if line else 0
        if cnt <= 0:
            continue
        # Kodu içeren temiz token'ları temsilci olarak topla
        rep_tokens = [tok for tok in line.split()
                      if len(tok) >= 3 and aranan_norm in norm(tok)]
        spans = _spans(aranan_norm, line)
        for i in range(cnt):
            found.append({
                "rep": rep_tokens[i] if i < len(rep_tokens) else line.strip()[:80],
                "cx": it.get("cx"), "cy": it.get("cy"), "box": it.get("box"), "line": id(it),
                "turn": it.get("turn"),
                "place": _place(_span_box(it, line, spans[i] if i < len(spans) else None), it.get("to_page")),
            })
    return found


def _next_item(item: dict, items: List[dict], below: bool) -> Optional[dict]:
    """Aynı satırda sağdaki ya da hemen alttaki en yakın öğe."""
    ax0, ay0, ax1, ay1 = item["box"]
    size = ay1 - ay0
    best, best_gap = None, 0.0
    for it in items:
        if it is item or not it.get("box") or it.get("turn") != item.get("turn"):
            continue
        x0, y0, x1, y1 = it["box"]
        down = (y0 + y1 - ay0 - ay1) / 2
        if below:
            gap, near = down, abs(x0 - ax0) < size and 0.4 * size < down < 1.6 * size
        else:
            gap = x0 - ax1
            near = abs(down) < 0.4 * size and -0.3 * size < gap < 6 * size
        if near and (best is None or gap < best_gap):
            best, best_gap = it, gap
    return best


def _find_split_matches(kod: str, items: List[dict], norm: Callable[[str], str] = _normalize) -> List[dict]:
    """Parçaları ayrı sütunda ya da alt alta yazılmış kodları bulur (ABCU | 1234567).

    Yalnızca harf-rakam sınırından ya da son rakamdan bölünmüş kodlara bakılır; ilgisiz iki hücre birleşip
    yanlış sonuç vermesin diye harfler tek başına bir kelime, rakamlar da hemen komşusu olmalı.
    """
    parts = re.fullmatch(r"([A-Z]{2,})([0-9]{4,})", re.sub(r"[^A-Z0-9]", "", _normalize(kod, fold=False)))
    if not parts:
        return []
    letters, digits = _normalize(parts[1]), parts[2]
    found = []

    def add(a, b, rep):
        box = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
        found.append({"rep": rep[:80], "cx": (box[0] + box[2]) / 2, "cy": (box[1] + box[3]) / 2, "box": box,
                      "turn": turn, "place": _place(box, it.get("to_page"))})

    for it in items:
        turn = it.get("turn")
        words = it.get("text", "").split()
        if not it.get("box") or not words:
            continue
        if norm(it["text"]).endswith(letters + digits[:-1]):
            # Son rakam ayrı yazılmış: "ABCU 123456 [7]"
            other = _next_item(it, items, below=False)
            close = other and other["box"][0] - it["box"][2] < 1.5 * (it["box"][3] - it["box"][1])
            if close and other["text"].strip(" []()|") == digits[-1]:
                add(it["box"], other["box"], f"{it['text'].strip()} {digits[-1]}")
            continue
        if norm(words[-1]).strip(".:-") != letters:
            continue
        for below in (False, True):
            other = _next_item(it, items, below)
            if other is None:
                continue
            texts = [other["text"], *other.get("framed", ()), *other.get("alts", ())]
            text = next((t for t in texts if norm(t).startswith(digits)
                         and sum(c.isdigit() for c in t[:len(digits) + 2]) > len(digits) / 2), None)
            if text is None:
                continue
            add(it["box"], other["box"], f"{words[-1]} {text.strip()}")
            break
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

def _reread_near_misses(pdf_bytes: bytes, page_idx: int, items: List[dict], terms: List[str]) -> None:
    """Aranan koda bir iki karakter uzak satırları daha dikkatli okur (yalnızca OCR sayfaları)."""
    near, seen = [], set()
    texts = [_normalize(it["text"]) for it in items]
    everything = "\n".join(texts)
    # Doğru okunan kodlar aradan çıkarılır; listedeki benzer kodlar yüzünden yeniden okunmasınlar
    known = sorted((t for t in set(terms) if len(t) >= 5 and t in everything), key=len, reverse=True)
    for term in known:
        texts = [text.replace(term, "\n") for text in texts]
    for term in terms:
        if len(term) < 5 or term in everything:
            continue
        limit = 1 if len(term) < 7 else 2
        for it, text in zip(items, texts):
            if "turn" in it and "alts" not in it and id(it) not in seen and _is_near(text, term, limit):
                near.append(it)
                seen.add(id(it))
    if not near:
        return
    try:
        with FITZ_LOCK:
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            image = _render_page(doc[page_idx]).copy()
            doc.close()
        _reread(image, near[:_MAX_REREAD])
    except Exception as ex:
        log.warning(f"Sayfa {page_idx + 1} ikinci okuma hatası: {ex}")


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
            # Zengin metin katmanı varsa dijital sayfadır, OCR atlanır. Katman bozuk
            # görünüyorsa sayfa yine okunur ve hangisinin doğru olduğuna bakılır.
            layer = page.get_text()
            rich = sum(len(it["text"]) for it in items) >= _TEXT_LAYER_THRESHOLD
            if _OCR_OK and (not rich or _looks_garbled(layer)):
                try:
                    image = _render_page(page).copy()
                except Exception as ex:
                    log.debug(f"Sayfa {page_num} render hatası: {ex}")
            doc.close()
        if image is not None:
            try:
                read = _ocr_page_items(image, lang)
                if not rich or not _layer_matches(layer, read):
                    items = read
            except Exception as ex:
                log.debug(f"Sayfa {page_num} OCR hatası: {ex}")
        _cache_put(cache_key, items)

    _reread_near_misses(pdf_bytes, page_idx, items, list(norm_terms.values()))

    # Eşleşme kontrolü — her kodun TÜM geçişlerini topla, AYNI satırdaki çift
    # tespitleri (RapidOCR'ın üst üste binen kutuları) konuma göre ayıkla.
    matches = []
    read: Dict[str, str] = {}

    def norm(text: str) -> str:
        if text not in read:
            read[text] = _normalize(text)
        return read[text]

    for kod in aranan_kodlar:
        norm_kod = norm_terms.get(kod, "")
        if not norm_kod:
            continue
        kept = []
        for o in _find_all_matches(norm_kod, items, norm) + _find_split_matches(kod, items, norm):
            box = o.get("box")
            # Aynı sayfada bu koda ait önceki bir geçişle kutusu örtüşüyorsa (aynı yer)
            # atla → çift/iç içe kutu sayımı önlenir; farklı yerdeki gerçek tekrarlar korunur.
            # Aynı satırda iki kez yazılmış kod iki geçiştir.
            if box is not None and any(_boxes_overlap(box, k.get("box")) for k in kept
                                       if k["turn"] == o["turn"] and ("line" not in o or k.get("line") != o["line"])):
                continue
            kept.append(o)
            matches.append((kod, o["rep"], o["place"]))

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
         "sonuclar": {"KOD": [{"sayfa": N, "bulunan": str, "yer": [x, y] × 4 ya da None}]}}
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
                for kod, bulunan, yer in matches:
                    sonuclar[kod].append({"sayfa": page_num, "bulunan": bulunan, "yer": yer})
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
