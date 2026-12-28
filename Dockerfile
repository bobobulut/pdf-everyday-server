# ── Stage 1: Build ───────────────────────────────────────────────
FROM python:3.11-slim

# System dependencies:
#   tesseract-ocr*        : yedek OCR motoru + dil paketleri
#   libgl1 / libglib2.0-0 : PyMuPDF + OpenCV (RapidOCR) runtime
#   libsm6/libxext6/libxrender1 : OpenCV (RapidOCR) ek runtime kütüphaneleri
#   libreoffice-*         : Office → PDF dönüşümleri (word/excel/powerpoint)
#                           headless soffice ile; gereksiz GUI/java paketleri
#                           hariç tutulur (imaj boyutunu sınırlamak için)
#   fonts-dejavu/-liberation : Office belgelerinde tutarlı font render'ı
#   fonts-crosextra-*      : Calibri ve Cambria ile aynı genişlikte yazı tipleri (fonts.conf)
#   fonts-noto-cjk         : Japonca, Çince ve Korece Office belgeleri
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-tur \
    tesseract-ocr-eng \
    tesseract-ocr-deu \
    tesseract-ocr-fra \
    tesseract-ocr-spa \
    tesseract-ocr-por \
    tesseract-ocr-ita \
    tesseract-ocr-ind \
    tesseract-ocr-jpn \
    tesseract-ocr-kor \
    tesseract-ocr-chi-sim \
    tesseract-ocr-chi-tra \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libreoffice-writer-nogui \
    libreoffice-calc-nogui \
    libreoffice-impress-nogui \
    fonts-dejavu \
    fonts-liberation \
    fonts-crosextra-carlito \
    fonts-crosextra-caladea \
    fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Python bağımlılıklarını önbelleğe al
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Proje dosyalarını kopyala
COPY main.py ocr_engine.py fonts.conf LICENSE ./

EXPOSE 8000

# Cloud Run $PORT değişkeni inject eder; yoksa 8000 kullan.
# Hypercorn: HTTP/1.1 yanında h2c (şifresiz HTTP/2) de konuşur. Cloud Run'ın 32 MB
# yükleme sınırı yalnızca HTTP/2 açıkken kalkar, 50 MB dosyalar için bu gerekli.
CMD ["sh", "-c", "exec hypercorn main:app --bind 0.0.0.0:${PORT:-8000} --access-logfile -"]
