# PDF Everyday sunucusu

[pdfeveryday.com](https://www.pdfeveryday.com) sitesindeki PDF araçlarını çalıştıran sunucu (FastAPI, PyMuPDF, RapidOCR/Tesseract, LibreOffice).

Site sayfaları bu depoda değildir; ayrı yayınlanır ve bu sunucuyu HTTP üzerinden çağırır.

## Çalıştırma

```sh
docker build -t pdf-everyday-server .
docker run -p 8000:8000 -e ALLOWED_ORIGIN_REGEX='http://localhost:.*' pdf-everyday-server
```

Araçların listesi: <http://localhost:8000/docs>

## Lisans

GNU Affero General Public License v3.0, bkz. [LICENSE](LICENSE).
