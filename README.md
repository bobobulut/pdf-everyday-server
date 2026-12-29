# PDF Everyday server

The server behind the PDF tools at [pdfeveryday.com](https://www.pdfeveryday.com): one FastAPI app that searches, converts and edits PDF files. It is built on PyMuPDF, RapidOCR, Tesseract and LibreOffice.

The part that took the most work is **searching scanned PDFs for codes**. You type a part, container or invoice number and get the pages where it is printed, even when the page is a tilted, stained or faint scan, and even when the paper prints the code with dots, dashes or spaces that you leave out.

![The sample scan with the found code marked](docs/sample-result.jpg)

*`examples/sample-scan.pdf`, a made-up delivery note. Searched for `4817250936KMT`; the page prints `4.817.250.936 KMT`. The two look-alike codes on the same page are not matched.*

## Run it

```sh
docker build -t pdf-everyday-server .
docker run -p 8000:8000 pdf-everyday-server
```

All endpoints with their form fields are listed at <http://localhost:8000/docs>.

To call the server from a web page on another origin, set `ALLOWED_ORIGIN_REGEX`, for example `-e ALLOWED_ORIGIN_REGEX='http://localhost:.*'`.

## Search a scan

```sh
curl -N -F "pdf=@examples/sample-scan.pdf" -F "kodlar=4817250936KMT" http://localhost:8000/ara
```

The answer is a stream of server-sent events: `found` for each hit as pages are read, `progress` per page, then one `result`:

```json
{"dosya_adi": "sample-scan.pdf", "toplam_sayfa": 1, "ocr_aktif": true,
 "sonuclar": {"4817250936KMT": [{"sayfa": 1, "bulunan": "4.817.250.936 KMT",
   "yer": [0.1347, 0.5666, 0.4074, 0.5579, 0.4088, 0.5791, 0.1361, 0.5879]}]},
 "sira": ["4817250936KMT"]}
```

- `kodlar`: the search terms. On one line, spaces separate terms; with several lines, each line is one term.
- `sayfa` is the page, `bulunan` the text as printed, `yer` the four corners of the hit as fractions of the page width and height.
- `lang` (optional, default `en`) chooses the script the OCR reads.
- `POST /tools/mark-pdf` returns a copy of the file with the hits marked.

Field names are Turkish because the project started that way: `ara` = search, `kodlar` = codes, `sayfa` = page, `bulunan` = found, `yer` = position.

### How the search reads a page

- Pages with a usable text layer are searched directly. Pages without one, or with a garbled one, are rendered and read with OCR.
- Before reading, the page is straightened (tilt up to about 28 degrees), ruled lines and speckles are removed and blurred pages are sharpened.
- Pieces of one printed line are joined before matching, so a code split by a table line, a boxed check digit or a column gap is still one code.
- Punctuation and spaces inside codes are ignored on both sides of the comparison.
- A hit that shows up only in a second, corrective reading counts only if it was read more often than any similar code at that spot. This keeps look-alike digits from producing matches.

### What it does not read

- Heavy blur, glare, and digits covered by ink.
- Very small print (around 6 pt) on rough copies can swap look-alike characters, so check a hit against the page when the copy is poor.
- Handwriting has not been tested.
- Japanese, Korean and Traditional Chinese go through Tesseract and do not get the line and tilt corrections.

## Other endpoints

| Area | Endpoints under `/tools/` |
|---|---|
| Pages | `merge`, `split`, `split-ranges`, `organize`, `rotate`, `crop`, `page-numbers`, `watermark` |
| Convert to PDF | `office-to-pdf`, `images-to-pdf`, `html-to-pdf`, `text-to-pdf`, `epub-to-pdf`, `email-to-pdf` |
| Convert from PDF | `pdf-to-word`, `pdf-to-pptx`, `pdf-to-images`, `pdf-to-html`, `extract-text`, `extract-images` |
| Scans | `ocr-pdf`, `mark-pdf` |
| Size and repair | `compress`, `grayscale`, `repair` |
| Security | `protect`, `unlock`, `redact-pdf`, `sign-pdf` |
| Other | `compare-pdf`, `qr` |

`GET /ocr-engine` reports which OCR engines are available.

Uploaded files are processed in memory or in a temporary folder and are not kept. Text recognised for a search stays in memory for about 10 minutes so that a second search in the same file is fast.

## Licence

GNU Affero General Public License v3.0, see [LICENSE](LICENSE). PyMuPDF is AGPL, and this server is published under the same licence. If you run a changed version as a network service, the AGPL asks you to offer its source to your users.
