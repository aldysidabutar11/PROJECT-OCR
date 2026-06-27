# PDF to CSV — Auto Detect (Text-based / Scan OCR)

Tool untuk mengubah file PDF menjadi CSV secara otomatis. Script akan:

1. **Mencoba extract teks langsung** dari PDF (untuk PDF text-based / digital) menggunakan `pdfplumber`.
2. Jika teks tidak cukup, **beralih ke OCR** (untuk PDF hasil scan) menggunakan `PaddleOCR`, dengan rekonstruksi tabel berbasis posisi (clustering baris & kolom).

Hasil disimpan sebagai `<nama_file>_hasil.csv` di folder yang sama dengan PDF input.

## Requirement

- Python 3.11
- Dependency Python (lihat `requirements.txt`):
  ```bash
  pip install -r requirements.txt
  ```
- **Poppler** (untuk `pdf2image` saat mode OCR) — binary tidak disertakan di repo ini.
  - Download Poppler untuk Windows: https://github.com/oschwartz10612/poppler-windows/releases
  - Extract, lalu sesuaikan variabel `POPPLER_PATH` di dalam `ocr_pdf_to_csv.py`:
    ```python
    POPPLER_PATH = r"D:\path\ke\poppler\Library\bin"
    ```

## Cara Pakai

```bash
python ocr_pdf_to_csv.py
```

Lalu masukkan path file PDF saat diminta. Contoh:

```
  Masukkan path file PDF: Data_Sample.pdf
```

## Konfigurasi

Beberapa parameter di bagian atas `ocr_pdf_to_csv.py`:

| Variabel | Default | Keterangan |
|----------|---------|------------|
| `DPI` | `300` | Resolusi render halaman ke gambar untuk OCR |
| `BAHASA` | `"en"` | Bahasa OCR PaddleOCR |
| `ROW_THRESHOLD` | `15` | Toleransi jarak vertikal untuk pengelompokan baris |
| `COL_THRESHOLD` | `40` | Toleransi jarak horizontal untuk pengelompokan kolom |
| `POPPLER_PATH` | path lokal | Lokasi folder `bin` Poppler |

## Struktur File

```
.
├── ocr_pdf_to_csv.py     # Script utama
├── requirements.txt      # Dependency Python
├── README.md
└── .gitignore
```

## Catatan

- Folder `poppler-*` di-ignore dari Git (binary besar). Download terpisah seperti dijelaskan di atas.
- File output `*_hasil.csv` dan file temporary `_temp_ocr_*.png` juga di-ignore.
