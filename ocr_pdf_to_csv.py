# PDF to CSV - Auto detect text-based / scan
# Cara pakai: python ocr_pdf_to_csv.py

import re
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import pdfplumber
from pdf2image import convert_from_path

DPI = 300
BAHASA = "en"
ROW_THRESHOLD = 15
COL_THRESHOLD = 40
POPPLER_PATH = r"D:\Aldy\Project - OCR\poppler-25.12.0\Library\bin"
ocr_engine = None


def proses_pdf(pdf_path):
    print("  Tahap 1: Mencoba extract teks langsung...")
    all_rows = extract_text_based(pdf_path)
    if len(all_rows) > 3:
        print("  -> Berhasil! " + str(len(all_rows)) + " baris (text-based)")
        return buat_dataframe(all_rows), "Text-based"
    print("  -> Teks langsung tidak cukup, beralih ke OCR...")
    all_rows = extract_dengan_ocr(pdf_path)
    if all_rows:
        print("  -> Berhasil! " + str(len(all_rows)) + " baris (OCR)")
        return buat_dataframe(all_rows), "OCR"
    return pd.DataFrame(), "Gagal"


def extract_text_based(pdf_path):
    all_rows = []
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            total = len(pdf.pages)
            for i, page in enumerate(pdf.pages):
                if (i + 1) % 10 == 1 or (i + 1) == total:
                    print("    Halaman " + str(i + 1) + "/" + str(total) + "...")
                tables = page.extract_tables()
                if tables:
                    for table in tables:
                        for row in table:
                            if row:
                                clean_row = [str(cell).strip() if cell else "" for cell in row]
                                if any(c for c in clean_row):
                                    all_rows.append(clean_row)
                else:
                    text = page.extract_text()
                    if text and text.strip():
                        for line in text.strip().split("\n"):
                            line = line.strip()
                            if line:
                                parts = re.split(r'\s{2,}', line)
                                if len(parts) >= 2:
                                    all_rows.append(parts)
                                else:
                                    all_rows.append([line])
    except Exception as e:
        print("    Error: " + str(e))
    return all_rows


def extract_dengan_ocr(pdf_path):
    print("  Mengkonversi PDF ke gambar...")
    images = convert_from_path(str(pdf_path), dpi=DPI, fmt="png", thread_count=4, poppler_path=POPPLER_PATH)
    total = len(images)
    print("  -> " + str(total) + " halaman")

    global ocr_engine
    if ocr_engine is None:
        print("  Menyiapkan OCR engine...")
        from paddleocr import PaddleOCR
        ocr_engine = PaddleOCR(lang=BAHASA)
        print("  -> OCR engine siap")

    all_rows = []
    for i, img in enumerate(images):
        page_num = i + 1
        if page_num % 5 == 1 or page_num == total:
            print("    Halaman " + str(page_num) + "/" + str(total) + "...")

        tmp_path = Path(pdf_path).parent / ("_temp_ocr_" + str(page_num) + ".png")
        img.save(str(tmp_path), "PNG")

        ocr_results = jalankan_ocr(str(tmp_path))

        if page_num == 1:
            print("    -> " + str(len(ocr_results)) + " teks di halaman 1")
            for r in ocr_results[:3]:
                print("      " + r["text"])

        if ocr_results:
            y_vals = sorted(set(round(r["cy"]) for r in ocr_results))
            row_groups = cluster(y_vals, ROW_THRESHOLD)
            x_vals = sorted(set(round(r["cx"]) for r in ocr_results))
            col_groups = cluster(x_vals, COL_THRESHOLD)
            grid = {}
            for r in ocr_results:
                ri = cari_group(round(r["cy"]), row_groups)
                ci = cari_group(round(r["cx"]), col_groups)
                key = (ri, ci)
                if key in grid:
                    grid[key] += " " + r["text"]
                else:
                    grid[key] = r["text"]
            n_rows = len(row_groups)
            n_cols = len(col_groups)
            for ri in range(n_rows):
                row = [grid.get((ri, ci), "") for ci in range(n_cols)]
                if any(c.strip() for c in row):
                    all_rows.append(row)

        tmp_path.unlink(missing_ok=True)
    return all_rows


def jalankan_ocr(image_input):
    global ocr_engine
    results = []

    if isinstance(image_input, str):
        img = cv2.imread(image_input)
    else:
        img = image_input

    if img is None:
        return results

    raw = None
    try:
        raw = ocr_engine.ocr(img)
    except Exception:
        pass

    if not raw:
        try:
            raw = ocr_engine.predict(img)
        except Exception:
            pass

    if not raw:
        return results

    try:
        items = raw
        if isinstance(items, dict):
            items = [items]

        for item in items:
            if item is None:
                continue

            if isinstance(item, dict):
                texts = (item.get("rec_texts") or item.get("rec_text") or [])
                scores = (item.get("rec_scores") or item.get("rec_score") or [])
                polys = (item.get("dt_polys") or item.get("dt_poly") or item.get("boxes") or [])
                for j in range(len(texts)):
                    text = texts[j] if j < len(texts) else ""
                    conf = float(scores[j]) if j < len(scores) else 0.5
                    poly = polys[j] if j < len(polys) else None
                    if poly is None or conf < 0.3 or not str(text).strip():
                        continue
                    poly = np.array(poly).tolist()
                    if len(poly) >= 4:
                        xs = [p[0] for p in poly[:4]]
                        ys = [p[1] for p in poly[:4]]
                        results.append({"text": str(text).strip(), "confidence": conf,
                                        "cx": sum(xs)/len(xs), "cy": sum(ys)/len(ys),
                                        "top": min(ys), "left": min(xs)})

            elif isinstance(item, list):
                for line in item:
                    if not line or not isinstance(line, (list, tuple)) or len(line) < 2:
                        continue
                    bbox = line[0]
                    info = line[1]
                    if isinstance(info, (tuple, list)) and len(info) >= 2:
                        text, conf = str(info[0]), float(info[1])
                    elif isinstance(info, str):
                        text, conf = info, 0.8
                    else:
                        continue
                    if conf < 0.3 or not text.strip():
                        continue
                    try:
                        bbox = np.array(bbox).tolist()
                        xs = [p[0] for p in bbox[:4]]
                        ys = [p[1] for p in bbox[:4]]
                        results.append({"text": text.strip(), "confidence": conf,
                                        "cx": sum(xs)/len(xs), "cy": sum(ys)/len(ys),
                                        "top": min(ys), "left": min(xs)})
                    except Exception:
                        continue
    except Exception:
        pass

    results.sort(key=lambda r: (round(r["top"] / ROW_THRESHOLD) * ROW_THRESHOLD, r["left"]))
    return results


def cluster(values, threshold):
    if not values:
        return []
    groups = [[values[0]]]
    for v in values[1:]:
        if v - groups[-1][-1] <= threshold:
            groups[-1].append(v)
        else:
            groups.append([v])
    return groups


def cari_group(value, groups):
    for i, g in enumerate(groups):
        if min(g) - 10 <= value <= max(g) + 10:
            return i
    centers = [sum(g) / len(g) for g in groups]
    return min(range(len(centers)), key=lambda idx: abs(centers[idx] - value))


def buat_dataframe(all_rows):
    if not all_rows:
        return pd.DataFrame()

    col_counts = {}
    for row in all_rows:
        n = len(row)
        col_counts[n] = col_counts.get(n, 0) + 1

    common_cols = max(col_counts, key=col_counts.get)
    if common_cols == 1 and len(col_counts) > 1:
        candidates = {k: v for k, v in col_counts.items() if k > 1}
        if candidates:
            common_cols = max(candidates, key=candidates.get)

    filtered = []
    for row in all_rows:
        if abs(len(row) - common_cols) <= 1:
            if len(row) < common_cols:
                row = row + [""] * (common_cols - len(row))
            elif len(row) > common_cols:
                row = row[:common_cols]
            filtered.append(row)

    if not filtered:
        filtered = all_rows

    header_idx = None
    for i, row in enumerate(filtered[:10]):
        joined = " ".join(str(c) for c in row).lower()
        if any(k in joined for k in ["no.sep", "verifikasi", "biaya", "nama/nip", "jabatan", "pangkat", "tunjangan"]):
            digit_count = sum(1 for c in joined if c.isdigit())
            if digit_count < len(joined) * 0.3:
                header_idx = i
                break

    if header_idx is not None:
        header_row = filtered[header_idx]
        sub_idx = header_idx + 1
        if sub_idx < len(filtered):
            sub_row = filtered[sub_idx]
            sub_joined = " ".join(str(c) for c in sub_row).lower()
            if any(k in sub_joined for k in ["riil", "diajukan", "disetujui"]):
                final_header = []
                for j in range(max(len(header_row), len(sub_row))):
                    h = str(header_row[j]) if j < len(header_row) else ""
                    s = str(sub_row[j]) if j < len(sub_row) else ""
                    if s and s.lower() not in ["", "biaya"]:
                        final_header.append(s)
                    elif h:
                        final_header.append(h)
                    else:
                        final_header.append("Kolom_" + str(j))
                data_rows = filtered[sub_idx + 1:]
            else:
                final_header = [str(c) for c in header_row]
                data_rows = filtered[header_idx + 1:]
        else:
            final_header = [str(c) for c in header_row]
            data_rows = filtered[header_idx + 1:]
    else:
        final_header = [str(c) for c in filtered[0]]
        data_rows = filtered[1:]

    clean_data = []
    for row in data_rows:
        joined = " ".join(str(c) for c in row).lower()
        if any(k in joined for k in ["no.sep", "tgl. verifikasi"]) and "2026" not in joined:
            continue
        if "riil" in joined and "diajukan" in joined and "disetujui" in joined:
            continue
        if not any(str(c).strip() for c in row):
            continue
        clean_data.append([bersihkan_sel(str(c)) for c in row])

    seen = {}
    unique_header = []
    for h in final_header:
        h = h.strip() if h and h.strip() else "Kolom"
        if h in seen:
            seen[h] += 1
            h = h + "_" + str(seen[h])
        else:
            seen[h] = 0
        unique_header.append(h)

    if not clean_data:
        return pd.DataFrame()
    return pd.DataFrame(clean_data, columns=unique_header)


def bersihkan_sel(v):
    if not v or v == "nan" or v == "None":
        return ""
    v = str(v).strip()
    m = re.match(r'^\(([0-9,.\s]+)\)$', v)
    if m:
        try:
            v = str(-float(m.group(1).replace(",", "").replace(" ", "")))
        except ValueError:
            pass
    return v


def main():
    print()
    print("=" * 50)
    print("  PDF -> CSV (Auto detect)")
    print("=" * 50)
    print()
    pdf_path = input("  Masukkan path file PDF: ").strip().strip('"').strip("'")
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        print("  File tidak ditemukan: " + str(pdf_path))
        return
    if pdf_path.suffix.lower() != ".pdf":
        print("  Bukan file PDF")
        return
    print()
    df, mode = proses_pdf(pdf_path)
    if df.empty:
        print()
        print("  Tidak ada data ditemukan.")
        return
    output_path = pdf_path.parent / (pdf_path.stem + "_hasil.csv")
    df.to_csv(str(output_path), index=False, encoding="utf-8-sig")
    print()
    print("=" * 50)
    print("  SELESAI!")
    print("  Mode      : " + mode)
    print("  Baris data: " + str(len(df)))
    print("  Kolom     : " + str(list(df.columns)))
    print("  CSV di    : " + str(output_path))
    print("=" * 50)
    print()
    print("  Preview 10 baris pertama:")
    print("-" * 80)
    print(df.head(10).to_string(index=False))
    print()


if __name__ == "__main__":
    main()