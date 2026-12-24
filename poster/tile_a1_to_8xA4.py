#!/usr/bin/env python3
"""
Export the final A1 Landscape HTML poster to a 1-page vector PDF (poster_A1_source.pdf)
via Playwright + local HTTP server, then tile it vectorially (100% lossless text/SVG/300DPI)
into two 8-page A4 Portrait (4 cols x 2 rows) print-ready PDFs + a 4x2 verification grid PNG.
"""

from __future__ import annotations

import functools
import http.server
import os
import socketserver
import sys
import threading
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)
import fitz  # PyMuPDF
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MM_TO_PT = 72.0 / 25.4
PT_TO_MM = 25.4 / 72.0

A1_W_MM, A1_H_MM = 841.0, 594.0
A4_W_MM, A4_H_MM = 210.0, 297.0
A4_W_PT = A4_W_MM * MM_TO_PT
A4_H_PT = A4_H_MM * MM_TO_PT

MARGIN_MM = 8.0
COLS, ROWS = 4, 2

WORKSPACE = Path(__file__).resolve().parent
HTML_CANDIDATES = [
    WORKSPACE / "poster_pointact_a1_posterly.html",
    WORKSPACE / "poster_pointact_a1.html",
]

SRC_PDF = WORKSPACE / "poster_A1_source.pdf"
OUT_MARGINS_PDF = WORKSPACE / "poster_8xA4_marges_et_reperes.pdf"
OUT_EXACT_PDF = WORKSPACE / "poster_8xA4_exact_sans_marge.pdf"
OUT_GRID_PNG = WORKSPACE / "verification_grille_8xA4.png"

TILE_LABELS = [
    ["Haut-Gauche [L1-C1]", "Haut-Centre-Gauche [L1-C2]", "Haut-Centre-Droite [L1-C3]", "Haut-Droite [L1-C4]"],
    ["Bas-Gauche [L2-C1]", "Bas-Centre-Gauche [L2-C2]", "Bas-Centre-Droite [L2-C3]", "Bas-Droite [L2-C4]"],
]


# ---------------------------------------------------------------------------
# Step 1: Export HTML -> 1-page Vector A1 PDF via Playwright + Local HTTP
# ---------------------------------------------------------------------------
class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass


def export_a1_source_pdf(html_path: Path, out_pdf: Path) -> None:
    handler = functools.partial(QuietHandler, directory=str(html_path.parent))
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    url = f"http://127.0.0.1:{port}/{html_path.name}"
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 3179, "height": 2245})
            page.goto(url, wait_until="networkidle", timeout=60_000)
            # Wait for all fonts and images to finish loading/decoding
            page.evaluate(
                """async () => {
                    await document.fonts.ready;
                    const imgs = Array.from(document.images);
                    await Promise.all(imgs.map(img => {
                        if (img.complete && img.naturalWidth > 0) return Promise.resolve();
                        return new Promise(res => {
                            img.addEventListener('load', res, { once: true });
                            img.addEventListener('error', res, { once: true });
                        });
                    }));
                }"""
            )
            page.emulate_media(media="print")
            page.pdf(
                path=str(out_pdf),
                width=f"{A1_W_MM}mm",
                height=f"{A1_H_MM}mm",
                print_background=True,
                prefer_css_page_size=True,
                margin={"top": "0", "right": "0", "bottom": "0", "left": "0"},
            )
            browser.close()
    finally:
        httpd.shutdown()
        httpd.server_close()

    # Strict verification of A1 source PDF
    with fitz.open(str(out_pdf)) as doc:
        assert len(doc) == 1, f"Expected strictly 1 page in {out_pdf.name}, got {len(doc)}"
        rect = doc[0].rect
        w_mm, h_mm = rect.width * PT_TO_MM, rect.height * PT_TO_MM
        assert abs(w_mm - A1_W_MM) < 1.0 and abs(h_mm - A1_H_MM) < 1.0, (
            f"Unexpected A1 page size: {w_mm:.2f} x {h_mm:.2f} mm"
        )
        print(
            f"[Step 1] OK: {out_pdf.name} — 1 page, "
            f"{w_mm:.2f} x {h_mm:.2f} mm ({rect.width:.2f} x {rect.height:.2f} pt)"
        )


# ---------------------------------------------------------------------------
# Step 2: Vector Tiling (4 cols x 2 rows -> 8 A4 Portrait pages)
# ---------------------------------------------------------------------------
def draw_crop_marks(page: fitz.Page, box: fitz.Rect) -> None:
    """Draw thin light-gray crop marks strictly in the outer white margin at the 4 corners."""
    gap = 1.5 * MM_TO_PT
    length = 4.8 * MM_TO_PT
    color = (0.55, 0.55, 0.55)
    lw = 0.4

    shape = page.new_shape()
    # Top-left
    shape.draw_line(fitz.Point(box.x0 - gap - length, box.y0), fitz.Point(box.x0 - gap, box.y0))
    shape.draw_line(fitz.Point(box.x0, box.y0 - gap - length), fitz.Point(box.x0, box.y0 - gap))
    # Top-right
    shape.draw_line(fitz.Point(box.x1 + gap, box.y0), fitz.Point(box.x1 + gap + length, box.y0))
    shape.draw_line(fitz.Point(box.x1, box.y0 - gap - length), fitz.Point(box.x1, box.y0 - gap))
    # Bottom-left
    shape.draw_line(fitz.Point(box.x0 - gap - length, box.y1), fitz.Point(box.x0 - gap, box.y1))
    shape.draw_line(fitz.Point(box.x0, box.y1 + gap), fitz.Point(box.x0, box.y1 + gap + length))
    # Bottom-right
    shape.draw_line(fitz.Point(box.x1 + gap, box.y1), fitz.Point(box.x1 + gap + length, box.y1))
    shape.draw_line(fitz.Point(box.x1, box.y1 + gap), fitz.Point(box.x1, box.y1 + gap + length))
    shape.finish(color=color, width=lw)
    shape.commit()


def tile_with_margins_and_marks(src_pdf: Path, out_pdf: Path) -> None:
    """
    Generate 8 A4 Portrait pages with >= 8 mm safety margin around every page,
    exact aspect-ratio preservation (zero distortion), thin outer crop marks,
    and a discreet assembly label in the top white margin.
    """
    src_doc = fitz.open(str(src_pdf))
    src_rect = src_doc[0].rect
    tile_src_w = src_rect.width / COLS
    tile_src_h = src_rect.height / ROWS

    # Usable box capacity per A4 page: 194 mm x 281 mm (8 mm margin on all 4 sides)
    usable_w_pt = (A4_W_MM - 2.0 * MARGIN_MM) * MM_TO_PT
    usable_h_pt = (A4_H_MM - 2.0 * MARGIN_MM) * MM_TO_PT

    # Uniform scale preserving exact A1 aspect ratio across the 4x2 grid
    scale = min(usable_w_pt / tile_src_w, usable_h_pt / tile_src_h)
    dest_w = tile_src_w * scale
    dest_h = tile_src_h * scale
    dx0 = (A4_W_PT - dest_w) / 2.0
    dy0 = (A4_H_PT - dest_h) / 2.0
    dest_rect = fitz.Rect(dx0, dy0, dx0 + dest_w, dy0 + dest_h)

    out_doc = fitz.open()
    page_idx = 0
    for r in range(ROWS):
        for c in range(COLS):
            page_idx += 1
            src_clip = fitz.Rect(
                c * tile_src_w,
                r * tile_src_h,
                (c + 1) * tile_src_w,
                (r + 1) * tile_src_h,
            )
            page = out_doc.new_page(width=A4_W_PT, height=A4_H_PT)
            page.show_pdf_page(dest_rect, src_doc, 0, clip=src_clip, keep_proportion=True)
            draw_crop_marks(page, dest_rect)

            # Discreet assembly label centered in the top white margin
            label = f"Page {page_idx}/8 \u00b7 {TILE_LABELS[r][c]}"
            label_rect = fitz.Rect(
                dx0,
                2.4 * MM_TO_PT,
                dx0 + dest_w,
                dy0 - 1.8 * MM_TO_PT,
            )
            page.insert_textbox(
                label_rect,
                label,
                fontsize=7.5,
                fontname="helv",
                color=(0.42, 0.46, 0.50),
                align=fitz.TEXT_ALIGN_CENTER,
            )

    out_doc.save(str(out_pdf), garbage=4, deflate=True)
    out_doc.close()
    src_doc.close()
    print(
        f"[Step 2a] OK: {out_pdf.name} — 8 pages A4 Portrait, "
        f"zone utile = {dest_w * PT_TO_MM:.2f} x {dest_h * PT_TO_MM:.2f} mm "
        f"(assemblé: {dest_w * PT_TO_MM * COLS:.1f} x {dest_h * PT_TO_MM * ROWS:.1f} mm, "
        f"marges H={dx0 * PT_TO_MM:.2f} mm / V={dy0 * PT_TO_MM:.2f} mm)"
    )


def tile_exact_borderless(src_pdf: Path, out_pdf: Path) -> None:
    """
    Generate 8 A4 Portrait pages with direct 4x2 borderless split
    (210.25 mm x 297 mm mapped full-bleed onto 210 mm x 297 mm).
    """
    src_doc = fitz.open(str(src_pdf))
    src_rect = src_doc[0].rect
    tile_src_w = src_rect.width / COLS
    tile_src_h = src_rect.height / ROWS
    dest_rect = fitz.Rect(0, 0, A4_W_PT, A4_H_PT)

    out_doc = fitz.open()
    for r in range(ROWS):
        for c in range(COLS):
            src_clip = fitz.Rect(
                c * tile_src_w,
                r * tile_src_h,
                (c + 1) * tile_src_w,
                (r + 1) * tile_src_h,
            )
            page = out_doc.new_page(width=A4_W_PT, height=A4_H_PT)
            page.show_pdf_page(dest_rect, src_doc, 0, clip=src_clip, keep_proportion=False)

    out_doc.save(str(out_pdf), garbage=4, deflate=True)
    out_doc.close()
    src_doc.close()
    print(f"[Step 2b] OK: {out_pdf.name} — 8 pages A4 Portrait (100% bord-à-bord)")


# ---------------------------------------------------------------------------
# Step 3: Automatic Verification + 4x2 Control Grid PNG
# ---------------------------------------------------------------------------
def verify_pdf_8xa4(pdf_path: Path) -> None:
    with fitz.open(str(pdf_path)) as doc:
        assert len(doc) == 8, f"{pdf_path.name}: expected 8 pages, found {len(doc)}"
        for i, page in enumerate(doc, start=1):
            w_mm = page.rect.width * PT_TO_MM
            h_mm = page.rect.height * PT_TO_MM
            assert abs(w_mm - A4_W_MM) < 0.2 and abs(h_mm - A4_H_MM) < 0.2, (
                f"{pdf_path.name} p.{i}: unexpected size {w_mm:.2f} x {h_mm:.2f} mm"
            )
        size_mb = pdf_path.stat().st_size / (1024 * 1024)
        print(
            f"[Verify] PASS: {pdf_path.name} — 8 pages exactes A4 Portrait "
            f"({w_mm:.2f} x {h_mm:.2f} mm), {size_mb:.2f} Mo"
        )


def render_verification_grid(pdf_path: Path, out_png: Path, dpi: int = 120) -> None:
    """Render all 8 pages side-by-side in a 4x2 verification grid PNG."""
    doc = fitz.open(str(pdf_path))
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)

    thumbs: list[Image.Image] = []
    for page in doc:
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        thumbs.append(img)
    doc.close()

    tw, th = thumbs[0].size
    pad = 24
    grid_w = COLS * tw + (COLS + 1) * pad
    grid_h = ROWS * th + (ROWS + 1) * pad
    canvas = Image.new("RGB", (grid_w, grid_h), (226, 232, 240))
    draw = ImageDraw.Draw(canvas)

    idx = 0
    for r in range(ROWS):
        for c in range(COLS):
            x = pad + c * (tw + pad)
            y = pad + r * (th + pad)
            canvas.paste(thumbs[idx], (x, y))
            draw.rectangle([x - 1, y - 1, x + tw, y + th], outline=(100, 116, 139), width=2)
            idx += 1

    canvas.save(str(out_png), optimize=True)
    print(f"[Step 3] OK: {out_png.name} — grille 4x2 ({grid_w} x {grid_h} px)")


def main() -> None:
    html_path = next((p for p in HTML_CANDIDATES if p.exists()), None)
    if html_path is None:
        sys.exit("ERROR: Aucun fichier HTML de poster trouvé dans le dossier.")
    print(f"[Init] Source HTML identifiée : {html_path.name}")

    export_a1_source_pdf(html_path, SRC_PDF)
    tile_with_margins_and_marks(SRC_PDF, OUT_MARGINS_PDF)
    tile_exact_borderless(SRC_PDF, OUT_EXACT_PDF)

    verify_pdf_8xa4(OUT_MARGINS_PDF)
    verify_pdf_8xa4(OUT_EXACT_PDF)
    render_verification_grid(OUT_MARGINS_PDF, OUT_GRID_PNG, dpi=110)
    print("[DONE] Tous les fichiers sont générés et vérifiés.")


if __name__ == "__main__":
    main()
