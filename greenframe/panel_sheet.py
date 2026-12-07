"""Fogli A4 da stampare: foglio di prova dei verdi e pannello verde.

Perché un foglio di prova
-------------------------
Lo stesso colore del file esce diverso da ogni stampante (inchiostri, carta,
livello delle cartucce) e la telecamera lo vede ancora diverso a seconda
della luce. In una prova reale un A4 stampato "verde" è stato ripreso come
giallo-oliva (R 133, G 132, B 72): per il programma non era verde e il
quadro non è mai stato trovato. Invece di indovinare il colore giusto si
stampano 12 verdi diversi, si riprende il foglio con il telefono e
``python -m greenframe verifica`` misura quale dei 12 la telecamera vede
come il verde migliore (vedi ``panel_check.py``). Poi si stampa il pannello
con quel colore.

Il foglio ha quattro marcatori ArUco (quadrati neri con un disegno) agli
angoli: danno la posizione esatta di ogni campione nella foto anche con il
foglio inclinato, senza dover cliccare niente.

Il PDF è scritto direttamente (immagine RGB a 300 dpi compressa senza
perdita, FlateDecode): nessuna compressione JPEG che sporchi i colori e
nessuna libreria in più. Pillow, se c'è, serve solo per scritte più belle;
senza Pillow le scritte usano i caratteri di OpenCV.
"""

from __future__ import annotations

import unicodedata
import zlib
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Geometria del foglio di prova (millimetri, A4 verticale, origine in alto a
# sinistra). La stessa geometria serve a disegnare il foglio e a misurarlo.
# ---------------------------------------------------------------------------

SHEET_W_MM, SHEET_H_MM = 210.0, 297.0
DPI = 300                                   # risoluzione di stampa

# Marcatori ArUco (dizionario 4x4, i primi quattro codici): lato e posizione
# dell'angolo in alto a sinistra di ciascuno. A 14 mm dal bordo restano
# dentro i margini di qualunque stampante.
MARKER_MM = 18.0
MARKER_POS_MM = {0: (14.0, 14.0), 1: (178.0, 14.0), 2: (14.0, 265.0), 3: (178.0, 265.0)}

# Griglia dei campioni: 3 colonne x 4 righe, numerati da 1 a 12 per righe.
GRID_COLS, GRID_ROWS = 3, 4
SWATCH_W_MM, SWATCH_H_MM = 52.0, 36.0
GRID_X0_MM, GRID_Y0_MM = 15.0, 44.0
GRID_DX_MM = 64.0            # passo tra le colonne (52 di colore + 12 di carta)
GRID_DY_MM = 49.0            # passo tra le righe (36 di colore + 13 per numero e carta)

# I 12 verdi: 6 tinte (gradi HSV in sRGB: 120 = verde puro, 180 = ciano) per
# 2 luminosità. Dal verde "pieno" al verde-azzurro: una stampante che tende
# al giallo (poco ciano) rende meglio i campioni più azzurri, e viceversa.
SWATCH_HUES = (120, 130, 140, 150, 160, 170)
SWATCH_VALUES = (0.85, 0.65)                # chiaro (meno inchiostro) e scuro


def swatch_colors() -> list[tuple[int, int, int]]:
    """I 12 colori del foglio di prova come (R, G, B) sRGB, nell'ordine dei numeri 1-12.

    Per ogni tinta prima il chiaro, poi lo scuro. Saturazione massima: il
    canale più debole è a 0 (solo verde e un po' di blu).
    """
    out = []
    for h in SWATCH_HUES:
        for v in SWATCH_VALUES:
            g = v * 255.0
            r = g * max(0.0, (120.0 - h) / 60.0)      # sotto 120°: verde-giallo
            b = g * max(0.0, (h - 120.0) / 60.0)      # sopra 120°: verde-azzurro
            out.append((int(round(r)), int(round(g)), int(round(b))))
    return out


def swatch_rect_mm(index: int) -> tuple[float, float, float, float]:
    """Rettangolo (x, y, larghezza, altezza) in mm del campione ``index`` (0-11)."""
    row, col = divmod(index, GRID_COLS)
    return (GRID_X0_MM + col * GRID_DX_MM, GRID_Y0_MM + row * GRID_DY_MM, SWATCH_W_MM, SWATCH_H_MM)


def paper_rects_mm() -> list[tuple[float, float, float, float]]:
    """Zone di carta bianca tra le colonne: dicono di che colore è la luce."""
    rects = []
    gap = GRID_DX_MM - SWATCH_W_MM
    for row in range(GRID_ROWS):
        y = GRID_Y0_MM + row * GRID_DY_MM
        for col in range(GRID_COLS - 1):
            x = GRID_X0_MM + col * GRID_DX_MM + SWATCH_W_MM
            # Fascia centrale dello spazio bianco, lontana dai bordi colorati.
            rects.append((x + 0.25 * gap, y + 4.0, 0.5 * gap, SWATCH_H_MM - 8.0))
    return rects


def mm_to_px(mm: float, dpi: int = DPI) -> int:
    """Millimetri -> pixel alla risoluzione di stampa."""
    return int(round(mm / 25.4 * dpi))


# ---------------------------------------------------------------------------
# Disegno
# ---------------------------------------------------------------------------

def _aruco_dictionary():
    """Dizionario ArUco usato dal foglio (OpenCV >= 4.7, anche nei moduli contrib)."""
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def _marker_image(marker_id: int, size_px: int) -> np.ndarray:
    """Immagine (uint8, nero/bianco) del marcatore ArUco ``marker_id``."""
    dic = _aruco_dictionary()
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(dic, marker_id, size_px)
    return cv2.aruco.drawMarker(dic, marker_id, size_px)          # OpenCV < 4.7


def _blank_page(dpi: int) -> np.ndarray:
    """Pagina A4 bianca (RGB uint8)."""
    return np.full((mm_to_px(SHEET_H_MM, dpi), mm_to_px(SHEET_W_MM, dpi), 3), 255, np.uint8)


def _fill_rect(page: np.ndarray, rect_mm, rgb, dpi: int) -> None:
    """Riempie un rettangolo (mm) con un colore RGB."""
    x, y, w, h = rect_mm
    x0, y0 = mm_to_px(x, dpi), mm_to_px(y, dpi)
    x1, y1 = mm_to_px(x + w, dpi), mm_to_px(y + h, dpi)
    page[y0:y1, x0:x1] = rgb


class _TextWriter:
    """Scrive testo sulla pagina: Pillow se c'è (accenti, font veri), altrimenti OpenCV."""

    # Font cercati nell'ordine: Linux, Windows, macOS.
    FONTS = ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf", "LiberationSans-Regular.ttf",
             "Helvetica.ttc")

    def __init__(self, dpi: int):
        self.dpi = dpi
        try:
            from PIL import Image, ImageDraw, ImageFont   # noqa: F401
            self._pil = True
        except ImportError:
            self._pil = False
        self._font_cache: dict[int, object] = {}

    def _font(self, size_px: int):
        """Font TrueType della dimensione richiesta (con ripieghi)."""
        if size_px in self._font_cache:
            return self._font_cache[size_px]
        from PIL import ImageFont

        font = None
        for name in self.FONTS:
            try:
                font = ImageFont.truetype(name, size_px)
                break
            except OSError:
                continue
        if font is None:
            try:
                font = ImageFont.load_default(size=size_px)      # Pillow >= 10.1
            except TypeError:
                font = ImageFont.load_default()
        self._font_cache[size_px] = font
        return font

    def write(self, page: np.ndarray, lines: list[tuple[str, float, float, float, bool]]) -> np.ndarray:
        """Scrive righe ``(testo, x_mm, y_mm, altezza_mm, centrato)``; y = alto del testo."""
        if self._pil:
            from PIL import Image, ImageDraw

            img = Image.fromarray(page)
            draw = ImageDraw.Draw(img)
            for text, x, y, h, centered in lines:
                font = self._font(mm_to_px(h, self.dpi))
                px, py = mm_to_px(x, self.dpi), mm_to_px(y, self.dpi)
                if centered:
                    w = draw.textlength(text, font=font)
                    px = int(px - w / 2)
                draw.text((px, py), text, fill=(0, 0, 0), font=font)
            return np.asarray(img).copy()
        # Ripiego OpenCV: solo ASCII, quindi tolgo gli accenti (à -> a).
        for text, x, y, h, centered in lines:
            ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
            scale = mm_to_px(h, self.dpi) / 22.0
            thick = max(1, int(round(scale * 1.6)))
            (w, th), _ = cv2.getTextSize(ascii_text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
            px, py = mm_to_px(x, self.dpi), mm_to_px(y, self.dpi) + th
            if centered:
                px -= w // 2
            cv2.putText(page, ascii_text, (px, py), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0),
                        thick, cv2.LINE_AA)
        return page


def render_test_sheet(dpi: int = DPI) -> np.ndarray:
    """Pagina A4 (RGB uint8) del foglio di prova con i 12 verdi e i 4 marcatori."""
    page = _blank_page(dpi)
    # Marcatori agli angoli.
    for mid, (x, y) in MARKER_POS_MM.items():
        size = mm_to_px(MARKER_MM, dpi)
        marker = _marker_image(mid, size)
        x0, y0 = mm_to_px(x, dpi), mm_to_px(y, dpi)
        page[y0:y0 + size, x0:x0 + size] = marker[..., None]
    # Campioni di colore con numero e valori RGB sotto.
    lines = [
        ("Foglio di prova dei verdi", SHEET_W_MM / 2, 17.0, 7.0, True),
        ("Green Frame Replacer  -  python -m greenframe verifica", SHEET_W_MM / 2, 27.0, 3.6, True),
    ]
    for i, rgb in enumerate(swatch_colors()):
        rect = swatch_rect_mm(i)
        _fill_rect(page, rect, rgb, dpi)
        x, y, w, h = rect
        lines.append((f"{i + 1}", x + 6.0, y + h + 1.5, 6.5, True))
        lines.append((f"RGB {rgb[0]},{rgb[1]},{rgb[2]}", x + w / 2 + 6.0, y + h + 3.2, 3.0, True))
    # Istruzioni in basso, tra i due marcatori inferiori.
    tips = [
        "1. Stampa a colori, qualità alta, senza risparmio d'inchiostro, su carta opaca e spessa.",
        "2. Riprendi il foglio intero con il telefono, con la stessa luce dei tuoi video.",
        "3. python -m greenframe verifica <foto o video>: ti dice quale numero stampare.",
        "Non coprire e non ritagliare i quattro quadrati neri agli angoli.",
    ]
    for k, text in enumerate(tips):
        lines.append((text, SHEET_W_MM / 2, 241.0 + 5.2 * k, 3.1, True))
    return _TextWriter(dpi).write(page, lines)


def render_panel(rgb: tuple[int, int, int], aspect: float | None = None, dpi: int = DPI,
                 margin_mm: float = 8.0) -> np.ndarray:
    """Pagina A4 (RGB uint8) da usare come pannello verde.

    Senza ``aspect`` il verde copre tutta la pagina: la stampante lascerà un
    bordo bianco di pochi millimetri da rifilare. Con ``aspect``
    (larghezza/altezza, es. 0.8 per un 40x50) il verde è il rettangolo più
    grande con quelle proporzioni, centrato, con i segni di taglio agli angoli.
    """
    page = _blank_page(dpi)
    if aspect is None:
        page[:] = rgb
        return page
    # Rettangolo più grande con le proporzioni richieste dentro i margini.
    avail_w, avail_h = SHEET_W_MM - 2 * margin_mm, SHEET_H_MM - 2 * margin_mm
    w = min(avail_w, avail_h * aspect)
    h = w / aspect
    x, y = (SHEET_W_MM - w) / 2, (SHEET_H_MM - h) / 2
    _fill_rect(page, (x, y, w, h), rgb, dpi)
    # Segni di taglio grigi agli angoli, fuori dal verde (non lo toccano).
    gray = (120, 120, 120)
    t = max(1, mm_to_px(0.25, dpi))
    gap, length = 1.5, 5.0
    for cx, sx in ((x, -1), (x + w, 1)):
        for cy, sy in ((y, -1), (y + h, 1)):
            px, py = mm_to_px(cx, dpi), mm_to_px(cy, dpi)
            # Tratto orizzontale e verticale che partono a 1.5 mm dall'angolo.
            hx0, hx1 = sorted((px + sx * mm_to_px(gap, dpi), px + sx * mm_to_px(gap + length, dpi)))
            vy0, vy1 = sorted((py + sy * mm_to_px(gap, dpi), py + sy * mm_to_px(gap + length, dpi)))
            page[max(py - t, 0):py + t, max(hx0, 0):hx1] = gray
            page[max(vy0, 0):vy1, max(px - t, 0):px + t] = gray
    return page


# ---------------------------------------------------------------------------
# Salvataggio
# ---------------------------------------------------------------------------

def write_pdf(page_rgb: np.ndarray, path: str | Path) -> None:
    """Salva un'immagine RGB come PDF di una pagina A4, senza perdita di qualità.

    PDF minimo scritto a mano: una pagina A4 (595.28 x 841.89 punti) con
    l'immagine compressa zlib (FlateDecode). I colori restano esattamente
    quelli del file (DeviceRGB, che stampanti e visualizzatori trattano come
    sRGB).
    """
    h, w = page_rgb.shape[:2]
    data = zlib.compress(np.ascontiguousarray(page_rgb, np.uint8).tobytes(), 9)
    pw, ph = SHEET_W_MM / 25.4 * 72.0, SHEET_H_MM / 25.4 * 72.0   # millimetri -> punti
    content = f"q {pw:.3f} 0 0 {ph:.3f} 0 0 cm /Im0 Do Q".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pw:.3f} {ph:.3f}] "
         f"/Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>").encode(),
        (f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB "
         f"/BitsPerComponent 8 /Filter /FlateDecode /Length {len(data)} >>\nstream\n").encode()
        + data + b"\nendstream",
        f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for k, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{k} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(bytes(out))


def save_page(page_rgb: np.ndarray, path: str | Path, dpi: int = DPI) -> None:
    """Salva la pagina come .pdf (consigliato per la stampa) o come immagine (.png)."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        write_pdf(page_rgb, path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Con Pillow il PNG porta anche i dpi: stampato "a dimensione reale" è un A4.
        from PIL import Image

        Image.fromarray(page_rgb).save(str(path), dpi=(dpi, dpi))
    except ImportError:
        ok, buf = cv2.imencode(path.suffix or ".png", cv2.cvtColor(page_rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError(f"Formato non supportato: {path.suffix}")
        buf.tofile(str(path))          # tofile: percorsi non ASCII su Windows
