"""Test del foglio di prova dei verdi e della verifica del pannello."""

import re
import shutil
import zlib

import cv2
import numpy as np
import pytest

from greenframe import panel_check as pc
from greenframe import panel_sheet as ps
from greenframe.cli import main


# ---------------------------------------------------------------------------
# Strumenti: "fotografare" una pagina con prospettiva, colore della luce e rumore
# ---------------------------------------------------------------------------

def _photo(page_rgb, gain=(1.0, 1.0, 1.0), size=(900, 700), seed=0, shift=0.0):
    """Simula una foto della pagina: prospettiva, guadagni per canale (luce), rumore.

    I guadagni sono applicati ai valori video (R, G, B): il colore atteso di
    ogni campione è semplicemente ``colore_file * guadagno``.
    """
    rng = np.random.default_rng(seed)
    h, w = page_rgb.shape[:2]
    width, height = size
    dst = np.float32([[300, 60], [610, 90], [640, 650], [270, 630]]) + np.float32([shift, 0])
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    m = cv2.getPerspectiveTransform(src, dst)
    bg = np.full((height, width, 3), (150, 140, 128), np.float32)       # parete beige (RGB)
    warped = cv2.warpPerspective(page_rgb.astype(np.float32), m, (width, height), flags=cv2.INTER_AREA)
    inside = cv2.warpPerspective(np.ones((h, w), np.float32), m, (width, height)) > 0.5
    img = np.where(inside[..., None], warped * np.float32(gain), bg)
    img = img + rng.normal(0.0, 1.5, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)[..., ::-1].copy()      # BGR


@pytest.fixture(scope="module")
def sheet_page():
    # Bassa risoluzione: bastano 60 dpi per i marcatori e i campioni.
    return ps.render_test_sheet(dpi=60)


# ---------------------------------------------------------------------------
# Foglio di prova
# ---------------------------------------------------------------------------

def test_swatch_colors_are_green_and_ordered():
    cols = ps.swatch_colors()
    assert len(cols) == ps.GRID_COLS * ps.GRID_ROWS == 12
    for r, g, b in cols:
        assert g > max(r, b)                     # tutti verdi nel file
    hues = [pc.hue_deg(c) for c in cols[::2]]    # i chiari, in ordine di tinta
    assert hues == sorted(hues)
    assert hues[0] == pytest.approx(120, abs=1) and hues[-1] == pytest.approx(170, abs=1)


def test_layout_inside_page_and_not_overlapping():
    rects = [ps.swatch_rect_mm(i) for i in range(12)] + ps.paper_rects_mm()
    markers = [(x, y, ps.MARKER_MM, ps.MARKER_MM) for x, y in ps.MARKER_POS_MM.values()]
    allr = rects + markers
    for x, y, w, h in allr:
        assert 10 <= x and x + w <= ps.SHEET_W_MM - 10           # dentro i margini di stampa
        assert 10 <= y and y + h <= ps.SHEET_H_MM - 10
    for i, a in enumerate(allr):
        for b in allr[i + 1:]:
            overlap = (a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and
                       a[1] < b[1] + b[3] and b[1] < a[1] + a[3])
            assert not overlap


def test_sheet_measured_through_perspective(sheet_page):
    gain = (1.0, 0.85, 0.75)                     # luce un po' calda, esposizione più bassa
    img = _photo(sheet_page, gain)
    res = pc.check_image(img)
    assert res.mode == "foglio" and res.markers == 4
    for rd, printed in zip(res.readings, ps.swatch_colors()):
        expected = np.array(printed) * gain
        assert rd.visible
        assert np.abs(np.array(rd.rgb) - expected).max() < 4.0
    # Carta bianca: 255 * guadagno.
    assert np.abs(np.array(res.paper_rgb) - 255 * np.array(gain)).max() < 4.0
    # Il consigliato è quello con il punteggio atteso più alto.
    exp_scores = []
    for printed in ps.swatch_colors():
        r, g, b = np.array(printed) * gain
        d = g - max(r, b)
        exp_scores.append(d * min(max(d / g, 0) / 0.35, 1))
    assert res.best.label == f"campione {int(np.argmax(exp_scores)) + 1}"
    assert "CONSIGLIATO" in pc.format_report(res, img.shape)


def test_sheet_partially_out_of_frame(sheet_page):
    img = _photo(sheet_page, shift=330.0)       # il lato destro del foglio esce dall'immagine
    res = pc.check_image(img)
    assert res.mode == "foglio" and 2 <= res.markers < 4
    hidden = [rd for rd in res.readings if not rd.visible]
    assert hidden and len(hidden) < 12
    assert any("non misurati" in n for n in res.notes)


def test_low_cyan_printer_is_diagnosed(sheet_page):
    # Stampante con poco ciano: il ciano toglie il rosso, quindi il rosso resta alto.
    page = sheet_page.astype(np.float32)
    cyan = 255.0 - page[..., 0]
    page[..., 0] = 255.0 - 0.2 * cyan
    img = _photo(page.astype(np.uint8))
    res = pc.check_image(img)
    assert res.mode == "foglio"
    assert any("poco ciano" in n for n in res.notes)
    assert res.best.grade == 0
    report = pc.format_report(res, img.shape)
    assert "NESSUN campione" in report


def test_warm_light_is_reported(sheet_page):
    res = pc.check_image(_photo(sheet_page, gain=(1.0, 0.92, 0.7)))
    assert any(n.startswith("luce calda") for n in res.notes)


# ---------------------------------------------------------------------------
# Giudizio del colore e pannelli qualsiasi
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rgb, grade, words", [
    ((133, 132, 72), 0, "giallo/oliva"),      # il foglio stampato della prova reale
    ((60, 140, 150), 0, "azzurro"),
    ((50, 170, 70), 3, None),
    ((100, 140, 90), 1, "purezza"),
    ((60, 110, 50), 2, None),
])
def test_judge(rgb, grade, words):
    rd = pc.judge(pc.ColorReading("zona 1", rgb))
    assert rd.grade == grade
    if words:
        assert any(words in r for r in rd.reasons)


def _scene_with_panel(rgb_panel, size=(640, 480), seed=1):
    """Stanza finta: parete con rumore, una persona scura e un pannello ruotato."""
    rng = np.random.default_rng(seed)
    w, h = size
    img = np.full((h, w, 3), (185, 180, 172), np.float32)               # parete chiara (RGB)
    cv2.rectangle(img, (380, 120), (560, 480), (40, 45, 70), -1)        # maglione blu scuro
    cv2.circle(img, (470, 90), 45, (190, 140, 120), -1)                 # viso
    box = cv2.boxPoints(((250, 260), (170, 240), 12.0)).astype(np.int32)
    cv2.fillConvexPoly(img, box, rgb_panel)
    img += rng.normal(0, 2.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)[..., ::-1].copy()


def test_yellow_olive_panel_found_and_rejected():
    img = _scene_with_panel((133, 132, 72))
    res = pc.check_image(img)
    assert res.mode == "zone" and res.readings
    top = res.readings[0]
    assert top.grade == 0 and abs(top.rgb[0] - 133) < 4 and abs(top.rgb[2] - 72) < 4
    assert any("giallo/oliva" in r for r in top.reasons)
    assert 0.08 < top.area_frac < 0.2
    report = pc.format_report(res, img.shape)
    assert "NON va bene" in report and "foglio --out" in report
    diag = pc.diagnose_frames([img])
    assert "non adatto" in diag[0] and "giallo/oliva" in diag[1]


def test_good_green_panel_passes():
    res = pc.check_image(_scene_with_panel((50, 170, 70)))
    assert res.readings[0].grade == 3
    assert "va bene" in pc.recommendation(res)[0]


def test_annotate_draws_outlines(sheet_page):
    img = _photo(sheet_page)
    res = pc.check_image(img)
    ann = pc.annotate(img, res)
    assert ann.shape == img.shape and np.abs(ann.astype(int) - img).sum() > 0


# ---------------------------------------------------------------------------
# PDF e riga di comando
# ---------------------------------------------------------------------------

def test_pdf_is_valid_and_lossless(tmp_path):
    page = ps.render_panel((0, 166, 83), aspect=0.8, dpi=40)
    out = tmp_path / "p.pdf"
    ps.write_pdf(page, out)
    data = out.read_bytes()
    assert data.startswith(b"%PDF-1.4") and data.rstrip().endswith(b"%%EOF")
    # La tabella xref punta davvero agli oggetti.
    xref = int(re.search(rb"startxref\n(\d+)", data).group(1))
    assert data[xref:xref + 4] == b"xref"
    offsets = [int(x) for x in re.findall(rb"(\d{10}) 00000 n", data)]
    for k, off in enumerate(offsets, start=1):
        assert data[off:].startswith(f"{k} 0 obj".encode())
    # L'immagine dentro il PDF è identica alla pagina (nessuna perdita).
    m = re.search(rb"/Length (\d+) >>\nstream\n", data)
    n = int(m.group(1))
    raw = zlib.decompress(data[m.end():m.end() + n])
    assert np.array_equal(np.frombuffer(raw, np.uint8).reshape(page.shape), page)
    # A4: 595 x 842 punti.
    assert b"/MediaBox [0 0 595.276 841.890]" in data


def test_committed_sheet_matches_layout():
    """Il PDF pronto da stampare in docs/stampa corrisponde alla geometria del codice.

    Si confrontano solo campioni e marcatori: le scritte dipendono dai font
    disponibili sul computer che ha generato il file.
    """
    from pathlib import Path

    data = (Path(__file__).parents[1] / "docs" / "stampa" / "foglio_prova_verdi.pdf").read_bytes()
    w = int(re.search(rb"/Width (\d+)", data).group(1))
    h = int(re.search(rb"/Height (\d+)", data).group(1))
    m = re.search(rb"/Length (\d+) >>\nstream\n", data)
    page = np.frombuffer(zlib.decompress(data[m.end():m.end() + int(m.group(1))]), np.uint8)
    page = page.reshape(h, w, 3)
    ref = ps.render_test_sheet()
    assert page.shape == ref.shape
    zones = [ps.swatch_rect_mm(i) for i in range(12)]
    zones += [(x, y, ps.MARKER_MM, ps.MARKER_MM) for x, y in ps.MARKER_POS_MM.values()]
    for x, y, zw, zh in zones:
        sl = (slice(ps.mm_to_px(y), ps.mm_to_px(y + zh)), slice(ps.mm_to_px(x), ps.mm_to_px(x + zw)))
        assert np.array_equal(page[sl], ref[sl])


def test_panel_page_with_aspect_and_crop_marks():
    page = ps.render_panel((0, 166, 83), aspect=0.8, dpi=50)
    green = np.all(page == (0, 166, 83), axis=2)
    ys, xs = np.nonzero(green)
    w, h = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    assert w / h == pytest.approx(0.8, abs=0.01)
    # Segni di taglio grigi fuori dal verde.
    assert np.all(page == (120, 120, 120), axis=2).any()
    full = ps.render_panel((0, 166, 83))
    assert np.all(full == (0, 166, 83))


def test_cli_sheet_then_check(tmp_path, capsys):
    sheet_png = tmp_path / "foglio.png"
    assert main(["foglio", "--out", str(sheet_png)]) == 0
    assert sheet_png.exists()
    # La pagina stessa è una "foto" perfetta del foglio.
    page = cv2.imread(str(sheet_png))
    small = tmp_path / "foto.png"
    cv2.imwrite(str(small), cv2.resize(page, None, fx=0.35, fy=0.35, interpolation=cv2.INTER_AREA))
    ann = tmp_path / "ann.png"
    assert main(["verifica", str(small), "--out", str(ann)]) == 0
    out = capsys.readouterr().out
    assert "Foglio di prova trovato (4/4 marcatori)" in out and "CONSIGLIATO" in out
    assert ann.exists()
    pdf = tmp_path / "pannello.pdf"
    assert main(["foglio", "--campione", "7", "--aspect", "40x50", "--out", str(pdf)]) == 0
    assert pdf.read_bytes().startswith(b"%PDF")
    assert main(["foglio", "--rgb", "0,300,0", "--out", str(pdf)]) == 1


def test_cli_check_rejects_yellow_panel(tmp_path, capsys):
    photo = tmp_path / "pannello.png"
    cv2.imwrite(str(photo), _scene_with_panel((133, 132, 72)))
    assert main(["verifica", str(photo)]) == 2             # 2 = pannello non adatto
    assert "giallo/oliva" in capsys.readouterr().out


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg non disponibile")
def test_check_video_of_sheet(tmp_path, sheet_page):
    # Video breve del foglio che si sposta un po': le misure dei fotogrammi si uniscono.
    video = tmp_path / "foglio.mp4"
    wr = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (900, 700))
    for k in range(12):
        wr.write(_photo(sheet_page, seed=k, shift=3.0 * k))
    wr.release()
    res, img = pc.check_file(str(video), device="cpu")
    assert res.mode == "foglio" and res.frames == 8 and res.markers == 4
    assert img.shape == (700, 900, 3)
    assert all(rd.visible for rd in res.readings)
    # Il codec cambia i colori di pochi livelli: il migliore resta un verde "ottimo".
    assert res.best.grade == 3


# ---------------------------------------------------------------------------
# Analisi di un video con un pannello che non è verde per la telecamera
# ---------------------------------------------------------------------------

@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg non disponibile")
def test_analyze_explains_yellow_panel(tmp_path, monkeypatch, capsys):
    import make_synthetic_video
    import make_test_painting

    # Il pannello del video sintetico diventa giallo-oliva (BGR) come nella prova reale.
    monkeypatch.setattr(make_synthetic_video, "GREEN_BGR", np.array([72.0, 132.0, 133.0]))
    video = tmp_path / "giallo.mp4"
    make_synthetic_video.main(["--out", str(video), "--width", "270", "--height", "480",
                               "--seconds", "1", "--subframes", "1", "--scenarios", "hold"])
    image = tmp_path / "quadro.png"
    make_test_painting.main(["--out", str(image), "--width", "200", "--height", "250"])
    out = tmp_path / "reel.mp4"
    code = main(["run", "--video", str(video), "--image", str(image), "--out", str(out),
                 "--quiet", "--device", "cpu"])
    captured = capsys.readouterr()
    assert code == 1 and not out.exists()
    assert "quadro verde mai trovato" in captured.out
    assert "giallo/oliva" in captured.out
    assert "NON creato" in captured.err
