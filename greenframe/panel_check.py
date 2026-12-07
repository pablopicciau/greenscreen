"""Verifica del pannello: com'è il suo verde *per la telecamera*.

Il programma riconosce il pannello dalla "differenza di verde"
``d = G - max(R, B)`` misurata nel video (vedi ``keyer.py``). Un pannello che
a occhio sembra verde può non esserlo per la telecamera: in una prova reale
un foglio A4 stampato in casa, ripreso sotto una luce calda, è risultato
giallo-oliva (R 133, G 132, B 72: ``d = -1``) e il quadro non è mai stato
trovato. Questo modulo misura il colore come lo vede il video e spiega cosa
non va, in due modi:

* **foglio di prova** (``python -m greenframe foglio``, vedi
  ``panel_sheet.py``): trova i 4 marcatori ArUco agli angoli, raddrizza il
  foglio e misura i 12 campioni e il bianco della carta. Risultato: la
  classifica dei campioni, quale stampare e, se tutti i verdi escono gialli,
  se la colpa è della stampante (poco ciano) o della luce (calda);
* **qualsiasi pannello** (cartoncino, tela dipinta, stoffa, foglio già
  stampato): cerca le zone colorate grandi e uniformi tra il giallo e
  l'azzurro e dà un giudizio su ciascuna.

Le soglie del giudizio vengono dalle prove sintetiche: il programma trova il
pannello già da ``d >= 14`` e purezza ``d/G >= 0.16``, ma a quel limite la
scontornatura è pessima (con ``d = 22`` l'errore era dieci volte quello di
un verde con ``d = 85``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import panel_sheet as sheet

# Giudizi, dal peggiore al migliore.
GRADE_NAMES = ("non adatto", "al limite", "buono", "ottimo")
# (giudizio, d minimo, purezza minima): valori video 0-255 misurati sul pannello.
GRADE_RULES = ((3, 60.0, 0.40), (2, 40.0, 0.30), (1, 20.0, 0.20))
# Sotto questa purezza (soglia del "buono") l'analisi avvisa che il verde è debole.
WEAK_GREEN_PURITY = GRADE_RULES[1][2]
# Pixel considerati "saturati" (verde al massimo): la misura è falsata.
CLIP_LEVEL = 250
# Risoluzione del foglio raddrizzato per le misure (pixel per millimetro).
RECTIFIED_PX_MM = 4.0


@dataclass
class ColorReading:
    """Colore di una zona come lo vede la telecamera (valori video 0-255)."""

    label: str                                   # "campione 7", "zona 1"
    rgb: tuple[float, float, float]              # colore tipico (mediana) R, G, B
    clipped: float = 0.0                         # frazione di pixel con il verde saturato
    spread: float = 0.0                          # variabilità di d nella zona (scarto interquartile)
    area_frac: float | None = None               # frazione dell'immagine (solo zone)
    center: tuple[float, float] | None = None    # centro in pixel dell'immagine
    outline: np.ndarray | None = None            # contorno (pixel) per l'immagine annotata
    printed_rgb: tuple[int, int, int] | None = None   # colore nel file (solo campioni)
    visible: bool = True                         # False se il campione è fuori inquadratura
    grade: int = 0
    reasons: list[str] = field(default_factory=list)

    @property
    def d(self) -> float:
        """Differenza di verde G - max(R, B): la misura usata dal programma."""
        r, g, b = self.rgb
        return g - max(r, b)

    @property
    def purity(self) -> float:
        """Purezza d / G (indipendente dalla luminosità)."""
        return self.d / max(self.rgb[1], 1.0)

    @property
    def hue(self) -> float:
        """Tinta in gradi (0 rosso, 60 giallo, 120 verde, 180 ciano, 240 blu)."""
        return hue_deg(self.rgb)

    @property
    def score(self) -> float:
        """Punteggio per la classifica: intensità del verde, penalizzata se poco puro."""
        return self.d * min(max(self.purity, 0.0) / 0.35, 1.0)


@dataclass
class CheckResult:
    """Risultato della verifica di un'immagine (o di più fotogrammi di un video)."""

    mode: str                                    # "foglio" | "zone"
    readings: list[ColorReading]
    paper_rgb: tuple[float, float, float] | None = None   # bianco della carta (solo foglio)
    markers: int = 0                             # marcatori ArUco trovati
    frames: int = 1                              # fotogrammi usati
    homography: np.ndarray | None = None         # foglio (mm) -> immagine
    notes: list[str] = field(default_factory=list)

    @property
    def best(self) -> ColorReading | None:
        """La zona o il campione migliore (punteggio più alto) tra quelli visibili."""
        vis = [r for r in self.readings if r.visible]
        return max(vis, key=lambda r: r.score) if vis else None


# ---------------------------------------------------------------------------
# Misure di colore e giudizio
# ---------------------------------------------------------------------------

def hue_deg(rgb) -> float:
    """Tinta HSV in gradi di un colore (R, G, B); NaN per un grigio."""
    r, g, b = (float(v) for v in rgb)
    mx, mn = max(r, g, b), min(r, g, b)
    c = mx - mn
    if c < 1e-6:
        return float("nan")
    if mx == r:
        h = ((g - b) / c) % 6.0
    elif mx == g:
        h = (b - r) / c + 2.0
    else:
        h = (r - g) / c + 4.0
    return 60.0 * h


def judge(rd: ColorReading) -> ColorReading:
    """Assegna giudizio e motivi a una lettura (la modifica e la ritorna)."""
    r, g, b = rd.rgb
    d, p = rd.d, rd.purity
    rd.grade = 0
    for grade, d_min, p_min in GRADE_RULES:
        if d >= d_min and p >= p_min:
            rd.grade = grade
            break
    reasons: list[str] = []
    if not rd.visible:
        rd.reasons = ["fuori inquadratura o coperto: non misurato"]
        return rd
    if d <= 0:
        # Il caso del foglio giallo-oliva: per la telecamera non è proprio verde.
        if r >= b:
            reasons.append(f"per la telecamera non è verde: il rosso ({r:.0f}) è alto quanto il "
                           f"verde ({g:.0f}), quindi appare giallo/oliva")
        else:
            reasons.append(f"per la telecamera non è verde: il blu ({b:.0f}) è alto quanto il "
                           f"verde ({g:.0f}), quindi appare azzurro")
    elif rd.grade < 3:
        # Quanto manca all'ottimo, con le due misure del programma.
        if d < GRADE_RULES[0][1]:
            reasons.append(f"verde poco intenso: G - max(R,B) = {d:.0f} (ottimo da {GRADE_RULES[0][1]:.0f})")
        if p < GRADE_RULES[0][2]:
            reasons.append(f"verde poco puro: purezza {p:.2f} (ottimo da {GRADE_RULES[0][2]:.2f})")
        # Perché: tinta sbilanciata o colore slavato.
        h = rd.hue
        if not math.isnan(h) and h < 100:
            reasons.append("tende al giallo (troppo rosso): serve un verde più freddo, verso l'azzurro")
        elif not math.isnan(h) and h > 165:
            reasons.append("tende all'azzurro (troppo blu): serve un verde più caldo")
        if min(r, b) > 0.55 * g:
            reasons.append("colore slavato (poco saturo): carta che assorbe l'inchiostro, "
                           "troppa luce o riflessi")
    if g < 60 and rd.clipped < 0.05:
        reasons.append("troppo scuro: serve più luce sul pannello (o esposizione più alta)")
    if rd.clipped > 0.2:
        reasons.append("sovraesposto (verde al massimo): abbassa l'esposizione, il colore "
                       "reale è probabilmente migliore di così")
    if rd.spread > 25:
        reasons.append("colore non uniforme (riflesso, ombra o pieghe?): misura incerta")
    rd.reasons = reasons
    return rd


def _region_reading(img: np.ndarray, mask: np.ndarray, label: str) -> ColorReading | None:
    """Lettura robusta (mediane) dei pixel ``img`` (BGR uint8) dove ``mask`` è vera."""
    px = img[mask.astype(bool)]
    if len(px) < 20:
        return None
    med = np.median(px, axis=0)                     # B, G, R
    d = px[:, 1].astype(np.float32) - np.maximum(px[:, 0], px[:, 2]).astype(np.float32)
    q75, q25 = np.percentile(d, [75, 25])
    return ColorReading(label=label, rgb=(float(med[2]), float(med[1]), float(med[0])),
                        clipped=float(np.mean(px[:, 1] >= CLIP_LEVEL)), spread=float(q75 - q25))


# ---------------------------------------------------------------------------
# Modo 1: foglio di prova con i marcatori
# ---------------------------------------------------------------------------

def find_sheet(img: np.ndarray) -> tuple[np.ndarray | None, int]:
    """Omografia foglio (mm) -> immagine dai marcatori ArUco: ``(H, marcatori trovati)``.

    Servono almeno 2 dei 4 marcatori (8 angoli noti); ``H`` è None altrimenti.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dic = sheet._aruco_dictionary()
    if hasattr(cv2.aruco, "ArucoDetector"):
        corners, ids, _ = cv2.aruco.ArucoDetector(dic, cv2.aruco.DetectorParameters()).detectMarkers(gray)
    else:                                                       # OpenCV < 4.7
        corners, ids, _ = cv2.aruco.detectMarkers(gray, dic)
    if ids is None:
        return None, 0
    src, dst, seen = [], [], set()
    for c, mid in zip(corners, ids.ravel()):
        mid = int(mid)
        if mid not in sheet.MARKER_POS_MM or mid in seen:
            continue
        seen.add(mid)
        x0, y0 = sheet.MARKER_POS_MM[mid]
        m = sheet.MARKER_MM
        # Angoli del marcatore nell'ordine di OpenCV: alto-sx, alto-dx, basso-dx, basso-sx.
        src += [(x0, y0), (x0 + m, y0), (x0 + m, y0 + m), (x0, y0 + m)]
        dst += [tuple(p) for p in c.reshape(4, 2)]
    if len(seen) < 2:
        return None, len(seen)
    h, _ = cv2.findHomography(np.float32(src), np.float32(dst), 0)
    return h, len(seen)


def _rect_outline(h: np.ndarray, rect_mm) -> np.ndarray:
    """Contorno (4, 2) in pixel dell'immagine di un rettangolo del foglio (mm)."""
    x, y, w, hh = rect_mm
    pts = np.float32([[x, y], [x + w, y], [x + w, y + hh], [x, y + hh]]).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, h).reshape(4, 2)


def measure_sheet(img: np.ndarray, h: np.ndarray, markers: int) -> CheckResult:
    """Misura i 12 campioni e il bianco della carta di un foglio di prova trovato."""
    s = RECTIFIED_PX_MM
    size = (int(sheet.SHEET_W_MM * s), int(sheet.SHEET_H_MM * s))
    # Foglio raddrizzato: pixel (u, v) = millimetri * s. M porta il foglio
    # raddrizzato nell'immagine, quindi va usata come mappa inversa.
    m = h @ np.diag([1.0 / s, 1.0 / s, 1.0])
    flat = cv2.warpPerspective(img, m, size, flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP)
    # Quali parti del foglio sono davvero nell'immagine (il resto è nero di riempimento).
    inside = cv2.warpPerspective(np.full(img.shape[:2], 255, np.uint8), m, size,
                                 flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0

    def zone(rect_mm, shrink: float) -> np.ndarray:
        """Maschera della parte interna di un rettangolo (lontano dai bordi)."""
        x, y, w, hh = rect_mm
        mask = np.zeros(size[::-1], bool)
        x0, x1 = int((x + shrink * w) * s), int((x + (1 - shrink) * w) * s)
        y0, y1 = int((y + shrink * hh) * s), int((y + (1 - shrink) * hh) * s)
        mask[y0:y1, x0:x1] = True
        return mask

    readings = []
    for i, printed in enumerate(sheet.swatch_colors()):
        rect = sheet.swatch_rect_mm(i)
        mask = zone(rect, 0.2)                      # 60% centrale: lontano da bordi e scritte
        full = mask & inside
        rd = _region_reading(flat, full, f"campione {i + 1}")
        if rd is None or full.sum() < 0.9 * mask.sum():
            rd = ColorReading(label=f"campione {i + 1}", rgb=(0.0, 0.0, 0.0), visible=False)
        rd.printed_rgb = printed
        rd.outline = _rect_outline(h, rect)
        rd.center = tuple(rd.outline.mean(axis=0))
        readings.append(judge(rd))
    # Bianco della carta tra i campioni: dice di che colore è la luce.
    paper_mask = np.zeros(size[::-1], bool)
    for rect in sheet.paper_rects_mm():
        paper_mask |= zone(rect, 0.0)
    paper = _region_reading(flat, paper_mask & inside, "carta")
    res = CheckResult(mode="foglio", readings=readings, markers=markers, homography=h,
                      paper_rgb=None if paper is None else paper.rgb)
    res.notes = sheet_notes(res)
    return res


def light_note(paper_rgb) -> str | None:
    """Commento sul colore della luce dal bianco della carta (None se neutra)."""
    r, g, b = paper_rgb
    warm = r / max(b, 1.0)          # carta bianca: R/B = 1 con luce neutra
    if warm > 1.25:
        return (f"luce calda: la carta bianca appare gialla/arancio (R {r:.0f}, G {g:.0f}, B {b:.0f}); "
                "con questa luce i verdi tendono al giallo. Meglio una luce neutra (luce del giorno, "
                "lampade da 4000-5500 K) o il bilanciamento del bianco bloccato sulla carta")
    if warm < 0.8:
        return (f"luce fredda: la carta bianca appare azzurra (R {r:.0f}, G {g:.0f}, B {b:.0f}); "
                "i verdi tendono all'azzurro")
    return None


def sheet_notes(res: CheckResult) -> list[str]:
    """Diagnosi d'insieme del foglio di prova: luce, stampante, esposizione."""
    notes = []
    vis = [r for r in res.readings if r.visible]
    if len(vis) < len(res.readings):
        notes.append(f"{len(res.readings) - len(vis)} campioni non misurati (fuori inquadratura o "
                     "coperti): riprendi il foglio intero")
    if res.paper_rgb is not None:
        ln = light_note(res.paper_rgb)
        if ln:
            notes.append(ln)
    if not vis:
        return notes
    # Spostamento di tinta "dovuto alla stampa": confronto tra la tinta del file
    # e quella vista, dopo aver tolto il colore della luce (divido per la carta).
    if res.paper_rgb is not None and min(res.paper_rgb) > 30:
        pr = np.array(res.paper_rgb, float)
        shifts = []
        for rd in vis:
            balanced = np.array(rd.rgb, float) / pr * 255.0
            hv, hp = hue_deg(balanced), hue_deg(rd.printed_rgb)
            if not (math.isnan(hv) or math.isnan(hp)):
                shifts.append(hv - hp)
        if shifts and float(np.median(shifts)) < -25:
            notes.append(
                f"la stampa tende al giallo (in media {-float(np.median(shifts)):.0f}° di tinta "
                "verso il giallo anche correggendo la luce): la stampante sta usando poco ciano. "
                "Controlla il livello della cartuccia del ciano e fai la pulizia delle testine "
                "e la stampa di prova degli ugelli")
    if sum(r.clipped > 0.2 for r in vis) >= 3:
        notes.append("immagine sovraesposta: blocca l'esposizione più bassa (tocca il foglio sullo "
                     "schermo e abbassa la luminosità)")
    return notes


# ---------------------------------------------------------------------------
# Modo 2: qualsiasi pannello (zone colorate uniformi)
# ---------------------------------------------------------------------------

def find_color_regions(img: np.ndarray, max_regions: int = 5, min_area_frac: float = 0.004
                       ) -> list[ColorReading]:
    """Zone grandi, uniformi e compatte con tinta tra il giallo e l'azzurro.

    Sono i candidati "pannello": un foglio, un cartoncino, una tela dipinta.
    La tinta va da 45° (giallo-arancio) a 200° (azzurro) apposta: così anche
    un pannello che *dovrebbe* essere verde ma esce giallo o azzurro viene
    trovato e giudicato, invece di essere ignorato. Pelle, legno, pareti
    bianche, grigi e blu scuri restano fuori.
    """
    # Lavoro su una copia piccola: le zone sono grandi e i colori medi non cambiano.
    scale = 640.0 / max(img.shape[:2])
    small = img if scale >= 1 else cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    scale = min(scale, 1.0)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hue = hsv[..., 0].astype(np.float32) * 2.0             # OpenCV: H in 0-179
    sat = hsv[..., 1].astype(np.float32) / 255.0
    val = hsv[..., 2].astype(np.float32) / 255.0
    colored = (hue >= 45) & (hue <= 200) & (sat >= 0.2) & (val >= 0.15)
    # Uniformità: il pannello è liscio, una pianta o un oggetto pieno di dettagli no.
    f = small.astype(np.float32)
    mean = cv2.blur(f, (7, 7))
    var = cv2.blur(f * f, (7, 7)) - mean * mean
    smooth = np.sqrt(np.maximum(var, 0).max(axis=2)) < 12.0
    mask = (colored & smooth).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    total = mask.size
    cands = []
    for k in range(1, n):
        area = stats[k, cv2.CC_STAT_AREA]
        if area < min_area_frac * total:
            continue
        comp = (labels == k).astype(np.uint8)
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = max(contours, key=cv2.contourArea)
        hull = cv2.convexHull(cnt)
        solidity = area / max(cv2.contourArea(hull), 1.0)     # 1 = forma piena e convessa
        cands.append((area * solidity ** 2, k, area, cnt, solidity))
    cands.sort(key=lambda c: -c[0])
    readings = []
    for rank, (_, k, area, cnt, solidity) in enumerate(cands[:max_regions], start=1):
        # Colore dall'interno della zona (lontano dai bordi sfumati).
        comp = (labels == k).astype(np.uint8)
        inner = cv2.erode(comp, np.ones((5, 5), np.uint8))
        if inner.sum() < 20:
            inner = comp
        rd = _region_reading(small, inner, f"zona {rank}")
        if rd is None:
            continue
        rd.area_frac = area / total
        rd.outline = cnt.reshape(-1, 2).astype(np.float32) / scale
        # Centro di massa della zona (i punti del contorno non sono uniformi).
        mom = cv2.moments(comp, binaryImage=True)
        rd.center = (mom["m10"] / mom["m00"] / scale, mom["m01"] / mom["m00"] / scale)
        if solidity < 0.7:
            rd.reasons.append("forma irregolare: forse non è un pannello")
        extra = rd.reasons
        judge(rd)
        rd.reasons += extra
        readings.append(rd)
    return readings


def where(center, shape) -> str:
    """Posizione a parole di un punto nell'immagine ("al centro", "in alto a sinistra", ...)."""
    x, y = center
    h, w = shape[:2]
    col = "a sinistra" if x < w / 3 else ("a destra" if x > 2 * w / 3 else "")
    row = "in alto" if y < h / 3 else ("in basso" if y > 2 * h / 3 else "")
    txt = " ".join(t for t in (row, col) if t)
    return txt or "al centro"


# ---------------------------------------------------------------------------
# Ingresso: immagine o video
# ---------------------------------------------------------------------------

def check_image(img: np.ndarray) -> CheckResult:
    """Verifica di una sola immagine BGR uint8: foglio di prova se ci sono i marcatori."""
    h, markers = find_sheet(img)
    if h is not None:
        return measure_sheet(img, h, markers)
    res = CheckResult(mode="zone", readings=find_color_regions(img), markers=markers)
    if markers:
        res.notes.append(f"trovato solo {markers} marcatore del foglio di prova (ne servono 2): "
                         "inquadra il foglio intero, ben a fuoco e senza riflessi")
    return res


def _sheet_quality(res: CheckResult) -> tuple[int, int]:
    """Quanto è "completo" un foglio trovato: marcatori, poi campioni visibili."""
    return res.markers, sum(x.visible for x in res.readings)


def combine_sheet_results(results: list[CheckResult]) -> CheckResult:
    """Unisce le misure del foglio di più fotogrammi (mediana per campione).

    Contorni e omografia vengono dal fotogramma più completo (lo stesso che
    :func:`check_frames` sceglie per l'immagine annotata).
    """
    base = max(results, key=_sheet_quality)
    readings = []
    for i in range(len(base.readings)):
        vis = [r.readings[i] for r in results if r.readings[i].visible]
        src = base.readings[i]
        if not vis:
            readings.append(src)
            continue
        rd = ColorReading(label=src.label, rgb=tuple(np.median([v.rgb for v in vis], axis=0)),
                          clipped=float(np.median([v.clipped for v in vis])),
                          spread=float(np.median([v.spread for v in vis])),
                          printed_rgb=src.printed_rgb, outline=src.outline, center=src.center)
        readings.append(judge(rd))
    papers = [r.paper_rgb for r in results if r.paper_rgb is not None]
    res = CheckResult(mode="foglio", readings=readings, markers=base.markers,
                      frames=len(results), homography=base.homography,
                      paper_rgb=tuple(np.median(papers, axis=0)) if papers else None)
    res.notes = sheet_notes(res)
    return res


def check_frames(frames) -> tuple[CheckResult, np.ndarray]:
    """Verifica più fotogrammi: ritorna il risultato e il fotogramma da annotare.

    Se il foglio di prova compare in qualche fotogramma si uniscono le misure
    di tutti quelli in cui compare; altrimenti si tiene il fotogramma con la
    zona colorata più grande (il pannello più visibile).
    """
    sheet_res, zone_res = [], []
    for img in frames:
        r = check_image(img)
        (sheet_res if r.mode == "foglio" else zone_res).append((r, img))
    if sheet_res:
        best_img = max(sheet_res, key=lambda t: _sheet_quality(t[0]))[1]
        return combine_sheet_results([r for r, _ in sheet_res]), best_img
    if not zone_res:
        raise ValueError("Nessun fotogramma da verificare")

    def biggest(t):
        rs = t[0].readings
        return max((x.area_frac or 0.0) for x in rs) if rs else 0.0

    res, img = max(zone_res, key=biggest)
    res.frames = len(zone_res)
    return res, img


# ---------------------------------------------------------------------------
# Resoconto e immagine annotata
# ---------------------------------------------------------------------------

_GRADE_BGR = {0: (40, 40, 230), 1: (0, 170, 255), 2: (60, 200, 60), 3: (40, 160, 0)}


def annotate(img: np.ndarray, res: CheckResult) -> np.ndarray:
    """Copia dell'immagine con zone/campioni contornati e numerati (colore = giudizio)."""
    out = img.copy()
    th = max(2, int(round(max(img.shape[:2]) / 500)))
    for rd in res.readings:
        if rd.outline is None:
            continue
        color = _GRADE_BGR[rd.grade] if rd.visible else (128, 128, 128)
        cv2.polylines(out, [np.round(rd.outline).astype(np.int32)], True, color, th, cv2.LINE_AA)
        num = rd.label.split()[-1]
        cx, cy = (int(v) for v in rd.center)
        fs = th * 0.6
        (tw, tht), _ = cv2.getTextSize(num, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        org = (cx - tw // 2, cy + tht // 2)
        cv2.putText(out, num, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th + 2, cv2.LINE_AA)
        cv2.putText(out, num, org, cv2.FONT_HERSHEY_SIMPLEX, fs, color, th, cv2.LINE_AA)
    return out


def _rgb_txt(rgb) -> str:
    return f"R {rgb[0]:3.0f} G {rgb[1]:3.0f} B {rgb[2]:3.0f}"


def format_report(res: CheckResult, image_shape=None) -> str:
    """Resoconto leggibile (italiano) della verifica, con la raccomandazione finale."""
    lines = []
    if res.mode == "foglio":
        lines.append(f"Foglio di prova trovato ({res.markers}/4 marcatori"
                     + (f", {res.frames} fotogrammi" if res.frames > 1 else "") + ").")
        if res.paper_rgb is not None:
            lines.append(f"Carta bianca vista dalla telecamera: {_rgb_txt(res.paper_rgb)}")
        lines.append("")
        lines.append(" N.  colore nel file    visto dalla telecamera   G-max(R,B)  purezza  giudizio")
        for rd in res.readings:
            num = rd.label.split()[-1]
            pr = rd.printed_rgb or (0, 0, 0)
            if not rd.visible:
                lines.append(f"{num:>3}  ({pr[0]:3d},{pr[1]:3d},{pr[2]:3d})     (non misurato)")
                continue
            lines.append(f"{num:>3}  ({pr[0]:3d},{pr[1]:3d},{pr[2]:3d})     {_rgb_txt(rd.rgb)}"
                         f"       {rd.d:4.0f}      {rd.purity:5.2f}   {GRADE_NAMES[rd.grade]}")
    else:
        if not res.readings:
            lines.append("Non ho trovato né il foglio di prova né zone colorate grandi e uniformi "
                         "(dal giallo all'azzurro).")
            lines.append("Inquadra il pannello in modo che occupi una buona parte dell'immagine.")
        else:
            lines.append("Nessun foglio di prova nell'immagine: misuro le zone colorate più grandi "
                         "(dal giallo all'azzurro).")
            for rd in res.readings:
                pos = "" if image_shape is None or rd.center is None else f", {where(rd.center, image_shape)}"
                lines.append("")
                lines.append(f"{rd.label.capitalize()} ({100 * (rd.area_frac or 0):.0f}% dell'immagine{pos}): "
                             f"{_rgb_txt(rd.rgb)} -> G-max(R,B) {rd.d:.0f}, purezza {rd.purity:.2f}: "
                             f"{GRADE_NAMES[rd.grade].upper()}")
                for reason in rd.reasons:
                    lines.append(f"   - {reason}")
    if res.notes:
        lines.append("")
        lines += [f"Nota: {n}" for n in res.notes]
    lines.append("")
    lines += recommendation(res)
    return "\n".join(lines)


def recommendation(res: CheckResult) -> list[str]:
    """Cosa fare adesso, in base al risultato."""
    best = res.best
    alternatives = [
        "Alternative che funzionano meglio di un foglio stampato:",
        "  - cartoncino colorato verde brillante (\"verde prato\" o \"smeraldo\", non \"verde mela\" "
        "o \"oliva\"), opaco;",
        "  - fogli di gomma crepla (EVA) verdi, opachi e rigidi;",
        "  - stoffa per chroma key (\"green screen\") tesa su un cartone o un telaio;",
        "  - per un quadro grande: una tela delle stesse misure dipinta con acrilico verde opaco "
        "(verifica il colore con questo comando prima di dipingerla tutta).",
    ]
    if res.mode == "foglio":
        if best is None:
            return ["Nessun campione misurato: riprendi il foglio intero e ben illuminato."]
        num = best.label.split()[-1]
        if best.grade >= 2:
            return [f"CONSIGLIATO: campione {num} ({GRADE_NAMES[best.grade]}). Stampa il pannello con:",
                    f"  python -m greenframe foglio --campione {num} --out pannello_verde.pdf",
                    "(aggiungi --aspect 40x50 per un rettangolo con le proporzioni del tuo quadro)"]
        if best.grade == 1:
            return [f"Il migliore è il campione {num}, ma è solo AL LIMITE: il pannello verrà trovato, "
                    "con bordi e dita meno precisi. Prima di stampare prova a sistemare quanto "
                    "indicato nelle note; altrimenti:",
                    f"  python -m greenframe foglio --campione {num} --out pannello_verde.pdf"] + alternatives
        return ["NESSUN campione è abbastanza verde per la telecamera: con questa stampa e questa luce "
                "un pannello stampato non funziona."] + alternatives
    if best is None:
        return ["Per scegliere il verde da stampare: python -m greenframe foglio --out foglio_prova.pdf, "
                "stampalo, riprendilo e verificalo con questo comando."]
    if best.grade >= 2:
        return [f"La {best.label} va bene come pannello ({GRADE_NAMES[best.grade]})."]
    tail = ["Per trovare il verde giusto per la tua stampante e la tua luce:",
            "  python -m greenframe foglio --out foglio_prova.pdf   (poi stampalo, riprendilo e verificalo)"]
    if best.grade == 1:
        return [f"La {best.label} è AL LIMITE: il pannello verrà trovato, ma con bordi e dita poco "
                "precisi."] + tail + alternatives
    return [f"La {best.label} NON va bene come pannello: il programma non la riconosce come verde."] \
        + tail + alternatives


def check_file(path: str, device: str = "auto", max_frames: int = 8) -> tuple[CheckResult, np.ndarray]:
    """Verifica una foto o un video (fino a ``max_frames`` fotogrammi distribuiti)."""
    from .image_fit import load_image

    suffix = Path(path).suffix.lower().lstrip(".")
    if suffix in ("jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"):
        return check_frames([load_image(path)])
    if suffix in ("heic", "heif"):
        raise ValueError("Le foto HEIC dell'iPhone non sono leggibili: fai uno screenshot della foto, "
                         "oppure riprendi qualche secondo di video (meglio: è il caso reale).")
    # Video: stessa conversione del colore usata dall'analisi.
    from .device import get_device
    from .video_io import FrameConverter, FrameReader, probe

    info = probe(path)
    n = max(info.n_frames, 1)
    wanted = set(np.linspace(0, n - 1, min(max_frames, n)).round().astype(int).tolist())
    frames = []
    with FrameReader(info) as reader:
        conv = FrameConverter(reader.fmt, get_device(device))
        for i, frame in enumerate(reader):
            if i in wanted:
                frames.append(conv.bgr_u8(frame))     # converto solo i fotogrammi scelti
            if i >= max(wanted):
                break
    if not frames:
        raise ValueError(f"Nessun fotogramma letto da {path}")
    return check_frames(frames)


def diagnose_frames(frames) -> list[str]:
    """Spiegazione per l'analisi quando il pannello verde non viene trovato.

    Cerca nei fotogrammi campione la zona colorata più grande e dice com'è
    il suo colore per la telecamera (per esempio un foglio giallo-oliva).
    """
    best = None
    for img in frames:
        for rd in find_color_regions(img, max_regions=1):
            if best is None or (rd.area_frac or 0) > (best.area_frac or 0):
                best = rd
    if best is None:
        return ["Nei fotogrammi non c'è nessuna zona grande e uniforme dal giallo all'azzurro: "
                "il pannello è inquadrato? È ben illuminato?"]
    msg = [f"La zona colorata più grande del video è {_rgb_txt(best.rgb)} "
           f"(G-max(R,B) = {best.d:.0f}, purezza {best.purity:.2f}): {GRADE_NAMES[best.grade]}."]
    if best.grade < 2:
        # Solo i motivi di colore: la forma dipende da cosa c'è attorno al pannello.
        why = [r for r in best.reasons if not r.startswith("forma irregolare")]
        msg.append("Se è il tuo pannello: " + "; ".join(why or ["verde troppo debole"]) + ".")
        msg.append("Controlla il colore con: python -m greenframe verifica <foto o video del pannello>"
                   " (vedi docs/GUIDA_RIPRESE.md, \"Pannello stampato\").")
    return msg
