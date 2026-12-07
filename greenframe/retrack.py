"""Ritracciamento da una chiave e aggancio degli angoli ai bordi.

Due strumenti dell'editor, ispirati ai tracker professionali:

* **Ritraccia da qui** (Nuke "track forward/backward" da un keyframe, Blender
  che ricalcola il piano dalla chiave fino alla successiva): l'utente sistema
  gli angoli in un fotogramma dove il tracker aveva sbagliato o perso il
  pannello, e il tracker riparte da quella posizione, in avanti o
  all'indietro, fino alla chiave successiva, alla fine del video o al primo
  fotogramma in cui perde il pannello;
* **Aggancia ai bordi** (come il pulsante "Auto" del nudge di Mocha): dopo
  aver trascinato gli angoli a occhio, la posizione viene rifinita sui bordi
  veri del verde con la stessa precisione sub-pixel dell'analisi.

Entrambi funzionano solo dove il pannello è riconoscibile come verde: dove
non lo è (per esempio un foglio stampato giallo-oliva) restano le chiavi
messe a mano e l'interpolazione tra di esse.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .config import Config
from .detector import detect_quad
from .frame_cache import iter_frames, read_frame
from .keyer import PanelColor
from .smoothing import smooth_track
from .tracker import STATUS_MODEL, STATUS_OK, Track, _quad_iou, track_frames

# Al massimo quanti secondi ritracciare in una volta (all'indietro i
# fotogrammi restano in memoria fino alla fine: un limite serve).
MAX_RETRACK_SECONDS = 20.0


def retrack_window(n_frames: int, fps: float, start: int, direction: int, stop_at: int | None = None,
                   max_seconds: float = MAX_RETRACK_SECONDS) -> tuple[int, int]:
    """Fotogrammi ``(primo, ultimo)`` esaminati da :func:`retrack` (vuoto se primo > ultimo)."""
    limit = max(1, int(round(max_seconds * fps)))
    if direction > 0:
        first = start + 1
        last = n_frames - 1 if stop_at is None else min(n_frames - 1, stop_at - 1)
        last = min(last, first + limit - 1)
    else:
        last = start - 1
        first = 0 if stop_at is None else max(0, stop_at + 1)
        first = max(first, last - limit + 1)
    return first, last


def retrack(video_path: str, track: Track, start: int, quad: np.ndarray, direction: int,
            cfg: Config, stop_at: int | None = None, device: str = "auto",
            progress: Callable[[int], None] | None = None,
            max_seconds: float = MAX_RETRACK_SECONDS) -> dict[int, np.ndarray]:
    """Ritraccia il pannello partendo da ``quad`` nel fotogramma ``start``.

    ``direction``: +1 in avanti, -1 all'indietro. ``stop_at``: fotogramma in
    cui fermarsi (escluso), di solito la chiave successiva. Ritorna
    ``{fotogramma: quad}`` per il tratto continuo ritrovato (vuoto se il
    pannello si perde subito). ``progress(i)`` viene chiamata a ogni
    fotogramma e può sollevare un'eccezione per annullare.
    """
    quad = np.asarray(quad, float).reshape(4, 2)
    first, last = retrack_window(track.n_frames, track.fps, start, direction, stop_at, max_seconds)
    if first > last:
        return {}
    ids: list[int] = []

    def frames():
        # Il tracker vuole solo le immagini, in ordine di elaborazione.
        for i, img in iter_frames(video_path, first, last, reverse=direction < 0, device=device):
            ids.append(i)
            yield img

    color = PanelColor.from_dict(track.panel_color) if track.panel_color else None
    # La chiave è il fotogramma "-1" della sequenza: il tracker parte da lì e,
    # con follow_only, segue soltanto il pannello (nessuna ricerca libera che
    # potrebbe agganciare un altro oggetto verde).
    part = track_frames(frames(), (track.width, track.height), track.fps, cfg, progress=progress,
                        seed=[(-1, quad)], seed_color=color, seed_ratio=track.green_ratio,
                        follow_only=True)
    if part.n_frames == 0:
        return {}
    # Lisciatura come nell'analisi, con la chiave come primo campione sicuro:
    # senza, i primi fotogrammi accanto alla chiave verrebbero estrapolati
    # (all'inizio di un tratto la regressione locale ha dati da un lato solo).
    smooth = smooth_track(_with_seed(part, quad), cfg.track.smooth_half_window,
                          cfg.track.outlier_px)[1:]
    out: dict[int, np.ndarray] = {}
    prev = quad
    for j, k in enumerate(ids[:part.n_frames]):
        # Solo il tratto continuo di misure vere, come nel tracking all'indietro.
        if part.status[j] not in (STATUS_OK, STATUS_MODEL) or not np.isfinite(smooth[j]).all():
            break
        if _quad_iou(prev, smooth[j]) < 0.2:
            break
        out[k] = smooth[j].copy()
        prev = smooth[j]
    return out


def _with_seed(part: Track, quad: np.ndarray) -> Track:
    """Copia di ``part`` con la chiave aggiunta come fotogramma 0, misurato e sicuro."""
    from dataclasses import replace

    def pre(arr, value):
        if arr is None:
            return None
        return np.concatenate([np.asarray([value], dtype=arr.dtype), arr])

    return replace(
        part,
        raw=pre(part.raw, quad), confidence=pre(part.confidence, 1.0),
        status=[STATUS_OK] + list(part.status), panel_luma=pre(part.panel_luma, np.nan),
        hidden_side=pre(part.hidden_side, -1), support=pre(part.support, np.ones(4)),
        edge_width=pre(part.edge_width, np.full(4, np.nan)),
        impostor=pre(part.impostor, np.full(4, np.nan)), strong=pre(part.strong, True),
        reasons=[""] + list(part.reasons), smooth=None,
    )


def refine_quad(video_path: str, track: Track, frame: int, quad: np.ndarray, cfg: Config,
                device: str = "auto", image: np.ndarray | None = None,
                max_move: float = 0.12) -> np.ndarray | None:
    """Aggancia ai bordi del verde un quad messo a occhio nel fotogramma ``frame``.

    Ritorna il quad rifinito, oppure None se il pannello non si riconosce lì
    vicino o se la posizione trovata si allontana troppo da quella scelta
    (più di ``max_move`` volte la diagonale: sarebbe un altro oggetto).
    ``image``: il fotogramma a piena risoluzione, se già letto.
    """
    quad = np.asarray(quad, float).reshape(4, 2)
    img = image if image is not None else read_frame(video_path, frame, device)
    color = PanelColor.from_dict(track.panel_color) if track.panel_color else None
    det = detect_quad(img, cfg.key, cfg.detect, prior=quad, green_ratio=track.green_ratio,
                      diag={}, motion_px=0.0, color=color, reference=quad)
    if det is None and color is not None:
        # Il colore del pannello può essere cambiato: verde generico.
        det = detect_quad(img, cfg.key, cfg.detect, prior=quad, green_ratio=track.green_ratio,
                          diag={}, motion_px=0.0, reference=quad)
    if det is None:
        return None
    from . import geometry as geo

    found = geo.align_to_reference(det.quad, quad)
    diag = float(np.linalg.norm(quad[0] - quad[2]))
    if float(np.linalg.norm(found - quad, axis=1).max()) > max_move * max(diag, 1.0):
        return None
    return found
