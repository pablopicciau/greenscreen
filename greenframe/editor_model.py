"""Stato e azioni dell'editor del tracciamento, senza finestra (testabile).

La finestra (``editor.py``) disegna e passa i clic e i tasti a questa classe;
qui c'è tutto ciò che decide *cosa succede*: quale fotogramma si guarda,
quale angolo si sta trascinando, come una modifica diventa una chiave, cosa
annullare, di che colore è ogni fotogramma nella timeline.

Scelte prese dai programmi di riferimento:

* trascinare un angolo crea (o aggiorna) una **chiave** in quel fotogramma
  partendo dal quad che si vede, come l'"auto keyframe" di Blender e i
  keyframe di Nuke: gli altri tre angoli restano dove sono;
* trascinando *dentro* il quad si sposta tutto il quadro (la "surface" di
  Mocha);
* la timeline è colorata come il "semaforo" di Nuke: dove la traccia
  automatica è debole (lato ricostruito, posizione solo prevista) si vede a
  colpo d'occhio, e "Prossimo dubbio" ci salta sopra;
* annulla/ripeti per ogni operazione.
"""

from __future__ import annotations

import numpy as np

from .track_edit import (SRC_AUTO, SRC_CORRECTED, SRC_EXCLUDED, SRC_FILLED, SRC_KEY, SRC_NONE,
                         SRC_RETRACKED, EditHistory, Resolved, TrackEdits, describe, quad_valid,
                         resolve)
from .tracker import STATUS_LOST, STATUS_MODEL, STATUS_OK, STATUS_PREDICTED, Track

# Colori della timeline e del contorno del quadro (formato Tk "#rrggbb").
COLORS = {
    "ok": "#3fae5a",              # automatico, misurato
    "model": "#e0a030",           # automatico, un lato ricostruito
    "predicted": "#d9772b",       # automatico, posizione solo prevista
    SRC_RETRACKED: "#3fa7d6",     # ricalcolato da una chiave
    SRC_CORRECTED: "#c86bd6",     # spostato dalle chiavi vicine
    SRC_KEY: "#ff5cf0",           # deciso a mano
    SRC_FILLED: "#9f7ae0",        # interpolato tra le chiavi
    SRC_EXCLUDED: "#6b6b6b",      # escluso
    SRC_NONE: "#2b2b2b",          # nessun quadro
}

# Spiegazione breve di ogni stato, per la barra di stato dell'editor.
DESCRIPTIONS = {
    "ok": "automatico: pannello misurato",
    "model": "automatico: un lato ricostruito (coperto o fuori campo), controllalo",
    "predicted": "automatico: posizione solo prevista, controllala",
    SRC_RETRACKED: "ritracciato da una tua chiave",
    SRC_CORRECTED: "automatico, spostato dalle tue chiavi vicine",
    SRC_KEY: "chiave: posizione decisa da te",
    SRC_FILLED: "interpolato tra le chiavi",
    SRC_EXCLUDED: "escluso: qui il quadro non viene inserito",
    SRC_NONE: "nessun quadro in questo fotogramma",
}

# Distanza (pixel dello schermo) entro cui un clic "prende" un angolo.
HIT_RADIUS = 14.0


def point_in_quad(p, quad) -> bool:
    """True se il punto ``p`` è dentro il quad (convesso o quasi)."""
    import cv2

    return cv2.pointPolygonTest(np.asarray(quad, np.float32).reshape(-1, 1, 2),
                                (float(p[0]), float(p[1])), False) >= 0


class EditorModel:
    """Traccia + correzioni in lavorazione, fotogramma corrente, selezione, annulla."""

    def __init__(self, track: Track):
        self.track = track
        n = track.n_frames
        self.auto = track.smooth if track.smooth is not None else np.full((n, 4, 2), np.nan)
        self.edits: TrackEdits = track.edits.copy()     # copia di lavoro
        self.history = EditHistory()
        self.frame = 0
        self.selected: int | None = None                # angolo selezionato (0-3)
        self.dirty = False
        self._resolved: Resolved | None = None
        self._drag_start: tuple[np.ndarray, np.ndarray] | None = None   # (punto, quad) a inizio trascinamento

    # -- lettura ------------------------------------------------------------------
    @property
    def n_frames(self) -> int:
        return self.track.n_frames

    def resolved(self) -> Resolved:
        if self._resolved is None:
            self._resolved = resolve(self.auto, self.edits)
        return self._resolved

    def _changed(self) -> None:
        self._resolved = None
        self.dirty = True

    def quad(self, t: int | None = None) -> np.ndarray | None:
        """Quad finale nel fotogramma ``t`` (corrente se None), o None."""
        t = self.frame if t is None else t
        if not 0 <= t < self.n_frames:
            return None
        q = self.resolved().quads[t]
        return q.copy() if quad_valid(q) else None

    def kind(self, t: int | None = None) -> str:
        """Stato del fotogramma per colori e descrizioni (chiave di COLORS)."""
        t = self.frame if t is None else t
        src = self.resolved().source[t]
        if src != SRC_AUTO:
            return src
        st = self.track.status[t] if t < len(self.track.status) else STATUS_LOST
        return {STATUS_OK: "ok", STATUS_MODEL: "model", STATUS_PREDICTED: "predicted"}.get(st, "ok")

    def color(self, t: int | None = None) -> str:
        return COLORS[self.kind(t)]

    def description(self, t: int | None = None) -> str:
        return DESCRIPTIONS[self.kind(t)]

    def keys(self) -> list[int]:
        return sorted(self.edits.keys)

    def timeline_runs(self) -> list[tuple[int, int, str]]:
        """Tratti consecutivi dello stesso colore: ``(primo, ultimo, colore)``."""
        runs: list[tuple[int, int, str]] = []
        for t in range(self.n_frames):
            c = self.color(t)
            if runs and runs[-1][2] == c and runs[-1][1] == t - 1:
                runs[-1] = (runs[-1][0], t, c)
            else:
                runs.append((t, t, c))
        return runs

    # -- navigazione ------------------------------------------------------------------
    def go(self, t: int) -> int:
        self.frame = int(min(max(t, 0), self.n_frames - 1))
        return self.frame

    def next_key(self) -> int | None:
        later = [k for k in self.keys() if k > self.frame]
        return later[0] if later else None

    def prev_key(self) -> int | None:
        earlier = [k for k in self.keys() if k < self.frame]
        return earlier[-1] if earlier else None

    def next_doubtful(self) -> int | None:
        """Prossimo fotogramma con la traccia automatica debole e non ancora corretto."""
        for t in range(self.frame + 1, self.n_frames):
            if self.kind(t) in ("model", "predicted"):
                return t
        return None

    # -- modifiche ------------------------------------------------------------------
    def _snapshot(self) -> None:
        """Da chiamare prima di ogni modifica: rende possibile l'annulla."""
        self.history.push(self.edits)

    def can_edit_here(self) -> bool:
        """C'è un quad da modificare nel fotogramma corrente (non escluso)."""
        return self.quad() is not None

    def hit_corner(self, p, to_screen, radius: float = HIT_RADIUS) -> int | None:
        """Angolo del quad corrente vicino al punto ``p`` (coordinate dello schermo)."""
        q = self.quad()
        if q is None:
            return None
        pts = np.array([to_screen(c) for c in q])
        d = np.linalg.norm(pts - np.asarray(p, float), axis=1)
        k = int(np.argmin(d))
        return k if d[k] <= radius else None

    def begin_drag(self, corner: int | None, point_video) -> bool:
        """Inizio del trascinamento di un angolo (o di tutto il quad se ``corner`` è None)."""
        q = self.quad()
        if q is None:
            return False
        self._snapshot()
        self.selected = corner
        self._drag_start = (np.asarray(point_video, float), q)
        self.edits.set_key(self.frame, q)                # la chiave parte da ciò che si vede
        self._changed()
        return True

    def drag_to(self, point_video) -> None:
        if self._drag_start is None:
            return
        p0, q0 = self._drag_start
        q = q0.copy()
        delta = np.asarray(point_video, float) - p0
        if self.selected is None:
            q = q + delta                                 # tutto il quadro
        else:
            q[self.selected] = q0[self.selected] + delta
        self.edits.keys[self.frame] = q
        self._changed()

    def end_drag(self) -> None:
        self._drag_start = None

    def nudge(self, dx: float, dy: float) -> bool:
        """Sposta l'angolo selezionato (o tutto il quad) di (dx, dy) pixel del video."""
        q = self.quad()
        if q is None:
            return False
        self._snapshot()
        if self.selected is None:
            q = q + [dx, dy]
        else:
            q[self.selected] += [dx, dy]
        self.edits.set_key(self.frame, q)
        self._changed()
        return True

    def set_key_quad(self, quad) -> None:
        """Chiave con un quad dato (per esempio quello agganciato ai bordi)."""
        self._snapshot()
        self.edits.set_key(self.frame, quad)
        self._changed()

    def confirm_here(self) -> bool:
        """Chiave con la posizione attuale: "qui è giusto" (limita le correzioni vicine)."""
        q = self.quad()
        if q is None:
            return False
        self.set_key_quad(q)
        return True

    def create_here(self, default_aspect: float = 0.8) -> np.ndarray:
        """Mette un quad dove non c'è: copia del fotogramma più vicino che ne ha uno,
        altrimenti un rettangolo al centro con le proporzioni del pannello."""
        q = None
        for d in range(1, self.n_frames):
            for t in (self.frame - d, self.frame + d):
                if 0 <= t < self.n_frames and t not in self.edits.excluded:
                    q = self.quad(t)
                    if q is not None:
                        break
            if q is not None:
                break
        if q is None:
            w, h = self.track.width, self.track.height
            aspect = self.track.panel_aspect or default_aspect
            qh = 0.4 * h
            qw = min(qh * aspect, 0.8 * w)
            qh = qw / aspect
            cx, cy = w / 2, h / 2
            q = np.array([[cx - qw / 2, cy - qh / 2], [cx + qw / 2, cy - qh / 2],
                          [cx + qw / 2, cy + qh / 2], [cx - qw / 2, cy + qh / 2]])
        self._snapshot()
        self.edits.excluded.discard(self.frame)
        self.edits.set_key(self.frame, q)
        self._changed()
        return q

    def delete_key(self) -> bool:
        if self.frame not in self.edits.keys:
            return False
        self._snapshot()
        self.edits.remove_key(self.frame)
        self._changed()
        return True

    def set_excluded(self, first: int, last: int, excluded: bool) -> None:
        self._snapshot()
        self.edits.set_excluded(first, last, excluded)
        self._changed()

    def toggle_excluded(self) -> bool:
        """Esclude o riammette il fotogramma corrente; ritorna il nuovo stato."""
        now = self.frame not in self.edits.excluded
        self.set_excluded(self.frame, self.frame, now)
        return now

    def clear_corrections(self, first: int, last: int) -> None:
        self._snapshot()
        self.edits.clear_range(first, last)
        self._changed()

    def set_radius(self, radius: int) -> None:
        radius = int(max(0, radius))
        if radius != self.edits.radius:
            self._snapshot()
            self.edits.radius = radius
            self._changed()

    def apply_retrack(self, result: dict[int, np.ndarray], window: tuple[int, int]) -> int:
        """Registra un ritracciamento: sostituisce i ritracciati vecchi nella finestra esaminata."""
        self._snapshot()
        a, b = window
        for k in [k for k in self.edits.tracked if a <= k <= b]:
            del self.edits.tracked[k]
        self.edits.set_tracked(result)
        self._changed()
        return len(result)

    def undo(self) -> bool:
        prev = self.history.undo(self.edits)
        if prev is None:
            return False
        self.edits = prev
        self._changed()
        return True

    def redo(self) -> bool:
        nxt = self.history.redo(self.edits)
        if nxt is None:
            return False
        self.edits = nxt
        self._changed()
        return True

    # -- salvataggio ------------------------------------------------------------------
    def save_to_track(self) -> None:
        """Copia le correzioni nella traccia (che poi va salvata su disco)."""
        self.track.edits = self.edits.copy()
        self.dirty = False

    def summary(self) -> str:
        return describe(self.edits)
