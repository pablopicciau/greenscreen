"""Correzioni manuali del tracciamento: chiavi, interpolazione, esclusioni.

Come nei programmi professionali, la traccia automatica non viene mai
modificata: le correzioni dell'utente sono uno **strato sopra**, salvato a
parte nella traccia (come l'AdjustTrack di Mocha, che aggiunge "offset" alla
traccia planare invece di sostituirla). Così una nuova analisi del video non
cancella il lavoro fatto a mano, e una correzione si può sempre togliere.

Gli strati, dal basso verso l'alto:

1. **traccia automatica** (``Track.smooth``): un quad per fotogramma, NaN dove
   il quadro non va inserito;
2. **ritracciato** (``tracked``): fotogrammi ricalcolati dal tracker partendo
   da una chiave dell'utente ("Ritraccia da qui", come in Nuke e Blender:
   il tracker riparte dalla posizione corretta);
3. **chiavi** (``keys``): i fotogrammi in cui l'utente ha messo a posto gli
   angoli con il mouse. Nella chiave il quad è *esattamente* quello scelto;
4. **esclusi** (``excluded``): fotogrammi in cui il quadro non va inserito,
   qualunque cosa dica la traccia (per esempio il retro della tela).

Come una chiave influenza i fotogrammi vicini
---------------------------------------------
La correzione di una chiave è misurata **nel piano del pannello**: si
esprimono i 4 angoli scelti dall'utente nelle coordinate del quad automatico
di quel fotogramma (un quadrato unitario deformato in prospettiva). Una
correzione così segue il movimento e la prospettiva del pannello: spostare un
angolo del 2% verso l'esterno resta "2% verso l'esterno" anche mentre il
quadro ruota. È lo stesso principio di Blender, che propaga la posizione
corretta di un piano lungo il movimento stimato e fonde le propagazioni
di due chiavi vicine.

* tra due chiavi vicine (distanza fino a ``2 * radius``) la correzione è
  interpolata linearmente (come Mocha e CVAT);
* altrimenti una correzione svanisce dolcemente entro ``radius`` fotogrammi
  (curva a coseno): un ritocco locale non sposta i fotogrammi lontani, dove
  la traccia automatica era già giusta;
* dove la traccia automatica manca, i fotogrammi tra due "ancore" (chiavi o
  fotogrammi tracciati) di cui almeno una è una chiave vengono interpolati:
  così con qualche chiave si può inserire il quadro anche dove il tracker
  non l'ha trovato, fino al tracciamento completamente manuale
  (una chiave per fotogramma).

Tutto è senza finestra e testabile; l'editor (``editor.py``) usa solo queste
funzioni.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import cv2
import numpy as np

# Quadrato unitario: coordinate "nel piano del pannello" degli angoli
# (alto-sinistra, alto-destra, basso-destra, basso-sinistra, come i quad).
UNIT = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])

# Etichette dei fotogrammi dopo le correzioni (per la timeline dell'editor).
SRC_NONE = "assente"          # nessun inserimento
SRC_AUTO = "automatico"       # traccia automatica, invariata
SRC_RETRACKED = "ritracciato" # ricalcolato dal tracker partendo da una chiave
SRC_CORRECTED = "corretto"    # traccia automatica spostata dalle chiavi vicine
SRC_KEY = "chiave"            # posizione scelta dall'utente
SRC_FILLED = "interpolato"    # tra due ancore, dove la traccia automatica manca
SRC_EXCLUDED = "escluso"      # escluso dall'utente

# Area minima (px²) perché un quad serva da riferimento per le correzioni nel
# piano del pannello: un quad quasi di taglio dà un piano mal definito.
MIN_PLANE_AREA = 50.0
# Una correzione più grande di così (frazione del pannello) non è un ritocco
# ma una posizione del tutto diversa: la chiave vale solo per sé.
MAX_PLANE_DEVIATION = 0.6


def quad_valid(q) -> bool:
    """True se ``q`` è un quad (4, 2) con coordinate finite."""
    q = np.asarray(q, float)
    return q.shape == (4, 2) and bool(np.isfinite(q).all())


def quad_area(q: np.ndarray) -> float:
    """Area (con segno) del quadrilatero, formula del laccio."""
    x, y = q[:, 0], q[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _plane_homography(q: np.ndarray) -> np.ndarray | None:
    """Omografia quadrato unitario -> quad, o None se il quad è degenere."""
    if not quad_valid(q) or abs(quad_area(q)) < MIN_PLANE_AREA:
        return None
    h = cv2.getPerspectiveTransform(UNIT.astype(np.float32), np.asarray(q, np.float32))
    if not np.isfinite(h).all():
        return None
    return h


def _apply(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Applica l'omografia ``h`` a punti (N, 2)."""
    p = np.c_[pts, np.ones(len(pts))] @ h.T
    return p[:, :2] / p[:, 2:3]


def fade(distance: float, radius: float) -> float:
    """Peso di una correzione a ``distance`` fotogrammi: 1 sulla chiave, 0 da ``radius`` in poi.

    Curva a coseno: parte piatta (i fotogrammi accanto alla chiave sono quasi
    identici a lei) e arriva a zero senza scalini, quindi niente scatti.
    """
    if radius <= 0 or distance >= radius:
        return 0.0
    return 0.5 * (1.0 + np.cos(np.pi * distance / radius))


@dataclass
class TrackEdits:
    """Correzioni dell'utente sopra la traccia automatica (vedi il modulo)."""

    keys: dict[int, np.ndarray] = field(default_factory=dict)       # fotogramma -> quad (4, 2)
    tracked: dict[int, np.ndarray] = field(default_factory=dict)    # ritracciati -> quad (4, 2)
    excluded: set[int] = field(default_factory=set)                 # senza inserimento
    radius: int = 12          # fotogrammi entro cui una correzione svanisce (0.4 s a 30 fps)

    # -- stato ------------------------------------------------------------------
    def is_empty(self) -> bool:
        return not (self.keys or self.tracked or self.excluded)

    def copy(self) -> "TrackEdits":
        return copy.deepcopy(self)

    # -- modifiche --------------------------------------------------------------
    def set_key(self, frame: int, quad) -> None:
        """Mette (o sostituisce) una chiave: in quel fotogramma il quad sarà esattamente questo."""
        q = np.asarray(quad, float).reshape(4, 2)
        if not quad_valid(q):
            raise ValueError("Quad non valido per una chiave")
        self.keys[int(frame)] = q.copy()

    def remove_key(self, frame: int) -> bool:
        return self.keys.pop(int(frame), None) is not None

    def set_excluded(self, first: int, last: int, excluded: bool = True) -> None:
        """Esclude (o riammette) i fotogrammi da ``first`` a ``last`` compresi."""
        a, b = sorted((int(first), int(last)))
        if excluded:
            self.excluded.update(range(a, b + 1))
        else:
            self.excluded.difference_update(range(a, b + 1))

    def clear_range(self, first: int, last: int) -> None:
        """Toglie chiavi, ritracciamenti ed esclusioni tra ``first`` e ``last`` compresi."""
        a, b = sorted((int(first), int(last)))
        for d in (self.keys, self.tracked):
            for k in [k for k in d if a <= k <= b]:
                del d[k]
        self.excluded.difference_update(range(a, b + 1))

    def set_tracked(self, quads: dict[int, np.ndarray]) -> None:
        """Registra il risultato di un ritracciamento (fotogrammi validi soltanto)."""
        for k, q in quads.items():
            if quad_valid(q):
                self.tracked[int(k)] = np.asarray(q, float).reshape(4, 2).copy()

    # -- serializzazione -----------------------------------------------------------
    def to_dict(self) -> dict:
        def quads(d):
            return {str(k): np.round(v, 3).tolist() for k, v in sorted(d.items())}

        return {"version": 1, "radius": int(self.radius), "keys": quads(self.keys),
                "tracked": quads(self.tracked), "excluded": _to_ranges(self.excluded)}

    @classmethod
    def from_dict(cls, data: dict | None) -> "TrackEdits":
        if not data:
            return cls()

        def quads(d):
            return {int(k): np.asarray(v, float).reshape(4, 2) for k, v in (d or {}).items()}

        excluded: set[int] = set()
        for a, b in data.get("excluded", []):
            excluded.update(range(int(a), int(b) + 1))
        return cls(keys=quads(data.get("keys")), tracked=quads(data.get("tracked")),
                   excluded=excluded, radius=int(data.get("radius", 12)))


def _to_ranges(frames: set[int]) -> list[list[int]]:
    """{3, 4, 5, 9} -> [[3, 5], [9, 9]]: compatto nel file della traccia."""
    out: list[list[int]] = []
    for f in sorted(frames):
        if out and f == out[-1][1] + 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out


def describe(edits: TrackEdits) -> str:
    """Riassunto delle correzioni per i messaggi: "3 chiavi, 1 fotogramma ritracciato, ..."."""
    def n(count, one, many):
        return f"{count} {one if count == 1 else many}"

    return ", ".join([n(len(edits.keys), "chiave", "chiavi"),
                      n(len(edits.tracked), "fotogramma ritracciato", "fotogrammi ritracciati"),
                      n(len(edits.excluded), "fotogramma escluso", "fotogrammi esclusi")])


# ---------------------------------------------------------------------------
# Applicazione delle correzioni
# ---------------------------------------------------------------------------

@dataclass
class Resolved:
    """Risultato delle correzioni: quad finali e provenienza di ogni fotogramma."""

    quads: np.ndarray            # (T, 4, 2), NaN = nessun inserimento
    source: list[str]            # (T,) una delle costanti SRC_*


def _plane_offsets(base: np.ndarray, keys: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """Correzione di ogni chiave nel piano del pannello: angoli della chiave
    nelle coordinate del quad di base, meno il quadrato unitario.

    Restano fuori le chiavi senza un quad di base utilizzabile (pannello non
    tracciato o visto di taglio) e quelle che spostano il pannello di molto
    (non è un ritocco, è un'altra posizione): valgono solo nel loro fotogramma
    e come ancore per l'interpolazione.
    """
    out = {}
    for k, key in keys.items():
        if not (0 <= k < len(base)):
            continue
        h = _plane_homography(base[k])
        if h is None:
            continue
        try:
            u = _apply(np.linalg.inv(h), key)
        except np.linalg.LinAlgError:
            continue
        delta = u - UNIT
        if np.isfinite(delta).all() and np.abs(delta).max() <= MAX_PLANE_DEVIATION:
            out[k] = delta
    return out


def _correction_at(t: int, offsets: dict[int, np.ndarray], order: list[int], radius: int):
    """Correzione nel piano (4, 2) per il fotogramma ``t``, o None se nulla."""
    if not order:
        return None
    i = np.searchsorted(order, t)
    left = order[i - 1] if i > 0 else None
    right = order[i] if i < len(order) else None
    if right is not None and right == t:
        return offsets[t]
    if left is not None and right is not None and right - left <= 2 * radius:
        # Tra due chiavi vicine: interpolazione lineare delle correzioni.
        s = (t - left) / (right - left)
        return (1.0 - s) * offsets[left] + s * offsets[right]
    # Altrimenti ogni chiave agisce da sola e svanisce entro ``radius``.
    corr = np.zeros((4, 2))
    used = False
    for k in (left, right):
        if k is None:
            continue
        w = fade(abs(t - k), radius)
        if w > 0:
            corr += w * offsets[k]
            used = True
    return corr if used else None


def resolve(auto: np.ndarray, edits: TrackEdits | None) -> Resolved:
    """Quad finali dopo le correzioni dell'utente.

    ``auto``: (T, 4, 2) traccia automatica con NaN dove manca. Il risultato ha
    la stessa forma: è quello che il rendering userà.
    """
    auto = np.asarray(auto, float)
    n = len(auto)
    edits = edits or TrackEdits()
    # 1) Base: traccia automatica, sostituita dove è stata ritracciata.
    base = auto.copy()
    source = [SRC_AUTO if quad_valid(base[t]) else SRC_NONE for t in range(n)]
    for t, q in edits.tracked.items():
        if 0 <= t < n:
            base[t] = q
            source[t] = SRC_RETRACKED
    out = base.copy()
    # 2) Correzioni delle chiavi nel piano del pannello, sui fotogrammi con una base.
    keys = {k: q for k, q in edits.keys.items() if 0 <= k < n}
    offsets = _plane_offsets(base, keys)
    order = sorted(offsets)
    if order:
        for t in range(n):
            if not quad_valid(base[t]) or t in keys:
                continue
            corr = _correction_at(t, offsets, order, edits.radius)
            if corr is None or np.abs(corr).max() < 1e-9:
                continue
            h = _plane_homography(base[t])
            if h is None:
                continue
            out[t] = _apply(h, UNIT + corr)
            source[t] = SRC_CORRECTED
    # 3) Le chiavi valgono esattamente.
    for k, q in keys.items():
        out[k] = q
        source[k] = SRC_KEY
    # 4) Buchi della traccia: interpolati tra due ancore se almeno una è una chiave.
    _fill_gaps(out, source, set(keys))
    # 5) Esclusioni: vincono su tutto.
    for t in edits.excluded:
        if 0 <= t < n:
            out[t] = np.nan
            source[t] = SRC_EXCLUDED
    return Resolved(out, source)


def _fill_gaps(out: np.ndarray, source: list[str], keys: set[int]) -> None:
    """Riempie i fotogrammi senza quad tra due ancore, se almeno una è una chiave.

    Interpolazione lineare degli angoli (come i "keyframe" di CVAT): con
    chiavi ogni pochi fotogrammi si può tracciare a mano anche un pannello
    che il tracker non vede. I buchi della traccia automatica senza chiavi
    restano buchi: lì il tracker ha deciso di non inserire (per esempio il
    retro della tela durante un reveal).
    """
    n = len(out)
    anchors = [t for t in range(n) if quad_valid(out[t])]
    for a, b in zip(anchors, anchors[1:]):
        if b - a <= 1 or not (a in keys or b in keys):
            continue
        for t in range(a + 1, b):
            s = (t - a) / (b - a)
            out[t] = (1.0 - s) * out[a] + s * out[b]
            source[t] = SRC_FILLED


# ---------------------------------------------------------------------------
# Annulla / ripeti
# ---------------------------------------------------------------------------

class EditHistory:
    """Annulla/ripeti a istantanee: le correzioni sono piccole, copiarle costa poco."""

    def __init__(self, limit: int = 200):
        self.undo_stack: list[TrackEdits] = []
        self.redo_stack: list[TrackEdits] = []
        self.limit = limit

    def push(self, state: TrackEdits) -> None:
        """Da chiamare *prima* di una modifica, con lo stato attuale."""
        self.undo_stack.append(state.copy())
        if len(self.undo_stack) > self.limit:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def undo(self, current: TrackEdits) -> TrackEdits | None:
        if not self.undo_stack:
            return None
        self.redo_stack.append(current.copy())
        return self.undo_stack.pop()

    def redo(self, current: TrackEdits) -> TrackEdits | None:
        if not self.redo_stack:
            return None
        self.undo_stack.append(current.copy())
        return self.redo_stack.pop()

    @property
    def can_undo(self) -> bool:
        return bool(self.undo_stack)

    @property
    def can_redo(self) -> bool:
        return bool(self.redo_stack)
