"""Accesso ai fotogrammi per l'editor del tracciamento.

Un editor deve saltare a qualunque fotogramma all'istante (cursore della
timeline, frecce, riproduzione). Rileggere il video con FFmpeg dall'inizio a
ogni salto sarebbe lento, e la ricerca per tempo dei lettori video non sempre
cade sul fotogramma esatto. Come fanno i programmi professionali (la cache
in RAM di Mocha e Nuke, i "proxy" di Blender e Resolve), il video viene letto
**una volta sola**, in ordine, e ogni fotogramma viene tenuto in memoria
rimpicciolito e compresso in JPEG:

* 450 fotogrammi (15 s) a 1280 px occupano ~50-60 MB invece di 2.8 GB;
* gli indici sono esattamente quelli dell'analisi (stesso lettore, stessa
  conversione del colore, HDR compreso).

Per le operazioni che richiedono la piena risoluzione (ritracciare, agganciare
gli angoli ai bordi) ci sono :func:`iter_frames` e :func:`read_frame`, che
leggono solo i fotogrammi richiesti.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Callable, Iterator

import cv2
import numpy as np

from .device import get_device
from .video_io import FrameConverter, FrameReader, probe

ProgressFn = Callable[[int, int], None]     # (fatti, totale); può sollevare un'eccezione per annullare


class FrameCache:
    """Fotogrammi rimpiccioliti (JPEG in memoria), letti una volta sola."""

    def __init__(self, video_path: str, max_side: int = 1280, quality: int = 90,
                 device: str = "auto", progress: ProgressFn | None = None, keep_decoded: int = 24):
        info = probe(video_path)
        self.video_path = video_path
        self.width, self.height, self.fps = info.width, info.height, info.fps
        # Fattore video -> anteprima (mai ingrandire).
        self.scale = min(1.0, max_side / max(info.width, info.height))
        self._jpegs: list[bytes] = []
        self._decoded: OrderedDict[int, np.ndarray] = OrderedDict()   # ultimi fotogrammi decodificati
        self._keep = keep_decoded
        total = max(info.n_frames, 1)
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        size = (max(1, round(info.width * self.scale)), max(1, round(info.height * self.scale)))
        with FrameReader(info) as reader:
            conv = FrameConverter(reader.fmt, get_device(device))
            for i, frame in enumerate(reader):
                img = conv.bgr_u8(frame)
                if self.scale < 1.0:
                    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
                ok, buf = cv2.imencode(".jpg", img, params)
                if not ok:
                    raise RuntimeError(f"Impossibile comprimere il fotogramma {i}")
                self._jpegs.append(buf.tobytes())
                if progress is not None:
                    progress(i + 1, total)

    def __len__(self) -> int:
        return len(self._jpegs)

    @property
    def size(self) -> tuple[int, int]:
        """Dimensioni (larghezza, altezza) delle anteprime."""
        return (max(1, round(self.width * self.scale)), max(1, round(self.height * self.scale)))

    def get(self, i: int) -> np.ndarray:
        """Anteprima BGR uint8 del fotogramma ``i`` (con una piccola cache dei decodificati)."""
        i = int(min(max(i, 0), len(self._jpegs) - 1))
        if i in self._decoded:
            self._decoded.move_to_end(i)
            return self._decoded[i]
        img = cv2.imdecode(np.frombuffer(self._jpegs[i], np.uint8), cv2.IMREAD_COLOR)
        self._decoded[i] = img
        if len(self._decoded) > self._keep:
            self._decoded.popitem(last=False)
        return img

    def memory_mb(self) -> float:
        """Memoria occupata dalle anteprime compresse (MB)."""
        return sum(len(b) for b in self._jpegs) / 2**20


def iter_frames(video_path: str, first: int, last: int, reverse: bool = False,
                device: str = "auto") -> Iterator[tuple[int, np.ndarray]]:
    """Fotogrammi a piena risoluzione ``first..last`` (compresi) come ``(indice, BGR)``.

    Il video si legge in ordine dall'inizio: i fotogrammi prima di ``first``
    vengono solo decodificati (non convertiti), quindi costano poco. Con
    ``reverse`` l'ordine è all'indietro: i fotogrammi richiesti vengono
    tenuti nel formato compatto del video (YUV, metà memoria del BGR) e
    convertiti uno alla volta.
    """
    if last < first:
        return
    info = probe(video_path)
    with FrameReader(info) as reader:
        conv = FrameConverter(reader.fmt, get_device(device))
        if not reverse:
            for i, frame in enumerate(reader):
                if i > last:
                    break
                if i >= first:
                    yield i, conv.bgr_u8(frame)
            return
        kept = {}
        for i, frame in enumerate(reader):
            if i > last:
                break
            if i >= first:
                kept[i] = frame
        for i in sorted(kept, reverse=True):
            yield i, conv.bgr_u8(kept.pop(i))


def read_frame(video_path: str, index: int, device: str = "auto") -> np.ndarray:
    """Un fotogramma a piena risoluzione (BGR uint8)."""
    for _, img in iter_frames(video_path, index, index, device=device):
        return img
    raise IndexError(f"Il video ha meno di {index + 1} fotogrammi")
