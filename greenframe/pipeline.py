"""Pipeline completa: analisi (tracking) e rendering (sostituzione).

Due fasi separate, collegate da un file di traccia JSON:

* ``analyze``: legge il video una volta, trova il quadro in ogni fotogramma,
  liscia le traiettorie e salva la traccia (pochi secondi per un Reel);
* ``render``: rilegge il video e inserisce l'immagine usando la traccia.

Così, per pubblicare lo stesso video con quadri diversi, l'analisi si fa una
volta sola.
"""

from __future__ import annotations

import queue
import sys
import threading
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import geometry as geo
from .blur_estimation import estimate_blur
from .config import Config
from .device import describe, get_device
from .image_fit import load_image
from .panel_check import GRADE_RULES, WEAK_GREEN_PURITY, diagnose_frames
from .render import Renderer
from .smoothing import flag_inconsistent_sides, smooth_track
from .keyer import PanelColor
from .tracker import (STATUS_LOST, STATUS_MODEL, STATUS_OK, STATUS_PREDICTED, Track, backward_starts,
                      discard_weak_segments, merge_backward, normalize_orientation, track_frames,
                      track_segments)
from .video_io import FrameConverter, FrameReader, FrameWriter, VideoInfo, YuvFrame, iter_bgr, probe

Logger = Callable[[str], None]
# Avanzamento per le interfacce: (fase, fotogrammi fatti, totale). Può sollevare
# un'eccezione (es. ``Cancelled``) per interrompere il lavoro.
ProgressCallback = Callable[[str, int, int], None]


class Cancelled(Exception):
    """Lavoro interrotto dall'utente."""


class Progress:
    """Barra di avanzamento minimale su stderr (nessuna dipendenza esterna).

    ``callback`` (facoltativo) riceve lo stesso avanzamento, ad esempio per la
    barra dell'interfaccia grafica.
    """

    def __init__(self, label: str, total: int, enabled: bool = True,
                 callback: ProgressCallback | None = None):
        self.label, self.total, self.enabled = label, max(total, 1), enabled
        self.callback = callback
        self.t0 = time.time()
        self.last = -1.0

    def __call__(self, i: int) -> None:
        if not self.enabled and self.callback is None:
            return
        now = time.time()
        if now - self.last < 0.25 and i + 1 < self.total:
            return
        self.last = now
        if self.callback is not None:
            self.callback(self.label, i + 1, self.total)
        if not self.enabled:
            return
        fps = (i + 1) / max(now - self.t0, 1e-6)
        pct = min(100.0, 100.0 * (i + 1) / self.total)
        sys.stderr.write(f"\r[{self.label}] {pct:5.1f}%  {i + 1}/{self.total}  {fps:5.1f} fot/s")
        sys.stderr.flush()

    def done(self) -> None:
        if self.enabled:
            sys.stderr.write(f"\r[{self.label}] completato in {time.time() - self.t0:.1f} s" + " " * 20 + "\n")


def _log_default(msg: str) -> None:
    print(msg)


def check_video(info: VideoInfo, log: Logger) -> None:
    """Avvisi utili sui video degli smartphone."""
    if info.hdr:
        log("ATTENZIONE: video HDR (" + info.color_transfer + "). Verrà convertito in SDR; "
            "per colori più fedeli disattiva l'HDR nelle impostazioni della fotocamera.")
    if info.width * info.height > 1920 * 1080 * 1.1:
        log(f"Nota: video {info.width}x{info.height} oltre il Full HD: l'elaborazione sarà più lenta.")
    if min(info.width, info.height) < 720:
        # Caso reale: un video passato da WhatsApp arriva a 478x850 e ricompresso.
        log(f"Nota: video a bassa risoluzione ({info.width}x{info.height}). Se è passato da WhatsApp "
            "o da un'altra app di messaggi è stato rimpicciolito e ricompresso: usa il file originale "
            "del telefono (cavo, Google Drive o \"invia come documento\"), bordi e colori saranno "
            "più precisi.")


def analyze(video_path: str, cfg: Config, track_path: str | None = None,
            debug_video: str | None = None, log: Logger = _log_default,
            show_progress: bool = True, progress: ProgressCallback | None = None) -> Track:
    """Fase 1+2: tracking del quadro e smoothing. Ritorna (e salva) la traccia."""
    info = probe(video_path)
    log(f"Video: {info.width}x{info.height}, {info.fps:.3f} fps, ~{info.n_frames} fotogrammi, "
        f"audio: {'sì' if info.has_audio else 'no'}")
    check_video(info, log)

    prog = Progress("analisi", info.n_frames, show_progress, progress)
    device = get_device(cfg.render.device)
    with FrameReader(info) as reader:
        conv = FrameConverter(reader.fmt, device, detail=cfg.detect.chroma_detail)
        # La conversione del colore (GPU) del fotogramma successivo procede in
        # parallelo al rilevamento (CPU) di quello attuale.
        frames = prefetch((conv.bgr_u8(f) for f in reader), 3)
        # Qualche fotogramma rimpicciolito da parte: se il pannello non si trova
        # servono a spiegare perché (per esempio un foglio che esce giallo-oliva).
        samples: list[np.ndarray] = []
        frames = _keep_samples(frames, info.n_frames, samples)
        track = track_frames(frames, (info.width, info.height), info.fps, cfg, prog)
    prog.done()
    # Bersagli sbagliati (es. un verde dello sfondo agganciato mentre il quadro
    # è di spalle): scartati, niente inserimento.
    dropped = discard_weak_segments(track, cfg.track.min_strong_frames)
    if dropped:
        log(f"Scartati {dropped} fotogrammi di un bersaglio che non era il pannello "
            f"(probabilmente un verde dello sfondo).")
    # Quadro che compare di taglio (reveal): tracking all'indietro dal primo
    # istante in cui il pannello è sicuro.
    recovered = _extend_backward(info, track, cfg, device)
    if recovered:
        log(f"Tracking all'indietro: recuperati {recovered} fotogrammi in cui il quadro compare.")
    reoriented = normalize_orientation(track)
    if reoriented:
        log(f"Orientamento degli angoli corretto su {reoriented} fotogrammi (primo aggancio di taglio).")
    fixed = flag_inconsistent_sides(track, cfg.track.aspect_tolerance, cfg.track.trusted_support)
    if fixed:
        log(f"Controllo di coerenza: {len(fixed)} fotogrammi con un lato coperto da un oggetto "
            f"sono stati ricostruiti.")
    track.smooth = smooth_track(track, cfg.track.smooth_half_window, cfg.track.outlier_px)
    if track.edge_width is not None:
        # La focale (anche solo predefinita) serve a riconoscere i lati accanto ai
        # quali si vede lo spessore della tela: lì il motion blur non è misurabile.
        est = estimate_blur(track.edge_width, track.smooth, focal=track.focal,
                            image_size=(track.width, track.height))
        if est is not None:
            track.lens_sigma, track.shutter, info_blur = est
            if not info_blur["shutter_observable"]:
                log("Nota: pannello quasi fermo, tempo di esposizione non misurabile (uso 180°).")
    log(track.summary())
    if track.n_frames and not track.usable_frames:
        log("ERRORE: quadro verde mai trovato. Controlla che il pannello sia ben illuminato "
            "e di un verde saturo (vedi docs/GUIDA_RIPRESE.md).")
        for line in diagnose_frames(samples):
            log("  " + line)
    elif track.green_ratio is not None and track.green_ratio < WEAK_GREEN_PURITY:
        # Trovato, ma con un verde debole: la scontornatura sarà imprecisa.
        log(f"ATTENZIONE: il verde del pannello è debole (purezza {track.green_ratio:.2f}, "
            f"ottimo da {GRADE_RULES[0][2]:.2f}): bordi e dita davanti al pannello saranno "
            "meno precisi. Controlla il colore con 'python -m greenframe verifica' "
            "(vedi docs/GUIDA_RIPRESE.md, \"Pannello stampato\").")
    if track_path:
        kept = _keep_previous_edits(track, track_path)
        if kept:
            log(f"Correzioni manuali conservate dalla traccia precedente: {kept}.")
        track.save(track_path)
        log(f"Traccia salvata in {track_path}")
    if debug_video:
        write_debug_video(info, track, debug_video, cfg, show_progress, progress)
        log(f"Video di debug salvato in {debug_video}")
    return track


def _keep_previous_edits(track: Track, track_path: str) -> str:
    """Riporta nella nuova traccia le correzioni fatte a mano su quella vecchia.

    Le correzioni sono angoli nelle coordinate del video: restano valide se
    il video è lo stesso (stesse dimensioni e stesso numero di fotogrammi),
    anche se l'analisi è cambiata (per esempio con misure del pannello nuove).
    Ritorna una descrizione di ciò che è stato conservato ("" se niente).
    """
    path = Path(track_path)
    if not path.exists() or not track.edits.is_empty():
        return ""
    try:
        old = Track.load(path)
    except Exception:  # noqa: BLE001 - traccia vecchia illeggibile: niente da conservare
        return ""
    if old.edits.is_empty() or (old.width, old.height, old.n_frames) != (track.width, track.height,
                                                                         track.n_frames):
        return ""
    from .track_edit import describe

    track.edits = old.edits
    return describe(old.edits)


def _keep_samples(frames, n_frames: int, store: list, count: int = 8, max_side: int = 640):
    """Passa i fotogrammi invariati, tenendone ``count`` (rimpiccioliti) in ``store``."""
    step = max(n_frames // count, 1)
    for i, frame in enumerate(frames):
        if i % step == step // 2 and len(store) < count:
            scale = max_side / max(frame.shape[:2])
            store.append(frame.copy() if scale >= 1 else
                         cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
        yield frame


def _extend_backward(info: VideoInfo, track: Track, cfg: Config, device) -> int:
    """Tracking all'indietro prima di ogni tratto valido preceduto da fotogrammi
    senza pannello. Rilegge solo i fotogrammi necessari (al massimo
    ``cfg.track.backward_seconds`` prima di ogni tratto) e li percorre a
    ritroso partendo dalla posizione sicura. Ritorna i fotogrammi recuperati.
    """
    if cfg.track.backward_seconds <= 0:
        return 0
    starts = backward_starts(track)
    if not starts:
        return 0
    n_back = max(1, int(round(cfg.track.backward_seconds * track.fps)))
    segs = track_segments(track)
    ranges = []
    for a in starts:
        lo = max(0, a - n_back)
        for _s0, e0 in segs:           # non oltre la fine del tratto precedente
            if e0 < a:
                lo = max(lo, e0 + 1)
        if lo < a:
            ranges.append((lo, a))
    if not ranges:
        return 0
    need = {k for lo, a in ranges for k in range(lo, a)}
    last = max(a for _, a in ranges)
    cache = {}
    with FrameReader(info) as reader:
        conv = FrameConverter(reader.fmt, device, detail=cfg.detect.chroma_detail)
        for i, frame in enumerate(reader):
            if i in need:
                cache[i] = frame
            if i >= last - 1:
                break
    color = PanelColor.from_dict(track.panel_color) if track.panel_color else None
    total = 0
    for lo, a in ranges:
        ids = [k for k in range(a - 1, lo - 1, -1) if k in cache]
        if not ids:
            continue
        # Posizioni di partenza: il primo fotogramma sicuro (e il successivo, per la velocità).
        seed = [(-1, track.raw[a].copy())]
        if a + 1 < track.n_frames and track.status[a + 1] in (STATUS_OK, STATUS_MODEL) \
                and not np.isnan(track.raw[a + 1]).any():
            seed = [(-2, track.raw[a + 1].copy())] + seed
        frames = (conv.bgr_u8(cache[k]) for k in ids)
        back = track_frames(frames, (track.width, track.height), track.fps, cfg, seed=seed,
                            seed_color=color, seed_ratio=track.green_ratio, follow_only=True)
        total += merge_backward(track, back, ids)
    return total


def prefetch(iterable, depth: int = 3):
    """Esegue un generatore in un thread, tenendo pronti fino a ``depth`` elementi.

    PyTorch, OpenCV e le pipe di FFmpeg rilasciano il GIL: lettura,
    conversione sulla GPU ed elaborazione sulla CPU si sovrappongono.
    """
    q: queue.Queue = queue.Queue(maxsize=max(1, depth))
    done = object()
    err: list[BaseException] = []
    stop = threading.Event()      # il consumatore ha smesso (errore o annullamento)

    def put(item) -> bool:
        while not stop.is_set():
            try:
                q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def worker():
        try:
            for item in iterable:
                if not put(item):
                    break
        except BaseException as exc:  # noqa: BLE001 - riportata al chiamante
            err.append(exc)
        finally:
            put(done)

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    try:
        while True:
            item = q.get()
            if item is done:
                break
            yield item
    finally:
        # Se il consumatore si interrompe a metà, il thread non deve restare
        # bloccato con i fotogrammi in memoria.
        stop.set()
        th.join(timeout=5.0)
    if err:
        raise err[0]


def render_frames(video_path: str, track: Track, image_path: str, cfg: Config,
                  log: Logger = _log_default, want_bgr: bool = True):
    """Generatore: ``(indice, YuvFrame originale, RenderResult)`` in ordine.

    Con ``want_bgr=True`` ogni risultato contiene anche l'immagine BGR finale
    (anteprime, benchmark); per scrivere il video bastano i piani YUV.
    """
    if track.smooth is None:
        raise ValueError("La traccia non contiene gli angoli finali (smooth)")
    info = probe(video_path)
    device = get_device(cfg.render.device)
    image = load_image(image_path)
    with FrameReader(info) as reader:
        rend = Renderer(image, track, cfg, device, reader.fmt)
        log(f"Immagine {image.shape[1]}x{image.shape[0]} -> pannello "
            f"{cfg.render.panel_aspect or track.panel_aspect or 1.0:.3f} (modalità '{cfg.render.mode}', "
            f"preparata {rend.prepared.shape[1]}x{rend.prepared.shape[0]}); calcolo su {describe(device)}; "
            f"motion blur: {'sì, otturatore %.0f°' % (360 * rend.shutter) if rend.shutter > 0 else 'no'}; "
            f"nitidezza adattata: sfocatura {rend.lens_sigma:.2f} px")
        for i, frame in enumerate(reader):
            yield i, frame, rend.render(frame, i, want_bgr=want_bgr)


def render(video_path: str, track: Track, image_path: str, out_path: str, cfg: Config,
           log: Logger = _log_default, show_progress: bool = True,
           progress: ProgressCallback | None = None) -> None:
    """Fase 3: genera il video finale con l'immagine inserita.

    Se il lavoro viene interrotto (errore o ``Cancelled`` dal callback) il file
    incompleto viene cancellato.
    """
    info = probe(video_path)
    prog = Progress("rendering", info.n_frames, show_progress, progress)
    try:
        with FrameWriter(out_path, info, cfg.encode, video_path, input_format="yuv420p") as writer:
            frames = prefetch(render_frames(video_path, track, image_path, cfg, log, want_bgr=False), 4)
            for i, _, res in frames:
                writer.write_yuv(YuvFrame(res.y, res.u, res.v))
                prog(i)
    except BaseException:
        Path(out_path).unlink(missing_ok=True)
        raise
    prog.done()
    log(f"Video salvato in {out_path}")


def grab_frame(video_path: str, frame_index: int, device_name: str = "auto") -> np.ndarray:
    """Un fotogramma del video originale (BGR uint8), con rotazione e colore corretti."""
    info = probe(video_path)
    with FrameReader(info) as reader:
        conv = FrameConverter(reader.fmt, get_device(device_name))
        for i, frame in enumerate(reader):
            if i == frame_index:
                return conv.bgr_u8(frame)
    raise IndexError(f"Il video ha meno di {frame_index + 1} fotogrammi")


def preview_images(video_path: str, track: Track, image_path: str, frame_index: int,
                   cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """Un fotogramma originale e lo stesso con il quadro inserito (BGR uint8)."""
    info = probe(video_path)
    device = get_device(cfg.render.device)
    with FrameReader(info) as reader:
        conv = FrameConverter(reader.fmt, device)
        rend = Renderer(load_image(image_path), track, cfg, device, reader.fmt)
        for i, frame in enumerate(reader):
            if i == frame_index:
                return conv.bgr_u8(frame), rend.render(frame, i, want_bgr=True).bgr
    raise IndexError(f"Il video ha meno di {frame_index + 1} fotogrammi")


def preview(video_path: str, track: Track, image_path: str, frame_index: int, out_png: str,
            cfg: Config) -> None:
    """Salva un PNG di un singolo fotogramma: originale | risultato."""
    src, out = preview_images(video_path, track, image_path, frame_index, cfg)
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", np.hstack([src, out]))
    buf.tofile(out_png)  # tofile: funziona anche con percorsi non ASCII su Windows


# ---------------------------------------------------------------------------
# Video di debug
# ---------------------------------------------------------------------------

# Quad corretto a mano nell'editor del tracciamento (magenta).
_MANUAL_COLOR = (255, 80, 255)

_STATUS_COLORS = {
    STATUS_OK: (60, 220, 60),          # verde: misurato
    STATUS_MODEL: (0, 200, 255),       # arancio: un lato ricostruito
    STATUS_PREDICTED: (0, 140, 255),   # arancio scuro: solo predizione
    STATUS_LOST: (40, 40, 255),        # rosso: perso
}


def draw_debug(frame: np.ndarray, track: Track, i: int, finals: np.ndarray | None = None) -> np.ndarray:
    """Disegna sul fotogramma i quad (grezzo e finale), gli angoli e lo stato.

    ``finals``: angoli finali già calcolati (``track.final_quads()``), per non
    ricalcolare le correzioni a ogni fotogramma del video di controllo.
    """
    out = frame.copy()
    status = track.status[i] if i < track.n_frames else STATUS_LOST
    color = _STATUS_COLORS.get(status, (255, 255, 255))
    scale = max(out.shape[:2]) / 1920.0
    th = max(1, int(round(2 * scale)))
    raw = track.raw[i] if i < track.n_frames else None
    if finals is None:
        finals = track.final_quads()        # con le correzioni dell'editor, se ci sono
    fin = finals[i] if finals is not None and i < track.n_frames else None
    if not track.edits.is_empty() and finals is not None and finals is not track.smooth \
            and fin is not None and np.isfinite(fin).all() \
            and not np.allclose(fin, track.smooth[i], equal_nan=True):
        color = _MANUAL_COLOR               # quad deciso o spostato a mano
    if raw is not None and not np.isnan(raw).any():
        cv2.polylines(out, [np.round(raw * 4).astype(np.int32)], True, (0, 0, 255), th, cv2.LINE_AA, shift=2)
    if fin is not None and not np.isnan(fin).any():
        cv2.polylines(out, [np.round(fin * 4).astype(np.int32)], True, color, th, cv2.LINE_AA, shift=2)
        for k, name in enumerate(geo.CORNER_NAMES):
            p = tuple(np.round(fin[k]).astype(int))
            cv2.circle(out, p, int(6 * scale) + 2, color, th, cv2.LINE_AA)
            cv2.putText(out, name, (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale + 0.2,
                        color, th, cv2.LINE_AA)
    text = f"#{i} {status} conf {track.confidence[i]:.2f}" if i < track.n_frames else f"#{i} fuori traccia"
    if i < track.n_frames and track.reasons and track.reasons[i]:
        text += f" ({track.reasons[i]})"
    # Scritta su un riquadro scuro semitrasparente (leggibile su qualunque
    # sfondo; un contorno disegnato con spessore maggiore non combacia col
    # testo in tutte le versioni di OpenCV).
    font_scale = 1.0 * scale + 0.3
    (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, th)
    org = (int(20 * scale) + 5, int(50 * scale) + 10)
    x0, y0 = org[0] - 6, org[1] - tht - 8
    x1, y1 = min(out.shape[1], org[0] + tw + 6), org[1] + base + 6
    box = out[max(0, y0):y1, max(0, x0):x1]
    box[:] = (box * 0.35).astype(np.uint8)
    cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, th, cv2.LINE_AA)
    return out


def write_debug_video(info: VideoInfo, track: Track, out_path: str, cfg: Config,
                      show_progress: bool = True, progress: ProgressCallback | None = None) -> None:
    """Video con l'overlay del tracking (rosso = misura grezza, colore = finale)."""
    prog = Progress("controllo", info.n_frames, show_progress, progress)
    finals = track.final_quads()            # una volta sola, correzioni comprese
    try:
        with FrameWriter(out_path, info, cfg.encode, None, input_format="bgr24") as writer:
            for i, frame in enumerate(iter_bgr(info, get_device(cfg.render.device))):
                writer.write(draw_debug(frame, track, i, finals))
                prog(i)
    except BaseException:
        Path(out_path).unlink(missing_ok=True)
        raise
    prog.done()
