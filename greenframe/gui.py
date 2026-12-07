"""Interfaccia grafica: tutto quello che fa la riga di comando, con i pulsanti.

Avvio: doppio clic su ``Green Frame.bat`` nella cartella del progetto (o
sull'icona sul desktop), oppure ``python -m greenframe.gui``.

1. si sceglie il video con il pannello verde e uno o più quadri;
2. l'anteprima mostra un fotogramma qualsiasi, originale e risultato affiancati;
3. "Crea i Reel" produce un video per ogni quadro.

Il lavoro pesante (analisi, anteprima, rendering) gira in un thread separato:
la finestra resta reattiva, mostra l'avanzamento e si può annullare. Il motore
(PyTorch) si carica in sottofondo all'apertura, così la finestra compare subito.
"""

from __future__ import annotations

import os
import queue
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .config import Config

VIDEO_TYPES = [("Video", "*.mp4 *.mov *.m4v *.mkv *.avi"), ("Tutti i file", "*.*")]
IMAGE_TYPES = [("Immagini", "*.jpg *.jpeg *.png *.tif *.tiff *.webp *.bmp"), ("Tutti i file", "*.*")]
PHASES = {"analisi": "Analisi del video", "rendering": "Creazione del Reel",
          "controllo": "Video di controllo"}
ACCENT = "#1f7a3a"


# ---------------------------------------------------------------------------
# Logica senza finestra (testabile)
# ---------------------------------------------------------------------------


@dataclass
class Settings:
    """Le scelte dell'utente nella finestra."""

    width_cm: float | None = None      # misure del pannello (facoltative)
    height_cm: float | None = None
    mode: str = "fill"                 # fill = ritaglia, fit = quadro intero con bande
    lighting: float = 1.0              # luce e ombre del pannello sul quadro (0-1)
    motion_blur: bool = True
    fast_export: bool = False          # codifica sulla scheda video (NVENC)
    control_video: bool = False        # salva anche il video di controllo

    def aspect(self) -> float | None:
        """Larghezza/altezza del pannello, se l'utente ha indicato entrambe le misure."""
        if self.width_cm and self.height_cm and self.width_cm > 0 and self.height_cm > 0:
            return self.width_cm / self.height_cm
        return None

    def to_config(self) -> Config:
        cfg = Config()
        cfg.render.panel_aspect = self.aspect()
        cfg.render.device = "auto"
        cfg.render.mode = self.mode
        cfg.render.fit_background = "blur"
        cfg.render.lighting = min(max(self.lighting, 0.0), 1.0)
        cfg.render.motion_blur = self.motion_blur
        if self.fast_export:
            cfg.encode.codec = "h264_nvenc"
            cfg.encode.preset = "p7"
        return cfg


def parse_cm(text: str) -> float | None:
    """Misura in cm scritta dall'utente ("40", "40,5", "") -> numero o None."""
    text = text.strip().replace(",", ".")
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if value > 0 else None


def track_path_for(video: str) -> Path:
    """Traccia accanto al video, come la riga di comando: ripresa.mp4 -> ripresa.track.json."""
    p = Path(video)
    return p.with_name(p.stem + ".track.json")


def output_path_for(video: str, image: str, folder: str) -> Path:
    """Nome del Reel: "<video> - <quadro>.mp4" nella cartella scelta."""
    return Path(folder) / f"{Path(video).stem} - {Path(image).stem}.mp4"


def track_matches(track, aspect: float | None, current_version: int) -> bool:
    """Una traccia salvata si può riusare se è aggiornata e con le stesse misure del pannello."""
    if track is None or track.version < current_version or track.smooth is None:
        return False
    if aspect is None:
        return track.aspect_source != "utente"
    return track.aspect_source == "utente" and abs((track.panel_aspect or 0) - aspect) < 1e-6


def format_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def short_path(path: str, limit: int = 42) -> str:
    """Percorso accorciato per le etichette: C:\\…\\cartella\\Reel."""
    p = Path(path)
    if len(str(p)) <= limit or len(p.parts) < 4:
        return str(p)
    return str(Path(p.parts[0]) / "…" / p.parts[-2] / p.parts[-1])


# ---------------------------------------------------------------------------
# Finestra
# ---------------------------------------------------------------------------


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Green Frame Replacer")
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h = min(int(sw * 0.9), 1600), min(int(sh * 0.88), 1050)
        self.geometry(f"{w}x{h}+{(sw - w) // 2}+{max((sh - h) // 2 - 20, 0)}")
        self.minsize(min(1000, sw - 40), min(640, sh - 80))
        self.q: queue.Queue = queue.Queue()
        self.cancel = threading.Event()
        self.busy = False
        self.engine_ready = threading.Event()
        self.engine_error: str | None = None
        self.video: str | None = None
        self.info = None                       # VideoInfo del video scelto
        self.paintings: list[str] = []
        self.track = None
        self.track_aspect: float | None = None
        self.out_dir: str | None = None
        self.outputs: list[str] = []
        self.preview_pil = None                # immagine mostrata (PIL), riscalata alla finestra
        self.showing_result = False            # l'anteprima mostra già un risultato
        self.preview_tk = None
        self.frame_cache = None                # fotogrammi già letti per l'editor (stesso video)
        self.phase_t0 = time.time()
        self._build_style()
        self._build_ui()
        self._set_icon()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(50, self._poll)
        threading.Thread(target=self._warm_up, daemon=True).start()
        self._refresh_buttons()

    # -- aspetto ----------------------------------------------------------------
    def _build_style(self):
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        base = ("Segoe UI", 10)
        self.option_add("*Font", base)
        style.configure(".", font=base)
        style.configure("Title.TLabel", font=("Segoe UI Semibold", 11))
        style.configure("Hint.TLabel", foreground="#666666", font=("Segoe UI", 9))
        style.configure("File.TLabel", font=("Segoe UI Semibold", 10))
        style.configure("Big.TButton", font=("Segoe UI Semibold", 11), padding=(14, 8))
        style.configure("TLabelframe.Label", font=("Segoe UI Semibold", 10))

    def _set_icon(self):
        assets = Path(__file__).with_name("assets")
        try:
            if (assets / "icona.ico").exists():
                self.iconbitmap(default=str(assets / "icona.ico"))     # barra delle applicazioni
            if (assets / "icona.png").exists():
                self._icon = tk.PhotoImage(file=str(assets / "icona.png"))
                self.iconphoto(True, self._icon)
        except Exception:  # noqa: BLE001 - l'icona è solo estetica
            pass

    def _build_ui(self):
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        left = ttk.Frame(self, padding=(14, 12, 8, 6))
        left.grid(row=0, column=0, sticky="ns")
        right = ttk.Frame(self, padding=(8, 12, 14, 6))
        right.grid(row=0, column=1, sticky="nsew")
        bottom = ttk.Frame(self, padding=(14, 0, 14, 10))
        bottom.grid(row=1, column=0, columnspan=2, sticky="ew")
        self._build_controls(left)
        self._build_preview(right)
        self._build_bottom(bottom)

    def _build_controls(self, parent):
        # 1. Video
        f1 = ttk.LabelFrame(parent, text="1 · Video con il pannello verde", padding=10)
        f1.pack(fill="x", pady=(0, 10))
        ttk.Button(f1, text="Scegli il video…", command=self.choose_video).pack(anchor="w")
        self.video_name = ttk.Label(f1, text="Nessun video scelto", style="File.TLabel", width=40)
        self.video_name.pack(anchor="w", pady=(8, 0))
        self.video_details = ttk.Label(f1, text="", style="Hint.TLabel")
        self.video_details.pack(anchor="w")

        # 2. Quadri
        f2 = ttk.LabelFrame(parent, text="2 · Quadri da inserire", padding=10)
        f2.pack(fill="x", pady=(0, 10))
        row = ttk.Frame(f2)
        row.pack(fill="x")
        self.listbox = tk.Listbox(row, height=4, width=34, activestyle="none", exportselection=False,
                                  highlightthickness=1, relief="flat", selectbackground=ACCENT)
        self.listbox.pack(side="left", fill="x", expand=True)
        self.listbox.bind("<<ListboxSelect>>", lambda e: self._on_painting_selected())
        btns = ttk.Frame(row)
        btns.pack(side="left", padx=(8, 0), anchor="n")
        ttk.Button(btns, text="Aggiungi…", command=self.add_paintings).pack(fill="x")
        ttk.Button(btns, text="Togli", command=self.remove_painting).pack(fill="x", pady=(6, 0))
        ttk.Label(f2, text="Un Reel per ogni quadro. L'anteprima mostra quello selezionato.",
                  style="Hint.TLabel").pack(anchor="w", pady=(6, 0))

        # 3. Impostazioni
        f3 = ttk.LabelFrame(parent, text="3 · Impostazioni", padding=10)
        f3.pack(fill="x", pady=(0, 10))
        size = ttk.Frame(f3)
        size.pack(fill="x")
        ttk.Label(size, text="Misure del pannello (cm):").pack(side="left")
        self.w_var, self.h_var = tk.StringVar(), tk.StringVar()
        ttk.Entry(size, textvariable=self.w_var, width=6, justify="center").pack(side="left", padx=(8, 4))
        ttk.Label(size, text="×").pack(side="left")
        ttk.Entry(size, textvariable=self.h_var, width=6, justify="center").pack(side="left", padx=(4, 0))
        ttk.Label(f3, text="Larghezza × altezza, facoltative: vuote = stimate dal video.",
                  style="Hint.TLabel").pack(anchor="w", pady=(2, 6))
        ttk.Label(f3, text="Se le proporzioni del quadro sono diverse dal pannello:").pack(anchor="w")
        self.mode_var = tk.StringVar(value="fill")
        ttk.Radiobutton(f3, text="ritaglia il quadro per riempire il pannello", value="fill",
                        variable=self.mode_var, command=self._refresh_preview_if_shown).pack(anchor="w")
        ttk.Radiobutton(f3, text="mostra il quadro intero, con bande sfumate", value="fit",
                        variable=self.mode_var, command=self._refresh_preview_if_shown).pack(anchor="w")
        light = ttk.Frame(f3)
        light.pack(fill="x", pady=(6, 0))
        ttk.Label(light, text="Luci e ombre della scena sul quadro:").pack(side="left")
        self.light_var = tk.DoubleVar(value=100)
        self.light_label = ttk.Label(light, text="100%", width=5)
        self.light_label.pack(side="right")
        light_scale = ttk.Scale(f3, from_=0, to=100, variable=self.light_var,
                                command=lambda v: self.light_label.configure(text=f"{float(v):.0f}%"))
        light_scale.pack(fill="x")
        light_scale.bind("<ButtonRelease-1>", lambda e: self._refresh_preview_if_shown())
        self.blur_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(f3, text="Sfocatura di movimento come nel video", variable=self.blur_var,
                        command=self._refresh_preview_if_shown).pack(anchor="w", pady=(6, 0))
        self.fast_var = tk.BooleanVar(value=False)
        self.fast_check = ttk.Checkbutton(f3, text="Esportazione veloce con la scheda video",
                                          variable=self.fast_var)
        self.fast_check.pack(anchor="w")
        self.control_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(f3, text="Salva anche il video di controllo del tracking",
                        variable=self.control_var).pack(anchor="w")

        # 4. Destinazione
        f4 = ttk.LabelFrame(parent, text="4 · Dove salvare i Reel", padding=10)
        f4.pack(fill="x")
        dest = ttk.Frame(f4)
        dest.pack(fill="x")
        ttk.Button(dest, text="Cambia…", command=self.choose_out_dir).pack(side="right", padx=(8, 0))
        self.out_label = ttk.Label(dest, text="Cartella «Reel» accanto al video", style="Hint.TLabel",
                                   width=38)
        self.out_label.pack(side="left", fill="x", expand=True)

    def _build_preview(self, parent):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(1, weight=1)
        head = ttk.Frame(parent)
        head.grid(row=0, column=0, sticky="ew")
        ttk.Label(head, text="Anteprima", style="Title.TLabel").pack(side="left")
        self.preview_caption = ttk.Label(head, text="", style="Hint.TLabel")
        self.preview_caption.pack(side="left", padx=(10, 0))
        self.canvas = tk.Canvas(parent, background="#1e1e1e", highlightthickness=0)
        self.canvas.grid(row=1, column=0, sticky="nsew", pady=(6, 6))
        self.canvas.bind("<Configure>", lambda e: self._draw_preview())
        nav = ttk.Frame(parent)
        nav.grid(row=2, column=0, sticky="ew")
        nav.columnconfigure(1, weight=1)
        ttk.Label(nav, text="Fotogramma:").grid(row=0, column=0, padx=(0, 8))
        self.frame_var = tk.IntVar(value=0)
        self.slider = ttk.Scale(nav, from_=0, to=1, orient="horizontal",
                                command=lambda v: self._on_slider_move(float(v)))
        self.slider.grid(row=0, column=1, sticky="ew")
        self.slider.bind("<ButtonRelease-1>", lambda e: self.show_preview())
        self.time_label = ttk.Label(nav, text="0:00.0 / 0:00.0", width=16, anchor="e")
        self.time_label.grid(row=0, column=2, padx=(8, 8))
        self.preview_btn = ttk.Button(nav, text="Mostra l'anteprima", command=self.show_preview)
        self.preview_btn.grid(row=0, column=3)
        # Editor del tracciamento: controlla e correggi il quadro fotogramma per fotogramma.
        self.editor_btn = ttk.Button(nav, text="Correggi il tracciamento…", command=self.open_editor)
        self.editor_btn.grid(row=0, column=4, padx=(8, 0))

    def _build_bottom(self, parent):
        parent.columnconfigure(0, weight=1)
        bar = ttk.Frame(parent)
        bar.grid(row=0, column=0, sticky="ew")
        bar.columnconfigure(3, weight=1)
        self.export_btn = ttk.Button(bar, text="Crea i Reel", style="Big.TButton", command=self.export)
        self.export_btn.grid(row=0, column=0, rowspan=2, sticky="w")
        self.cancel_btn = ttk.Button(bar, text="Annulla", command=self.request_cancel)
        self.cancel_btn.grid(row=0, column=1, rowspan=2, padx=(8, 16))
        self.status = ttk.Label(bar, text="Avvio del motore di calcolo…")
        self.status.grid(row=0, column=2, columnspan=2, sticky="w")
        self.progress = ttk.Progressbar(bar, mode="determinate", maximum=1000)
        self.progress.grid(row=1, column=2, columnspan=2, sticky="ew", pady=(4, 0))
        self.open_video_btn = ttk.Button(bar, text="Guarda il Reel", command=self.open_last_video)
        self.open_video_btn.grid(row=0, column=4, rowspan=2, padx=(16, 0))
        self.open_dir_btn = ttk.Button(bar, text="Apri la cartella", command=self.open_out_dir)
        self.open_dir_btn.grid(row=0, column=5, rowspan=2, padx=(8, 0))
        logf = ttk.Frame(parent)
        logf.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        logf.columnconfigure(0, weight=1)
        self.log_text = tk.Text(logf, height=4, wrap="word", relief="flat", background="#f4f4f4",
                                font=("Consolas", 9), state="disabled")
        self.log_text.grid(row=0, column=0, sticky="ew")
        sb = ttk.Scrollbar(logf, command=self.log_text.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=sb.set)

    # -- motore -----------------------------------------------------------------
    def _warm_up(self):
        """Carica PyTorch e il resto del motore in sottofondo."""
        try:
            from . import pipeline  # noqa: F401 - import pesante (PyTorch)
            from .device import describe, get_device
            from .video_io import has_encoder

            desc = describe(get_device("auto"))
            nvenc = has_encoder("h264_nvenc")
            self.q.put(("engine", desc, nvenc))
        except Exception as exc:  # noqa: BLE001
            self.engine_error = f"{exc}"
            self.q.put(("engine_error", traceback.format_exc()))
        finally:
            self.engine_ready.set()

    def _run(self, title: str, job: Callable[[], None]):
        """Esegue ``job`` nel thread di lavoro (uno alla volta)."""
        if self.busy:
            return
        self.busy = True
        self.cancel.clear()
        self._set_status(title, 0.0)
        self._refresh_buttons()

        def runner():
            try:
                self.engine_ready.wait()
                if self.engine_error:
                    raise RuntimeError("Il motore di calcolo non si è avviato: " + self.engine_error)
                job()
                self.q.put(("idle", None))
            except Exception as exc:  # noqa: BLE001 - riportata nella finestra
                if type(exc).__name__ == "Cancelled":
                    self.q.put(("idle", "Operazione annullata."))
                else:
                    self.q.put(("error", f"{exc}", traceback.format_exc()))

        threading.Thread(target=runner, daemon=True).start()

    def _progress_cb(self, label: str, done: int, total: int):
        from .pipeline import Cancelled

        if self.cancel.is_set():
            raise Cancelled()
        self.q.put(("progress", label, done, total))

    def _log_cb(self, msg: str):
        self.q.put(("log", msg))

    # -- azioni -------------------------------------------------------------------
    def choose_video(self):
        if self.busy:
            return
        path = filedialog.askopenfilename(title="Scegli il video con il pannello verde", filetypes=VIDEO_TYPES)
        if not path:
            return
        self.video = path
        self.info = None
        self.track = None
        self.frame_cache = None
        self.outputs = []
        self.video_name.configure(text=Path(path).name)
        self.video_details.configure(text="lettura…")
        if not self.out_dir:
            self.out_label.configure(text=short_path(str(Path(path).parent / "Reel")))
        aspect = self._settings().aspect()     # letto qui: tkinter si usa solo da questo thread

        def job():
            from .pipeline import grab_frame
            from .tracker import TRACK_VERSION, Track
            from .video_io import probe

            info = probe(path)
            self.q.put(("video", path, info))
            tp = track_path_for(path)
            if tp.exists():
                try:
                    track = Track.load(tp)
                    if track_matches(track, aspect, TRACK_VERSION):
                        self.q.put(("track", track, aspect, "Analisi già fatta in precedenza: la riuso."))
                except Exception:  # noqa: BLE001 - traccia illeggibile: si rifà l'analisi
                    pass
            self.q.put(("preview_raw", grab_frame(path, 0)))

        self._run("Lettura del video…", job)

    def add_paintings(self):
        paths = filedialog.askopenfilenames(title="Scegli i quadri", filetypes=IMAGE_TYPES)
        for p in paths:
            if p not in self.paintings:
                self.paintings.append(p)
                self.listbox.insert("end", Path(p).name)
        if paths and not self.listbox.curselection():
            self.listbox.selection_set(0)
        self._refresh_buttons()
        if paths and self.video and not self.busy:
            self.show_preview()

    def remove_painting(self):
        sel = self.listbox.curselection()
        if not sel or self.busy:
            return
        i = sel[0]
        self.listbox.delete(i)
        del self.paintings[i]
        if self.paintings:
            self.listbox.selection_set(min(i, len(self.paintings) - 1))
        self._refresh_buttons()

    def choose_out_dir(self):
        d = filedialog.askdirectory(title="Cartella in cui salvare i Reel")
        if d:
            self.out_dir = d
            self.out_label.configure(text=short_path(d))

    def request_cancel(self):
        if self.busy:
            self.cancel.set()
            self._set_status("Annullamento in corso…", None)

    def open_out_dir(self):
        folder = self._output_folder()
        if folder and Path(folder).exists():
            os.startfile(folder)  # noqa: S606 - apre Esplora file

    def open_last_video(self):
        if self.outputs and Path(self.outputs[-1]).exists():
            os.startfile(self.outputs[-1])  # noqa: S606 - lettore video predefinito

    def _selected_painting(self) -> str | None:
        sel = self.listbox.curselection()
        if sel:
            return self.paintings[sel[0]]
        return self.paintings[0] if self.paintings else None

    def _settings(self) -> Settings:
        return Settings(width_cm=parse_cm(self.w_var.get()), height_cm=parse_cm(self.h_var.get()),
                        mode=self.mode_var.get(), lighting=self.light_var.get() / 100.0,
                        motion_blur=self.blur_var.get(), fast_export=self.fast_var.get(),
                        control_video=self.control_var.get())

    def _output_folder(self) -> str | None:
        if self.out_dir:
            return self.out_dir
        return str(Path(self.video).parent / "Reel") if self.video else None

    def _ensure_track(self, settings: Settings, cfg: Config):
        """Analisi del video se manca (o se sono cambiate le misure del pannello)."""
        if self.track is not None and self.track_aspect == settings.aspect():
            return self.track
        from .pipeline import analyze

        self.q.put(("log", "— Analisi del video —"))
        track = analyze(self.video, cfg, str(track_path_for(self.video)), log=self._log_cb,
                        show_progress=False, progress=self._progress_cb)
        self.q.put(("track", track, settings.aspect(), None))
        self.track, self.track_aspect = track, settings.aspect()
        return track

    def show_preview(self):
        if self.busy or not self.video:
            return
        painting = self._selected_painting()
        frame = int(round(self.slider.get()))
        if not painting:
            def job_raw():
                from .pipeline import grab_frame

                self.q.put(("preview_raw", grab_frame(self.video, frame)))

            self._run("Lettura del fotogramma…", job_raw)
            return
        settings = self._settings()

        def job():
            from .pipeline import preview_images

            cfg = settings.to_config()
            track = self._ensure_track(settings, cfg)
            self.q.put(("status", "Anteprima del fotogramma…"))
            src, out = preview_images(self.video, track, painting, frame, cfg)
            self.q.put(("preview", src, out, frame, Path(painting).name))

        self._run("Preparazione dell'anteprima…", job)

    def open_editor(self):
        """Apre l'editor del tracciamento sul fotogramma mostrato (analizzando prima, se serve)."""
        if self.busy or not self.video:
            return
        settings = self._settings()
        painting = self._selected_painting()
        frame = int(round(self.slider.get()))

        def job():
            cfg = settings.to_config()
            track = self._ensure_track(settings, cfg)
            self.q.put(("editor", track, cfg, painting, frame))

        self._run("Preparazione dell'editor…", job)

    def _on_edits_saved(self, track):
        """L'editor ha salvato: il Reel e l'anteprima useranno le correzioni."""
        from .track_edit import describe

        self.track = track
        self._log(f"Correzioni del tracciamento salvate: {describe(track.edits)}.")
        self._refresh_preview_if_shown()

    def _on_frame_cache(self, cache):
        self.frame_cache = cache

    def export(self):
        if self.busy:
            return
        if not self.video:
            messagebox.showinfo("Green Frame Replacer", "Scegli prima il video con il pannello verde.")
            return
        if not self.paintings:
            messagebox.showinfo("Green Frame Replacer", "Aggiungi almeno un quadro da inserire.")
            return
        settings = self._settings()
        paintings = list(self.paintings)
        folder = self._output_folder()

        def job():
            from .pipeline import render, write_debug_video
            from .video_io import probe

            cfg = settings.to_config()
            Path(folder).mkdir(parents=True, exist_ok=True)
            analysed_now = self.track is None or self.track_aspect != settings.aspect()
            track = self._ensure_track(settings, cfg)
            if not track.usable_frames:
                # Come la riga di comando: niente Reel identici al video originale.
                raise RuntimeError("Il pannello verde non è stato trovato in nessun fotogramma: "
                                   "Reel non creati. Il motivo è nei messaggi della finestra; "
                                   "per controllare il colore del pannello vedi la guida alle "
                                   "riprese, «Pannello stampato».")
            if settings.control_video:
                out = Path(folder) / f"{Path(self.video).stem} - controllo.mp4"
                self.q.put(("log", "— Video di controllo —"))
                write_debug_video(probe(self.video), track, str(out), cfg, False, self._progress_cb)
                self.q.put(("log", f"Video di controllo salvato in {out}"))
            done = []
            for k, img in enumerate(paintings, 1):
                out = output_path_for(self.video, img, folder)
                self.q.put(("log", f"— Reel {k} di {len(paintings)}: {Path(img).name} —"))
                self.q.put(("phase_title", f"Reel {k} di {len(paintings)}"))
                render(self.video, track, img, str(out), cfg, log=self._log_cb, show_progress=False,
                       progress=self._progress_cb)
                done.append(str(out))
                self.q.put(("output", str(out)))
            self.q.put(("finished", done, analysed_now))

        self._run("Preparazione…", job)

    # -- eventi dalla finestra -------------------------------------------------------
    def _refresh_preview_if_shown(self):
        """Dopo un cambio di impostazione, rifà l'anteprima se ne è già visibile una."""
        if self.showing_result and self.track is not None and not self.busy:
            self.show_preview()

    def _on_painting_selected(self):
        if self.video and not self.busy and self.track is not None:
            self.show_preview()

    def _on_slider_move(self, value: float):
        if not self.info:
            return
        fps = self.info.fps or 30.0
        self.time_label.configure(text=f"{format_time(value / fps)} / {format_time(self.info.duration)}")

    def _on_close(self):
        if self.busy:
            if not messagebox.askyesno("Green Frame Replacer",
                                       "C'è un lavoro in corso. Vuoi interromperlo e chiudere?"):
                return
            self.cancel.set()
        self.destroy()

    # -- aggiornamento della finestra --------------------------------------------
    def _poll(self):
        try:
            while True:
                self._handle(self.q.get_nowait())
        except queue.Empty:
            pass
        self.after(50, self._poll)

    def _handle(self, msg):
        kind = msg[0]
        if kind == "engine":
            _, desc, nvenc = msg
            self._log(f"Motore pronto: calcolo su {desc}.")
            if not nvenc:
                self.fast_var.set(False)
                self.fast_check.state(["disabled"])
            if not self.busy:
                self._set_status("Pronto. Scegli il video con il pannello verde.", None)
        elif kind == "engine_error":
            self._log(msg[1])
            self._set_status("Errore nell'avvio del motore (dettagli sotto).", None)
        elif kind == "video":
            _, path, info = msg
            self.info = info
            self.video_details.configure(
                text=f"{info.width} × {info.height} · {info.duration:.1f} s · {info.fps:.0f} fotogrammi/s"
                     + (" · HDR" if info.hdr else ""))
            self.slider.configure(to=max(info.n_frames - 1, 1))
            self.slider.set(0)
            self._on_slider_move(0)
        elif kind == "track":
            from .tracker import STATUS_LOST

            _, track, aspect, note = msg
            self.track, self.track_aspect = track, aspect
            if note:
                self._log(note)
            if track.n_frames and (track.status.count(STATUS_LOST) == track.n_frames
                                   or not track.usable_frames):
                messagebox.showwarning("Green Frame Replacer",
                                       "Il pannello verde non è stato trovato in nessun fotogramma.\n"
                                       "I messaggi della finestra spiegano il motivo (per esempio un "
                                       "pannello che per la telecamera è giallo/oliva).\n"
                                       "Per scegliere il verde giusto: foglio di prova e comando "
                                       "«verifica» (guida alle riprese, «Pannello stampato»).")
        elif kind == "editor":
            from .editor import EditorWindow

            _, track, cfg, painting, frame = msg
            cache = self.frame_cache if (self.frame_cache is not None
                                         and self.frame_cache.video_path == self.video) else None
            EditorWindow(self, self.video, track, str(track_path_for(self.video)), cfg,
                         painting=painting, start_frame=frame, cache=cache,
                         on_saved=self._on_edits_saved, on_cache=self._on_frame_cache)
        elif kind == "preview_raw":
            self.showing_result = False
            self._show_images([msg[1]], "originale")
        elif kind == "preview":
            _, src, out, frame, name = msg
            self.showing_result = True
            self._show_images([src, out], f"fotogramma {frame} · a sinistra l'originale, "
                                          f"a destra con «{name}»")
        elif kind == "progress":
            _, label, done, total = msg
            frac = done / max(total, 1)
            elapsed = time.time() - self.phase_t0
            # Nuova fase (o nuovo Reel della stessa fase): si riparte con il cronometro.
            if label != getattr(self, "_phase", None) or done < getattr(self, "_last_done", 0):
                self._phase, self.phase_t0 = label, time.time()
                elapsed = 0.0
            self._last_done = done
            eta = elapsed / frac - elapsed if frac > 0.02 else None
            title = PHASES.get(label, label)
            if label == "rendering" and getattr(self, "_phase_title", None):
                title = f"{title} — {self._phase_title}"
            self._set_status(f"{title}: {frac * 100:.0f}%"
                             + (f" · ancora circa {eta:.0f} s" if eta is not None else ""), frac)
        elif kind == "phase_title":
            self._phase_title = msg[1]
        elif kind == "status":
            self._set_status(msg[1], None)
        elif kind == "log":
            self._log(msg[1])
        elif kind == "output":
            self.outputs.append(msg[1])
        elif kind == "finished":
            _, done, _analysed = msg
            self._set_status(f"Fatto: {len(done)} Reel salvati in {self._output_folder()}", 1.0)
            self._phase_title = None
        elif kind == "idle":
            self.busy = False
            if msg[1]:
                self._set_status(msg[1], 0.0)
                self._log(msg[1])
            elif not self.status.cget("text").startswith("Fatto"):
                self._set_status("Pronto.", 0.0)
            self._refresh_buttons()
        elif kind == "error":
            self.busy = False
            _, text, tb = msg
            self._log(tb)
            self._set_status("Si è verificato un errore (dettagli sotto).", 0.0)
            self._refresh_buttons()
            messagebox.showerror("Green Frame Replacer", text)

    def _set_status(self, text: str, frac: float | None):
        self.status.configure(text=text)
        if frac is not None:
            self.progress.configure(value=frac * 1000)

    def _log(self, text: str):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", text.rstrip() + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _refresh_buttons(self):
        ready = not self.busy
        for b in (self.export_btn, self.preview_btn, self.editor_btn):
            b.state(["!disabled"] if ready and self.video else ["disabled"])
        if ready and not self.paintings:
            self.export_btn.state(["disabled"])
        self.cancel_btn.state(["!disabled"] if self.busy else ["disabled"])
        has_out = bool(self.outputs) and not self.busy
        self.open_video_btn.state(["!disabled"] if has_out else ["disabled"])
        self.open_dir_btn.state(["!disabled"] if has_out else ["disabled"])

    # -- anteprima ------------------------------------------------------------------
    def _show_images(self, images_bgr, caption: str):
        from PIL import Image

        tiles = [Image.fromarray(im[..., ::-1]) for im in images_bgr]
        gap = 12 if len(tiles) > 1 else 0
        w = sum(t.width for t in tiles) + gap * (len(tiles) - 1)
        h = max(t.height for t in tiles)
        canvas = Image.new("RGB", (w, h), (30, 30, 30))
        x = 0
        for t in tiles:
            canvas.paste(t, (x, 0))
            x += t.width + gap
        self.preview_pil = canvas
        self.preview_caption.configure(text=caption)
        self._draw_preview()

    def _draw_preview(self):
        cw, ch = max(self.canvas.winfo_width(), 10), max(self.canvas.winfo_height(), 10)
        if self.preview_pil is None:
            self.canvas.delete("all")
            self.canvas.create_text(cw // 2, ch // 2, fill="#9a9a9a", font=("Segoe UI", 12), justify="center",
                                    text="Scegli il video con il pannello verde e aggiungi un quadro:\n"
                                         "qui vedrai l'originale e il risultato affiancati.")
            return
        from PIL import Image, ImageTk

        img = self.preview_pil
        s = min(cw / img.width, ch / img.height)
        size = (max(1, int(img.width * s)), max(1, int(img.height * s)))
        self.preview_tk = ImageTk.PhotoImage(img.resize(size, Image.LANCZOS))
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self.preview_tk, anchor="center")


def _dpi_aware():
    """Testo nitido sugli schermi ad alta risoluzione di Windows."""
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:  # noqa: BLE001 - non Windows o versione vecchia
        pass


def main() -> None:
    _dpi_aware()
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
