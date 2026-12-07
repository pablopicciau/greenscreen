"""Editor del tracciamento: controlla e correggi il quadro fotogramma per fotogramma.

Si apre dalla finestra principale ("Correggi il tracciamento…") oppure con
``python -m greenframe correggi --video ripresa.mp4``. Flusso di lavoro, lo
stesso dei programmi professionali (Mocha, Nuke, Blender):

1. il tracciamento automatico fa il grosso del lavoro;
2. scorri il video: la timeline in basso è colorata (verde = misurato,
   arancio = da controllare, viola/magenta = corretto da te, grigio =
   escluso) e "Prossimo dubbio" salta dove la traccia è debole;
3. dove il quadro non combacia trascina gli angoli (la lente ingrandisce
   mentre trascini; "Aggancia ai bordi" rifinisce sul verde): nasce una
   **chiave** e la correzione si estende con dolcezza ai fotogrammi vicini;
4. se il tracker si era perso, "Ritraccia" lo fa ripartire dalla posizione
   corretta, in avanti o all'indietro;
5. dove il tracker non vede il pannello si può fare tutto a mano: una
   chiave ogni pochi fotogrammi, quelli in mezzo vengono interpolati;
6. "Salva": le correzioni vanno nella traccia e il Reel le usa.

Il lavoro pesante (lettura del video, ritracciamento) gira in un thread: la
finestra resta reattiva e si può interrompere.
"""

from __future__ import annotations

import queue
import threading
import time
import traceback
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import tkinter as tk
from tkinter import messagebox, ttk

from .editor_model import COLORS, DESCRIPTIONS, EditorModel, point_in_quad

LOUPE_SIZE = 200          # lato della lente (pixel dello schermo)
LOUPE_ZOOM = 4.0          # ingrandimento della lente rispetto all'anteprima
TIMELINE_H = 54           # altezza della timeline (pixel)


class _Cancelled(Exception):
    """Lavoro interrotto dall'utente."""


class EditorWindow(tk.Toplevel):
    """Finestra dell'editor. ``on_saved(track)`` viene chiamata dopo ogni salvataggio."""

    def __init__(self, master, video_path: str, track, track_path: str, cfg,
                 painting: str | None = None, start_frame: int = 0, cache=None,
                 on_saved: Callable | None = None, on_cache: Callable | None = None,
                 device: str = "auto"):
        super().__init__(master)
        self.video_path, self.track, self.track_path, self.cfg = video_path, track, track_path, cfg
        self.device = device
        self.on_saved, self.on_cache = on_saved, on_cache
        self.model = EditorModel(track)
        self.model.go(start_frame)
        self.cache = cache
        self.painting_path = painting
        self.painting = None                  # immagine preparata (BGR) per la sovrapposizione
        self.q: queue.Queue = queue.Queue()
        self.cancel = threading.Event()
        self.job_running = False
        self.playing = False
        self.selection: tuple[int, int] | None = None     # intervallo selezionato nella timeline
        self._sel_anchor: int | None = None
        self.zoom = None                       # pixel dello schermo per pixel dell'anteprima
        self.pan = (0.0, 0.0)                  # posizione dell'anteprima nella tela
        self._pan_start = None
        self._drag_mode: str | None = None     # "corner" | "all" | None
        self._cursor = None                    # ultima posizione del mouse sulla tela
        self._photo = None                     # riferimenti alle immagini Tk (non vanno liberate)
        self._loupe_photo = None
        self._fullres: tuple[int, np.ndarray] | None = None   # fotogramma a piena risoluzione in memoria

        self.title(f"Correggi il tracciamento — {Path(video_path).name}")
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h = min(int(sw * 0.92), 1600), min(int(sh * 0.9), 1050)
        self.geometry(f"{w}x{h}+{(sw - w) // 2}+{max((sh - h) // 2 - 20, 0)}")
        self.minsize(900, 600)
        self._build_ui()
        self._bind_keys()
        self.protocol("WM_DELETE_WINDOW", self.close)
        if master is not None:
            self.transient(master)
            try:
                self.grab_set()                # finestra modale: la principale aspetta
            except tk.TclError:
                pass
        self._prepare_painting()
        self.after(50, self._poll)
        self.after(100, self.canvas.focus_set)          # le scorciatoie funzionano subito
        if self.cache is None:
            self._load_frames()
        else:
            self.after(10, self._fit_and_draw)

    # =====================================================================
    # Costruzione della finestra
    # =====================================================================
    def _build_ui(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        # -- barra in alto: navigazione -------------------------------------
        top = ttk.Frame(self, padding=(10, 8, 10, 4))
        top.grid(row=0, column=0, columnspan=2, sticky="ew")
        self.btn_prev_key = ttk.Button(top, text="« Chiave", width=9, command=self.prev_key)
        self.btn_prev = ttk.Button(top, text="<", width=3, command=lambda: self.step(-1))
        self.btn_play = ttk.Button(top, text="Riproduci", width=11, command=self.toggle_play)
        self.btn_next = ttk.Button(top, text=">", width=3, command=lambda: self.step(1))
        self.btn_next_key = ttk.Button(top, text="Chiave »", width=9, command=self.next_key)
        self.btn_doubt = ttk.Button(top, text="Prossimo dubbio »", command=self.next_doubtful)
        for b in (self.btn_prev_key, self.btn_prev, self.btn_play, self.btn_next, self.btn_next_key):
            b.pack(side="left", padx=(0, 4))
        self.btn_doubt.pack(side="left", padx=(12, 0))
        self.frame_label = ttk.Label(top, text="", font=("Segoe UI Semibold", 10))
        self.frame_label.pack(side="left", padx=(16, 0))
        # -- tela del fotogramma ----------------------------------------------
        self.canvas = tk.Canvas(self, background="#1a1a1a", highlightthickness=0, cursor="crosshair")
        self.canvas.grid(row=1, column=0, sticky="nsew", padx=(10, 6))
        self.img_item = self.canvas.create_image(0, 0, anchor="nw")
        self.loupe_item = self.canvas.create_image(0, 0, anchor="nw", state="hidden")
        self.canvas.bind("<Configure>", lambda e: self._on_resize())
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Motion>", self._on_motion)
        self.canvas.bind("<Leave>", lambda e: self._set_cursor(None))
        for btn in ("<ButtonPress-3>", "<ButtonPress-2>"):
            self.canvas.bind(btn, self._on_pan_start)
        for btn in ("<B3-Motion>", "<B2-Motion>"):
            self.canvas.bind(btn, self._on_pan)
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<Button-4>", lambda e: self._zoom_at(e.x, e.y, 1.2))
        self.canvas.bind("<Button-5>", lambda e: self._zoom_at(e.x, e.y, 1 / 1.2))
        # -- pannello laterale ---------------------------------------------------
        side = ttk.Frame(self, padding=(6, 0, 10, 0))
        side.grid(row=1, column=1, sticky="ns")
        self._build_side(side)
        # -- timeline -----------------------------------------------------------------
        self.timeline = tk.Canvas(self, height=TIMELINE_H, background="#202020", highlightthickness=0,
                                  cursor="hand2")
        self.timeline.grid(row=2, column=0, columnspan=2, sticky="ew", padx=10, pady=(6, 0))
        self.timeline.bind("<Configure>", lambda e: self._draw_timeline())
        self.timeline.bind("<ButtonPress-1>", self._on_tl_press)
        self.timeline.bind("<B1-Motion>", self._on_tl_drag)
        self.timeline.bind("<Shift-ButtonPress-1>", self._on_tl_shift_press)
        self.timeline.bind("<Shift-B1-Motion>", self._on_tl_shift_drag)
        # -- barra in basso --------------------------------------------------------------
        bottom = ttk.Frame(self, padding=(10, 6, 10, 10))
        bottom.grid(row=3, column=0, columnspan=2, sticky="ew")
        bottom.columnconfigure(0, weight=1)
        self.status = ttk.Label(bottom, text="", foreground="#444444")
        self.status.grid(row=0, column=0, sticky="w")
        self.progress = ttk.Progressbar(bottom, mode="determinate", maximum=1000, length=220)
        self.progress.grid(row=0, column=1, padx=(8, 4))
        self.btn_stop = ttk.Button(bottom, text="Interrompi", command=self.cancel.set)
        self.btn_stop.grid(row=0, column=2, padx=(0, 16))
        ttk.Button(bottom, text="Salva", command=self.save).grid(row=0, column=3, padx=(0, 6))
        ttk.Button(bottom, text="Salva e chiudi", command=lambda: self.save(close=True)) \
            .grid(row=0, column=4, padx=(0, 6))
        ttk.Button(bottom, text="Chiudi", command=self.close).grid(row=0, column=5)
        self._show_progress(None)

    def _build_side(self, side):
        wrap = 270
        self.state_label = ttk.Label(side, text="", wraplength=wrap, justify="left")
        self.state_label.pack(anchor="w", fill="x", pady=(0, 8))

        f1 = ttk.LabelFrame(side, text="Correggi questo fotogramma", padding=8)
        f1.pack(fill="x", pady=(0, 8))
        ttk.Label(f1, text="Trascina un angolo, oppure dentro il quadro per spostarlo tutto. "
                           "La rotella ingrandisce, il tasto destro sposta la vista.",
                  wraplength=wrap - 20, foreground="#555555").pack(anchor="w", pady=(0, 6))
        self.btn_snap = ttk.Button(f1, text="Aggancia ai bordi (A)", command=self.snap)
        self.btn_snap.pack(fill="x")
        row = ttk.Frame(f1)
        row.pack(fill="x", pady=(4, 0))
        self.btn_confirm = ttk.Button(row, text="Conferma qui (K)", command=self.confirm_here)
        self.btn_confirm.pack(side="left", fill="x", expand=True)
        self.btn_delkey = ttk.Button(row, text="Togli chiave (Canc)", command=self.delete_key)
        self.btn_delkey.pack(side="left", fill="x", expand=True, padx=(4, 0))
        row = ttk.Frame(f1)
        row.pack(fill="x", pady=(4, 0))
        self.btn_create = ttk.Button(row, text="Crea il quadro qui (N)", command=self.create_here)
        self.btn_create.pack(side="left", fill="x", expand=True)
        self.btn_exclude = ttk.Button(row, text="Escludi (E)", command=self.toggle_exclude)
        self.btn_exclude.pack(side="left", fill="x", expand=True, padx=(4, 0))

        f2 = ttk.LabelFrame(side, text="Ritraccia da questa posizione", padding=8)
        f2.pack(fill="x", pady=(0, 8))
        row = ttk.Frame(f2)
        row.pack(fill="x")
        self.btn_back = ttk.Button(row, text="« All'indietro", command=lambda: self.retrack(-1))
        self.btn_back.pack(side="left", fill="x", expand=True)
        self.btn_fwd = ttk.Button(row, text="In avanti »", command=lambda: self.retrack(+1))
        self.btn_fwd.pack(side="left", fill="x", expand=True, padx=(4, 0))
        ttk.Label(f2, text="Il tracker riparte da qui fino alla chiave successiva o finché vede "
                           "il pannello verde.", wraplength=wrap - 20, foreground="#555555") \
            .pack(anchor="w", pady=(6, 0))

        f3 = ttk.LabelFrame(side, text="Selezione (Maiusc + trascina sulla timeline)", padding=8)
        f3.pack(fill="x", pady=(0, 8))
        row = ttk.Frame(f3)
        row.pack(fill="x")
        self.btn_sel_ex = ttk.Button(row, text="Escludi", command=lambda: self._selection_do("ex"))
        self.btn_sel_in = ttk.Button(row, text="Includi", command=lambda: self._selection_do("in"))
        self.btn_sel_clear = ttk.Button(row, text="Togli correzioni",
                                        command=lambda: self._selection_do("clear"))
        for b in (self.btn_sel_ex, self.btn_sel_in, self.btn_sel_clear):
            b.pack(side="left", fill="x", expand=True, padx=(0, 4))

        f4 = ttk.LabelFrame(side, text="Opzioni", padding=8)
        f4.pack(fill="x", pady=(0, 8))
        row = ttk.Frame(f4)
        row.pack(fill="x")
        ttk.Label(row, text="Una correzione si estende per").pack(side="left")
        self.radius_var = tk.IntVar(value=self.model.edits.radius)
        spin = ttk.Spinbox(row, from_=0, to=300, width=4, textvariable=self.radius_var,
                           command=self._on_radius)
        spin.pack(side="left", padx=4)
        spin.bind("<Return>", lambda e: self._on_radius())
        spin.bind("<FocusOut>", lambda e: self._on_radius())
        ttk.Label(row, text="fotogr.").pack(side="left")
        self.overlay_var = tk.BooleanVar(value=self.painting_path is not None)
        self.overlay_check = ttk.Checkbutton(f4, text="Mostra il quadro", variable=self.overlay_var,
                                             command=self._draw)
        self.overlay_check.pack(anchor="w", pady=(6, 0))
        if self.painting_path is None:
            self.overlay_check.state(["disabled"])
        self.opacity_var = tk.DoubleVar(value=70)
        ttk.Scale(f4, from_=10, to=100, variable=self.opacity_var, command=lambda v: self._draw()) \
            .pack(fill="x")
        self.loupe_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(f4, text="Lente d'ingrandimento", variable=self.loupe_var,
                        command=self._draw).pack(anchor="w")
        self.onion_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(f4, text="Contorni dei fotogrammi vicini", variable=self.onion_var,
                        command=self._draw).pack(anchor="w")
        row = ttk.Frame(f4)
        row.pack(fill="x", pady=(6, 0))
        ttk.Button(row, text="Adatta (F)", command=self._fit_and_draw).pack(side="left", fill="x",
                                                                            expand=True)
        self.btn_undo = ttk.Button(row, text="Annulla", command=self.undo)
        self.btn_undo.pack(side="left", fill="x", expand=True, padx=(4, 0))
        self.btn_redo = ttk.Button(row, text="Ripeti", command=self.redo)
        self.btn_redo.pack(side="left", fill="x", expand=True, padx=(4, 0))

        legend = ttk.LabelFrame(side, text="Colori", padding=8)
        legend.pack(fill="x")
        for key, text in (("ok", "misurato"), ("model", "un lato ricostruito"),
                          ("predicted", "solo previsto"), ("chiave", "chiave tua"),
                          ("corretto", "corretto dalle chiavi"), ("interpolato", "interpolato"),
                          ("ritracciato", "ritracciato"), ("escluso", "escluso")):
            row = ttk.Frame(legend)
            row.pack(anchor="w")
            tk.Label(row, background=COLORS[key], width=2).pack(side="left", padx=(0, 6), pady=1)
            ttk.Label(row, text=text).pack(side="left")

    def _bind_keys(self):
        bind = self.bind
        bind("<Left>", lambda e: self._key(e, lambda: self.step(-1)))
        bind("<Right>", lambda e: self._key(e, lambda: self.step(1)))
        bind("<Shift-Left>", lambda e: self._key(e, lambda: self.step(-10)))
        bind("<Shift-Right>", lambda e: self._key(e, lambda: self.step(10)))
        bind("<Home>", lambda e: self._key(e, lambda: self.goto(0)))
        bind("<End>", lambda e: self._key(e, lambda: self.goto(self.model.n_frames - 1)))
        bind("<Prior>", lambda e: self._key(e, self.prev_key))         # Pag su
        bind("<Next>", lambda e: self._key(e, self.next_key))          # Pag giù
        bind("<space>", lambda e: self._key(e, self.toggle_play))
        for k in ("<Control-z>", "<Control-Z>"):
            bind(k, lambda e: self._key(e, self.undo, allow_entry=True))
        for k in ("<Control-y>", "<Control-Shift-Z>", "<Control-Shift-z>"):
            bind(k, lambda e: self._key(e, self.redo, allow_entry=True))
        bind("<Delete>", lambda e: self._key(e, self.delete_key))
        bind("<BackSpace>", lambda e: self._key(e, self.delete_key))
        for ch, fn in (("k", self.confirm_here), ("e", self.toggle_exclude), ("a", self.snap),
                       ("n", self.create_here), ("f", self._fit_and_draw)):
            bind(f"<KeyPress-{ch}>", lambda e, fn=fn: self._key(e, fn))
            bind(f"<KeyPress-{ch.upper()}>", lambda e, fn=fn: self._key(e, fn))
        bind("<Escape>", lambda e: self._key(e, self._deselect))
        # Spostamento fine dell'angolo selezionato: Ctrl + frecce (1 px), con Maiusc 10 px.
        for key, d in (("Left", (-1, 0)), ("Right", (1, 0)), ("Up", (0, -1)), ("Down", (0, 1))):
            bind(f"<Control-{key}>", lambda e, d=d: self._key(e, lambda: self.nudge(*d)))
            bind(f"<Control-Shift-{key}>", lambda e, d=d: self._key(e, lambda: self.nudge(10 * d[0],
                                                                                          10 * d[1])))

    def _key(self, event, fn, allow_entry: bool = False):
        """Esegue una scorciatoia, ma non mentre si scrive in un campo numerico."""
        if not allow_entry and isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Spinbox)):
            return None
        if self.job_running and fn not in (self.toggle_play,):
            return "break"
        fn()
        return "break"

    # =====================================================================
    # Lettura dei fotogrammi (thread)
    # =====================================================================
    def _load_frames(self):
        from .frame_cache import FrameCache

        def work(progress):
            return FrameCache(self.video_path, device=self.device,
                              progress=lambda a, b: progress(a, b))

        def done(cache):
            self.cache = cache
            if self.on_cache is not None:
                self.on_cache(cache)
            self._fit_and_draw()
            self._msg(f"Fotogrammi pronti ({len(cache)}, {cache.memory_mb():.0f} MB in memoria).")

        self._run_job("Preparazione dei fotogrammi…", work, done)

    def _prepare_painting(self):
        """Quadro da sovrapporre, già con le proporzioni del pannello (come nel Reel)."""
        if not self.painting_path:
            return
        try:
            from .image_fit import fit_to_aspect, load_image

            img = load_image(self.painting_path)
            aspect = self.cfg.render.panel_aspect or self.track.panel_aspect or img.shape[1] / img.shape[0]
            img = fit_to_aspect(img, aspect, self.cfg.render.mode, self.cfg.render.fit_background)
            s = 700.0 / max(img.shape[:2])
            if s < 1:
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            self.painting = img
        except Exception:  # noqa: BLE001 - la sovrapposizione è solo un aiuto
            self.painting = None
            self.overlay_var.set(False)

    # =====================================================================
    # Lavori in sottofondo
    # =====================================================================
    def _run_job(self, title: str, work: Callable, done: Callable):
        """``work(progress)`` gira in un thread; ``done(risultato)`` poi nella finestra."""
        if self.job_running:
            return
        self.job_running = True
        self.cancel.clear()
        self.stop_play()
        self._show_progress(0.0)
        self._msg(title)
        self._refresh_buttons()

        def progress(doneN, total):
            if self.cancel.is_set():
                raise _Cancelled()
            self.q.put(("progress", doneN / max(total, 1)))

        def runner():
            try:
                res = work(progress)
                self.q.put(("done", done, res))
            except _Cancelled:
                self.q.put(("cancelled",))
            except Exception as exc:  # noqa: BLE001 - mostrato nella finestra
                self.q.put(("error", f"{exc}", traceback.format_exc()))

        threading.Thread(target=runner, daemon=True).start()

    def _poll(self):
        try:
            while True:
                msg = self.q.get_nowait()
                kind = msg[0]
                if kind == "progress":
                    self._show_progress(msg[1])
                elif kind == "done":
                    self._job_end()
                    msg[1](msg[2])
                elif kind == "cancelled":
                    self._job_end()
                    self._msg("Operazione interrotta.")
                elif kind == "error":
                    self._job_end()
                    self._msg("Errore: " + msg[1])
                    messagebox.showerror("Correggi il tracciamento", msg[1], parent=self)
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(50, self._poll)

    def _job_end(self):
        self.job_running = False
        self._show_progress(None)
        self._refresh_buttons()
        self._draw_timeline()

    def _show_progress(self, frac: float | None):
        if frac is None:
            self.progress.grid_remove()
            self.btn_stop.grid_remove()
        else:
            self.progress.grid()
            self.btn_stop.grid()
            self.progress.configure(value=frac * 1000)

    def _msg(self, text: str):
        self.status.configure(text=text)

    # =====================================================================
    # Vista: trasformazioni tra video, anteprima e tela
    # =====================================================================
    def _view_scale(self) -> float:
        """Pixel della tela per pixel del video."""
        return self.zoom * self.cache.scale

    def to_screen(self, p) -> tuple[float, float]:
        s = self._view_scale()
        return self.pan[0] + s * float(p[0]), self.pan[1] + s * float(p[1])

    def to_video(self, x: float, y: float) -> np.ndarray:
        s = self._view_scale()
        return np.array([(x - self.pan[0]) / s, (y - self.pan[1]) / s])

    def _fit(self):
        if self.cache is None:
            return
        cw, ch = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
        pw, ph = self.cache.size
        self.zoom = 0.98 * min(cw / pw, ch / ph)
        self.pan = ((cw - pw * self.zoom) / 2, (ch - ph * self.zoom) / 2)

    def _fit_and_draw(self):
        self._fit()
        self._draw()

    def _on_resize(self):
        if self.cache is None:
            self._draw()
            return
        if self.zoom is None:
            self._fit()
        self._draw()

    def _zoom_at(self, x, y, factor):
        if self.cache is None or self.zoom is None:
            return
        new = float(np.clip(self.zoom * factor, 0.05, 40.0))
        f = new / self.zoom
        self.pan = (x - (x - self.pan[0]) * f, y - (y - self.pan[1]) * f)
        self.zoom = new
        self._draw()

    def _on_wheel(self, event):
        self._zoom_at(event.x, event.y, 1.2 if event.delta > 0 else 1 / 1.2)

    def _on_pan_start(self, event):
        self._pan_start = (event.x, event.y, self.pan)

    def _on_pan(self, event):
        if self._pan_start is None or self.zoom is None:
            return
        x0, y0, (px, py) = self._pan_start
        self.pan = (px + event.x - x0, py + event.y - y0)
        self._draw()

    # =====================================================================
    # Disegno
    # =====================================================================
    def _draw(self):
        """Ridisegna fotogramma, quadro, contorni, lente e scritte."""
        cv = self.canvas
        cv.delete("overlay")
        cw, ch = max(cv.winfo_width(), 10), max(cv.winfo_height(), 10)
        if self.cache is None or self.zoom is None:
            cv.itemconfigure(self.img_item, state="hidden")
            cv.create_text(cw // 2, ch // 2, text="Preparazione dei fotogrammi…", fill="#aaaaaa",
                           font=("Segoe UI", 12), tags="overlay")
            return
        m = self.model
        t = m.frame
        frame = self.cache.get(t)
        quad = m.quad()
        view, (vx, vy) = self._visible_crop(frame, cw, ch)
        if view is not None and quad is not None and self.overlay_var.get() and self.painting is not None:
            view = self._overlay_painting(view, quad, vx, vy)
        if view is not None:
            from PIL import Image, ImageTk

            self._photo = ImageTk.PhotoImage(Image.fromarray(view[..., ::-1]))
            cv.itemconfigure(self.img_item, image=self._photo, state="normal")
            cv.coords(self.img_item, vx, vy)
        else:
            cv.itemconfigure(self.img_item, state="hidden")
        # Contorni dei fotogrammi vicini (tratteggiati): aiutano a vedere la continuità.
        if self.onion_var.get():
            for dt, col in ((-1, "#8fd3ff"), (1, "#ffd27f")):
                q = m.quad(t + dt)
                if q is not None:
                    pts = [c for p in q for c in self.to_screen(p)]
                    cv.create_polygon(*pts, outline=col, fill="", width=1, dash=(4, 4), tags="overlay")
        if quad is not None:
            color = m.color()
            pts = [c for p in quad for c in self.to_screen(p)]
            cv.create_polygon(*pts, outline=color, fill="", width=2, tags="overlay")
            for k, p in enumerate(quad):
                x, y = self.to_screen(p)
                sel = k == m.selected
                r = 7 if sel else 6
                cv.create_oval(x - r, y - r, x + r, y + r, outline=color, width=2,
                               fill="#ffffff" if sel else "#1a1a1a", tags="overlay")
        else:
            if t in m.edits.excluded:
                hint = "Fotogramma escluso: qui il quadro non viene inserito. «Includi» (E) per rimetterlo."
            else:
                hint = ("Nessun quadro in questo fotogramma: «Crea il quadro qui» (N) per metterne "
                        "uno da sistemare.")
            cv.create_text(cw // 2, 16, fill="#dddddd", font=("Segoe UI", 11), tags="overlay",
                           text=hint, width=max(cw - 40, 100), justify="center", anchor="n")
        self._draw_loupe(frame, quad, cw, ch)
        self._update_labels()

    def _visible_crop(self, frame, cw, ch):
        """Parte visibile dell'anteprima, già alla scala della tela, e la sua posizione."""
        ph, pw = frame.shape[:2]
        z, (ox, oy) = self.zoom, self.pan
        x0 = int(max(0, np.floor(-ox / z)))
        y0 = int(max(0, np.floor(-oy / z)))
        x1 = int(min(pw, np.ceil((cw - ox) / z)))
        y1 = int(min(ph, np.ceil((ch - oy) / z)))
        if x1 <= x0 or y1 <= y0:
            return None, (0, 0)
        crop = frame[y0:y1, x0:x1]
        size = (max(1, int(round((x1 - x0) * z))), max(1, int(round((y1 - y0) * z))))
        interp = cv2.INTER_AREA if z < 1 else (cv2.INTER_NEAREST if z >= 3 else cv2.INTER_LINEAR)
        view = cv2.resize(crop, size, interpolation=interp)
        return view, (ox + x0 * z, oy + y0 * z)

    def _overlay_painting(self, view, quad, vx, vy):
        """Il quadro proiettato nel quad, semitrasparente, come apparirà nel Reel."""
        ph, pw = self.painting.shape[:2]
        src = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
        dst = np.float32([[x - vx, y - vy] for x, y in (self.to_screen(p) for p in quad)])
        try:
            h = cv2.getPerspectiveTransform(src, dst)
        except cv2.error:
            return view
        size = (view.shape[1], view.shape[0])
        warped = cv2.warpPerspective(self.painting, h, size, flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), h, size, flags=cv2.INTER_LINEAR)
        a = (mask.astype(np.float32) / 255.0 * (self.opacity_var.get() / 100.0))[..., None]
        return (view * (1 - a) + warped * a).astype(np.uint8)

    def _draw_loupe(self, frame, quad, cw, ch):
        """Lente: ingrandimento attorno al mouse (o all'angolo trascinato)."""
        cv = self.canvas
        show = self.loupe_var.get() and self._cursor is not None and (
            self._drag_mode == "corner" or (quad is not None and self.model.hit_corner(
                self._cursor, self.to_screen, radius=24) is not None))
        if not show:
            cv.itemconfigure(self.loupe_item, state="hidden")
            return
        if self._drag_mode == "corner" and quad is not None and self.model.selected is not None:
            center = np.array(quad[self.model.selected]) * self.cache.scale     # in pixel dell'anteprima
        else:
            center = self.to_video(*self._cursor) * self.cache.scale
        half = LOUPE_SIZE / (2 * LOUPE_ZOOM)
        # Ritaglio con bordo nero se si esce dall'immagine.
        x0, y0 = int(np.floor(center[0] - half)), int(np.floor(center[1] - half))
        n = int(np.ceil(2 * half)) + 1
        patch = np.zeros((n, n, 3), np.uint8)
        fh, fw = frame.shape[:2]
        sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(fw, x0 + n), min(fh, y0 + n)
        if sx1 > sx0 and sy1 > sy0:
            patch[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = frame[sy0:sy1, sx0:sx1]
        big = cv2.resize(patch, None, fx=LOUPE_ZOOM, fy=LOUPE_ZOOM, interpolation=cv2.INTER_NEAREST)
        big = big[:LOUPE_SIZE, :LOUPE_SIZE].copy()

        def to_loupe(p):
            q = np.asarray(p, float) * self.cache.scale
            return (q - [x0, y0]) * LOUPE_ZOOM

        if quad is not None:
            pts = np.array([to_loupe(p) for p in quad])
            cv2.polylines(big, [np.round(pts * 4).astype(np.int32)], True, _hex_bgr(self.model.color()),
                          1, cv2.LINE_AA, shift=2)
        c = to_loupe(center / self.cache.scale)
        cx, cy = int(round(c[0])), int(round(c[1]))
        cv2.line(big, (cx - 10, cy), (cx + 10, cy), (255, 255, 255), 1)
        cv2.line(big, (cx, cy - 10), (cx, cy + 10), (255, 255, 255), 1)
        cv2.rectangle(big, (0, 0), (LOUPE_SIZE - 1, LOUPE_SIZE - 1), (230, 230, 230), 1)
        from PIL import Image, ImageTk

        self._loupe_photo = ImageTk.PhotoImage(Image.fromarray(big[..., ::-1]))
        # Nell'angolo opposto al mouse, per non coprire ciò che si sta guardando.
        lx = 12 if self._cursor[0] > cw / 2 else cw - LOUPE_SIZE - 12
        cv.itemconfigure(self.loupe_item, image=self._loupe_photo, state="normal")
        cv.coords(self.loupe_item, lx, 12)
        cv.tag_raise(self.loupe_item)

    def _update_labels(self):
        m = self.model
        fps = self.cache.fps if self.cache is not None else (self.track.fps or 30.0)
        t = m.frame
        key = "  ·  chiave" if t in m.edits.keys else ""
        self.frame_label.configure(text=f"Fotogramma {t + 1} di {m.n_frames}  ·  {t / fps:.2f} s{key}")
        self.state_label.configure(text=f"Stato: {m.description()}")
        self._refresh_buttons()

    def _draw_timeline(self):
        tl = self.timeline
        tl.delete("all")
        m = self.model
        n = max(m.n_frames, 1)
        x = self._tl_x
        bar_top, bar_bot = 14, 38
        for a, b, color in m.timeline_runs():
            tl.create_rectangle(x(a), bar_top, max(x(b + 1), x(a) + 1), bar_bot, fill=color, width=0)
        if self.selection is not None:
            a, b = self.selection
            tl.create_rectangle(x(a), bar_top - 3, x(b + 1), bar_bot + 3, outline="#ffe14d", width=2)
            tl.create_rectangle(x(a), bar_top, x(b + 1), bar_bot, fill="#ffe14d", stipple="gray25",
                                width=0)
        # Secondi sotto la barra.
        fps = self.cache.fps if self.cache is not None else (self.track.fps or 30.0)
        dur = n / fps
        step = 1 if dur <= 20 else (5 if dur <= 120 else 15)
        width = max(tl.winfo_width(), 50)
        for s in range(0, int(dur) + 1, step):
            xs = x(int(round(s * fps)))
            if xs > width - 24:
                break                                     # niente scritte tagliate a destra
            tl.create_line(xs, bar_bot, xs, bar_bot + 4, fill="#888888")
            tl.create_text(xs + 2, bar_bot + 9, text=f"{s}s", fill="#9a9a9a", anchor="w",
                           font=("Segoe UI", 7))
        cx = (x(m.frame) + x(m.frame + 1)) / 2           # posizione corrente
        tl.create_line(cx, 0, cx, TIMELINE_H, fill="#ffffff", width=2)
        for k in m.keys():                                # chiavi: triangolini sopra la barra
            kx = (x(k) + x(k + 1)) / 2
            tl.create_polygon(kx - 5, 2, kx + 5, 2, kx, 12, fill=COLORS["chiave"], outline="#000000")

    def _tl_x(self, t: float) -> float:
        w = max(self.timeline.winfo_width(), 50)
        return 8 + (w - 16) * t / max(self.model.n_frames, 1)

    def _tl_frame(self, x: float) -> int:
        w = max(self.timeline.winfo_width(), 50)
        return int(np.clip((x - 8) / max(w - 16, 1) * self.model.n_frames, 0, self.model.n_frames - 1))

    # =====================================================================
    # Mouse sulla tela
    # =====================================================================
    def _set_cursor(self, pos):
        self._cursor = pos
        if self.cache is not None and self.zoom is not None:
            self._draw()

    def _on_motion(self, event):
        self._cursor = (event.x, event.y)
        if self.cache is None or self.zoom is None or self.job_running:
            return
        m = self.model
        k = m.hit_corner((event.x, event.y), self.to_screen)
        q = m.quad()
        inside = q is not None and point_in_quad(self.to_video(event.x, event.y), q)
        self.canvas.configure(cursor="fleur" if (k is not None or inside) else "crosshair")
        # Ridisegno solo se la lente deve comparire, muoversi o sparire.
        near = q is not None and m.hit_corner((event.x, event.y), self.to_screen, radius=24) is not None
        loupe_on = self.canvas.itemcget(self.loupe_item, "state") == "normal"
        if self.loupe_var.get() and (near or loupe_on):
            self._draw()

    def _on_press(self, event):
        self.canvas.focus_set()
        if self.cache is None or self.zoom is None or self.job_running:
            return
        self.stop_play()
        m = self.model
        self._cursor = (event.x, event.y)
        p = self.to_video(event.x, event.y)
        k = m.hit_corner((event.x, event.y), self.to_screen)
        q = m.quad()
        if k is not None:
            self._drag_mode = "corner" if m.begin_drag(k, p) else None
        elif q is not None and point_in_quad(p, q):
            self._drag_mode = "all" if m.begin_drag(None, p) else None
        else:
            m.selected = None
            self._drag_mode = None
        self._draw()

    def _on_drag(self, event):
        if self._drag_mode is None:
            return
        self._cursor = (event.x, event.y)
        self.model.drag_to(self.to_video(event.x, event.y))
        self._draw()

    def _on_release(self, event):
        if self._drag_mode is None:
            return
        mode = self._drag_mode
        self.model.end_drag()
        self._drag_mode = None
        if mode == "all":
            self.model.selected = None
        self._draw()
        self._draw_timeline()
        self._msg("Chiave aggiornata. «Aggancia ai bordi» (A) la rifinisce sul verde.")

    def _deselect(self):
        self.model.selected = None
        self._draw()

    # =====================================================================
    # Timeline
    # =====================================================================
    def _on_tl_press(self, event):
        self.selection = None
        self.goto(self._tl_frame(event.x))

    def _on_tl_drag(self, event):
        self.goto(self._tl_frame(event.x))

    def _on_tl_shift_press(self, event):
        self._sel_anchor = self._tl_frame(event.x)
        self.selection = (self._sel_anchor, self._sel_anchor)
        self.goto(self._sel_anchor)
        return "break"

    def _on_tl_shift_drag(self, event):
        if self._sel_anchor is None:
            return "break"
        t = self._tl_frame(event.x)
        self.selection = (min(self._sel_anchor, t), max(self._sel_anchor, t))
        self.goto(t)
        return "break"

    def _selection_do(self, what: str):
        if self.selection is None:
            return
        a, b = self.selection
        if what == "ex":
            self.model.set_excluded(a, b, True)
            self._msg(f"Esclusi i fotogrammi da {a + 1} a {b + 1}.")
        elif what == "in":
            self.model.set_excluded(a, b, False)
            self._msg(f"Riammessi i fotogrammi da {a + 1} a {b + 1}.")
        else:
            self.model.clear_corrections(a, b)
            self._msg(f"Tolte le correzioni dai fotogrammi {a + 1}-{b + 1}.")
        self._after_edit()

    # =====================================================================
    # Navigazione e riproduzione
    # =====================================================================
    def goto(self, t: int):
        self.model.go(t)
        if self.model.selected is not None and self.model.quad() is None:
            self.model.selected = None
        self._draw()
        self._draw_timeline()

    def step(self, d: int):
        self.stop_play()
        self.goto(self.model.frame + d)

    def prev_key(self):
        k = self.model.prev_key()
        if k is not None:
            self.goto(k)

    def next_key(self):
        k = self.model.next_key()
        if k is not None:
            self.goto(k)

    def next_doubtful(self):
        t = self.model.next_doubtful()
        if t is None:
            self._msg("Nessun altro fotogramma dubbio più avanti.")
            return
        self.goto(t)

    def toggle_play(self):
        if self.playing:
            self.stop_play()
            return
        if self.cache is None:
            return
        self.playing = True
        self.btn_play.configure(text="Pausa")
        self._play_t0 = (time.perf_counter(), self.model.frame)
        self._play_tick()

    def stop_play(self):
        if self.playing:
            self.playing = False
            self.btn_play.configure(text="Riproduci")

    def _play_tick(self):
        if not self.playing or not self.winfo_exists():
            return
        t0, f0 = self._play_t0
        fps = self.cache.fps or 30.0
        target = f0 + int((time.perf_counter() - t0) * fps)
        if target >= self.model.n_frames - 1:
            self.goto(self.model.n_frames - 1)
            self.stop_play()
            return
        if target != self.model.frame:
            self.goto(target)
        self.after(max(5, int(1000 / fps / 2)), self._play_tick)

    # =====================================================================
    # Azioni di correzione
    # =====================================================================
    def _after_edit(self):
        self.radius_var.set(self.model.edits.radius)
        self._draw()
        self._draw_timeline()

    def nudge(self, dx, dy):
        if self.model.nudge(dx, dy):
            self._after_edit()

    def confirm_here(self):
        if self.model.confirm_here():
            self._msg("Chiave messa: qui la posizione è giusta (limita le correzioni vicine).")
            self._after_edit()

    def delete_key(self):
        if self.model.delete_key():
            self._msg("Chiave tolta.")
            self._after_edit()

    def create_here(self):
        if self.model.quad() is not None:
            self._msg("C'è già un quadro: trascina gli angoli per correggerlo.")
            return
        self.model.create_here()
        self._msg("Quadro creato: trascina gli angoli sui bordi del pannello.")
        self._after_edit()

    def toggle_exclude(self):
        now = self.model.toggle_excluded()
        self._msg("Fotogramma escluso: qui il quadro non sarà inserito." if now
                  else "Fotogramma riammesso.")
        self._after_edit()

    def undo(self):
        if self.model.undo():
            self._msg("Annullato.")
            self._after_edit()

    def redo(self):
        if self.model.redo():
            self._msg("Ripetuto.")
            self._after_edit()

    def _on_radius(self):
        try:
            self.model.set_radius(int(self.radius_var.get()))
        except (tk.TclError, ValueError):
            self.radius_var.set(self.model.edits.radius)
            return
        self._after_edit()

    def snap(self):
        """Rifinisce il quad corrente sui bordi del verde (piena risoluzione)."""
        quad = self.model.quad()
        if quad is None or self.job_running:
            return
        t = self.model.frame
        from .retrack import refine_quad

        cached = self._fullres if self._fullres is not None and self._fullres[0] == t else None

        def work(progress):
            from .frame_cache import read_frame

            img = cached[1] if cached is not None else read_frame(self.video_path, t, self.device)
            progress(1, 2)
            return img, refine_quad(self.video_path, self.track, t, quad, self.cfg, image=img)

        def done(res):
            img, found = res
            self._fullres = (t, img)
            if found is None:
                self._msg("Non trovo i bordi del verde vicino a questo quadro: sistemalo a mano.")
                return
            if self.model.frame == t:
                self.model.set_key_quad(found)
                self._msg("Angoli agganciati ai bordi del verde.")
                self._after_edit()

        self._run_job("Aggancio ai bordi…", work, done)

    def retrack(self, direction: int):
        """Ritraccia da qui fino alla chiave successiva (o precedente)."""
        m = self.model
        quad = m.quad()
        if quad is None or self.job_running:
            if quad is None:
                self._msg("Per ritracciare serve un quadro in questo fotogramma (crea o correggi).")
            return
        from .retrack import retrack, retrack_window

        t = m.frame
        stop = m.next_key() if direction > 0 else m.prev_key()
        window = retrack_window(m.n_frames, self.track.fps, t, direction, stop)
        if window[0] > window[1]:
            self._msg("Niente da ritracciare in questa direzione.")
            return
        if t not in m.edits.keys:
            m.set_key_quad(quad)                         # il punto di partenza diventa una chiave
        span = window[1] - window[0] + 1

        def work(progress):
            return retrack(self.video_path, self.track, t, quad, direction, self.cfg, stop_at=stop,
                           device=self.device, progress=lambda i: progress(i + 1, span))

        def done(result):
            n = m.apply_retrack(result, window)
            if n:
                last = max(result) if direction > 0 else min(result)
                self._msg(f"Ritracciati {n} fotogrammi {'in avanti' if direction > 0 else 'all indietro'} "
                          f"(fino al {last + 1}).")
            else:
                self._msg("Il pannello non è stato ritrovato: serve il verde visibile. "
                          "Puoi continuare a mano con le chiavi.")
            self._after_edit()

        self._run_job("Ritracciamento…", work, done)

    # =====================================================================
    # Pulsanti, salvataggio, chiusura
    # =====================================================================
    def _refresh_buttons(self):
        m = self.model
        busy = self.job_running or self.cache is None
        has_quad = m.quad() is not None

        def st(btn, ok):
            btn.state(["!disabled"] if ok and not busy else ["disabled"])

        st(self.btn_snap, has_quad)
        st(self.btn_confirm, has_quad)
        st(self.btn_delkey, m.frame in m.edits.keys)
        st(self.btn_create, not has_quad)
        st(self.btn_exclude, True)
        self.btn_exclude.configure(text="Includi (E)" if m.frame in m.edits.excluded else "Escludi (E)")
        st(self.btn_back, has_quad and m.frame > 0)
        st(self.btn_fwd, has_quad and m.frame < m.n_frames - 1)
        for b in (self.btn_sel_ex, self.btn_sel_in, self.btn_sel_clear):
            st(b, self.selection is not None)
        st(self.btn_undo, m.history.can_undo)
        st(self.btn_redo, m.history.can_redo)
        for b in (self.btn_prev_key, self.btn_next_key, self.btn_prev, self.btn_next, self.btn_play,
                  self.btn_doubt):
            st(b, True)

    def save(self, close: bool = False) -> bool:
        if self.job_running:
            return False
        self.model.save_to_track()
        try:
            self.track.save(self.track_path)
        except OSError as exc:
            messagebox.showerror("Correggi il tracciamento", f"Salvataggio non riuscito:\n{exc}", parent=self)
            return False
        self._msg(f"Correzioni salvate ({self.model.summary()}).")
        if self.on_saved is not None:
            self.on_saved(self.track)
        if close:
            self._destroy()
        return True

    def close(self):
        if self.job_running:
            if not messagebox.askyesno("Correggi il tracciamento",
                                       "C'è un lavoro in corso. Interromperlo e chiudere?", parent=self):
                return
            self.cancel.set()
        if self.model.dirty:
            ans = messagebox.askyesnocancel("Correggi il tracciamento",
                                            "Salvare le correzioni prima di chiudere?", parent=self)
            if ans is None:
                return
            if ans and not self.save():
                return
        self._destroy()

    def _destroy(self):
        self.stop_play()
        try:
            self.grab_release()
        except tk.TclError:
            pass
        self.destroy()


def _hex_bgr(color: str) -> tuple[int, int, int]:
    """'#rrggbb' -> (b, g, r) per OpenCV."""
    c = color.lstrip("#")
    return int(c[4:6], 16), int(c[2:4], 16), int(c[0:2], 16)


def open_editor(video: str, track_path: str | None = None, image: str | None = None,
                aspect: float | None = None, device: str = "auto") -> None:
    """Apre l'editor da solo (comando ``correggi``), analizzando il video se serve."""
    from .config import Config
    from .tracker import TRACK_VERSION, Track

    p = Path(video)
    track_path = track_path or str(p.with_name(p.stem + ".track.json"))
    cfg = Config()
    cfg.render.panel_aspect = aspect
    cfg.render.device = device
    track = Track.load(track_path) if Path(track_path).exists() else None
    if track is None or track.version < TRACK_VERSION:
        from . import pipeline

        print("Analisi del video (serve una traccia aggiornata)…")
        track = pipeline.analyze(video, cfg, track_path)
    root = tk.Tk()
    root.withdraw()
    win = EditorWindow(None, video, track, track_path, cfg, painting=image, device=device)
    # Chiusa la finestra dell'editor, finisce il programma.
    win.bind("<Destroy>", lambda e: root.destroy() if e.widget is win else None)
    root.mainloop()
