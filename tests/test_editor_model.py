"""Test dell'editor del tracciamento senza finestra (EditorModel) e, dove c'è uno
schermo, della finestra vera con clic e tasti simulati."""

import os
import sys

import numpy as np
import pytest

from greenframe import track_edit as te
from greenframe.editor_model import COLORS, EditorModel
from greenframe.tracker import STATUS_MODEL, STATUS_OK, STATUS_PREDICTED, Track


def _track(n=60, aspect=0.8):
    """Traccia finta: quadrato che trasla di 2 px a fotogramma."""
    base = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float) * 100
    smooth = np.array([base + [100 + 2 * t, 200] for t in range(n)])
    return Track(width=640, height=480, fps=30.0, raw=smooth.copy(), confidence=np.ones(n),
                 status=[STATUS_OK] * n, panel_luma=np.ones(n), smooth=smooth, panel_aspect=aspect)


IDENTITY = lambda p: (float(p[0]), float(p[1]))     # noqa: E731 - schermo = coordinate del video


def test_drag_corner_creates_key_from_visible_quad():
    m = EditorModel(_track())
    m.go(20)
    q = m.quad()
    assert m.hit_corner(q[0] + 3, IDENTITY) == 0
    assert m.hit_corner(q[0] + 40, IDENTITY) is None
    assert m.begin_drag(0, q[0])
    m.drag_to(q[0] + [-5, 4])
    m.end_drag()
    new = m.quad()
    assert np.allclose(new[0], q[0] + [-5, 4]) and np.allclose(new[1:], q[1:])
    assert 20 in m.edits.keys and m.dirty
    assert m.kind(21) == te.SRC_CORRECTED and m.kind(50) == "ok"
    # Annulla: tutto come prima.
    assert m.undo() and 20 not in m.edits.keys
    assert m.redo() and 20 in m.edits.keys


def test_drag_inside_moves_whole_quad_and_nudge():
    m = EditorModel(_track())
    m.go(10)
    q = m.quad()
    m.begin_drag(None, q.mean(axis=0))
    m.drag_to(q.mean(axis=0) + [7, 0])
    m.end_drag()
    assert np.allclose(m.quad(), q + [7, 0])
    m.selected = 2
    m.nudge(0, -1)
    assert np.allclose(m.quad()[2], q[2] + [7, -1])


def test_create_here_copies_nearest_or_centers():
    tr = _track()
    tr.smooth[30:40] = np.nan
    m = EditorModel(tr)
    m.go(35)
    assert m.quad() is None and m.kind() == te.SRC_NONE
    q = m.create_here()
    assert np.allclose(q, tr.smooth[29]) or np.allclose(q, tr.smooth[40])
    assert m.kind(32) == te.SRC_FILLED                  # tra la chiave e la traccia: interpolato
    # Traccia vuota: rettangolo al centro con le proporzioni del pannello.
    empty = _track(aspect=0.5)
    empty.smooth[:] = np.nan
    m2 = EditorModel(empty)
    q2 = m2.create_here()
    w, h = q2[1, 0] - q2[0, 0], q2[2, 1] - q2[1, 1]
    assert w / h == pytest.approx(0.5) and q2.mean(axis=0) == pytest.approx([320, 240])


def test_kinds_colors_and_doubtful_frames():
    tr = _track()
    tr.status[12] = STATUS_MODEL
    tr.status[14] = STATUS_PREDICTED
    m = EditorModel(tr)
    assert m.kind(12) == "model" and m.color(14) == COLORS["predicted"]
    assert m.next_doubtful() == 12
    m.go(12)
    assert m.next_doubtful() == 14
    m.go(14)
    m.confirm_here()                                    # una chiave: non è più dubbio
    m.go(0)
    assert m.next_doubtful() == 12
    runs = m.timeline_runs()
    assert runs[0] == (0, 11, COLORS["ok"]) and sum(b - a + 1 for a, b, _ in runs) == 60


def test_exclusion_keys_navigation_and_retrack():
    m = EditorModel(_track())
    m.go(5)
    assert m.toggle_excluded() and m.quad() is None and m.kind() == te.SRC_EXCLUDED
    assert not m.toggle_excluded() and m.quad() is not None
    for k in (10, 30):
        m.go(k)
        m.confirm_here()
    m.go(20)
    assert (m.prev_key(), m.next_key()) == (10, 30)
    assert m.delete_key() is False                      # nessuna chiave al 20
    # Ritracciamento: i vecchi ritracciati nella finestra vengono sostituiti.
    m.edits.set_tracked({22: m.quad(22) + 1.0, 40: m.quad(40) + 1.0})
    n = m.apply_retrack({23: m.quad(23) + 2.0}, (21, 29))
    assert n == 1 and sorted(m.edits.tracked) == [23, 40]
    m.set_radius(5)
    assert m.edits.radius == 5
    m.save_to_track()
    assert not m.dirty and sorted(m.track.edits.keys) == [10, 30]
    assert m.summary() == "2 chiavi, 2 fotogrammi ritracciati, 0 fotogrammi esclusi"


# ---------------------------------------------------------------------------
# Finestra vera (solo dove c'è tkinter e uno schermo)
# ---------------------------------------------------------------------------

def _has_display() -> bool:
    if sys.platform.startswith("win") or sys.platform == "darwin":
        return True
    return bool(os.environ.get("DISPLAY"))


class _FakeCache:
    """Cache finta: fotogrammi grigi con un quadrato verde, senza leggere video."""

    video_path = "finto.mp4"
    fps = 30.0
    scale = 0.5

    def __init__(self, track):
        self.track = track
        self.size = (320, 240)

    def __len__(self):
        return self.track.n_frames

    def get(self, i):
        img = np.full((240, 320, 3), 90, np.uint8)
        q = self.track.smooth[i]
        if np.isfinite(q).all():
            import cv2

            cv2.fillConvexPoly(img, np.round(q * self.scale).astype(np.int32), (60, 180, 60))
        return img

    def memory_mb(self):
        return 0.0


@pytest.mark.skipif(not _has_display(), reason="nessuno schermo")
def test_editor_window_mouse_and_keys(tmp_path):
    tk = pytest.importorskip("tkinter")
    from greenframe.config import Config
    from greenframe.editor import EditorWindow

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk non disponibile")
    root.withdraw()
    tr = _track()
    path = tmp_path / "t.track.json"
    win = EditorWindow(None, "finto.mp4", tr, str(path), Config(), start_frame=20, cache=_FakeCache(tr))
    try:
        win.geometry("1000x700+0+0")
        for _ in range(5):
            root.update()
        win._fit_and_draw()
        q = win.model.quad()
        x, y = win.to_screen(q[1])
        c = win.canvas
        c.event_generate("<ButtonPress-1>", x=int(round(x)), y=int(round(y)))
        c.event_generate("<B1-Motion>", x=int(round(x)) + 10, y=int(round(y)))
        c.event_generate("<ButtonRelease-1>", x=int(round(x)) + 10, y=int(round(y)))
        root.update()
        assert 20 in win.model.edits.keys
        moved = win.model.quad()[1] - q[1]
        assert moved[0] == pytest.approx(10 / win._view_scale(), abs=2.5) and abs(moved[1]) < 2.5
        # Tasti: fotogramma successivo, esclusione, annulla.
        c.focus_force()
        root.update()
        win.event_generate("<Right>")
        win.event_generate("<KeyPress-e>")
        root.update()
        assert win.model.frame == 21 and 21 in win.model.edits.excluded
        win.event_generate("<Control-z>")
        root.update()
        assert 21 not in win.model.edits.excluded
        assert win.save()
        assert Track.load(path).edits.keys.keys() == {20}
    finally:
        win.model.dirty = False
        win._destroy()
        root.destroy()
