"""Test della finestra (parti senza interfaccia) e dei collegamenti con la pipeline."""

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

# La finestra usa tkinter: incluso in Python per Windows, può mancare su un server.
pytest.importorskip("tkinter")

from greenframe import gui  # noqa: E402
from greenframe.pipeline import Cancelled, Progress, prefetch
from greenframe.tracker import TRACK_VERSION


def test_settings_to_config():
    cfg = gui.Settings().to_config()
    assert cfg.render.panel_aspect is None
    assert cfg.render.mode == "fill" and cfg.encode.codec == "libx264"
    cfg = gui.Settings(width_cm=40, height_cm=50, mode="fit", lighting=0.5, motion_blur=False,
                       fast_export=True).to_config()
    assert cfg.render.panel_aspect == pytest.approx(0.8)
    assert cfg.render.mode == "fit" and cfg.render.lighting == 0.5 and not cfg.render.motion_blur
    assert cfg.encode.codec == "h264_nvenc" and cfg.encode.preset == "p7"
    # Una sola misura non basta: proporzioni stimate dal video.
    assert gui.Settings(width_cm=40).aspect() is None


@pytest.mark.parametrize("text,expected", [("40", 40.0), ("40,5", 40.5), (" 50.0 ", 50.0), ("", None),
                                           ("abc", None), ("-3", None), ("0", None)])
def test_parse_cm(text, expected):
    assert gui.parse_cm(text) == expected


def test_output_and_track_paths():
    out = gui.output_path_for("C:/video/ripresa.mp4", "D:/quadri/quadro blu.jpg", "C:/uscita")
    assert out == Path("C:/uscita/ripresa - quadro blu.mp4")
    assert gui.track_path_for("C:/video/ripresa.mov") == Path("C:/video/ripresa.track.json")


def test_track_reuse_rules():
    estimated = SimpleNamespace(version=TRACK_VERSION, smooth=np.zeros((3, 4, 2)),
                                aspect_source="stimato", panel_aspect=0.8)
    user = SimpleNamespace(version=TRACK_VERSION, smooth=np.zeros((3, 4, 2)),
                           aspect_source="utente", panel_aspect=0.8)
    old = SimpleNamespace(version=TRACK_VERSION - 1, smooth=np.zeros((3, 4, 2)),
                          aspect_source="stimato", panel_aspect=0.8)
    assert gui.track_matches(estimated, None, TRACK_VERSION)
    assert not gui.track_matches(estimated, 0.8, TRACK_VERSION)      # ora le misure ci sono
    assert gui.track_matches(user, 0.8, TRACK_VERSION)
    assert not gui.track_matches(user, 0.75, TRACK_VERSION)          # misure cambiate
    assert not gui.track_matches(user, None, TRACK_VERSION)
    assert not gui.track_matches(old, None, TRACK_VERSION)           # versione precedente
    assert not gui.track_matches(None, None, TRACK_VERSION)


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="percorsi di Windows")
def test_short_path_and_time():
    long = r"C:\Users\Pablo\Documents\progetti\video\2026\Reel"
    assert gui.short_path(long) == str(Path("C:\\") / "…" / "2026" / "Reel")
    assert gui.short_path(r"C:\Reel") == r"C:\Reel"
    assert gui.format_time(75.25) == "1:15.2"


def test_progress_callback_and_cancel():
    seen = []
    prog = Progress("analisi", 10, enabled=False, callback=lambda *a: seen.append(a))
    for i in range(10):
        prog(i)
    assert seen[0] == ("analisi", 1, 10) and seen[-1] == ("analisi", 10, 10)

    def stop(*_):
        raise Cancelled()

    with pytest.raises(Cancelled):
        Progress("rendering", 5, enabled=False, callback=stop)(0)


def test_prefetch_stops_when_consumer_stops():
    """Se chi consuma si ferma (annullamento), il thread di lettura non resta appeso."""
    produced = []

    def source():
        for i in range(10_000):
            produced.append(i)
            yield i

    it = prefetch(source(), depth=2)
    assert next(it) == 0
    it.close()
    n = len(produced)
    time.sleep(0.3)
    assert len(produced) == n and n < 10
