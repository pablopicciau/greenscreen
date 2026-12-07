"""Test di cache dei fotogrammi, ritracciamento da una chiave e aggancio ai bordi."""

import json
import shutil

import numpy as np
import pytest

from greenframe import pipeline
from greenframe.config import Config
from greenframe.frame_cache import FrameCache, iter_frames, read_frame
from greenframe.retrack import refine_quad, retrack

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg non disponibile")


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    import make_synthetic_video

    d = tmp_path_factory.mktemp("retrack")
    video = d / "clip.mp4"
    make_synthetic_video.main(["--out", str(video), "--width", "270", "--height", "480",
                               "--seconds", "1.5", "--subframes", "1", "--scenarios", "hold"])
    gt = json.loads(video.with_suffix(".gt.json").read_text())
    truth = np.array([g["corners"] for g in gt["ground_truth"]], float)
    track = pipeline.analyze(str(video), Config(), None, log=lambda m: None, show_progress=False)
    return str(video), track, truth


def test_frame_cache_matches_video(clip):
    video, track, truth = clip
    done = []
    cache = FrameCache(video, max_side=240, progress=lambda a, b: done.append(a))
    assert len(cache) == track.n_frames == len(truth)
    assert done[-1] == len(cache)
    small = cache.get(7)
    assert small.shape[:2] == (cache.size[1], cache.size[0]) and cache.scale < 1
    # Stesso fotogramma della lettura a piena risoluzione (a meno del JPEG e del ridimensionamento).
    import cv2

    full = read_frame(video, 7)
    ref = cv2.resize(full, cache.size, interpolation=cv2.INTER_AREA)
    assert np.abs(ref.astype(int) - small).mean() < 3.0
    assert cache.get(10**6).shape == small.shape            # indice oltre la fine: ultimo fotogramma
    assert cache.memory_mb() < 5


def test_iter_frames_order(clip):
    video, track, _ = clip
    fwd = [i for i, _ in iter_frames(video, 3, 6)]
    back = [i for i, _ in iter_frames(video, 3, 6, reverse=True)]
    assert fwd == [3, 4, 5, 6] and back == [6, 5, 4, 3]


def test_retrack_forward_and_backward(clip):
    video, track, truth = clip
    cfg = Config()
    # Precisione di riferimento: quella dell'analisi completa sugli stessi fotogrammi.
    auto_err = np.linalg.norm(track.smooth - truth, axis=2).max(axis=1)
    fwd = retrack(video, track, 10, truth[10], +1, cfg)
    assert sorted(fwd) == list(range(11, track.n_frames))
    for k in fwd:
        assert np.linalg.norm(fwd[k] - truth[k], axis=1).max() <= auto_err[k] + 0.15
    back = retrack(video, track, 30, truth[30], -1, cfg, stop_at=20)
    assert sorted(back) == list(range(21, 30))               # si ferma prima della chiave 20
    # All'indietro il tratto è corto e attraversa un movimento brusco: nel
    # complesso la precisione resta quella dell'analisi.
    back_err = np.array([np.linalg.norm(back[k] - truth[k], axis=1).max() for k in sorted(back)])
    assert back_err.mean() <= auto_err[21:30].mean() + 0.2
    assert back_err.max() <= max(auto_err[21:30].max(), 1.0) + 0.3
    # Annullabile dal callback di avanzamento.

    class Stop(Exception):
        pass

    def stop(i):
        if i >= 3:
            raise Stop()

    with pytest.raises(Stop):
        retrack(video, track, 10, truth[10], +1, cfg, progress=stop)


def test_refine_quad_snaps_to_edges(clip):
    video, track, truth = clip
    rough = truth[15] + np.array([[4, -3], [-3, 4], [3, 3], [-4, -2]], float)
    fine = refine_quad(video, track, 15, rough, Config())
    assert fine is not None
    assert np.linalg.norm(fine - truth[15], axis=1).max() < 1.0
    # Lontano dal pannello non si aggancia a niente.
    far = truth[15] + [120.0, 0.0]
    assert refine_quad(video, track, 15, far, Config()) is None
