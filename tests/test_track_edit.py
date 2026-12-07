"""Test delle correzioni manuali del tracciamento (chiavi, interpolazione, esclusioni)."""

import numpy as np
import pytest

from greenframe import track_edit as te


def _moving_square(n=60, size=100.0, speed=2.0, x0=100.0, y0=200.0):
    """Traccia automatica finta: un quadrato che trasla di ``speed`` px a fotogramma."""
    base = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float) * size
    return np.array([base + [x0 + speed * t, y0] for t in range(n)])


def test_no_edits_keeps_auto():
    auto = _moving_square()
    auto[40:45] = np.nan
    res = te.resolve(auto, te.TrackEdits())
    assert np.array_equal(np.isnan(res.quads), np.isnan(auto))
    assert np.allclose(res.quads[:40], auto[:40])
    assert res.source[0] == te.SRC_AUTO and res.source[42] == te.SRC_NONE


def test_key_is_exact_and_fades_out():
    auto = _moving_square()
    edits = te.TrackEdits(radius=10)
    key = auto[30] + [6.0, 0.0]                      # tutto spostato di 6 px a destra
    edits.set_key(30, key)
    res = te.resolve(auto, edits)
    assert np.allclose(res.quads[30], key) and res.source[30] == te.SRC_KEY
    shift = [res.quads[t, 0, 0] - auto[t, 0, 0] for t in range(30, 42)]
    # Diminuisce senza scalini fino a zero entro il raggio, poi niente.
    assert all(a >= b - 1e-9 for a, b in zip(shift, shift[1:]))
    assert shift[1] > 5.8                              # accanto alla chiave quasi identico
    assert abs(shift[10]) < 1e-9 and res.source[41] == te.SRC_AUTO
    # Simmetrico prima della chiave.
    assert res.quads[25, 0, 0] - auto[25, 0, 0] == pytest.approx(shift[5])


def test_two_close_keys_are_interpolated():
    auto = _moving_square()
    edits = te.TrackEdits(radius=10)
    edits.set_key(10, auto[10] + [10.0, 0.0])
    edits.set_key(20, auto[20] + [20.0, 0.0])
    res = te.resolve(auto, edits)
    # A metà strada la correzione è la media: +15 px (quadrato di 100 px).
    assert res.quads[15, 0, 0] - auto[15, 0, 0] == pytest.approx(15.0, abs=1e-6)
    assert res.source[15] == te.SRC_CORRECTED


def test_far_keys_do_not_interpolate():
    auto = _moving_square(n=100)
    edits = te.TrackEdits(radius=10)
    edits.set_key(10, auto[10] + [10.0, 0.0])
    edits.set_key(60, auto[60] + [10.0, 0.0])
    res = te.resolve(auto, edits)
    # Nel mezzo, lontano da entrambe, la traccia automatica resta com'era.
    assert np.allclose(res.quads[35], auto[35])


def test_correction_follows_the_panel_in_perspective():
    # Il pannello raddoppia di dimensione: la stessa correzione nel piano vale il doppio in pixel.
    n = 21
    auto = np.array([np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float) * (100 + 5 * t) + 50
                     for t in range(n)])
    edits = te.TrackEdits(radius=50)
    edits.set_key(0, auto[0] + [[-5, 0], [0, 0], [0, 0], [-5, 0]])     # lato sinistro 5% più a sinistra
    edits.set_key(20, auto[20] + [[-10, 0], [0, 0], [0, 0], [-10, 0]])
    res = te.resolve(auto, edits)
    # A metà (pannello di 150 px) la correzione nel piano è sempre il 5%: 7.5 px.
    assert res.quads[10, 0, 0] - auto[10, 0, 0] == pytest.approx(-7.5, abs=1e-6)
    assert res.quads[10, 1, 0] == pytest.approx(auto[10, 1, 0])


def test_gap_filled_only_next_to_keys():
    auto = _moving_square()
    auto[30:40] = np.nan                             # il tracker ha perso il pannello
    auto[50:55] = np.nan                             # un altro buco, senza chiavi
    edits = te.TrackEdits()
    truth35 = _moving_square()[35]
    edits.set_key(35, truth35)
    res = te.resolve(auto, edits)
    full = _moving_square()
    # Movimento uniforme: l'interpolazione ritrova la posizione vera.
    assert np.allclose(res.quads[30:40], full[30:40])
    assert res.source[32] == te.SRC_FILLED and res.source[35] == te.SRC_KEY
    assert np.isnan(res.quads[50:55]).all()          # buco senza chiavi: niente inserimento


def test_fully_manual_tracking_with_keys():
    auto = np.full((40, 4, 2), np.nan)
    truth = _moving_square(n=40)
    edits = te.TrackEdits()
    for k in (0, 10, 20):
        edits.set_key(k, truth[k])
    res = te.resolve(auto, edits)
    assert np.allclose(res.quads[:21], truth[:21])
    assert np.isnan(res.quads[21:]).all()            # dopo l'ultima chiave non si inventa nulla


def test_exclusion_wins():
    auto = _moving_square()
    edits = te.TrackEdits()
    edits.set_key(5, auto[5])
    edits.set_excluded(3, 7)
    res = te.resolve(auto, edits)
    assert np.isnan(res.quads[3:8]).all()
    assert all(res.source[t] == te.SRC_EXCLUDED for t in range(3, 8))
    edits.set_excluded(6, 7, excluded=False)
    assert te.resolve(auto, edits).source[6] == te.SRC_AUTO


def test_edge_on_base_key_stays_local():
    auto = _moving_square()
    auto[30] = [[100, 100], [100.2, 100], [100.2, 200], [100, 200]]  # di taglio: area 20 px², degenere
    edits = te.TrackEdits()
    edits.set_key(30, auto[30] + [50.0, 0.0])
    res = te.resolve(auto, edits)
    assert np.allclose(res.quads[30], auto[30] + [50.0, 0.0])
    assert np.allclose(res.quads[29], auto[29]) and np.allclose(res.quads[31], auto[31])


def test_huge_correction_stays_local():
    auto = _moving_square()
    edits = te.TrackEdits()
    edits.set_key(30, auto[30] + [300.0, 0.0])        # 3 volte il pannello: è un'altra posizione
    res = te.resolve(auto, edits)
    assert np.allclose(res.quads[29], auto[29])


def test_retracked_layer_replaces_auto():
    auto = _moving_square()
    edits = te.TrackEdits()
    edits.set_tracked({12: auto[12] + 3.0, 13: np.full((4, 2), np.nan)})
    res = te.resolve(auto, edits)
    assert np.allclose(res.quads[12], auto[12] + 3.0) and res.source[12] == te.SRC_RETRACKED
    assert 13 not in edits.tracked                    # i quad non validi non vengono registrati


def test_serialization_round_trip():
    auto = _moving_square()
    edits = te.TrackEdits(radius=7)
    edits.set_key(4, auto[4] + 1.5)
    edits.set_tracked({9: auto[9]})
    edits.set_excluded(20, 25)
    edits.set_excluded(30, 30)
    data = edits.to_dict()
    assert data["excluded"] == [[20, 25], [30, 30]]
    back = te.TrackEdits.from_dict(data)
    assert back.radius == 7 and back.excluded == edits.excluded
    assert np.allclose(back.keys[4], edits.keys[4]) and np.allclose(back.tracked[9], auto[9])
    assert te.TrackEdits.from_dict(None).is_empty()


def test_clear_range_and_remove():
    auto = _moving_square()
    edits = te.TrackEdits()
    for k in (2, 5, 8):
        edits.set_key(k, auto[k])
    edits.set_excluded(4, 6)
    edits.clear_range(4, 8)
    assert sorted(edits.keys) == [2] and not edits.excluded
    assert edits.remove_key(2) and not edits.remove_key(2)
    with pytest.raises(ValueError):
        edits.set_key(1, np.full((4, 2), np.nan))


def test_history_undo_redo():
    hist = te.EditHistory()
    edits = te.TrackEdits()
    hist.push(edits)
    edits.set_key(3, _moving_square()[3])
    assert hist.can_undo and not hist.can_redo
    edits = hist.undo(edits)
    assert edits.is_empty() and hist.can_redo
    edits = hist.redo(edits)
    assert 3 in edits.keys
    assert hist.redo(edits) is None


# ---------------------------------------------------------------------------
# Integrazione: traccia salvata, nuova analisi, rendering
# ---------------------------------------------------------------------------

def test_track_final_quads_and_usable_frames():
    from greenframe.tracker import Track

    n = 20
    track = Track(width=640, height=480, fps=30.0, raw=np.full((n, 4, 2), np.nan),
                  confidence=np.zeros(n), status=["perso"] * n, panel_luma=np.full(n, np.nan),
                  smooth=np.full((n, 4, 2), np.nan))
    assert track.usable_frames == 0
    sq = _moving_square(n=n)
    track.edits.set_key(2, sq[2])
    track.edits.set_key(8, sq[8])
    # Tracciamento a mano: due chiavi bastano per i fotogrammi in mezzo.
    assert track.usable_frames == 7
    assert np.allclose(track.final_quads()[5], sq[5])


@pytest.mark.skipif(__import__("shutil").which("ffmpeg") is None, reason="ffmpeg non disponibile")
def test_edits_survive_reanalysis_and_drive_rendering(tmp_path):
    import make_synthetic_video
    import make_test_painting

    from greenframe import pipeline
    from greenframe.config import Config
    from greenframe.tracker import Track

    video = tmp_path / "clip.mp4"
    make_synthetic_video.main(["--out", str(video), "--width", "270", "--height", "480",
                               "--seconds", "1", "--subframes", "1", "--scenarios", "hold"])
    image = tmp_path / "quadro.png"
    make_test_painting.main(["--out", str(image), "--width", "200", "--height", "250"])
    tpath = tmp_path / "clip.track.json"
    cfg = Config()
    track = pipeline.analyze(str(video), cfg, str(tpath), log=lambda m: None, show_progress=False)
    # Correzioni: un fotogramma escluso e una chiave che sposta il quadro di 6 px.
    track.edits.set_excluded(1, 1)
    track.edits.set_key(10, track.smooth[10] + [6.0, 0.0])
    track.save(tpath)
    # Una nuova analisi (es. misure del pannello cambiate) conserva le correzioni.
    logs = []
    again = pipeline.analyze(str(video), cfg, str(tpath), log=logs.append, show_progress=False)
    assert any("Correzioni manuali conservate" in m for m in logs)
    assert again.edits.excluded == {1} and np.allclose(again.edits.keys[10], track.edits.keys[10])
    loaded = Track.load(tpath)
    assert np.allclose(loaded.final_quads()[10], track.edits.keys[10])
    # Rendering: il fotogramma escluso resta originale, quello corretto no.
    src, out = pipeline.preview_images(str(video), loaded, str(image), 1, cfg)
    assert np.array_equal(src, out)
    src, out = pipeline.preview_images(str(video), loaded, str(image), 10, cfg)
    assert np.abs(src.astype(int) - out).max() > 50
