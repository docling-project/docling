# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for docling.utils.speaker_diarization.

assign_speakers is pure overlap logic and runs fully in core CI. diarize() is
only exercised for the missing-dependency fallback so Resemblyzer / audio
decoding stay out of the default pytest lane.
"""

from __future__ import annotations

import builtins
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from docling.utils.speaker_diarization import (
    DiarizationResult,
    SpeakerSegment,
    _import_webrtcvad,
    assign_speakers,
    diarize,
)


def _item(
    start: float | None,
    end: float | None,
    *,
    speaker: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(start_time=start, end_time=end, speaker=speaker)


# --------------------------------------------------------------------------- #
# assign_speakers
# --------------------------------------------------------------------------- #


def test_assign_speakers_empty_diarization_leaves_items_unchanged() -> None:
    items = [_item(0.0, 1.0)]
    result = assign_speakers(items, DiarizationResult())

    assert result is items
    assert items[0].speaker is None


def test_assign_speakers_empty_transcript_returns_empty_list() -> None:
    diarization = DiarizationResult(
        segments=[SpeakerSegment(0.0, 1.0, "SPEAKER_00")],
        num_speakers=1,
        speaker_ids=["SPEAKER_00"],
    )

    assert assign_speakers([], diarization) == []


def test_assign_speakers_picks_speaker_with_maximum_overlap() -> None:
    items = [_item(0.4, 1.2)]
    diarization = DiarizationResult(
        segments=[
            SpeakerSegment(0.0, 0.5, "SPEAKER_00"),
            SpeakerSegment(0.5, 2.0, "SPEAKER_01"),
        ],
        num_speakers=2,
        speaker_ids=["SPEAKER_00", "SPEAKER_01"],
    )

    assign_speakers(items, diarization)

    # Overlap with SPEAKER_00 is 0.1s; with SPEAKER_01 is 0.7s.
    assert items[0].speaker == "SPEAKER_01"


def test_assign_speakers_leaves_speaker_unset_when_no_overlap() -> None:
    items = [_item(5.0, 6.0)]
    diarization = DiarizationResult(
        segments=[SpeakerSegment(0.0, 1.0, "SPEAKER_00")],
        num_speakers=1,
        speaker_ids=["SPEAKER_00"],
    )

    assign_speakers(items, diarization)

    assert items[0].speaker is None


def test_assign_speakers_missing_times_collapse_to_zero_length_and_stay_unset() -> None:
    # None start → 0.0; None end → start. Zero-length intervals never produce
    # positive overlap, so speaker stays unset without erroring.
    items = [_item(None, None), _item(1.2, None)]
    diarization = DiarizationResult(
        segments=[
            SpeakerSegment(0.0, 0.5, "SPEAKER_00"),
            SpeakerSegment(1.0, 2.0, "SPEAKER_01"),
        ],
        num_speakers=2,
        speaker_ids=["SPEAKER_00", "SPEAKER_01"],
    )

    assign_speakers(items, diarization)

    assert items[0].speaker is None
    assert items[1].speaker is None


def test_assign_speakers_keeps_earlier_speaker_on_tied_overlap() -> None:
    items = [_item(0.0, 2.0)]
    diarization = DiarizationResult(
        segments=[
            SpeakerSegment(0.0, 1.0, "SPEAKER_00"),
            SpeakerSegment(1.0, 2.0, "SPEAKER_01"),
        ],
        num_speakers=2,
        speaker_ids=["SPEAKER_00", "SPEAKER_01"],
    )

    assign_speakers(items, diarization)

    # Both overlaps are 1.0s; assignment uses strict > so the first winner stays.
    assert items[0].speaker == "SPEAKER_00"


# --------------------------------------------------------------------------- #
# diarize — dependency fallback only
# --------------------------------------------------------------------------- #


def test_diarize_returns_empty_result_when_dependencies_missing(
    monkeypatch, tmp_path: Path
) -> None:
    real_import = builtins.__import__

    def _block_resemblyzer(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "resemblyzer" or name.startswith("resemblyzer."):
            raise ImportError("blocked for test")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _block_resemblyzer)

    result = diarize(tmp_path / "missing.wav")

    assert result == DiarizationResult()
    assert result.segments == []
    assert result.num_speakers == 0
    assert result.speaker_ids == []


def test_webrtcvad_imports_without_pkg_resources(monkeypatch, tmp_path: Path) -> None:
    # webrtcvad 2.0.10 starts like this; setuptools 82+ has no pkg_resources.
    (tmp_path / "webrtcvad.py").write_text(
        "import pkg_resources\n"
        "__version__ = pkg_resources.get_distribution('webrtcvad').version\n"
    )
    dist_info = tmp_path / "webrtcvad-2.0.10.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: webrtcvad\nVersion: 2.0.10\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(sys.modules, "pkg_resources", None)
    monkeypatch.delitem(sys.modules, "webrtcvad", raising=False)

    try:
        _import_webrtcvad()

        assert sys.modules["webrtcvad"].__version__ == "2.0.10"
        assert sys.modules.get("pkg_resources") is None
    finally:
        sys.modules.pop("webrtcvad", None)


@pytest.mark.parametrize("sample_count", [24000, 31999])
@pytest.mark.parametrize("num_speakers", [None, 1])
def test_diarize_single_window_returns_single_speaker_without_clustering(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    sample_count: int,
    num_speakers: int | None,
) -> None:
    sr = 16000
    wav = np.zeros(sample_count, dtype=np.float32)

    soundfile_mod = ModuleType("soundfile")
    soundfile_mod.read = lambda *_args, **_kwargs: (wav, sr)  # type: ignore[attr-defined]

    resemblyzer_mod = ModuleType("resemblyzer")

    class _VoiceEncoder:
        def __init__(self, device: str = "cpu") -> None:
            self.device = device

        def embed_utterance(self, _wav: np.ndarray) -> np.ndarray:
            return np.ones(4, dtype=np.float32)

    resemblyzer_mod.VoiceEncoder = _VoiceEncoder  # type: ignore[attr-defined]
    resemblyzer_audio_mod = ModuleType("resemblyzer.audio")
    resemblyzer_audio_mod.audio_norm_target_dBFS = -30.0  # type: ignore[attr-defined]
    resemblyzer_audio_mod.normalize_volume = lambda data, *_args, **_kwargs: data  # type: ignore[attr-defined]
    resemblyzer_audio_mod.sampling_rate = sr  # type: ignore[attr-defined]

    sklearn_mod = ModuleType("sklearn")
    sklearn_cluster_mod = ModuleType("sklearn.cluster")

    class _FailAgglomerativeClustering:
        def __init__(self, **_kwargs: object) -> None:
            raise AssertionError(
                "AgglomerativeClustering should not run for a single window"
            )

    sklearn_cluster_mod.AgglomerativeClustering = _FailAgglomerativeClustering  # type: ignore[attr-defined]

    torch_mod = ModuleType("torch")
    torch_mod.get_num_threads = lambda: 4  # type: ignore[attr-defined]
    torch_mod.set_num_threads = lambda _n: None  # type: ignore[attr-defined]

    for mod_name, mod in {
        "librosa": ModuleType("librosa"),
        "soundfile": soundfile_mod,
        "webrtcvad": ModuleType("webrtcvad"),
        "resemblyzer": resemblyzer_mod,
        "resemblyzer.audio": resemblyzer_audio_mod,
        "sklearn": sklearn_mod,
        "sklearn.cluster": sklearn_cluster_mod,
        "torch": torch_mod,
    }.items():
        monkeypatch.setitem(sys.modules, mod_name, mod)
    monkeypatch.setattr(
        "docling.utils.accelerator_utils.decide_device", lambda _dev: "cpu"
    )

    result = diarize(
        tmp_path / "short.wav", num_speakers=num_speakers, accelerator_device="cpu"
    )

    assert result == DiarizationResult(
        segments=[SpeakerSegment(0.0, sample_count / sr, "SPEAKER_00")],
        num_speakers=1,
        speaker_ids=["SPEAKER_00"],
    )
