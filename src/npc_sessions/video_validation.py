"""Validate video frame times against the camera's own record of the lick sensor.

MVR latches the camera's GPIO input (wired to the lick sensor on the behavior camera,
from 2024) on every frame and writes the transitions to the info json as `CameraInput`:
`["<input>,<initial state>,<frame ID>,<state>,<frame ID>,<state>,..."]`. Frame IDs count
frames listed in `LostFrames`, so the video frame index is the frame ID minus the number
of lost frame IDs before it (`frame_times` index 0 is the metadata frame, frame ID 0).

With correct frame times, each latched lick onset falls within one frame period of a
sync `lick_sensor` rising edge: `sync onset - frame_times[i]` is in about
[-13.7, +3.0] ms (60 Hz, 3 ms exposure, input latched at the end of the exposure;
median -5.3 ms over 285 sessions). A whole-frame error in the frame times (e.g. a lost
frame placed in the wrong spot) shifts every latched onset after it by 16.7 ms, out of
that window.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

logger = logging.getLogger(__name__)

WINDOW_S: tuple[float, float] = (-0.0145, 0.0040)
"""Accepted `sync lick onset - frame time` for a latched onset: one frame period at
60 Hz around the observed [-13.7, +3.0] ms, with ~1 ms of margin either side."""

MIN_FRACTION_IN_WINDOW: float = 0.98
"""Minimum fraction of latched onsets in `WINDOW_S`."""

MAX_CONSECUTIVE_OUT: int = 5
"""Maximum run of consecutive latched onsets outside `WINDOW_S`: a whole-frame error
moves every onset after it, so even a late, short-lived error gives a long run."""

MIN_TESTABLE: int = 20
"""Minimum number of latched onsets needed for a verdict."""


@dataclasses.dataclass(frozen=True)
class CameraInputCheck:
    status: Literal["pass", "fail", "untestable"]
    reason: str
    n_camera_onsets: int = 0
    n_sync_onsets: int = 0
    fraction_in_window: float = np.nan
    max_consecutive_out: int = 0
    median_offset_ms: float = np.nan
    """Median `sync onset - frame time` (ms)."""
    first_out_time: float = np.nan
    """Sync time of the first latched onset outside the window (s)."""
    frame_offsets: tuple[tuple[int, float], ...] = ()
    """(whole-frame offset, start time) segments, where offset k means the sync onset
    matches `frame_times[i + k]`: k > 0 means frame times are early by k frames."""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def get_camera_input_onset_frame_ids(
    info: Mapping[str, Any],
) -> npt.NDArray[np.int64] | None:
    """Frame IDs at which `CameraInput` went high, or None if the json has no
    input transitions.

    >>> get_camera_input_onset_frame_ids({'CameraInput': ['1,0,10,1,12,0,20,1,25,0'], 'CameraInputCount': 2})
    array([10, 20])
    >>> get_camera_input_onset_frame_ids({'CameraInput': ['1,0'], 'CameraInputCount': 0}) is None
    True
    """
    entries = info.get("CameraInput") or []
    if not entries or not info.get("CameraInputCount"):
        return None
    values = np.array(str(entries[0]).split(","), dtype=np.int64)[2:]
    if values.size < 2:
        return None
    pairs = values[: values.size // 2 * 2].reshape(-1, 2)
    return pairs[pairs[:, 1] == 1, 0]


def get_lost_frame_ids(info: Mapping[str, Any]) -> npt.NDArray[np.int64]:
    """
    >>> get_lost_frame_ids({'LostFrames': ['3,7-9'], 'FramesLostCount': 4})
    array([3, 7, 8, 9])
    >>> get_lost_frame_ids({'LostFrames': [], 'FramesLostCount': 0})
    array([], dtype=int64)
    """
    ids: list[int] = []
    for span in ",".join(str(s) for s in (info.get("LostFrames") or [])).split(","):
        span = span.strip()
        if not span:
            continue
        start, _, end = span.partition("-")
        ids.extend(range(int(start), int(end or start) + 1))
    return np.array(sorted(ids), dtype=np.int64)


def frame_ids_to_video_indices(
    frame_ids: npt.ArrayLike, lost_frame_ids: npt.ArrayLike
) -> npt.NDArray[np.int64]:
    """Video frame index for each frame ID (-1 for a lost frame).

    >>> frame_ids_to_video_indices([2, 5, 6, 9], [3, 6])
    array([ 2,  4, -1,  7])
    """
    ids = np.asarray(frame_ids, dtype=np.int64)
    lost = np.sort(np.asarray(lost_frame_ids, dtype=np.int64))
    idx = ids - np.searchsorted(lost, ids)
    return np.where(np.isin(ids, lost), -1, idx)


def _runs(mask: npt.NDArray[np.bool_]) -> int:
    best = run = 0
    for m in mask:
        run = run + 1 if m else 0
        best = max(best, run)
    return best


def check_frame_times_with_camera_input(
    frame_times: npt.ArrayLike,
    info: Mapping[str, Any],
    sync_lick_onsets: npt.ArrayLike,
    frame_interval: float = 1 / 60,
) -> CameraInputCheck:
    """Compare a camera's frame times with its `CameraInput` record of the lick sensor.

    - `frame_times`: sync time of each video frame (npc_mvr `frame_times`, NaN where unknown)
    - `info`: the camera's MVR `RecordingReport`
    - `sync_lick_onsets`: rising edges of the `lick_sensor` sync line (s)
    """
    info = info.get("RecordingReport", info)  # type: ignore[assignment]
    ids = get_camera_input_onset_frame_ids(info)
    sync = np.sort(np.asarray(sync_lick_onsets, dtype=float))
    if ids is None:
        return CameraInputCheck("untestable", "no CameraInput transitions in info json")
    if sync.size < 2:
        return CameraInputCheck(
            "untestable", "no lick sensor onsets on sync", n_camera_onsets=ids.size
        )
    ft = np.asarray(frame_times, dtype=float)
    idx = frame_ids_to_video_indices(ids, get_lost_frame_ids(info))
    idx = idx[(idx >= 0) & (idx < ft.size)]
    t = ft[idx]
    t = t[np.isfinite(t)]
    # only latched onsets within the sync lick record (camera may run before/after)
    t = t[(t > sync[0] - 1) & (t < sync[-1] + 1)]
    if t.size < MIN_TESTABLE:
        return CameraInputCheck(
            "untestable",
            f"only {t.size} latched lick onsets with frame times (need {MIN_TESTABLE})",
            n_camera_onsets=ids.size,
            n_sync_onsets=sync.size,
        )
    j = np.clip(np.searchsorted(sync, t), 1, sync.size - 1)
    d = np.where(
        np.abs(sync[j] - t) < np.abs(sync[j - 1] - t), sync[j] - t, sync[j - 1] - t
    )
    inside = (d >= WINDOW_S[0]) & (d <= WINDOW_S[1])
    frac = float(inside.mean())
    max_out = _runs(~inside)
    centre = float(np.median(d[inside])) if inside.any() else -0.0053
    k = np.round((d - centre) / frame_interval).astype(int)
    k = np.where(np.abs(d - centre - k * frame_interval) < frame_interval / 2, k, 0)
    # segments of constant offset (>= 3 consecutive onsets); diagnostic only: an offset
    # over half the inter-lick interval matches the wrong sync onset
    segs: list[tuple[int, float]] = []
    for i in range(k.size - 2):
        if (not segs or k[i] != segs[-1][0]) and k[i] == k[i + 1] == k[i + 2]:
            segs.append((int(k[i]), float(t[i] + d[i])))
    ok = frac >= MIN_FRACTION_IN_WINDOW and max_out <= MAX_CONSECUTIVE_OUT
    reason = (
        f"{frac:.1%} of {t.size} latched lick onsets within one frame of a sync lick onset"
        f" (min {MIN_FRACTION_IN_WINDOW:.0%}); longest run outside: {max_out}"
        f" (max {MAX_CONSECUTIVE_OUT})"
    )
    if not ok and segs:
        reason += "; frame offset segments (frames, from s): " + ", ".join(
            f"{kk:+d} from {tt:.0f}" for kk, tt in segs[:10]
        )
    return CameraInputCheck(
        status="pass" if ok else "fail",
        reason=reason,
        n_camera_onsets=int(ids.size),
        n_sync_onsets=int(sync.size),
        fraction_in_window=frac,
        max_consecutive_out=int(max_out),
        median_offset_ms=float(np.median(d) * 1e3),
        first_out_time=float(t[~inside][0] + d[~inside][0]) if (~inside).any() else np.nan,
        frame_offsets=tuple(segs),
    )
