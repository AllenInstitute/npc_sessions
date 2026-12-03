import numpy as np

from npc_sessions import video_validation as vv


def _session(step_at: float | None = None, step_frames: int = 1, lost: tuple[int, ...] = ()):
    """60 Hz camera, frame ID n exposed at 10 + n/60 s (lost IDs not in the video);
    licks latched on the frame whose window contains the onset."""
    rng = np.random.default_rng(0)
    n_ids = 60 * 600
    id_times = 10 + np.arange(n_ids) / 60
    video_ids = np.setdiff1d(np.arange(n_ids), lost)
    frame_times = id_times[video_ids].copy()
    licks = np.sort(rng.uniform(20, 590, 400))
    latched = np.searchsorted(id_times, licks - 0.003)  # first frame ending after onset
    if step_at is not None:  # frame times early by `step_frames` after `step_at`
        i = np.searchsorted(frame_times, step_at)
        frame_times[i:] -= step_frames / 60
    pairs = ",".join(f"{f},1,{f + 2},0" for f in latched)
    info = {
        "CameraInput": [f"1,0,{pairs}"],
        "CameraInputCount": len(latched),
        "LostFrames": [",".join(map(str, lost))] if lost else [],
        "FramesLostCount": len(lost),
    }
    return frame_times, info, licks


def test_pass() -> None:
    r = vv.check_frame_times_with_camera_input(*_session())
    assert r.status == "pass", r
    assert r.fraction_in_window == 1


def test_lost_frames_accounted() -> None:
    r = vv.check_frame_times_with_camera_input(*_session(lost=(5000, 9000, 9001)))
    assert r.status == "pass", r


def test_late_step_fails() -> None:
    r = vv.check_frame_times_with_camera_input(*_session(step_at=575))
    assert r.status == "fail", r
    assert r.max_consecutive_out > vv.MAX_CONSECUTIVE_OUT
    assert abs(r.first_out_time - 575) < 3
    assert r.frame_offsets[-1][0] == 1


def test_untestable() -> None:
    ft, info, licks = _session()
    assert vv.check_frame_times_with_camera_input(ft, {"CameraInput": ["1,0"], "CameraInputCount": 0}, licks).status == "untestable"
    assert vv.check_frame_times_with_camera_input(ft, info, []).status == "untestable"
