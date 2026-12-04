import types

import pytest

from npc_sessions.sessions import DynamicRoutingSession


def _session(value) -> DynamicRoutingSession:
    # avoid __init__ (network lookups): only the exclusion config is needed
    session = DynamicRoutingSession.__new__(DynamicRoutingSession)
    session.id = "000000_2000-01-01"
    session._excluded_nwb_containers = value
    return session


@pytest.mark.parametrize(
    "value",
    ["eye_tracking", "eye_tracking, lp_side_camera", ["eye_tracking", "lp_side_camera"]],
)
def test_names_get_default_reason(value) -> None:
    session = _session(value)
    assert session.get_nwb_container_exclusion_reason("eye_tracking") == (
        "excluded in session config"
    )
    assert not session.is_excluded_nwb_container("licks")


def test_mapping_patterns_and_false() -> None:
    session = _session({"lp_*": "bad fits", "trials": False, "units": None})
    assert session.excluded_nwb_containers == {
        "lp_*": "bad fits",
        "units": "excluded in session config",
    }
    assert session.get_nwb_container_exclusion_reason("lp_front_camera") == "bad fits"
    assert not session.is_excluded_nwb_container("trials")
    assert session.is_excluded_nwb_container("units")


def test_electrodes_exclude_dependents() -> None:
    session = _session({"electrodes": "bad CCF"})
    assert session.get_nwb_container_exclusion_reason("units") == (
        "electrodes excluded (bad CCF)"
    )
    assert session.is_excluded_nwb_container("LFP")
    assert not session.is_excluded_nwb_container("trials")


def test_filter_by_name_and_unmatched_raises() -> None:
    session = _session(["frametimes_eye_camera", "typo"])
    containers = [
        types.SimpleNamespace(name=n)
        for n in ("frametimes_eye_camera", "frametimes_side_camera")
    ]
    assert [c.name for c in session._without_excluded_nwb_containers(containers)] == [
        "frametimes_side_camera"
    ]
    assert session._unless_excluded("frametimes_eye_camera", lambda: 1 / 0) is None
    with pytest.raises(ValueError, match=r"\['typo'\]"):
        session._validate_nwb_container_exclusions()
    session._excluded_nwb_containers = ["frametimes_*"]
    session._validate_nwb_container_exclusions()  # matched: no error


def test_no_config() -> None:
    session = _session(None)
    assert session.excluded_nwb_containers == {}
    assert not session.is_excluded_nwb_container("units")


@pytest.mark.parametrize(
    ("name", "parent"),
    [
        ("performance", "trials"),
        ("quiescent_interval_violations", "trials"),
        ("units", "electrodes"),
        ("LFP", "electrodes"),
        ("eye_tracking", "frametimes_eye_camera"),
        ("lp_side_camera", "frametimes_side_camera"),
        ("facemap_front_camera", "frametimes_front_camera"),
        ("dlc_eye_camera", "frametimes_eye_camera"),
    ],
)
def test_dependents_excluded_with_parent(name, parent) -> None:
    session = _session({parent: "bad"})
    assert session.get_nwb_container_exclusion_reason(name) == f"{parent} excluded (bad)"
    assert not session.is_excluded_nwb_container("licks")


def test_invalid_times_cannot_be_excluded() -> None:
    for value in ("invalid_times", "invalid_*", "*"):
        with pytest.raises(ValueError, match="invalid_times"):
            _ = _session(value).excluded_nwb_containers


def test_dependent_of_excluded_parent_passes_validation() -> None:
    # `performance` isn't built when `trials` is excluded, so it's never checked
    session = _session(["trials", "performance"])
    session.get_nwb_container_exclusion_reason("trials")
    session._validate_nwb_container_exclusions()


def _notes_session(is_video: bool, mvr=None, _is_video=None) -> DynamicRoutingSession:
    session = _session(None)
    # (timing/stim checks fail without data: `notes` logs and skips them)
    session.is_video = is_video  # overrides cached_property
    if _is_video is not None:
        session._is_video = _is_video
    if mvr is not None:
        session.mvr = mvr  # overrides cached_property
    return session


def test_notes_list_excluded_cameras_when_all_excluded() -> None:
    mvr = types.SimpleNamespace(excluded_cameras={"eye": "too many lost frames"})
    # all cameras excluded: is_video False, but mvr was built while checking it
    notes = _notes_session(is_video=False, mvr=mvr).notes
    assert notes == "eye camera video data excluded: too many lost frames"
    assert _notes_session(is_video=True, mvr=mvr).notes == notes


def test_notes_dont_build_mvr_without_video() -> None:
    # no video found / mvr never built: notes must not build it
    assert _notes_session(is_video=False).notes is None
    mvr = types.SimpleNamespace(excluded_cameras={"eye": "x"})
    assert _notes_session(is_video=False, mvr=mvr, _is_video=False).notes is None
