from __future__ import annotations

import contextlib
import functools
import logging
import typing
from collections.abc import Mapping, Sequence

from npc_sessions._lazy import lazy_import

if typing.TYPE_CHECKING:
    import aind_session
    import npc_lims
    import npc_session
else:
    aind_session = lazy_import("aind_session")
    npc_lims = lazy_import("npc_lims")
    npc_session = lazy_import("npc_session")
import numpy as np

if typing.TYPE_CHECKING:
    import pandas as pd
else:
    pd = lazy_import("pandas")
if typing.TYPE_CHECKING:
    import polars as pl
else:
    pl = lazy_import("polars")

TISSUECYTE_MICRONS_PER_PIXEL = 25

logger = logging.getLogger(__name__)


class NoElectrodeDataError(ValueError):
    """Raised when no electrode annotation data can be found for a session."""

    pass


@functools.cache
def get_electrodes_table(session: str | npc_session.SessionRecord) -> pd.DataFrame:
    """Get electrode annotation data for a session, from either TissueCyte or IBL
    annotation files. Columns are ready for insertion into nwb ElectrodeTable.

    If both TissueCyte and IBL annotation files are found for a session, IBL
    data will be used.
    """
    with contextlib.suppress(NoElectrodeDataError):
        return get_tissuecyte_electrodes_table(session)
    with contextlib.suppress(NoElectrodeDataError):
        return get_ibl_electrodes_table(session)
    raise NoElectrodeDataError(
        f"No TissueCyte or IBL electrode annotation data found for session {session}"
    )


@functools.cache
def get_structure_tree_df() -> pd.DataFrame:
    return pd.read_csv(
        "https://raw.githubusercontent.com/cortex-lab/allenCCF/refs/heads/master/structure_tree_safe_2017.csv"
    )


def strip_layer_from_area(areastr: str) -> str:
    areastr = areastr.split("-")[0]
    # remove layer stuff
    structure_tree_df = get_structure_tree_df()
    areaname = structure_tree_df[structure_tree_df["acronym"] == areastr]["name"].values
    if len(areaname) == 0:
        return areastr
    else:
        areaname = areaname[0]

    if "layer" in areaname:
        layer = areaname.split("layer")[-1].split(" ")[-1]
        areastr = areastr.replace(layer, "")

    # the above logic fails for some areas
    for prefix in ["ACAd", "ACAv", "MOp", "ECT"]:
        if areastr.startswith(prefix):
            areastr = prefix
            break

    return areastr


def is_white_matter(structure: str) -> bool:
    """White matter, fiber tracts and other non-grey-matter labels in the CCF
    have lowercase acronyms (e.g. 'ccb', 'root', 'chpl', 'fiber tracts'). Matches
    the channels reassigned for TissueCyte annotations by
    Tissuecyte_Annotation/Software/merge_white_matter_channels.py. 'out of brain'
    and 'unannotated' are not white matter. Ventricles (e.g. 'VL') are uppercase
    and are not reassigned, as for TissueCyte.

    >>> labels = ('ccb', 'root', 'fiber tracts', 'VL', 'CA1', 'out of brain')
    >>> [is_white_matter(s) for s in labels]
    [True, True, True, False, False, False]
    """
    if not isinstance(structure, str) or not structure:
        return False
    if structure in ("out of brain", "unannotated"):
        return False
    return structure[0].islower()


def reassign_white_matter(
    electrodes: pd.DataFrame,
    anchor_depths: Mapping[str, Sequence[float]] | None = None,
) -> pd.DataFrame:
    """Reassign `location` and `structure` of white-matter channels to those of
    the nearest (CCF euclidean distance) non-white-matter, in-brain channel on
    the same probe, within the same segment between alignment anchors. The
    original `structure` is kept in `raw_structure`.

    Follows the TissueCyte post-processing
    (Tissuecyte_Annotation/Software/merge_white_matter_channels.py):
    - segments are bounded by consecutive anchors (exclusive), plus the
      segment below the deepest anchor
    - channels at an anchor or above the shallowest anchor are not reassigned
    - segments with no grey matter are left unchanged

    `anchor_depths` maps `group_name` to anchor positions along the probe, in
    the same units as the `axial` column (microns from the tip). Probes with no
    anchors on the probe are reassigned using the whole probe as one segment.

    >>> df = pd.DataFrame({
    ...     'group_name': ['probeA'] * 6,
    ...     'channel': [0, 1, 2, 3, 4, 5],
    ...     'axial': [0.0, 20, 40, 60, 80, 100],
    ...     'location': ['CA1', 'alv', 'alv', 'VISp6a', 'scwm', 'out of brain'],
    ...     'structure': ['CA1', 'alv', 'alv', 'VISp', 'scwm', 'out of brain'],
    ...     'x': [0.0, 10, 30, 40, 50, float('nan')], 'y': [0.0] * 6, 'z': [0.0] * 6,
    ... })
    >>> out = reassign_white_matter(df)
    >>> out['structure'].tolist()
    ['CA1', 'CA1', 'VISp', 'VISp', 'VISp', 'out of brain']
    >>> out['location'].tolist()
    ['CA1', 'CA1', 'VISp6a', 'VISp6a', 'VISp6a', 'out of brain']
    >>> out['raw_structure'].tolist()
    ['CA1', 'alv', 'alv', 'VISp', 'scwm', 'out of brain']

    Anchor at 30 um: channel 2 can't take VISp from across the anchor, and
    channel 4 is above the shallowest anchor:
    >>> reassign_white_matter(df, {'probeA': [30.0]})['structure'].tolist()
    ['CA1', 'CA1', 'alv', 'VISp', 'scwm', 'out of brain']
    """
    df = electrodes.copy()
    df["raw_structure"] = df["structure"]
    coords = ["x", "y", "z"]
    for group_name, probe in df.groupby("group_name"):
        has_coords = probe[coords].notna().all(axis=1).to_numpy()
        is_wm_label = probe["structure"].map(is_white_matter).to_numpy(dtype=bool)
        is_grey = (
            ~is_wm_label
            & ~probe["structure"].isin(["out of brain", "unannotated"]).to_numpy()
            & has_coords
        )
        is_wm = is_wm_label & has_coords
        if not is_wm.any() or not is_grey.any():
            continue
        segments: list[np.ndarray] = []
        depth = probe["axial"].to_numpy(dtype=float) if "axial" in probe else None
        anchors = sorted(
            a
            for a in (anchor_depths or {}).get(str(group_name), ())
            if depth is not None and depth.min() <= a <= depth.max()
        )
        if depth is None or not anchors:
            segments.append(np.ones(len(probe), dtype=bool))
        else:
            bounds = [-np.inf, *anchors]
            for lower, upper in zip(bounds[:-1], bounds[1:], strict=True):
                segments.append((depth > lower) & (depth < upper))
        for in_segment in segments:
            seg_wm, seg_grey = is_wm & in_segment, is_grey & in_segment
            if not seg_wm.any() or not seg_grey.any():
                continue
            grey = probe[seg_grey]
            wm = probe[seg_wm]
            distance = np.linalg.norm(
                wm[coords].to_numpy(dtype=float)[:, None, :]
                - grey[coords].to_numpy(dtype=float)[None, :, :],
                axis=-1,
            )
            nearest = grey.iloc[distance.argmin(axis=1)]
            df.loc[wm.index, "location"] = nearest["location"].to_numpy()
            df.loc[wm.index, "structure"] = nearest["structure"].to_numpy()
    return df


def get_ibl_anchor_depths(
    annotations: Mapping[str, Mapping[str, typing.Any]],
) -> dict[str, list[float]]:
    """Alignment anchors (reference lines) from the IBL ephys alignment GUI, as
    microns from the probe tip (same space as channel `axial` depths), keyed by
    group_name (e.g. 'probeA').

    Uses the most recent entry in each probe's `previous_alignments`
    (`{datetime: [feature, track]}`, in meters); `feature` holds the anchor
    positions in channel-depth space. Points beyond the probe (the GUI's
    padding at the ends, e.g. -6000 / 6000 um, and offsets below the tip) are
    kept here and filtered against channel depths in `reassign_white_matter`.

    >>> get_ibl_anchor_depths({'ProbeA_0': {'previous_alignments': {
    ...     '2025-01-01T00:00:00': [[-0.006, 0.003], [-0.006, 0.0025]],
    ...     '2025-02-01T00:00:00': [
    ...         [-0.006, -0.0002, 0.0031, 0.006], [-0.006, 0, 0.0025, 0.005]
    ...     ],
    ... }}})
    {'probeA': [-6000.0, -200.0, 3100.0, 6000.0]}
    """
    anchors: dict[str, list[float]] = {}
    for device_name, annotation in annotations.items():
        previous = annotation.get("previous_alignments") or {}
        if not previous:
            continue
        feature, _track = previous[max(previous)]
        group_name = device_name.replace("Probe", "probe").split("_")[0]
        anchors.setdefault(group_name, []).extend(round(f * 1e6, 3) for f in feature)
    return anchors


def get_tissuecyte_electrodes_table(
    session: str | npc_session.SessionRecord,
) -> pd.DataFrame:
    """Get annotation data for each electrode (channel) on each probe inserted in
    a session. Column names are ready for insertion into nwb ElectrodeTable.

    >>> df = get_tissuecyte_electrodes_table('626791_2022-08-16')
    >>> list(df.columns)
    ['group_name', 'channel', 'location', 'structure', 'x', 'y', 'z', 'raw_structure']
    """
    try:
        electrode_files = npc_lims.get_tissuecyte_annotation_files_from_s3(session)
    except FileNotFoundError:
        raise NoElectrodeDataError(
            f"No TissueCyte electrode annotation files found for session {session}"
        ) from None

    session_electrodes = pd.DataFrame()

    for electrode_file in electrode_files:
        with electrode_file.open("rb") as f:  # UPath isn't os.PathLike for remote paths
            probe_electrodes = pd.read_csv(f)

        probe_name = npc_session.ProbeRecord(electrode_file.stem).name

        probe_electrodes["group_name"] = [str(probe_name)] * len(probe_electrodes)

        session_electrodes = pd.concat([session_electrodes, probe_electrodes])

    session_electrodes.rename(
        columns={
            "AP": "x",
            "DV": "y",
            "ML": "z",
            "region": "location",
            "region_stripped": "structure",
        },
        inplace=True,
    )
    # an upstream bug leaves ECT structure with layers: they need to be stripped
    session_electrodes["structure"] = session_electrodes["structure"].where(
        ~session_electrodes["structure"].str.startswith("ECT"), other="ECT"
    )
    if "raw_structure" in session_electrodes.columns:
        session_electrodes["raw_structure"] = session_electrodes["raw_structure"].where(
            ~session_electrodes["raw_structure"].str.startswith("ECT"), other="ECT"
        )
    for column in ("x", "y", "z"):
        # -1 is code for "not inserted": make this NaN
        session_electrodes[column] = session_electrodes[column].replace(-1, np.nan)
        session_electrodes[column] = (
            session_electrodes[column].astype(float) * TISSUECYTE_MICRONS_PER_PIXEL
        )
    session_electrodes = session_electrodes[
        [
            "group_name",
            "channel",
            "location",
            "structure",
            "x",
            "y",
            "z",
        ]
        + (
            [
                "raw_structure",
            ]
            if "raw_structure" in session_electrodes.columns
            else []
        )
    ]
    return session_electrodes


def get_ibl_electrodes_table(
    session: str | npc_session.SessionRecord,
) -> pd.DataFrame:
    """Get annotation data for each electrode (channel) on each probe inserted in
    a session. Column names are ready for insertion into nwb ElectrodeTable.

    >>> df = get_ibl_electrodes_table('795555_2025-08-26') # docdb session
    >>> list(df.columns)
    ['group_name', 'channel', 'location', 'structure', 'x', 'y', 'z', 'raw_structure']

    White-matter channels are reassigned to the nearest grey-matter area
    between alignment anchors (see `reassign_white_matter`), as for TissueCyte
    annotations.
    """
    # try 2 sources
    annotation_df: pl.DataFrame | None = None
    anchor_depths: dict[str, list[float]] = {}

    aind_sessions = aind_session.get_sessions(*session.split("_")[:2])
    if not aind_sessions:
        raise NoElectrodeDataError(
            f"No AIND session found for {session} (raw data may not be uploaded yet): "
            "cannot get IBL electrode annotations"
        )
    aind_session_id = aind_sessions[0].id
    with contextlib.suppress(KeyError):
        annotation_df = pl.DataFrame(
            aind_session.ecephys.get_latest_ibl_annotations(
                aind_session_id, as_ccf_records=True
            ),
            infer_schema_length=None,  # keys can differ between channels
        )
        anchor_depths = get_ibl_anchor_depths(
            aind_session.ecephys.get_latest_ibl_annotations(aind_session_id)
        )

    if annotation_df is None:
        raise NoElectrodeDataError(
            f"No IBL electrode annotation files found for session {session} in docdb"
        ) from None
    df = (
        annotation_df.join(
            pl.DataFrame(get_structure_tree_df()[["acronym", "name", "id"]]),
            left_on="brain_region_id",
            right_on="id",
            how="left",
        )
        .drop("x", "y", "z")  # original IBL coordinate values
        .rename(
            {
                "channel_number": "channel",
                "device_name": "group_name",
                "acronym": "location",
                "ccf_ap": "x",
                "ccf_dv": "y",
                "ccf_ml": "z",
            },
            strict=False,
        )
        .with_columns(
            pl.col("location")
            .map_elements(strip_layer_from_area, return_dtype=pl.String)
            .alias("structure")
        )
        .with_columns(
            # ProbeA_0 -> probeA
            pl.col("group_name")
            .str.replace("Probe", "probe")
            .str.split("_")
            .list.first()
            .alias("group_name"),
        )
        .with_columns(
            pl.col("structure").fill_null(pl.lit("out of brain")),
            pl.col("location").fill_null(pl.lit("out of brain")),
            pl.col("x").fill_null(pl.lit(float("nan"))),
            pl.col("y").fill_null(pl.lit(float("nan"))),
            pl.col("z").fill_null(pl.lit(float("nan"))),
        )
        .select(
            "group_name", "channel", "location", "structure", "x", "y", "z", "axial"
        )
    ).to_pandas()
    return reassign_white_matter(df, anchor_depths).drop(columns="axial")


if __name__ == "__main__":
    import doctest

    import dotenv

    dotenv.load_dotenv(dotenv.find_dotenv(usecwd=True))
    doctest.testmod(
        optionflags=(doctest.IGNORE_EXCEPTION_DETAIL | doctest.NORMALIZE_WHITESPACE)
    )
