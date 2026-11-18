from __future__ import annotations

import contextlib
import copy
import datetime
import enum
import functools
import io
import itertools
import json
import logging
import re
import typing
import uuid
from collections.abc import Iterable, Iterator, Mapping
from typing import Any, Literal

from npc_sessions._lazy import cached_property, lazy_import

if typing.TYPE_CHECKING:
    import botocore.exceptions
    import cv2
    import h5py
    import hdmf
    import hdmf.common
    import hdmf_zarr
    import npc_ephys
    import npc_io
    import npc_lims
    import npc_mvr
    import npc_samstim
    import npc_session
    import npc_stim
    import npc_sync
    import PIL.Image
    import pynwb
    import upath
    import zarr
else:
    botocore = lazy_import("botocore", "botocore.exceptions")
    cv2 = lazy_import("cv2")
    h5py = lazy_import("h5py")
    hdmf = lazy_import("hdmf", "hdmf.common")
    hdmf_zarr = lazy_import("hdmf_zarr")
    npc_ephys = lazy_import("npc_ephys")
    npc_io = lazy_import("npc_io")
    npc_lims = lazy_import("npc_lims")
    npc_mvr = lazy_import("npc_mvr")
    npc_samstim = lazy_import("npc_samstim")
    npc_session = lazy_import("npc_session")
    npc_stim = lazy_import("npc_stim")
    npc_sync = lazy_import("npc_sync")
    PIL = lazy_import("PIL", "PIL.Image")
    pynwb = lazy_import("pynwb")
    upath = lazy_import("upath")
    zarr = lazy_import("zarr")
import numpy as np
import numpy.typing as npt

if typing.TYPE_CHECKING:
    import pandas as pd
else:
    pd = lazy_import("pandas")
if typing.TYPE_CHECKING:
    import polars as pl
else:
    pl = lazy_import("polars")
if typing.TYPE_CHECKING:
    from DynamicRoutingTask.Analysis import DynamicRoutingAnalysisUtils
else:
    DynamicRoutingAnalysisUtils = lazy_import(
        "DynamicRoutingTask.Analysis.DynamicRoutingAnalysisUtils"
    )

import npc_sessions.trials as TaskControl
import npc_sessions.trials.sam as sam_utils
import npc_sessions.utils as utils
import npc_sessions.video_validation as video_validation

if typing.TYPE_CHECKING:
    from npc_sessions import qc

logger = logging.getLogger(__name__)


@typing.overload
def get_sessions(
    id_or_ids: None = None,
    **all_session_kwargs,
) -> Iterator[DynamicRoutingSession]: ...


@typing.overload
def get_sessions(
    id_or_ids: str | npc_session.SessionRecord | npc_lims.SessionInfo,
    **all_session_kwargs,
) -> DynamicRoutingSession: ...


@typing.overload
def get_sessions(
    id_or_ids: list | set | tuple,
    **all_session_kwargs,
) -> Iterator[DynamicRoutingSession]: ...


# see overloads above for type hints
def get_sessions(id_or_ids=None, **all_session_kwargs):
    """Uploaded sessions, tracked in npc_lims via `get_session_info()`, newest
    to oldest.

    - if `id_or_ids` is provided as a single string or record, a single session object is returned
    - if `id_or_ids` is an iterable of strings or records, a generator of session
      objects is returned for those sessions
    - if `id_or_ids` is None, a generator over all sessions is returned

    - sessions with known issues are excluded

    - `all_session_kwargs` will be applied on top of any session-specific kwargs
        - session-specific config from `npc_lims.get_session_kwargs`
          is always applied
        - add extra kwargs here if you want to override or append
          parameters passed to every session __init__

    - returns a generator not because objects take long to create (data is
      loaded lazily) but because some large attributes are cached in memory, so
      we want to avoid keeping references to sessions that are no longer needed

    ## looping over sessions
    Data is cached in each session object after fetching from the cloud, so
    looping over all sessions can use a lot of memory if all sessions are
    retained.

    ### do this:
    loop over the generator so each session object is discarded after use:
    >>> nwbs = []
    >>> for session in get_sessions():                          # doctest: +SKIP
    ...     nwbs.append(session.nwb)

    ### avoid this:
    `sessions` will end up storing all data for all sessions in memory:
    >>> sessions = list(get_sessions())                         # doctest: +SKIP
    >>> nwbs = []
    >>> for session in sessions:                                # doctest: +SKIP
    ...     nwbs.append(session.nwb)

    ## using `all_session_kwargs`
    if, for example, you wanted to get trials tables for all sessions without using sync
    information for timing (the default when `session.is_sync == True`), you can set the
    property on all sessions (just for this loop) by passing it in as a kwarg:
    >>> trials_dfs = []
    >>> for session in get_sessions(is_sync=False):             # doctest: +SKIP
    ...     trials_dfs.append(session.trials)
    """
    cls = DynamicRoutingSession  # may dispatch type in future

    is_single_session: bool = id_or_ids is not None and (
        isinstance(id_or_ids, str)  # single str is iterable
        or not isinstance(id_or_ids, Iterable)
    )
    if is_single_session:
        return cls(id_or_ids, **all_session_kwargs)

    session_info_kwargs = {
        k: v for k, v in all_session_kwargs.items() if not k.startswith("_")
    }

    def multi_session_generator() -> Iterator[DynamicRoutingSession]:
        if id_or_ids is None:
            session_infos = sorted(
                npc_lims.get_session_info(**session_info_kwargs),
                key=lambda x: x.date,
                reverse=True,
            )
        else:
            session_infos = [
                npc_lims.get_session_info(id_, **session_info_kwargs)
                for id_ in id_or_ids
            ]
        for session_info in session_infos:
            if session_info.issues:
                logger.warning(
                    f"Skipping session {session_info.id} due to known issues: {session_info.issues}"
                )
                continue
            try:
                yield cls(
                    session_info.id,
                    **all_session_kwargs,
                )
            except Exception as exc:
                logger.warning(
                    f"Error instantiating {cls}({session_info.id!r}): {exc!r}"
                )
                continue

    return multi_session_generator()


def _n_trials_in_stim_file(trials: TaskControl.TaskControl) -> int:
    """Total trials in the stim file behind a TaskControl object, including any left out of
    its table (`trial_index` offsets for the next file of the same table)."""
    for attr in ("_n_all_trials", "_len_all_trials"):
        n = getattr(trials, attr, None)
        if n is not None:
            return int(n)
    index = np.asarray(getattr(trials, "trial_index", ()))
    return int(index.max()) + 1 if index.size else 0


def _build_session_description(
    base: str, is_opto: bool, is_video: bool, is_sync: bool
) -> str:
    """Append optional data streams to the base description of a session.

    >>> _build_session_description('ecephys session (day 1) with behavioral task data (day 74)', False, False, True)
    'ecephys session (day 1) with behavioral task data (day 74)'
    >>> _build_session_description('session', False, True, True)
    'session, with video recording of behavior'
    >>> _build_session_description('session', True, False, True)
    'session, with optogenetic inactivation during task'
    >>> _build_session_description('training session with behavioral task data (day 3)', True, True, True)
    'training session with behavioral task data (day 3), with optogenetic inactivation during task and video recording of behavior'
    >>> _build_session_description('session', False, False, False)
    'session, without precise timing information'
    >>> _build_session_description('session', True, True, False)
    'session, with optogenetic inactivation during task and video recording of behavior, without precise timing information'
    """
    extras = [
        name
        for name, present in (
            ("optogenetic inactivation during task", is_opto),
            ("video recording of behavior", is_video),
        )
        if present
    ]
    description = base
    if extras:
        description += ", with " + " and ".join(extras)
    if not is_sync:
        description += ", without precise timing information"
    return description


def _dynamic_table_from_dataframe(**kwargs: Any) -> pynwb.core.DynamicTable:
    """`pynwb.core.DynamicTable.from_dataframe`, but also for an empty dataframe (hdmf fails
    on `df[col].iloc[0]`): the table is built with typed, empty columns (#202)."""
    df: pd.DataFrame = kwargs["df"]
    if len(df) > 0:
        return pynwb.core.DynamicTable.from_dataframe(**kwargs)
    column_descriptions = kwargs.get("column_descriptions") or {}
    table = pynwb.core.DynamicTable(
        name=kwargs["name"], description=kwargs["table_description"]
    )
    for col in df.columns:
        dtype = df[col].dtype
        if not isinstance(dtype, np.dtype) or dtype == object:
            dtype = np.dtype(str)
        table.add_column(
            name=col,
            description=column_descriptions.get(col, "no description"),
            data=np.array([], dtype=dtype),
        )
    return table


class DynamicRoutingSession:
    """Class for fetching & processing raw data for a session, making
    NWB modules and an NWBFile instance available as attributes.

    >>> s = DynamicRoutingSession('670248_2023-08-03')

    # paths/raw data processing:
    >>> 'DynamicRouting1' in s.stim_names
    True
    >>> s.stim_paths[0].name
    'DynamicRouting1_670248_20230803_123154.hdf5'
    >>> s.sync_path.as_posix()
    's3://aind-ephys-data/ecephys_670248_2023-08-03_12-04-15/behavior/20230803T120415.h5'
    >>> t = s.ephys_timing_data[0]
    >>> t.device.name, round(t.sampling_rate, 2), round(t.start_time, 3)
    ('Neuropix-PXI-100.ProbeA-AP', 30000.07, 20.08)
    >>> s.sam.dprimeSameModal
    [3.5501294698425694]

    # access nwb modules individually before compiling a whole nwb file:
    >>> s.session_start_time
    datetime.datetime(2023, 8, 3, 12, 4, 15, tzinfo=zoneinfo.ZoneInfo(key='America/Los_Angeles'))
    >>> s.subject.age
    'P167D'
    >>> s.subject.genotype
    'VGAT-ChR2-YFP/wt'
    >>> 'task' in s.epoch_tags
    True
    >>> s.probe_insertions['A']
    'A2'
    """

    class _SessionType(enum.Enum):
        SURVEY = "brainwide survey"
        SURFACE = "deep-insertion surface channels recording"
        TEMPLETON = "templeton"
        CONTEXT_NAIVE = "context naive"
        OPTO = "opto perturbation"
        OPTO_CONTROL = "opto control"
        MUSCIMOL = "muscimol perturbation"
        MUSCIMOL_CONTROL = "muscimol control"
        HAB = "habituation"
        TRAINING = "training"

    # pass any of these properties to init to set
    # NWB metadata -------------------------------------------------------------- #
    institution: str | None = (
        "Neural Circuits & Behavior | MindScope program | Allen Institute for Neural Dynamics"
    )

    # --------------------------------------------------------------------------- #

    task_stim_name: str = "DynamicRouting1"
    """Used to distinguish the main behavior task stim file from others"""

    excluded_stim_file_names = ["DynamicRouting1_670248_20230802_120703"]
    """File names (or substrings) that should never be considered as valid stim
    files, for example they are known to be corrupt and cannot be opened"""

    MAX_EPOCH_BLOCK_START_DIFF_SEC = 30.0
    """For the epoch of a stim file without frame times: the sync vsync block that starts
    closest to the stim file's start time gives the epoch's start/stop times, if it starts
    within this many seconds of it (the stim computer's clock, and the time from the start
    of the script to its first frame, are within seconds)"""

    mvr_to_nwb_camera_name = {
        "eye": "eye_camera",
        "face": "front_camera",
        "behavior": "side_camera",
        "nose": "zoomed_side_camera",
    }

    def __init__(
        self, session_or_path: str | npc_io.PathLike | npc_lims.SessionInfo, **kwargs
    ) -> None:
        if isinstance(session_or_path, npc_lims.SessionInfo):
            session_or_path = session_or_path.id
        self.id = npc_session.SessionRecord(str(session_or_path))

        # if a path was supplied and it exists, set it as the root data path for the session
        if any(
            char in (path := npc_io.from_pathlike(session_or_path)).as_posix()
            for char in "\\/."
        ):
            if path.is_dir():
                self._root_path: upath.UPath | None = path
            elif path.is_file():
                self._root_path = path.parent
            elif not path.exists():
                raise FileNotFoundError(f"{path} does not exist")

        # if available, get session config kwargs from the npc_lims session-tracking yaml file
        if self.info is not None:
            if issues := self.info.issues:
                logger.warning(f"Session {self.id} has known issues: {issues}")
            kwargs = copy.copy(self.info.session_kwargs) | kwargs
            if self.info.is_sync and not (self.info.is_uploaded or self.root_path):
                logger.warning(
                    f"Session {self.id} is marked as `is_sync=True` by `npc_lims`, but raw data has not been uploaded. "
                    "`is_sync` and `is_ephys` will be set to False for this session (disabling all related data)."
                )
                kwargs["is_sync"] = False
                kwargs["is_ephys"] = False

        if kwargs:
            logger.info(f"Applying session kwargs to {self.id}: {kwargs}")
        self.kwargs = kwargs
        for key, value in kwargs.items():
            if isinstance(
                getattr(self.__class__, key, None), functools.cached_property
            ):
                # avoid overwriting cached properties
                setattr(self, f"_{key}", value)
            else:
                try:
                    setattr(self, key, value)
                except AttributeError:
                    setattr(self, f"_{key}", value)

        _ = self.excluded_nwb_containers  # validate config early

        # as a shortcut, make all plotting functions available as instance methods
        self._add_plots_as_methods()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.id!r})"

    def __eq__(self, other: Any) -> bool:
        if other_id := getattr(other, "id", None):
            return self.id == other_id
        return self.id == str(other)

    def __hash__(self) -> int:
        return hash(self.id)

    @classmethod
    def _add_plots_as_methods(cls) -> None:
        """Add plots as methods to session object, so they can be called
        directly, e.g. `session.plot_drift_maps()`.

        - requires `npc_sessions_cache` to be installed
        - looks for functions starting with `plot_`
        """
        try:
            import npc_sessions_cache.plots as plots
        except ImportError:
            logger.debug(
                "npc_sessions_cache not installed - plotting functions will not be available"
            )
            return
        for attr in (attr for attr in plots.__dict__ if attr.startswith("plot_")):
            if getattr((fn := getattr(plots, attr)), "__call__", None) is not None:
                setattr(cls, attr, fn)

    # NWB container exclusions ------------------------------------------------- #

    @staticmethod
    def _get_nwb_container_parents(name: str) -> tuple[str, ...]:
        """Containers the named container is built from: excluding a parent excludes its
        dependents (transitively)."""
        if name in ("performance", "quiescent_interval_violations"):
            return ("trials",)  # task data
        if name in ("units", "LFP"):
            return ("electrodes",)  # both link to rows in the electrodes table
        if name == "eye_tracking":
            return ("frametimes_eye_camera",)
        if m := re.fullmatch(r"(?:lp|facemap|dlc)_(\w+_camera)", name):
            return (f"frametimes_{m.group(1)}",)
        return ()

    @property
    def excluded_nwb_containers(self) -> dict[str, str]:
        """NWB containers declared unusable, as `{name: reason}`: e.g. raw data is fine but
        QC showed a processed output is bad.

        Set with the session kwarg `excluded_nwb_containers` (e.g. in `session_kwargs` in
        npc_lims `tracked_sessions.yaml`), as a mapping of name to reason, or a name/list of
        names. Names are those of the containers in the NWB file and may be glob patterns
        (e.g. `lp_*`, `*_side_camera`).

        Excluding a container has the same effect as its data being unusable (e.g. a
        corrupt file): it's left out of the NWB file and the cache, along with all
        containers, keywords and flags built on it, and the reason is added to `notes`:
        - `trials`: no task data, as `is_task=False` (no `performance`,
          `quiescent_interval_violations`, 'task' or behavior keywords, task-derived unit
          metrics); the task epoch is tagged 'task_excluded'
        - `performance`: also no behavior keywords ('good_behavior', 'bad_behavior')
        - `electrodes`: also `units` and `LFP` (both link to it): `is_sorted`,
          `is_annotated`, `is_lfp` False
        - `units`: `is_sorted` False; `LFP`: `is_lfp` False
        - `frametimes_<camera>`: also that camera's `lp_`/`facemap_`/`dlc_` tables (and
          `eye_tracking` for the eye camera); all cameras: `is_video` False
        - `epochs`: also the keywords from epoch tags
        - `manipulator_positions`: also the manipulator devices
        - other containers (intervals tables like `vis_rf_mapping_trials`, `eye_tracking`,
          `licks`, `running_speed`, `rewards`, video analysis tables...) have nothing built
          on them
        - `invalid_times` can't be excluded: it marks data that is unusable
        - building `nwb` raises ValueError if an entry matches none of the session's
          containers (typos, or containers the session doesn't have)

        >>> DynamicRoutingSession('668755_2023-08-31', excluded_nwb_containers='eye_tracking').excluded_nwb_containers
        {'eye_tracking': 'excluded in session config'}
        >>> s = DynamicRoutingSession('668755_2023-08-31', excluded_nwb_containers={'frametimes_side_camera': 'bad sync'})
        >>> s.get_nwb_container_exclusion_reason('lp_side_camera')
        'frametimes_side_camera excluded (bad sync)'
        >>> s.get_nwb_container_exclusion_reason('eye_tracking') is None
        True
        """
        import fnmatch

        value = getattr(self, "_excluded_nwb_containers", None)
        if not value:
            return {}
        default_reason = "excluded in session config"
        if isinstance(value, str):
            value = [v for v in re.split(r"[,\s]+", value) if v]
        if isinstance(value, Mapping):
            exclusions = {
                str(k): (str(v) if v not in (None, True, "") else default_reason)
                for k, v in value.items()
                if v is not False
            }
        else:
            exclusions = {str(v): default_reason for v in value}
        if any(fnmatch.fnmatchcase("invalid_times", k) for k in exclusions):
            raise ValueError(
                f"{self.id}: `invalid_times` can't be in `excluded_nwb_containers`: it marks "
                "unusable data (add intervals to `invalid_times` instead)"
            )
        return exclusions

    def get_nwb_container_exclusion_reason(self, name: str) -> str | None:
        """Reason the named NWB container is excluded (see `excluded_nwb_containers`),
        directly or via a container it's built from, or None if it isn't excluded."""
        import fnmatch

        exclusions = self.excluded_nwb_containers
        if not exclusions:
            return None
        checked: set[str] = self.__dict__.setdefault(
            "_checked_nwb_container_names", set()
        )
        checked.add(name)
        for pattern, reason in exclusions.items():
            if fnmatch.fnmatchcase(name, pattern):
                return reason
        for parent in self._get_nwb_container_parents(name):
            if parent_reason := self.get_nwb_container_exclusion_reason(parent):
                return (
                    parent_reason
                    if parent_reason.startswith(f"{parent} excluded")
                    else f"{parent} excluded ({parent_reason})"
                )
        return None

    def is_excluded_nwb_container(self, name: str) -> bool:
        return self.get_nwb_container_exclusion_reason(name) is not None

    def _without_excluded_nwb_containers(
        self, containers: Iterable[Any]
    ) -> tuple[Any, ...]:
        """Filter out excluded containers by their `name`."""
        included = []
        for container in containers:
            name = getattr(container, "name", None)
            if isinstance(name, str) and (
                reason := self.get_nwb_container_exclusion_reason(name)
            ):
                logger.info(f"{self.id} {name} excluded from NWB: {reason}")
                continue
            included.append(container)
        return tuple(included)

    def _unless_excluded(self, name: str, getter: typing.Callable[[], Any]) -> Any:
        """Return `getter()`, or None without calling it if `name` is excluded."""
        if reason := self.get_nwb_container_exclusion_reason(name):
            logger.info(f"{self.id} {name} excluded from NWB: {reason}")
            return None
        return getter()

    def validate_nwb_container_exclusions(self) -> None:
        """Raise ValueError if an `excluded_nwb_containers` entry matches none of the
        session's NWB containers (a typo, or a container the session doesn't have).

        Computes the NWB containers (as needed for the NWB file anyway) without
        assembling an NWBFile: called when building `nwb`, and by the cache writer."""
        if not self.excluded_nwb_containers:
            return
        for name in (
            ("epochs", "invalid_times")
            + (("trials",) if self.is_task else ())
            + (("electrodes",) if self.is_ephys else ())
            + (("units",) if self.is_sorted else ())
        ):
            self.get_nwb_container_exclusion_reason(name)
        _ = (
            self._acquisition,
            self._behavior,
            self._ecephys,
            self._intervals,
            self._analysis,
        )
        self._validate_nwb_container_exclusions()

    def _validate_nwb_container_exclusions(self) -> None:
        """Raise if an `excluded_nwb_containers` entry didn't match any container
        considered while building the NWB file (e.g. a typo, or a container the session
        doesn't have) - so config mistakes aren't silently ignored."""
        import fnmatch

        checked = self.__dict__.get("_checked_nwb_container_names", set())
        unmatched = [
            pattern
            for pattern in self.excluded_nwb_containers
            if not any(fnmatch.fnmatchcase(name, pattern) for name in checked)
            # dependents of an excluded container aren't built, so aren't checked:
            and not any(
                self.is_excluded_nwb_container(parent)
                for parent in self._get_nwb_container_parents(pattern)
            )
        ]
        if unmatched:
            raise ValueError(
                f"{self.id} `excluded_nwb_containers` entries {unmatched} didn't match any NWB "
                f"container for this session (available: {sorted(checked)}). Fix the session config."
            )

    @property
    def nwb_from_cache(self) -> pynwb.NWBFile | None:
        if (
            path := npc_lims.get_nwb_path(
                self.id, version=None
            )  # always return the latest
        ).exists():
            if path.suffix == ".zarr":
                return hdmf_zarr.NWBZarrIO(path=path.as_posix(), mode="r").read()
            else:
                return pynwb.NWBHDF5IO(path=path.as_posix(), mode="r").read()
        return None

    @property
    def nwb(self) -> pynwb.NWBFile:
        nwb = pynwb.NWBFile(
            session_id=self.session_id,
            session_description=self.session_description,
            experiment_description=self.experiment_description,
            identifier=self.identifier,
            institution=self.institution,
            session_start_time=self.session_start_time,
            experimenter=self.experimenter,
            lab=self.lab,
            notes=self.notes,
            source_script=self.source_script,
            source_script_file_name=self.source_script_file_name,
            stimulus_notes=self.task_version if self.is_task else None,
            subject=self.subject,
            keywords=self.keywords,
            epochs=self._unless_excluded("epochs", lambda: self.epochs),
            stimulus_template=None,  # TODO pass tuple of stimulus templates
            invalid_times=self._unless_excluded(
                "invalid_times", lambda: self.invalid_times
            ),
            trials=(
                self._unless_excluded("trials", lambda: self.trials)
                if self.is_task
                else None
            ),  # we have one session without trials (670248_2023-08-02)
            intervals=self._intervals,
            acquisition=self._acquisition,
            # processing=tuple(self.processing.values()), # unsupported:
            # causes recursive references in the hdf5 file on disk
            analysis=self._analysis,
            devices=self._devices if self._devices else None,
            electrode_groups=self._electrode_groups if self.is_ephys else None,
            electrodes=(
                self._unless_excluded("electrodes", lambda: self.electrodes)
                if self.is_ephys
                else None
            ),
            units=(
                self._unless_excluded("units", lambda: self.units)
                if self.is_sorted
                else None
            ),
        )
        #! keep the following in-sync with in-memory view at `self.processing`:
        for module_name in ("behavior",) + (("ecephys",) if self.is_ephys else ()):
            module = getattr(self, f"_{module_name}")
            _ = nwb.create_processing_module(
                name=module_name,
                description=f"processed {module_name} data",
                data_interfaces=module,
            )
        self._validate_nwb_container_exclusions()
        return nwb

    def write_nwb(
        self,
        path: str | npc_io.PathLike | None = None,
        metadata_only: bool = False,
        zarr=False,
        force=False,
    ) -> upath.UPath:
        """Write NWB file to disk - file path is normalized and returned"""
        if path is None:
            path = npc_lims.get_nwb_path(self.id)
        else:
            path = npc_io.from_pathlike(path)
        path = path.with_stem(
            path.name.replace(".hdf5", "").replace(".nwb", "").replace(".zarr", "")
        ).with_suffix(".nwb.zarr" if zarr else ".nwb")
        if not force and path.exists() and (npc_io.get_size(path) // 1024) > 1:
            raise FileExistsError(
                f"{path} already exists - use `force=True` to overwrite"
            )
        elif force and zarr and path.exists():
            logger.warning(
                f"Overwriting zarr directories is not advised: remnants of previous data may remain.\nSuggest deleting {path} first."
            )
        nwb = self.nwb if not metadata_only else self.metadata
        if zarr:
            with hdmf_zarr.NWBZarrIO(path.as_posix(), "w") as io:
                io.write(
                    nwb, link_data=False
                )  # link_data=False so that lazily-opened zarrays are read and copied into nwb (instead of being added as a link, which is currently broken)
        else:
            with pynwb.NWBHDF5IO(path.as_posix(), "w") as io:
                io.write(nwb, link_data=False)
        logger.info(
            f"Saved NWB file to {path}: {npc_io.get_size(path) // 1024 ** 2} MB"
        )
        return path

    # metadata ------------------------------------------------------------------ #

    @cached_property
    def metadata(self) -> pynwb.NWBFile:
        """NWB file with session metadata-alone"""
        return pynwb.NWBFile(
            session_id=self.session_id,
            session_description=self.session_description,
            experiment_description=self.experiment_description,
            institution=self.institution,
            identifier=self.identifier,
            session_start_time=self.session_start_time,
            experimenter=self.experimenter,
            lab=self.lab,
            notes=self.notes,
            source_script=self.source_script,
            source_script_file_name=self.source_script_file_name,
            stimulus_notes=self.task_version if self.is_task else None,
            subject=self.subject,
            keywords=self.keywords,
            invalid_times=self._unless_excluded(
                "invalid_times", lambda: self.invalid_times
            ),
        )

    @property
    def session_id(self) -> str:
        return str(self.id)

    @property
    def session_start_time(self) -> datetime.datetime:
        if self.is_sync:
            return utils.get_aware_dt(self._raw_sync_data.start_time)
        return utils.get_aware_dt(npc_stim.get_stim_start_time(self.task_data))

    @property
    def notes(self) -> str | None:
        notes = ""
        if self.info and self.info.notes:
            notes = "; ".join([notes, self.info.notes])
        if self.info and self.info.issues:
            notes = "; ".join([notes, *self.info.issues])
        try:
            exclusions = self.ephys_timing_exclusions
        except Exception as exc:
            logger.warning(
                f"{self.id} could not check ephys timing QC for notes: {exc!r}"
            )
            exclusions = {}
        if exclusions:
            notes = "; ".join(
                [
                    notes,
                    *(
                        f"{name} excluded: ephys timing QC failed ({reason})"
                        for name, reason in exclusions.items()
                    ),
                ]
            )
        try:
            invalid_stims = {
                stim: validity
                for stim, validity in self.stim_validity.items()
                if not validity.is_valid
            }
        except Exception as exc:
            logger.warning(
                f"{self.id} could not check stim validity for notes: {exc!r}"
            )
            invalid_stims = {}
        for stim, validity in invalid_stims.items():
            if self.task_stim_name in stim:
                what = "task excluded (no trials or performance tables)"
            elif validity.usable_intervals:
                what = "visual stimuli excluded"
            else:
                what = "excluded"
            notes = "; ".join([notes, f"{stim} {what}: {validity.reason}"])
        for name, reason in self.excluded_nwb_containers.items():
            notes = "; ".join([notes, f"{name} excluded: {reason}"])
        try:
            # list excluded cameras even when all were excluded (`is_video` False):
            # evaluating `is_video` builds `mvr` (cached) unless video was disabled or
            # every camera was excluded via `excluded_nwb_containers` (already noted
            # above) - don't build `mvr` here for sessions where `is_video` didn't
            excluded_cameras = (
                dict(self.mvr.excluded_cameras)
                if getattr(self, "_is_video", None) is not False
                and (self.is_video or "mvr" in self.__dict__)
                else {}
            )
        except Exception as exc:
            logger.warning(
                f"{self.id} could not check excluded cameras for notes: {exc!r}"
            )
            excluded_cameras = {}
        for camera_name, reason in excluded_cameras.items():
            notes = "; ".join(
                [notes, f"{camera_name} camera video data excluded: {reason}"]
            )
        return notes.strip("; ") or None

    @property
    def exp_path(self) -> upath.UPath | None:
        """Dir with record of experiment workflow, environment lock file, logs
        etc. - may not be a dedicated subfolder if contents were moved to behavior
        root.

        - does not exist for some sessions (surface channel recordings, sessions recorded before ipynb workflow was implemented)
        """
        behavior_path = next(
            (p.parent for p in self.raw_data_paths if p.parent.name == "behavior"), None
        )
        if behavior_path is None:
            return None
        exp_path = next(behavior_path.glob("exp"), None)
        if exp_path:
            return exp_path
        if (behavior_path / "debug.log").exists():
            return behavior_path
        logger.debug(
            f"exp path not found for {self.id} - likely a session recorded before ipynb workflow was implemented"
        )
        return None

    @property
    def exp_log_path(self) -> upath.UPath | None:
        """Debug log file from experiment.

        - used to be in a subfolder: `behavior/exp/logs/debug.log`
        - directories may be flattened too: `behavior/debug.log`
        """
        exp_path = self.exp_path
        if exp_path is None:
            return None
        log_path = next(exp_path.rglob("debug.log"), None)
        return log_path

    def get_experimenter_from_experiment_log(self) -> str | None:
        """Returns lims user name, if found in the experiment log file. Otherwise,
        None.

        >>> s = DynamicRoutingSession('DRpilot_662892_20230822')
        >>> s.get_experimenter_from_experiment_log()
        'Hannah Cabasco'
        """
        if (log_path := self.exp_log_path) is None:
            return None
        text = log_path.read_text()
        matches = re.findall(r"User\(\'(.+)\'\)", text)
        if not matches:
            return None

        def _get_name(match: str) -> str | None:
            if "." in match:
                return match.replace(".", " ").title()
            return {
                "samg": "Sam Gale",
                "corbettb": "Corbett Bennett",
            }.get(match)

        return _get_name(
            matches[-1]
        )  # last user, in case it changed at the start of the session

    @property
    def experimenter(self) -> list[str] | None:
        with contextlib.suppress(FileNotFoundError, ValueError):
            if experimenter := self.get_experimenter_from_experiment_log():
                return [experimenter]
        if self.id.date.dt < datetime.date(2023, 8, 8):
            # older DR/Templeton sessions, prior to Hannah C becoming 100% DR
            return ["Jackie Kuyat"]
        elif self.is_task and "NP" in self.rig:
            # older DR/Templeton sessions, prior to Hannah C becoming 100% DR
            return ["Sam Gale"]
            # some sessions Sam ran with no experiment log
        return None

    @property
    def session_description(self) -> str:
        """Uses `is_` bools to construct a text description.
        - won't be correct if testing with datastreams manually disabled
        """
        if not self.is_task and not self.is_ephys:
            description = "session"
            if self.info and (e := self.info.experiment_day) is not None:
                description += f" (day {e})"
        elif not self.is_ephys:
            description = "training session with behavioral task data"
            if self.info and (b := self.info.behavior_day) is not None:
                description += f" (day {b})"
        else:
            description = "ecephys session"
            if self.info and (e := self.info.experiment_day) is not None:
                description += f" (day {e})"
            description += " without sorted units," if not self.is_sorted else ""
            description += (
                " without CCF-annotated units,"
                if self.is_sorted and not self.is_annotated
                else ""
            )
            description += (
                f" {'with' if self.is_task else 'without'} behavioral task data"
            )
            if self.info and (b := self.info.behavior_day) is not None:
                description += f" (day {b})"
        return _build_session_description(
            description,
            is_opto=self.is_opto,
            is_video=self.is_video,
            is_sync=self.is_sync,
        )

    @property
    def experiment_description(self) -> str:
        """Also used for description of main behavior task intervals table"""
        if (v := getattr(self, "_experiment_description", None)) is not None:
            desc = v
        elif self.is_templeton:
            desc = "sensory discrimination task experiment with task-irrelevant stimuli"
        elif self.epoch_tags == ["LuminanceTest"]:
            desc = "experiment with varying luminance levels of visual stimulus display for assessing pupil size"
        else:
            desc = "visual-auditory task-switching behavior experiment"
        assert (
            "experiment" in desc
        ), "experiment description should contain 'experiment', due to other function which replaces the word"
        return desc

    @cached_property
    def source_script(self) -> str:
        """`githubTaskScript` from the task stim file, if available.
        Otherwise, url to Sam's repo on github"""
        if self.is_task and (script := self.task_data.get("githubTaskScript", None)):
            if isinstance(script[()], bytes):
                return script.asstr()[()].replace("Task//", "Task/")
            if isinstance(script[()], np.floating) and not np.isnan(script[()]):
                return str(script[()]).replace("Task//", "Task/")
        return (
            "https://github.com/samgale/DynamicRoutingTask/blob/main/DynamicRouting1.py"
        )

    @property
    def source_script_file_name(self) -> str:
        """url to tagged version of packaging code repo on github"""
        return f"https://github.com/AllenInstitute/npc_sessions/releases/tag/v{utils.get_package_version()}"

    @property
    def lab(self) -> str | None:
        with contextlib.suppress(AttributeError):
            return self.rig
        return None

    @property
    def identifier(self) -> str:
        if getattr(self, "_identifier", None) is None:
            self._identifier = str(uuid.uuid4())
        return self._identifier

    @cached_property
    def session_type(self) -> _SessionType:
        """Primary session variant used in NWB/AIND metadata."""
        if self.is_templeton:
            return self._SessionType.TEMPLETON
        elif self.is_context_naive:
            return self._SessionType.CONTEXT_NAIVE
        if self.is_injection_perturbation:
            return self._SessionType.MUSCIMOL
        if self.is_injection_control:
            return self._SessionType.MUSCIMOL_CONTROL
        if self.is_opto:
            return self._SessionType.OPTO
        if self.is_opto_control:
            return self._SessionType.OPTO_CONTROL
        if self.is_hab:
            return self._SessionType.HAB
        if self.is_training:
            return self._SessionType.TRAINING
        if not self.is_ephys:
            raise LookupError(f"Cannot determine type for non-ephys session {self.id}")
        return self._SessionType.SURVEY

    @property
    def keywords(self) -> list[str]:
        if getattr(self, "_keywords", None) is None:
            self._keywords: list[str] = []
            if self.info and self.info.issues:
                self.keywords.append("issues")
            if self.is_task:
                self.keywords.append("task")
            elif self.task_exclusion_reason is not None:
                # has a task stim file that can't be used: see `notes` and `epochs`
                self.keywords.append("task_excluded")
            if self.is_sync:
                self.keywords.append("sync")
            if self.is_video:
                self.keywords.append("video")
            if self.is_ephys:
                self.keywords.append("ephys")
                if self.is_surface_channels:
                    self.keywords.append("deep_insertions")
            if self.is_sorted:
                self.keywords.append("units")
            if self.is_annotated:
                self.keywords.append("ccf")
            if self.is_training:
                self.keywords.append("training")
            if self.is_hab:
                self.keywords.append("hab")
            if self.session_type is not self._SessionType.TEMPLETON:
                self.keywords.append("dynamic_routing")
            if self.is_production:
                self.keywords.append("prod")
            else:
                self.keywords.append("dev")
            if self.is_context_naive:
                self.keywords.append("context_naive")
            if self.is_stage_5_passed:
                self.keywords.append("stage_5_passed")
            if self.is_task and self.is_first_block_aud:
                self.keywords.append("first_block_aud")
            elif self.is_task and self.is_first_block_vis:
                self.keywords.append("first_block_vis")
            if self.is_task and self.is_late_autorewards:
                self.keywords.append("late_autorewards")
            elif self.is_task:
                self.keywords.append("early_autorewards")
            if self.is_task and self.is_good_behavior:
                self.keywords.append("good_behavior")
            if self.is_task and self.is_bad_behavior:
                self.keywords.append("bad_behavior")
            if self.is_sync and self.is_task and not self.is_photodiode:
                self.keywords.append("no_photodiode")
            for t in (
                self.epoch_tags if not self.is_excluded_nwb_container("epochs") else ()
            ):
                # 'invalid', 'timing_issues': about one epoch, not the session. The other
                # tags of an invalid epoch don't include 'task' (see `epochs`)
                if t not in self.keywords and t not in ("invalid", "timing_issues"):
                    self.keywords.append(t)
            if self.info and self.info.experiment_day is not None:
                self.keywords.append(f"day_{self.info.experiment_day}")
            if (t := self.session_type.value.replace(" ", "_")) not in self.keywords:
                self.keywords.append(t)
        return self._keywords

    @keywords.setter
    def keywords(self, value: Iterable[str]) -> None:
        keywords = getattr(self, "_keywords", [])
        keywords += list(value)
        self._keywords = list(set(keywords))

    @cached_property
    def subject(self) -> pynwb.file.Subject:
        with contextlib.suppress(FileNotFoundError, ValueError):
            return self.get_subject_from_aind_metadata()
        with contextlib.suppress(KeyError):
            return self.get_subject_from_training_sheet()
        logger.warning(f"Limited Subject information is available for {self.id}")
        return pynwb.file.Subject(
            subject_id=str(self.id.subject),
        )

    @property
    def epoch_tags(self) -> list[str]:
        if getattr(self, "_epoch_tags", None) is None:
            self._epoch_tags: list[str] = list(set(self.epochs.tags or []))
        return self._epoch_tags

    @epoch_tags.setter
    def epoch_tags(self, value: Iterable[str]) -> None:
        epoch_tags = getattr(self, "_epoch_tags", [])
        epoch_tags += list(value)
        self._epoch_tags = list(set(epoch_tags))

    # LabelledDicts ------------------------------------------------------------- #

    @property
    def acquisition(
        self,
    ) -> pynwb.core.LabelledDict[
        str, pynwb.core.NWBDataInterface | pynwb.core.DynamicTable
    ]:
        """Raw data, as acquired - filtered data goes in `processing`.

        The property as it appears on an NWBFile"""
        acquisition = pynwb.core.LabelledDict(label="acquisition", key_attr="name")
        for module in self._acquisition:
            acquisition[module.name] = module
        return acquisition

    @cached_property
    def _acquisition(
        self,
    ) -> tuple[pynwb.core.NWBDataInterface | pynwb.core.DynamicTable, ...]:
        """The version passed to NWBFile.__init__"""
        modules: list[pynwb.core.NWBDataInterface | pynwb.core.DynamicTable] = []
        # if self.is_lfp:
        #     modules.append(self._raw_lfp)
        # if self.is_ephys:
        #     modules.append(self._raw_ap)
        if self.is_video:
            modules.extend(self._video_frame_times)
        if not self.is_excluded_nwb_container("manipulator_positions"):
            with contextlib.suppress(AttributeError):
                modules.append(self._manipulator_positions)
        return self._without_excluded_nwb_containers(modules)

    @property
    def processing(
        self,
    ) -> pynwb.core.LabelledDict[str, pynwb.base.ProcessingModule]:
        """Data after processing and filtering - raw data goes in
        `acquisition`.
        """
        #! keep the following in-sync with nwb construction in `self.nwb`
        # - cannot pass modules to NWBFile.__init__ as it causes recursive
        #   references in the hdf5 file on disk
        processing = pynwb.core.LabelledDict(label="processing", key_attr="name")
        for module_name in ("behavior",) + (("ecephys",) if self.is_ephys else ()):
            module = getattr(self, f"_{module_name}")
            processing[module_name] = pynwb.base.ProcessingModule(
                name=module_name,
                description=f"processed {module_name} data",
                data_interfaces=module,
            )
        return processing

    @cached_property
    def _behavior(
        self,
    ) -> tuple[pynwb.core.NWBDataInterface | pynwb.core.DynamicTable, ...]:
        modules: list[pynwb.core.NWBDataInterface | pynwb.core.DynamicTable] = []
        excluded = self.is_excluded_nwb_container
        if self.is_task and not excluded("quiescent_interval_violations"):
            modules.append(self._quiescent_interval_violations)
        if not excluded("licks") and self._licks is not None:
            modules.append(self._licks)
        if not excluded("running_speed"):
            modules.append(self._running_speed)
        if not excluded("rewards"):
            modules.append(self._reward_frame_times)
        if self.is_video:
            if excluded("eye_tracking"):
                pass
            elif self.info and self.info.is_dlc_eye:
                if "eye" in self.mvr.video_paths:
                    modules.append(self._eye_tracking)
                else:
                    logger.warning(
                        f"{self.id} eye camera not available (excluded: "
                        f"{getattr(self.mvr, 'excluded_cameras', {}).get('eye')}): skipping eye tracking"
                    )
            modules.extend(self._dlc)
            modules.extend(self._facemap)
            modules.extend(self._lp)

        return self._without_excluded_nwb_containers(modules)

    @cached_property
    def _ecephys(
        self,
    ) -> tuple[pynwb.core.NWBDataInterface | pynwb.core.DynamicTable, ...]:
        modules: list[pynwb.core.NWBDataInterface | pynwb.core.DynamicTable] = []
        if self.is_ephys and self.is_lfp and self._subsampled_LFP is not None:
            modules.append(self._subsampled_LFP)
        return self._without_excluded_nwb_containers(modules)

    @property
    def analysis(
        self,
    ) -> pynwb.core.LabelledDict[
        str, pynwb.core.NWBDataInterface | pynwb.core.DynamicTable
    ]:
        """Derived data that would take time to re-compute.

        The property as it appears on an NWBFile"""
        analysis = pynwb.core.LabelledDict(label="analysis", key_attr="name")
        for module in self._analysis:
            analysis[module.name] = module
        return analysis

    @cached_property
    def _analysis(
        self,
    ) -> tuple[pynwb.core.NWBDataInterface | pynwb.core.DynamicTable, ...]:
        """The version passed to NWBFile.__init__"""
        # TODO add RF maps
        modules: list[pynwb.core.NWBDataInterface | pynwb.core.DynamicTable] = []
        # if self.is_sorted:
        #     modules.append(self.all_spike_histograms)
        # modules.append(self.drift_maps) # TODO no longer in sorted output: generate from scratch
        return self._without_excluded_nwb_containers(modules)

    # intervals ----------------------------------------------------------------- #

    @property
    def intervals_descriptions(self) -> dict[type[TaskControl.TaskControl], str]:
        return {
            TaskControl.VisRFMapping: "visual receptive-field mapping trials",
            TaskControl.AudRFMapping: "auditory receptive-field mapping trials",
            TaskControl.DynamicRouting1: self.experiment_description.replace(
                "experiment", "trials"
            ),  # name will be "trials" if assigned as main trials table in nwb
            TaskControl.OptoTagging: "optotagging trials",
        }

    def is_valid_interval(self, start_time: Any, stop_time: Any) -> bool:
        """Check if time interval is valid, based on `invalid_times`"""
        return utils.is_valid_interval(self, (start_time, stop_time))

    @cached_property
    def invalid_times(self) -> pynwb.epoch.TimeIntervals | None:
        """Time intervals when recording was interrupted, stim malfunctioned or
        otherwise invalid.

        - current strategy is to not include intervals (in trials tables) where
          they overlap with entries in `invalid_times`
        - replayed sync intervals are not invalid times: frame times are reconstructed
          there, and events on lines that can't be are NaN in the trials tables (see
          `npc_sessions.timing`)

        A separate attribute can mark invalid times for individual ecephys units:
        see `NWBFile.Units.get_unit_obs_intervals()`
        """
        invalid_times = getattr(self, "_invalid_times", None)
        if invalid_times is None:
            return None
        invalid_times = [dict(x) for x in invalid_times]
        intervals = pynwb.epoch.TimeIntervals(
            name="invalid_times",
            description="time intervals to be removed from analysis",
        )
        intervals.add_column(
            name="reason",
            description="reason for invalidation",
        )
        if invalid_times:
            for interval in invalid_times:
                if (
                    stop_time := interval.get("stop_time", None)
                ) is None or stop_time == -1:
                    interval["stop_time"] = (
                        self.sync_data.total_seconds
                        if self.is_sync
                        else self.sam.frameTimes[-1]
                    )
                _ = interval.setdefault("reason", "unknown")
                for time in ("start_time", "stop_time"):
                    interval[time] = float(interval[time])
                intervals.add_interval(**interval)
        return intervals

    @property
    def trials(self) -> pynwb.epoch.TimeIntervals:
        if not self.is_task:
            if self.id == "670248_20230802":
                raise AttributeError(
                    "DynamicRouting1*.hdf5 was recorded badly for 670248_20230802 and won't open. "
                    "If you wish to compile an nwb anyway, set `session.is_task = False` for this session and re-run"
                )
            rejected = (
                next(
                    (
                        v
                        for k, v in self._stim_frame_times.items()
                        if self.task_stim_name in k and isinstance(v, Exception)
                    ),
                    None,
                )
                if self.is_sync
                else None
            )
            raise AttributeError(
                f"No trials table available for {self.id}: "
                + (
                    f"the task stim file has no usable frame times ({rejected!r})"
                    if rejected is not None
                    else f"{self.is_task=}"
                )
            )
        if (cached := getattr(self, "_cached_nwb_trials", None)) is not None:
            return cached
        trials = pynwb.epoch.TimeIntervals(
            name="trials",
            description=self.intervals_descriptions.get(
                self._trials.__class__,
                f"trials table for {self._trials.__class__.__name__}",
            ),
        )
        for column in self._trials.to_add_trial_column():
            trials.add_column(**column)
        for trial in self._trials.to_add_trial():
            if self.is_valid_interval(trial["start_time"], trial["stop_time"]):
                trials.add_interval(**trial)
        self._cached_nwb_trials = trials
        return trials

    @cached_property
    def _trials(self) -> TaskControl.DynamicRouting1:
        """Main behavior task trials"""
        try:
            _ = self.task_path
        except StopIteration:
            raise ValueError(
                f"no stim named {self.task_stim_name}* found for {self.id}"
            ) from None
        # avoid iterating over values and checking for type, as this will
        # create all intervals in lazydict if they don't exist
        trials = self._all_trials[self.task_path.stem]
        assert isinstance(trials, TaskControl.DynamicRouting1)  # for mypy
        return trials

    @property
    def performance(self) -> pynwb.epoch.TimeIntervals:
        if not self.is_task:
            raise AttributeError(
                f"No performance table available for {self.id}: {self.is_task=}"
            )
        task_performance_by_block: dict[str, dict[str, float | str]] = {}
        all_trials = pl.DataFrame(self.trials[:])  # this is easier in polars
        # we can't defer to self._sam at this point, because extra cutting of invalid times
        # has been done to create self.trials, and we want to calculate performance using the reported
        # trials table for self-consistency

        # same for all blocks:
        is_first_block_aud = any(
            v in self.sam.blockStimRewarded[0] for v in ("aud", "sound")
        )  # for the first block aud, we do want to know what the original first block was, from self._sam

        for block_idx in all_trials["block_index"].unique().sort():
            block_trials = all_trials.filter(pl.col("block_index") == block_idx)

            block_performance: dict[str, float | str] = {}
            block_performance["block_index"] = block_idx
            block_performance["is_first_block_aud"] = is_first_block_aud

            rewarded_modality = block_trials["rewarded_modality"][0]
            block_performance["rewarded_modality"] = rewarded_modality
            if block_idx == 0 and is_first_block_aud:
                assert rewarded_modality in (
                    "aud",
                    "sound",
                ), f"Mismatch: {is_first_block_aud=} {rewarded_modality=}"

            nonrewarded_modality = (
                pl.col("is_vis_stim") & pl.col("is_aud_rewarded")
            ) | (pl.col("is_aud_stim") & pl.col("is_vis_rewarded"))
            # exclude instruction / non-contingent-reward trials from dprime, consistent
            # with `*_response_rate` below and DynRoutData.goTrials (& ~autoRewardScheduled)
            scored_trials = block_trials.filter(~pl.col("is_reward_scheduled"))
            block_performance["cross_modality_dprime"] = (
                DynamicRoutingAnalysisUtils.calcDprime(
                    hitRate=float(scored_trials["is_hit"].sum())
                    / (float(scored_trials["is_go"].sum()) or float("nan")),
                    falseAlarmRate=float(
                        (
                            a := scored_trials.filter(
                                nonrewarded_modality & pl.col("is_target")
                            )
                        )["is_false_alarm"].sum()
                    )
                    / (a.height or float("nan")),
                    goTrials=scored_trials["is_go"].sum(),
                    nogoTrials=a.height,
                )
            )

            if rewarded_modality == "vis":
                block_performance["signed_cross_modality_dprime"] = block_performance[
                    "cross_modality_dprime"
                ]
            elif rewarded_modality in ("aud", "sound"):
                block_performance["signed_cross_modality_dprime"] = -block_performance["cross_modality_dprime"]  # type: ignore[operator]
            else:
                raise NotImplementedError(
                    f"Unknown rewarded modality: {rewarded_modality}"
                )

            # use is_response (not is_hit, which requires is_go) so that responses to the
            # target of the non-rewarded modality are counted
            block_performance["vis_dprime"] = DynamicRoutingAnalysisUtils.calcDprime(
                hitRate=float(
                    (a := scored_trials.filter(pl.col("is_vis_target")))[
                        "is_response"
                    ].sum()
                )
                / (a.height or float("nan")),
                falseAlarmRate=float(
                    (b := scored_trials.filter(pl.col("is_vis_nontarget")))[
                        "is_response"
                    ].sum()
                )
                / (b.height or float("nan")),
                goTrials=a.height,
                nogoTrials=b.height,
            )
            # use is_response (not is_hit, which requires is_go) so that responses to the
            # target of the non-rewarded modality are counted
            block_performance["aud_dprime"] = DynamicRoutingAnalysisUtils.calcDprime(
                hitRate=float(
                    (a := scored_trials.filter(pl.col("is_aud_target")))[
                        "is_response"
                    ].sum()
                )
                / (a.height or float("nan")),
                falseAlarmRate=float(
                    (b := scored_trials.filter(pl.col("is_aud_nontarget")))[
                        "is_response"
                    ].sum()
                )
                / (b.height or float("nan")),
                goTrials=a.height,
                nogoTrials=b.height,
            )

            block_performance["n_trials"] = block_trials.height
            block_performance["n_responses"] = float(block_trials["is_response"].sum())
            block_performance["n_hits"] = float(block_trials["is_hit"].sum())
            block_performance["n_contingent_rewards"] = float(
                block_trials["is_contingent_reward"].sum()
            )
            block_performance["hit_rate"] = float(block_trials["is_hit"].sum()) / (
                float(block_trials["is_go"].sum()) or float("nan")
            )
            block_performance["false_alarm_rate"] = float(
                block_trials["is_false_alarm"].sum()
            ) / (float(block_trials["is_nogo"].sum()) or float("nan"))
            block_performance["catch_response_rate"] = float(
                block_trials.filter("is_catch")["is_response"].sum()
            ) / (float(block_trials["is_catch"].sum()) or float("nan"))
            for stim, target in itertools.product(
                ("vis", "aud"), ("target", "nontarget")
            ):
                stimulus_trials = block_trials.filter(
                    pl.col(f"is_{stim}_{target}"),
                    ~pl.col("is_instruction"),
                )
                n_stimuli = stimulus_trials.height
                n_responses = (
                    stimulus_trials.filter(
                        pl.col("is_response"),
                        ~pl.col("is_reward_scheduled"),
                    )
                ).height
                block_performance[f"{stim}_{target}_response_rate"] = n_responses / (
                    n_stimuli or float("nan")
                )

            task_performance_by_block[block_idx] = block_performance

        nwb_intervals = pynwb.epoch.TimeIntervals(
            name="performance",
            description=f"behavioral performance for each context block in task (refers to `trials` or `intervals[{self.task_stim_name!r}])",
        )
        column_name_to_description = {
            "block_index": "presentation position of the block in the task (0-indexed)",
            "n_trials": "the number of trials in the block",
            "n_responses": "the number of responses the subject made in trials in the block",
            "n_hits": "the number of correct responses the subject made in GO trials in the block (excluding trials with scheduled reward)",
            "n_contingent_rewards": "the number of rewards the subject received for correct responses in the block",
            "hit_rate": "the proportion of correct responses the subject made in GO trials in the block (excluding trials with scheduled reward)",
            "false_alarm_rate": "the proportion of incorrect responses the subject made in NOGO trials in the block",
            "catch_response_rate": "the proportion of responses the subject made in catch trials in the block",
            "rewarded_modality": "the modality of the target stimulus that was rewarded in the block: normally `vis` or `aud`",
            "is_first_block_aud": "whether the rewarded modality of the first block in the task was auditory",
            "cross_modality_dprime": "dprime across modalities; hits=response rate to rewarded target stimulus, false alarms=response rate to non-rewarded target stimulus (excluding trials with scheduled reward)",
            "signed_cross_modality_dprime": "same as cross_modality_dprime, but with negative values for auditory blocks",
            "vis_dprime": "dprime within visual modality, in any block; hits=response rate to visual target stimulus, false alarms=response rate to visual non-target stimulus (excluding trials with scheduled reward)",
            "aud_dprime": "dprime within auditory modality, in any block; hits=response rate to auditory target stimulus, false alarms=response rate to auditory non-target stimulus (excluding trials with scheduled reward)",
        } | {
            f"{stim}_{target}_response_rate": f"the proportion of responses the subject made to {'auditory' if stim == 'aud' else 'visual'} {target} stimulus trials in the block{' (excluding trials with scheduled reward)' if target else ''}"
            for stim, target in itertools.product(
                ("vis", "aud"), ("target", "nontarget")
            )
        }
        for name, description in column_name_to_description.items():
            nwb_intervals.add_column(name=name, description=description)
        for block_index in task_performance_by_block:
            start_time = all_trials.filter(pl.col("block_index") == block_index)[
                "start_time"
            ].min()
            stop_time = all_trials.filter(pl.col("block_index") == block_index)[
                "stop_time"
            ].max()
            items: dict[str, str | float] = dict.fromkeys(
                column_name_to_description, np.nan
            )
            assert self.is_valid_interval(
                start_time, stop_time
            ), f"Invalid interval found in {self.id} performance table, when non expected (trials table should be filtered already): {block_index=} ({start_time=}, {stop_time=})"
            nwb_intervals.add_interval(
                start_time=start_time,
                stop_time=stop_time,
                **items | task_performance_by_block[block_index],
            )
        return nwb_intervals

    @cached_property
    def intervals(self) -> pynwb.core.LabelledDict:
        """AKA trials tables other than the main behavior task.

        The property as it appears on an NWBFile.
        """
        intervals = pynwb.core.LabelledDict(
            label="intervals",
            key_attr="name",
        )
        for module in self._intervals:
            intervals[module.name] = module
        return intervals

    @cached_property
    def _intervals(self) -> tuple[pynwb.epoch.TimeIntervals, ...]:
        """The version passed to NWBFile.__init__"""
        intervals: list[pynwb.epoch.TimeIntervals] = []
        # `trial_index` continues across the stim files of a table (in time order), offset by
        # the total trial count of the earlier files, so it doesn't reset to 0; trials left out
        # of a table don't change it (`trial_index_in_epoch` is the index within the file)
        next_trial_index: dict[str, int] = {}
        for k, v in sorted(
            self._all_trials.items(),
            key=lambda kv: npc_session.DatetimeRecord(kv[0]).dt,
        ):
            if (
                self.task_stim_name in k
                and self.is_task
                and not self.is_excluded_nwb_container("performance")
            ):
                # intervals.append(self.trials)
                intervals.append(self.performance)
            intervals_table_name = utils.get_taskcontrol_intervals_table_name(
                v.__class__.__name__
            )
            if self.is_excluded_nwb_container(intervals_table_name):
                continue
            if not any(
                existing := [i for i in intervals if i.name == intervals_table_name]
            ):
                nwb_intervals = pynwb.epoch.TimeIntervals(
                    name=intervals_table_name,
                    description=self.intervals_descriptions.get(
                        v.__class__,
                        f"{intervals_table_name.replace('_', ' ')} table",
                    ),
                )
                is_new_table = True
                for column in v.to_add_trial_column():
                    nwb_intervals.add_column(**column)
            else:
                nwb_intervals = existing[0]
                is_new_table = False
                assert (a := set(nwb_intervals.colnames)) == (
                    b := set(v.keys())
                ), f"columns don't match for {k} and existing {nwb_intervals.name} intervals: {a.symmetric_difference(b) = }"
            trial_index_offset = next_trial_index.get(intervals_table_name, 0)
            next_trial_index[intervals_table_name] = (
                trial_index_offset + _n_trials_in_stim_file(v)
            )
            n_unknown = 0
            for trial in v.to_add_trial():
                if "trial_index" in trial:
                    trial["trial_index"] = (
                        int(trial["trial_index"]) + trial_index_offset  # type: ignore[arg-type]
                    )
                if not np.isfinite(
                    np.asarray([trial["start_time"], trial["stop_time"]], dtype=float)
                ).all():
                    # e.g. OptoTagging trials whose onset is on a sync line that is unknown in
                    # a replayed interval (see `npc_sessions.timing`)
                    n_unknown += 1
                    continue
                if self.is_valid_interval(trial["start_time"], trial["stop_time"]):
                    nwb_intervals.add_interval(**trial)
            if n_unknown:
                logger.warning(
                    f"{self.id} {k}: {n_unknown} trials omitted from {intervals_table_name}: "
                    "start/stop time unknown (sync line unknown in a replayed interval)"
                )
            if is_new_table:
                intervals.append(nwb_intervals)
        # TODO deal with stimuli across epochs
        #! requires stimulus param hashes or links to stimulus table, to
        # identify unique stims across stim files
        return tuple(intervals)

    @cached_property
    def _all_trials(self) -> npc_io.LazyDict[str, TaskControl.TaskControl]:
        if self.is_sync:
            # get the only stims for which we have times:
            stim_paths = tuple(
                path
                for path in self.stim_paths
                if path.stem in self.stim_data_without_timing_issues.keys()
            )
        else:
            stim_paths = self.stim_paths

        def get_intervals(
            cls: type[TaskControl.TaskControl], stim_path: upath.UPath, **kwargs
        ) -> TaskControl.TaskControl:
            logger.info(f"Generating intervals: {cls.__name__}({stim_path.stem!r})")
            stim_path = next(path for path in stim_paths if path.stem == stim_path.stem)
            return cls(stim_path, **kwargs)

        lazy_dict_items: dict[str, tuple] = {}  # tuple of (func, args, kwargs)

        def set_lazy_eval(
            key: str,
            cls: type[TaskControl.TaskControl],
            stim_path: upath.UPath,
            taskcontrol_kwargs: dict[str, Any],
        ) -> None:
            lazy_dict_items[key] = (
                get_intervals,
                (cls, stim_path),
                taskcontrol_kwargs,
            )

        for stim_path in stim_paths:
            assert isinstance(stim_path, upath.UPath)
            stim_filename = stim_path.stem
            validity = self.stim_validity[stim_filename]
            if not validity.is_valid and not validity.usable_intervals:
                # e.g. the task with `is_task=False`; with sync, invalid stims have no frame
                # times, so aren't in `stim_paths` here
                continue
            kwargs: dict[str, Any] = {}
            if self.is_sync:
                kwargs |= {
                    "sync": self.sync_data,
                    # the session's display times (with the constant-lag fallback and its
                    # provenance in the epochs table), rather than recomputing them per stim
                    "vis_display_times": self.stim_frame_times[stim_filename],
                }
            if self.is_ephys and self.is_sync:
                kwargs |= {"ephys_recording_dirs": self.ephys_recording_dirs}
            if (
                reward_times := getattr(self, "_reward_times_with_duration", None)
            ) is not None:
                kwargs |= {"reward_times_with_duration": reward_times.timestamps}
            # set items in LazyDict for postponed evaluation
            if "RFMapping" in stim_filename:
                # create two separate trials tables
                set_lazy_eval(
                    key=f"Aud{stim_filename}",
                    cls=TaskControl.AudRFMapping,
                    stim_path=stim_path,
                    taskcontrol_kwargs=kwargs,
                )
                if not validity.is_valid:
                    # constant-lag display times that failed the checks (`stim_validity`):
                    # no visual table for this block. Sound onsets don't use display times
                    assert validity.usable_intervals == (
                        utils.get_taskcontrol_intervals_table_name("AudRFMapping"),
                    )
                    continue
                set_lazy_eval(
                    key=f"Vis{stim_filename}",
                    cls=TaskControl.VisRFMapping,
                    stim_path=stim_path,
                    taskcontrol_kwargs={
                        k: v for k, v in kwargs.items() if k != "ephys_recording_dirs"
                    },
                    # passing ephys_recordings would run sound alignment unnecessarily
                )
            else:
                try:
                    cls: type[TaskControl.TaskControl] = getattr(
                        TaskControl, stim_filename.split("_")[0]
                    )
                except AttributeError:
                    # some stims (e.g. Spontaneous) have no trials class
                    continue
                set_lazy_eval(
                    key=stim_filename,
                    cls=cls,
                    stim_path=stim_path,
                    taskcontrol_kwargs=kwargs,
                )
        return npc_io.LazyDict((k, v) for k, v in lazy_dict_items.items())

    @cached_property
    def epochs(self) -> pynwb.file.TimeIntervals:
        epochs = pynwb.file.TimeIntervals(
            name="epochs",
            description="time intervals corresponding to different phases of the session; each epoch corresponds to one TaskControl subclass that controlled stimulus presentation during the epoch, which corresponds to one .hdf5 stimulus file. Every stimulus file recorded during the session has a row, including those whose data isn't used: filter on `is_qc_pass`",
        )
        epochs.add_column(
            "script_name",
            description="the name of the TaskControl subclass that controlled stimulus presentation during the epoch",
        )
        epochs.add_column(
            "notes",
            description="notes about the experiment or the data collected during the epoch",
        )
        epochs.add_column(
            "interval_names",
            description="names of other intervals tables that contain trial data from the epoch",
            index=True,
        )
        epochs.add_column(
            "display_time_source",
            description=(
                "how the frame display times (and so visual stimulus times in the epoch's "
                "intervals tables, and the epoch's start/stop times) were estimated: "
                "'photodiode' (from the diode-measured sync square; `notes` lists any frames "
                "given vsync + constant lag instead), 'constant_lag' (photodiode unusable: vsync "
                f"+ {npc_stim.CONSTANT_MONITOR_LAG * 1e3:.2f} ms, typically within ~5 ms of the "
                "photodiode; the reason is in `notes`, with the acceptance checks that decide "
                "`is_qc_pass`; tagged 'no_photodiode'), 'unavailable' (no frame times on sync: the "
                "epoch is invalid, and `notes` gives the source of its start/stop times) or "
                "'no_sync' (no sync recording: times from the stim file)"
            ),
        )

        epochs.add_column(
            "is_qc_pass",
            description=(
                "whether the epoch's data can be used: filter on `is_qc_pass == True`. False "
                "for stim blocks that are in the table as a record only (tagged 'invalid', "
                "with the reason in `notes`): no frame times on sync, visual stimulus times "
                "that can't be measured or verified (photodiode unusable, and vsync + constant "
                "lag failed the acceptance checks), or excluded for the session. Their trials "
                "aren't in any intervals table, except those named in `interval_names` "
                "(auditory RF mapping trials don't use display times)"
            ),
        )

        def get_stim_file_data(stim_file: upath.UPath) -> h5py.File | None:
            try:
                if stim_file.stem in self.stim_data:
                    return self.stim_data[stim_file.stem]
                return npc_stim.get_h5_stim_data(stim_file)
            except Exception as exc:
                logger.warning(f"{self.id}: {stim_file.name} can't be opened: {exc!r}")
                return None

        def get_times_without_frame_times(
            stim_file: upath.UPath, h5: h5py.File | None
        ) -> tuple[float, float, str]:
            """(start, stop, note on their source) for the epoch of a stim without frame
            display times, on the sync clock. In order of preference:

            1. first and last vsync of the sync block that starts closest to the stim file's
               start time (within `MAX_EPOCH_BLOCK_START_DIFF_SEC`), if no other stim file
               has that block
            2. the stim file's start time, on the sync clock via the two computers' clocks
               (seconds apart, at most), and its duration
            3. if the stim file can't be read: the start time in its name, to the start of
               the next stim file or the end of the sync recording (an upper bound)
            """
            start_dt = None
            duration = None
            if h5 is not None:
                with contextlib.suppress(Exception):
                    start_dt = npc_stim.get_stim_start_time(h5)
                with contextlib.suppress(Exception):
                    duration = float(npc_stim.get_stim_duration(h5))
            if start_dt is None:
                start_dt = npc_session.DatetimeRecord(stim_file.stem).dt
            sync_start = self.sync_data.start_time
            sync_stop = float(self.sync_data.total_seconds)
            start = (start_dt - sync_start).total_seconds()
            # 1. vsync block
            try:
                blocks = npc_sync.SyncDataset(
                    self.sync_data, on_invalid="ignore"
                ).vsync_times_in_blocks
                claimed = {
                    v.block_index
                    for k, v in self._stim_display_times.items()
                    if k != stim_file.stem and isinstance(v, npc_stim.BlockDisplayTimes)
                }
                candidates = [
                    (abs(float(b[0]) - start), i)
                    for i, b in enumerate(blocks)
                    if i not in claimed and len(b)
                ]
            except Exception as exc:
                logger.warning(f"{self.id}: no vsync blocks for epoch times: {exc!r}")
                candidates = []
            if candidates:
                diff, i = min(candidates)
                if diff <= self.MAX_EPOCH_BLOCK_START_DIFF_SEC:
                    return (
                        float(blocks[i][0]),
                        float(blocks[i][-1]),
                        f"start/stop times are the first/last vsync of sync block {i} "
                        "(no frame display times)",
                    )
            # 2. stim file's clock
            start = float(min(max(start, 0.0), sync_stop))
            if duration is not None:
                return (
                    start,
                    float(min(start + duration, sync_stop)),
                    "start/stop times are from the stim file's start time and duration "
                    "(stim computer's clock: not aligned to sync)",
                )
            # 3. stim file's name
            later = [
                t
                for p in (*self.stim_paths, *self.excluded_stim_paths)
                if (
                    t := (
                        npc_session.DatetimeRecord(p.stem).dt - sync_start
                    ).total_seconds()
                )
                > start
            ]
            return (
                start,
                float(min([*later, sync_stop])),
                "start time is from the stim file's name (stim computer's clock: not "
                "aligned to sync); stop time unknown: it is the start of the next stim "
                "file, or the end of the sync recording",
            )

        def get_epoch_record(stim_file: npc_io.PathLike) -> dict[str, Any]:
            stim_file = npc_io.from_pathlike(stim_file)
            h5 = get_stim_file_data(stim_file)
            stim_name = stim_file.stem.split("_")[0]
            validity = self.stim_validity[stim_file.stem]
            block = (
                self._stim_display_times.get(stim_file.stem) if self.is_sync else None
            )
            if (
                not isinstance(block, npc_stim.BlockDisplayTimes)
                or block.display_times is None
            ):
                block = None
            has_frame_times = block is not None or not self.is_sync

            tags = []
            if self.task_stim_name in stim_file.name:
                if validity.is_valid and self.is_task:
                    tags.append("task")
                    if npc_samstim.is_opto(h5) or npc_samstim.is_galvo_opto(h5):
                        if self.is_opto:
                            tags.append("opto_perturbation")
                        else:
                            tags.append("opto_control")
                else:
                    # not 'task': session keywords include the epochs' tags
                    tags.append("task_excluded")
            if (
                h5 is not None
                and (rewards := h5.get("rewardFrames", None)) is not None
                and any(rewards[:])
            ):
                tags.append("rewards")
            if not has_frame_times:
                tags.append("timing_issues")
            for tag in ("spontaneous", "mapping"):
                if tag in stim_name.lower():
                    tags.append(tag)
            if "optotagging" in stim_file.stem.lower():
                if self.is_wildtype:
                    tags.append("optotagging_control")
                else:
                    tags.append("optotagging")
            if not validity.is_valid:
                tags.append("invalid")

            interval_names: list[str] = []
            if not validity.is_valid:
                interval_names.extend(validity.usable_intervals)
            elif "RFMapping" in stim_name:
                interval_names.extend(
                    [
                        utils.get_taskcontrol_intervals_table_name(n)
                        for n in ("VisRFMapping", "AudRFMapping")
                    ]
                )
            else:
                if hasattr(TaskControl, stim_name):
                    interval_names.append(
                        utils.get_taskcontrol_intervals_table_name(stim_name)
                    )
                    if self.task_stim_name in stim_file.name and self.is_task:
                        interval_names.append("performance")
            if self.task_stim_name in stim_file.name and not self.is_task:
                # no trials or performance tables (see `is_task`)
                task_table = utils.get_taskcontrol_intervals_table_name(stim_name)
                interval_names = [n for n in interval_names if n != task_table]
            interval_names = list(dict.fromkeys(interval_names).keys())
            exclusion_notes = [
                f"{n} excluded: {reason}"
                for n in interval_names
                if (reason := self.get_nwb_container_exclusion_reason(n))
            ]
            if (
                self.task_stim_name in stim_file.name
                and validity.is_valid
                and (reason := self.get_nwb_container_exclusion_reason("trials"))
            ):
                exclusion_notes.append(f"task excluded: {reason}")
            interval_names = [
                n for n in interval_names if not self.is_excluded_nwb_container(n)
            ]

            invalid_times_notes: list[str] = []
            replayed_notes: list[str] = []
            display_time_notes: list[str] = []
            display_time_source = "unavailable" if self.is_sync else "no_sync"
            if block is not None:
                display_time_source = block.source
                if block.source == "constant_lag":
                    tags.append("no_photodiode")
                    display_time_notes.append(
                        f"frame display times are vsync + constant lag "
                        f"({npc_stim.CONSTANT_MONITOR_LAG * 1e3:.2f} ms), photodiode not used: "
                        f"{block.reason}"
                    )
                elif block.notes:
                    display_time_notes.append(f"frame display times: {block.notes}")
            if validity.summary:
                # invalid: the reason first. Valid with constant lag: the checks, after why
                # the photodiode wasn't used
                if validity.is_valid:
                    display_time_notes.append(validity.summary)
                else:
                    display_time_notes.insert(0, validity.summary)
            if not self.is_sync:
                # only one stim, so we use its frame times as recorded on stim computer
                start_time = 0.0
                stop_time = npc_stim.get_stim_duration(h5)
            elif block is not None:
                # also for an invalid block with (constant-lag) display times: the vsyncs
                # are fine
                assert block.display_times is not None
                start_time = block.display_times[0]
                stop_time = block.display_times[-1]
            else:
                start_time, stop_time, note = get_times_without_frame_times(
                    stim_file, h5
                )
                display_time_notes.append(note)
            assert start_time != stop_time or not validity.is_valid
            if self.is_sync and self.sync_patch is not None:
                from npc_sessions import timing

                for replayed in timing.get_replayed_intervals(self.sync_data):
                    if (
                        replayed["start_time"] < stop_time
                        and replayed["stop_time"] > start_time
                    ):
                        replayed_notes.append(
                            f"{replayed['reason']} at {replayed['start_time']:.3f}-"
                            f"{replayed['stop_time']:.3f} s"
                        )
                        if "replayed_sync" not in tags:
                            tags.append("replayed_sync")
            if self.invalid_times is not None:
                for _, invalid_interval in self.invalid_times[:].iterrows():
                    if any(
                        start_time <= invalid_interval[time] <= stop_time
                        for time in ("start_time", "stop_time")
                    ):
                        invalid_times_notes.append(invalid_interval["reason"])
                        if "invalid_times" not in tags:
                            tags.append("invalid_times")

            return {
                "start_time": start_time,
                "stop_time": stop_time,
                "script_name": stim_name,
                "tags": tags,
                "interval_names": interval_names,
                "display_time_source": display_time_source,
                "is_qc_pass": bool(validity.is_valid),
                "notes": "; ".join(
                    exclusion_notes
                    + display_time_notes
                    + (
                        [f"includes invalid times: {'; '.join(invalid_times_notes)}"]
                        if invalid_times_notes
                        else []
                    )
                    + (
                        [f"includes {'; '.join(replayed_notes)}"]
                        if replayed_notes
                        else []
                    )
                ),
            }

        # every stim file of the session gets a row, usable or not (`stim_validity`)
        records = [
            get_epoch_record(stim)
            for stim in (*self.stim_paths, *self.excluded_stim_paths)
        ]
        for record in sorted(records, key=lambda _: _["start_time"]):
            epochs.add_interval(**record)
        for name in ("interval_names", "tags"):
            if name in epochs.colnames and len(epochs[name].target.data) == 0:
                # every row has an empty list (e.g. no valid epoch): hdmf can't infer the
                # column's dtype on write ("could not resolve dtype for VectorData"), so
                # give it an empty str array
                object.__setattr__(
                    epochs[name].target, "_Data__data", np.array([], dtype="U1")
                )
        return epochs

    # probes, devices, units ---------------------------------------------------- #

    @cached_property
    def _probes(self) -> tuple[pynwb.device.Device, ...]:
        if not self.is_ephys:
            raise AttributeError(f"{self.id} is not an ephys session")
        return tuple(
            pynwb.device.Device(
                name=str(serial_number),
                description=probe_type,
                manufacturer="imec",
            )
            for serial_number, probe_type, probe_letter in zip(
                self.ephys_settings_xml_data.probe_serial_numbers,
                self.ephys_settings_xml_data.probe_types,
                self.ephys_settings_xml_data.probe_letters,
                strict=True,
            )
            if probe_letter in self.probe_letters_to_use
        )

    @cached_property
    def _manipulators(self) -> tuple[pynwb.device.Device, ...]:
        if not self.is_ephys:
            raise AttributeError(f"{self.id} is not an ephys session")
        if reason := self.get_nwb_container_exclusion_reason("manipulator_positions"):
            raise AttributeError(f"{self.id} manipulator positions excluded: {reason}")
        try:
            _ = self._manipulator_positions
        except AttributeError as exc:
            raise AttributeError(
                f"{self.id} is an ephys session, but no manipulator info available"
            ) from exc
        return tuple(
            pynwb.device.Device(
                name=row["device_name"],
                description=f"motorized 3-axis micromanipulator for positioning and inserting {probe.name}",
                manufacturer="NewScale",
            )
            for _, row in self._manipulator_positions[:].iterrows()
            if (probe := npc_session.ProbeRecord(row["electrode_group_name"]))
            in self.probe_letters_to_use
        )

    @property
    def _devices(self) -> tuple[pynwb.device.Device, ...]:
        """The version passed to NWBFile.__init__"""
        devices: list[pynwb.device.Device] = []
        if self.is_ephys:
            devices.extend(self._probes)
            with contextlib.suppress(AttributeError):
                devices.extend(self._manipulators)
        return tuple(devices)  # add other devices as we need them

    @cached_property
    def devices(self) -> pynwb.core.LabelledDict[str, pynwb.device.Device]:
        """Currently just probe model + serial number.

        Could include other devices: laser, monitor, etc.

        The property as it appears on an NWBFile"""
        devices = pynwb.core.LabelledDict(label="devices", key_attr="name")
        for module in self._devices:
            devices[module.name] = module
        return devices

    @cached_property
    def electrode_groups(self) -> pynwb.core.LabelledDict[str, pynwb.device.Device]:
        """The group of channels on each inserted probe.

        The property as it appears on an NWBFile"""
        if not self.is_ephys:
            raise AttributeError(f"{self.id} is not an ephys session")
        electrode_groups = pynwb.core.LabelledDict(
            label="electrode_groups", key_attr="name"
        )
        for module in self._electrode_groups:
            electrode_groups[module.name] = module
        return electrode_groups

    @cached_property
    def _electrode_groups(self) -> tuple[pynwb.ecephys.ElectrodeGroup, ...]:
        """The version passed to NWBFile.__init__"""
        if not self.is_ephys:
            raise AttributeError(f"{self.id} is not an ephys session")
        locations: dict[str, str | None] = {}
        if self.probe_insertions and self.implant:
            for probe_letter in self.probe_insertions:
                locations[probe_letter] = (
                    f"{self.implant} {self.probe_insertions[probe_letter]}"
                )
        return tuple(
            pynwb.ecephys.ElectrodeGroup(
                name=f"probe{probe_letter}",
                device=next(p for p in self._probes if p.name == str(serial_number)),
                description=probe_type,
                location=locations.get(probe_letter, "unknown"),
            )
            for serial_number, probe_type, probe_letter in zip(
                self.ephys_settings_xml_data.probe_serial_numbers,
                self.ephys_settings_xml_data.probe_types,
                self.ephys_settings_xml_data.probe_letters,
                strict=True,
            )
            if probe_letter in self.probe_letters_to_use
        )

    @property
    def electrode_channel_idx_offset(self) -> int:
        """Can be overloaded for surface channels with incorrect xml data"""
        return 0

    @cached_property
    def electrodes(self) -> pynwb.core.DynamicTable:
        """Individual channels on an inserted probe, including location, CCF
        coords.

        Currently assumes Neuropixels 1.0 probes.
        """
        if not self.is_ephys:
            raise AttributeError(f"{self.id} is not an ephys session")

        electrodes = pynwb.file.ElectrodeTable()

        column_names: tuple[str, ...] = (
            "channel",
            "rel_x",
            "rel_y",
            "reference",
            "imp",
        )
        if self.is_annotated:
            column_names = (
                "structure",
                "x",
                "y",
                "z",
            ) + column_names
            ccf_df = utils.get_electrodes_table(self.id)
            if "raw_structure" in ccf_df:
                column_names = column_names + ("raw_structure",)
        column_description = {
            "structure": "acronym for the Allen CCF structure that the electrode recorded from - less-specific than `location`",
            "raw_structure": "same as `structure`, except white matter areas (lowercase names) have not been reassigned",
            "x": "x coordinate in the Allen CCF, +x is posterior",
            "y": "y coordinate in the Allen CCF, +y is inferior",
            "z": "z coordinate in the Allen CCF, +z is right",
            "channel": "channel index on the probe, as used in OpenEphys (0 at probe tip)",
            "rel_x": "position on the short-axis of the probe surface, in microns",
            "rel_y": "position on the long-axis of the probe surface, relative to the tip, in microns",
            "reference": "the reference electrode or referencing scheme used",
            "imp": "impedance, in ohms",
        }
        for column in column_names:
            electrodes.add_column(
                name=column,
                description=column_description[column],
            )

        for probe_letter, channel_pos_xy in zip(
            self.ephys_settings_xml_data.probe_letters,
            self.ephys_settings_xml_data.channel_pos_xy,
            strict=True,
        ):
            if probe_letter not in self.probe_letters_to_use:
                continue
            group = self.electrode_groups[f"probe{probe_letter}"]
            for channel_label, (x, y) in channel_pos_xy.items():
                channel_idx = (
                    int(channel_label.strip("CH")) + self.electrode_channel_idx_offset
                )
                row_kwargs: dict[str, str | float] = {
                    "group": group,
                    "group_name": group.name,
                    "rel_x": x,
                    "rel_y": y,
                    "channel": channel_idx,
                    "imp": 150e3,  # https://www.neuropixels.org/_files/ugd/832f20_4a14406ba1204e60ae8534b09e201b49.pdf
                    "reference": "tip",
                    "location": "unannotated",
                }
                if self.is_annotated:
                    # sentinels for channels without CCF annotation (e.g. a
                    # probe annotated for 384 channels only, viewed from a
                    # surface recording with channel offset): all rows must
                    # have the same set of columns
                    row_kwargs |= {
                        "structure": "unannotated",
                        "x": np.nan,
                        "y": np.nan,
                        "z": np.nan,
                    }
                    if "raw_structure" in column_names:
                        row_kwargs["raw_structure"] = "unannotated"
                if self.is_annotated and any(
                    (
                        annotated_probes := ccf_df.query(
                            f"group_name == {group.name!r}"
                        )
                    ).any()
                ):
                    channel_row = annotated_probes.query(f"channel == {channel_idx}")
                    if not channel_row.empty:
                        row_kwargs |= channel_row.iloc[0].to_dict()
                electrodes.add_row(
                    **row_kwargs,
                )

        return electrodes

    @cached_property
    def is_waveforms(self) -> bool:
        """Whether to include waveform arrays in the units table"""
        if (v := getattr(self, "_is_waveforms", None)) is not None:
            return v
        return False

    @cached_property
    def _units(self) -> pd.DataFrame:
        if not self.is_sorted:
            raise AttributeError(f"{self.id} hasn't been spike-sorted")
        units = npc_ephys.add_global_unit_ids(
            units=npc_ephys.make_units_table_from_spike_interface_ks25(
                self.sorted_data,
                self.ephys_timing_data,
                include_waveform_arrays=self.is_waveforms,
            ),
            session=self.id,
        )
        # remove units from probes that weren't inserted
        units = units[units["electrode_group_name"].isin(self.probes_inserted)]
        group_to_obs_intervals = {}
        for electrode_group_name in units["electrode_group_name"].unique():
            group_to_obs_intervals[electrode_group_name] = self.get_obs_intervals(
                electrode_group_name
            )
        units["obs_intervals"] = units["electrode_group_name"].map(
            group_to_obs_intervals
        )
        if self.is_annotated:
            units = npc_ephys.add_electrode_annotations_to_units(
                units=units,
                annotated_electrodes=utils.get_electrodes_table(self.id),
            )
            units = utils.add_atlas_labels_to_units(units)
        if self.is_task:
            # obs_intervals are needed for calculating spike-counts correctly
            units = utils.add_activity_drift_metric(
                units_df=units,
                trials_df=self.trials[:],
                col_name="activity_drift",
            )
        else:
            units["activity_drift"] = np.nan

        # add offset in case this is a surface recording
        units["peak_channel"] = units["peak_channel"].map(
            lambda pk: pk + self.electrode_channel_idx_offset
        )
        if self.is_waveforms:
            units["channels"] = units["channels"].map(
                lambda channels: [
                    c + self.electrode_channel_idx_offset for c in channels
                ]
            )

        # replace sorting-pipeline amplitude_cutoff (SpikeInterface 0.100, wrong tail for
        # negative-going spikes) with corrected values computed from spike amplitudes:
        units["amplitude_cutoff"] = units["spike_amplitudes"].map(
            utils.get_amplitude_cutoff
        )

        # drop the sorting pipeline's `default_qc` (from npc_ephys): superseded by `is_qc_pass`
        units = units.drop(columns="default_qc", errors="ignore").assign(
            is_qc_pass=lambda df: (
                df["activity_drift"] < utils.ACTIVITY_DRIFT_THRESHOLD
            )
            & (df["isi_violations_ratio"] <= 0.5)
            & (df["amplitude_cutoff"] <= 0.1)
            & (df["presence_ratio"] >= 0.7)
            & (df["decoder_label"] != "noise")
        )

        return units

    def get_obs_intervals(
        self, probe: str | npc_session.ProbeRecord
    ) -> tuple[tuple[float, float], ...]:
        """[[start stop], ...] for intervals in which ephys data is available for
        a given probe.

        - times are on sync clock, relative to start
        - one interval for most sessions: start and stop of ephys recording
        - multiple intervals when recording is split into parts # TODO not supported yet
        - if sync stopped before ephys for any reason, stop time is sync stop time
        """
        candidates = [
            t
            for t in self.ephys_timing_data
            if npc_session.extract_probe_letter(t.device.name)
            == npc_session.ProbeRecord(probe)
        ]
        # units come from the AP stream: prefer its timing (and its invalid intervals)
        timing_data = next(
            (t for t in candidates if not t.device.name.endswith("-LFP")),
            candidates[0] if candidates else None,
        )
        if timing_data is None:
            raise ValueError(f"no ephys timing data for {self.id} {probe}")
        stop_time = min(timing_data.stop_time, self.sync_data.total_seconds)
        return utils.subtract_intervals(
            ((float(timing_data.start_time), float(stop_time)),),
            getattr(timing_data, "invalid_intervals", ()),
        )

    @cached_property
    def sorted_channel_indices(self) -> dict[npc_session.ProbeRecord, tuple[int, ...]]:
        """SpikeInterface stores channels as 1-indexed integers: "AP1", ...,
        "AP384". This method returns the 0-indexed *integers* for each probe
        recorded, for use in indexing into the electrode table.
        """
        return {
            probe: self.sorted_data.sparse_channel_indices(probe)
            for probe in self.probe_letters_to_use
        }

    @cached_property
    def units(self) -> pynwb.misc.Units:
        if not self.is_ephys:
            raise AttributeError(f"{self.id} is not an ephys session")
        units = pynwb.misc.Units(
            name="units",
            description="spike-sorted units from Kilosort 2.5",
            waveform_rate=30_000.0,
            waveform_unit="microvolts",
            electrode_table=self.electrodes,
        )
        description_map = {
            "activity_drift": (
                "a measure of activity drift over the behavior task trials (epochs.script_name == DynamicRouting1); "
                "spike counts in [-1.5, 2) s around stimulus onset on each non-catch trial are grouped by context (rewarded modality) and stimulus, "
                "and within each group `scipy.stats.anderson_ksamp(midrank=True)` tests whether counts in each block are drawn from the same distribution "
                "(sessions without context blocks are split into 3 consecutive chunks of trials); "
                "the value is the maximum standardized test statistic across groups, divided by 100 and clipped to [0, 1], with 0 being the lowest activity drift; "
                "it is approximately linear in the test's asymptotic -log10(p-value) (-log10(p) ~= 45.5 * activity_drift + 0.3), so 0.2 corresponds to p ~= 4e-10 per group, "
                "but trials are not independent, so this should be treated as a strength-of-evidence scale rather than a calibrated false-positive rate; "
                f"it is recommended to filter for units with a value below {utils.ACTIVITY_DRIFT_THRESHOLD} for analyses that depend on stationary activity across the behavior task; "
                "against manual drift ratings of unit rasters (4791 units, 149 sessions), a threshold of 0.2 passes 95% of units rated as not drifting and 21% of units rated as drifting; "
                "nan values indicate either that the unit had too few spikes to calculate the metric, or that the session had no behavior task trials"
            ),
            "is_qc_pass": (
                f"whether the unit passes default QC: `activity_drift < {utils.ACTIVITY_DRIFT_THRESHOLD}` (false wherever `activity_drift` is nan), "
                "`isi_violations_ratio <= 0.5`, `amplitude_cutoff <= 0.1`, `presence_ratio >= 0.7` and `decoder_label != 'noise'`"
            ),
            "peak_electrode": "index in `electrodes` table of channel with largest amplitude waveform",
            "peak_waveform_index": "index in `waveform_mean` and `waveform_sd` arrays for channel with largest amplitude waveform",
            "electrodes": "indices in `electrodes` table of channels on the probe that the unit was recorded on",
            "channels": "1-indexed channel numbers on the probe that the unit was recorded on (1 is the tip of the probe)",
            "device_name": "name in `devices` table of the probe that the unit was recorded on",
            **(utils.UNITS_ATLAS_COLUMN_DESCRIPTIONS if self.is_annotated else {}),
            # TODO add descriptions for other columns
        }
        for column in sorted(set(self._units.columns) | set(description_map.keys())):
            if column in (
                "spike_times",
                "electrodes",
                "electrode_group",
                "obs_intervals",
                "waveform_mean",
                "waveform_sd",
            ):
                continue
            if (
                column
                in (
                    "peak_waveform_index",
                    "channels",
                )
                and not self.is_waveforms
            ):
                continue
            elif column in (
                "spike_amplitudes",
                "channels",
            ):
                index = True
            else:
                index = False
            units.add_column(
                name=column,
                description=description_map.get(column, ""),
                index=index,
            )

        electrodes = self.electrodes[:]
        for _, row in self._units.iterrows():
            group_query = f"group_name == {row['electrode_group_name']!r}"
            if len(electrodes.query(group_query)) == 0:
                raise IndexError(
                    f"No electrodes found matching {group_query} - annotations may be missing"
                )
            row["peak_electrode"] = electrodes.query(
                f"{group_query} & channel == {row['peak_channel']}"
            ).index.item()
            row["electrode_group"] = self.electrode_groups[row["electrode_group_name"]]
            row["device_name"] = self.electrode_groups[
                row["electrode_group_name"]
            ].device.name
            if self.is_waveforms:
                row["electrodes"] = electrodes.query(
                    f"{group_query} & channel in {row['channels']}"
                ).index.to_list()
                row["peak_waveform_index"] = row["electrodes"].index(
                    row["peak_electrode"]
                )
                # ragged arrays aren't supported in waveform_mean/sd:
                sparse_waveforms = False
                for col in ("waveform_mean", "waveform_sd"):
                    d = np.array(row[col])  # time, electrodes
                    a = np.zeros((d.shape[0], 384), dtype=np.float64)
                    # `channels` include the offset (surface recording: 384-767), the
                    # dense array is per probe channel (0-383)
                    a[
                        :,
                        np.asarray(row["channels"]) - self.electrode_channel_idx_offset,
                    ] = d
                    row[col] = a
            ## for ref:
            # add_unit(spike_times=None, obs_intervals=None, electrodes=None, electrode_group=None, waveform_mean=None, waveform_sd=None, waveforms=None, id=None)
            units.add_unit(**row)
        if self.is_waveforms and sparse_waveforms:
            for _, unit in units[:].iterrows():
                for col in ("waveform_mean", "waveform_sd"):
                    assert (
                        len(unit.electrodes) == np.array(unit[col]).shape[1]
                    ), f"{unit.electrodes = } != {unit[col].shape = }"
        return units

    class AP(pynwb.core.MultiContainerInterface):
        """
        AP-band ephys data from one or more channels. The electrode map in each published ElectricalSeries will
        identify which channels are providing AP data. Filter properties should be noted in the
        ElectricalSeries description or comments field.
        """

        __clsconf__ = [
            {
                "attr": "electrical_series",
                "type": pynwb.ecephys.ElectricalSeries,
                "add": "add_electrical_series",
                "get": "get_electrical_series",
                "create": "create_electrical_series",
            }
        ]

    @cached_property
    def _raw_ap(self) -> pynwb.core.MultiContainerInterface:
        ap = self.AP()
        #! this will likely not write to disk as the class is not registered with 'CORE_NAMESPACE'
        # there's currently no appropriate ephys MultiContainerInterface
        # but `pynwb.ecephys.FilteredEphys()` would work if otherwise unused
        band: str = "0.3-10 kHz"
        for probe in self.electrode_groups.values():
            timing_info = next(
                (
                    d
                    for d in self.ephys_timing_data
                    if d.device.name.endswith("AP")
                    and probe.name.lower() in d.device.name.lower()
                ),
                None,
            )
            if (
                timing_info is None
            ):  # this may happen when accessing raw adatap for surface channels
                logger.debug(
                    f"No timing info available for {probe} - will not be added to raw data NWB container"
                )
                continue
            electrode_table_region = hdmf.common.DynamicTableRegion(
                name="electrodes",  # pynwb requires this not be renamed
                description=f"channels with AP data on {probe.name}",
                data=tuple(range(0, 384)),  # TODO get correct channel indices
                table=self.electrodes,
            )

            # as long as we don't index into the data array (ie to take a subset), it
            # will be instantly inserted into the electrical series container for lazy access
            if timing_info.device.compressed:
                data = npc_ephys.openephys.open_zarr(timing_info.device.compressed)[
                    "traces_seg0"
                ]
            else:
                data = np.memmap(  # type: ignore[call-overload]
                    timing_info.device.continuous / "continuous.dat",
                    dtype=np.int16,
                    mode="r",
                ).reshape(-1, 384)

            ap.create_electrical_series(
                name=probe.name,
                data=data,
                electrodes=electrode_table_region,
                **utils.electrical_series_timing(timing_info, data.shape[0]),
                channel_conversion=None,
                filtering=band,
                conversion=0.195e-6,  # bit/microVolt from open-ephys
                comments="",
                resolution=0.195e-6,
                description=f"action potential-band voltage timeseries ({band}) from electrodes on {probe.name}",
                # units=microvolts, # doesn't work - electrical series must be in volts
            )
        return ap

    @cached_property
    def _raw_lfp(self) -> pynwb.ecephys.LFP:
        lfp = pynwb.ecephys.LFP()
        band: str = "0.5-500 Hz"

        for probe in self.electrode_groups.values():
            timing_info = next(
                (
                    d
                    for d in self.ephys_timing_data
                    if d.device.name.endswith("LFP")
                    and probe.name.lower() in d.device.name.lower()
                ),
                None,
            )
            if (
                timing_info is None
            ):  # this may happen when accessing raw data for surface channels
                logger.debug(
                    f"No timing info available for {probe} - will not be added to raw data NWB container"
                )
                continue

            electrode_table_region = hdmf.common.DynamicTableRegion(
                name="electrodes",  # pynwb requires this not be renamed
                description=f"channels with LFP data on {probe.name}",
                data=tuple(range(0, 384)),  # TODO get correct channel indices
                table=self.electrodes,
            )

            # as long as we don't index into the data array (ie to take a subset), it
            # will be instantly inserted into the electrical series container for lazy access
            if timing_info.device.compressed:
                data = npc_ephys.openephys.open_zarr(timing_info.device.compressed)[
                    "traces_seg0"
                ]
            else:
                data = np.memmap(  # type: ignore[call-overload]
                    timing_info.device.continuous / "continuous.dat",
                    dtype=np.int16,
                    mode="r",
                ).reshape(-1, 384)

            lfp.create_electrical_series(
                name=probe.name,
                data=data,
                electrodes=electrode_table_region,
                **utils.electrical_series_timing(timing_info, data.shape[0]),
                channel_conversion=None,
                filtering=band,
                conversion=0.195e-6,  # bit/microVolt from open-ephys
                comments="",
                resolution=0.195e-6,
                description=f"local field potential-band voltage timeseries ({band}) from electrodes on {probe.name}",
                # units=microvolts, # doesn't work - electrical series must be in volts
            )
        return lfp

    @cached_property
    def _subsampled_LFP(self) -> pynwb.ecephys.LFP | None:
        LFP = pynwb.ecephys.LFP()
        band: str = "0.5-500 Hz"

        try:  # only run on one session so far: '674562_2023-10-03'
            subsampled_LFP_results = npc_ephys.get_LFP_subsampled_results(
                self.id, self.ephys_timing_data
            )
        except FileNotFoundError:
            logger.warning(
                f"{self.id} has no LFP subsampled results. Session either has not been processed or failed in codeocean"
            )
            return None
        except (ValueError, IndexError) as exc:
            logger.warning(f"{self.id} failed to load LFP: {exc!r}")
            return None

        for probe in self.electrode_groups.values():
            probe_subsampled_LFP_result = tuple(
                subsampled_LFP
                for subsampled_LFP in subsampled_LFP_results
                if subsampled_LFP.probe.lower() == probe.name.lower()
            )

            if not probe_subsampled_LFP_result:
                logger.warning(
                    f"{probe.name} has no subsampled LFP result. Possibly no surface channel for {probe.name}. Check codeocean. Skipping"
                )
                continue

            probe_subsampled_LFP = probe_subsampled_LFP_result[0]
            electrode_table_region = hdmf.common.DynamicTableRegion(
                name="electrodes",  # pynwb requires this not be renamed
                description=f"channels with subsampled LFP data on {probe.name}. Spatially downsampled resulting in {len(probe_subsampled_LFP.channel_ids)} channels",
                data=probe_subsampled_LFP.channel_ids,  # channel indices
                table=self.electrodes,
            )

            LFP.create_electrical_series(
                name=probe.name,
                data=probe_subsampled_LFP.traces,
                electrodes=electrode_table_region,
                timestamps=probe_subsampled_LFP.timestamps,
                channel_conversion=None,
                filtering=band,
                conversion=0.195e-6,  # bit/microVolt from open-ephys
                comments="",
                resolution=0.195e-6,
                description=f"temporally- and spatially-subsampled local field potential-band voltage timeseries ({band}) from electrodes on {probe.name} with sampling rate {probe_subsampled_LFP.sampling_rate} across {len(probe_subsampled_LFP.channel_ids)} channels. See electrodes table for channels selected.",
                # units=microvolts, # doesn't work - electrical series must be in volts
            )

        return LFP

    # images -------------------------------------------------------------------- #

    @cached_property
    def drift_maps(self) -> pynwb.image.Images:
        return pynwb.image.Images(
            name="drift_maps",
            images=tuple(
                self.img_to_nwb(p)
                for p in self.drift_map_paths
                if npc_session.ProbeRecord(p.as_posix()) in self.probe_letters_to_use
            ),
            description="activity plots (time x probe depth x firing rate) over the entire ecephys recording, for assessing probe drift",
        )

    @staticmethod
    def img_to_nwb(path: npc_io.PathLike) -> pynwb.image.Image:
        path = npc_io.from_pathlike(path)
        img = PIL.Image.open(io.BytesIO(path.read_bytes()))
        mode_to_nwb_cls = {
            "L": pynwb.image.GrayscaleImage,
            "RGB": pynwb.image.RGBImage,
            "RGBA": pynwb.image.RGBAImage,
        }
        return mode_to_nwb_cls[img.mode](
            name=path.stem,
            data=np.array(img.convert(img.mode)),
        )

    # session ------------------------------------------------------------------- #

    @cached_property
    def info(self) -> npc_lims.SessionInfo | None:
        with contextlib.suppress(
            ValueError, KeyError, botocore.exceptions.BotoCoreError
        ):
            return npc_lims.get_session_info(self.id)
        return None

    @cached_property
    def is_task(self) -> bool:
        """Whether the session has a usable behavior task: a task stim file that is valid
        (`stim_validity`: it has usable frame times, and passed the checks if they are
        vsync + constant lag), unless disabled with `is_task=False`. Without, there's no
        trials or performance table, or anything derived from them, and no 'task' keyword
        ('task_excluded' instead, if there is a task stim file: the reason is in `notes`
        and in the stim's row in `epochs`)."""
        v = getattr(self, "_is_task", None)
        if v is False:
            return False
        if self.is_excluded_nwb_container("trials"):
            return False
        with contextlib.suppress(
            FileNotFoundError, ValueError, StopIteration, npc_lims.MissingCredentials
        ):
            _ = self.task_data
            return True
        if v:
            # validity is decided from the data: it can't be forced
            logger.warning(
                f"{self.id}: `is_task=True` was set, but there is no usable task stim file: "
                "is_task is False"
            )
        return False

    @property
    def task_exclusion_reason(self) -> str | None:
        """Why a session with a task stim file has no task data (`is_task` False): None if
        it has task data, or if there is no task stim file."""
        if self.is_task:
            return None
        if reason := self.get_nwb_container_exclusion_reason("trials"):
            return reason
        for stim, validity in self.stim_validity.items():
            if self.task_stim_name in stim:
                return validity.reason or "unknown"
        return None

    @cached_property
    def is_sync(self) -> bool:
        if (v := getattr(self, "_is_sync", None)) is not None:
            return v
        if (v := getattr(self, "_sync_path", None)) is not None:
            return True
        with contextlib.suppress(
            FileNotFoundError, ValueError, npc_lims.MissingCredentials
        ):
            if self.get_sync_paths():
                return True
        return False

    @cached_property
    def is_video(self) -> bool:
        if (v := getattr(self, "_is_video", None)) is False:
            return False
        if self.excluded_nwb_containers:
            with contextlib.suppress(
                FileNotFoundError, ValueError, KeyError, npc_lims.MissingCredentials
            ):
                cameras = {
                    self.mvr_to_nwb_camera_name[npc_mvr.get_camera_name(p.name)]
                    for p in self.video_paths
                }
                if cameras and all(
                    self.is_excluded_nwb_container(f"frametimes_{c}") for c in cameras
                ):
                    return False  # nothing from video is usable
        if v is not None:
            return v
        with contextlib.suppress(
            FileNotFoundError, ValueError, npc_lims.MissingCredentials
        ):
            if self.video_paths:
                return True
        return False

    @cached_property
    def is_ephys(self) -> bool:
        if (v := getattr(self, "_is_ephys", None)) is not None:
            return v
        if self.info:
            return self.info.is_ephys
        with contextlib.suppress(
            FileNotFoundError, ValueError, npc_lims.MissingCredentials
        ):
            if self.ephys_record_node_dirs:
                return True
        return False

    @cached_property
    def is_training(self) -> bool:
        if (v := getattr(self, "_is_training", None)) is not None:
            return v
        return (
            self.is_task
            and not self.is_ephys
            and not any(name in self.rig for name in ("NP", "OG"))
        )

    @cached_property
    def is_hab(self) -> bool:
        if (v := getattr(self, "_is_hab", None)) is not None:
            return v
        return (
            self.is_task
            and not self.is_ephys
            and "NP" in self.rig
            and not (self.is_opto or self.is_opto_control)
        )

    @cached_property
    def is_sorted(self) -> bool:
        if self.is_excluded_nwb_container("units"):
            return False
        if (v := getattr(self, "_is_sorted", None)) is not None:
            return v
        if not self.is_ephys:
            return False
        if self.info:
            return self.info.is_sorted
        with contextlib.suppress(
            FileNotFoundError, ValueError, npc_lims.MissingCredentials
        ):
            _ = npc_lims.get_session_sorted_data_asset(self.id)
            return True
        return False

    @cached_property
    def is_annotated(self) -> bool:
        """CCF annotation data accessible"""
        if not self.is_ephys or self.is_excluded_nwb_container("electrodes"):
            return False
        if self.info:
            return self.info.is_annotated
        with contextlib.suppress(
            FileNotFoundError,
            ValueError,
        ):
            utils.electrodes.get_electrodes_table(self.id)
            return True
        return False

    @cached_property
    def is_surface_channels(self) -> bool:
        if self.info and self.info.is_surface_channels:
            return True
        with contextlib.suppress(FileNotFoundError, ValueError):
            return bool(self.surface_root_path)
        return False

    @cached_property
    def is_lfp(self) -> bool:
        if self.is_excluded_nwb_container("LFP"):
            return False
        if (v := getattr(self, "_is_lfp", None)) is not None:
            return v
        return self.is_ephys

    @cached_property
    def is_wildtype(self) -> bool:
        if self.subject.genotype is None:
            logger.warning(
                f"Could not find genotype for {self.id}: returning is_wildtype = True regardless"
            )
            return True
        return "wt/wt" in self.subject.genotype.lower()

    @cached_property
    def is_opto(self) -> bool:
        """Opto during behavior task && not wt/wt (if genotype info available)"""
        if self.is_task and sam_utils.is_opto(self.task_data) and not self.is_wildtype:
            return True
        return False

    @cached_property
    def is_opto_control(self) -> bool:
        """Opto during behavior task && wt/wt"""
        if self.is_task and sam_utils.is_opto(self.task_data) and self.is_wildtype:
            return True
        return False

    @property
    def is_production(self) -> bool:
        if (v := getattr(self, "_is_production", None)) is not None:
            return v
        return True

    @property
    def is_injection_perturbation(self) -> bool:
        if (v := getattr(self, "_is_injection_perturbation", None)) is not None:
            return v
        return False

    @property
    def is_injection_control(self) -> bool:
        if (v := getattr(self, "_is_injection_control", None)) is not None:
            return v
        return False

    @property
    def is_naive(self) -> bool:
        if (v := getattr(self, "_is_naive", None)) is not None:
            return v
        if self.is_templeton:
            logger.warning(
                f"{self.id} is a Templeton session: returning is_naive = False, but we don't currently track this"
            )
            return False
        if self.info is None:
            return True
        if not self.info.training_info:
            return True
        return self.info.behavior_day == 1

    @property
    def is_stage_5_passed(self) -> bool:
        """Before this session, had the subject passed stage 5 (two sessions meeting crossmodal
        dprime threshold)?"""
        subject_id = str(self.id.subject)
        if self.is_templeton:
            logger.warning(
                f"{self.id} is a Templeton session: returning is_stage_5_passed = False, but we don't currently track this"
            )
            return False
        for path in npc_lims.get_training_spreadsheet_paths():
            try:
                with npc_io.from_pathlike(path).open("rb") as f:
                    df = pd.read_excel(f, subject_id)
            except ValueError:  # mouse not in this spreadsheet
                continue
            else:
                break
        else:
            logger.warning(
                f"Could not find {subject_id} in training spreadsheets (and not a known Templeton session) - returning is_stage_5_passed = False, but this may be incorrect"
            )
            return False
        if df.empty:
            return False
        return np.isnan(
            DynamicRoutingAnalysisUtils.getSessionsToPass(
                mouseId=int(subject_id),
                df=df,
                sessions=np.where(
                    [
                        (
                            str(start_time).split(" ")[0]
                            < self.session_start_time.strftime("%Y-%m-%d")
                        )
                        and str(task_version).startswith("stage 5")
                        for start_time, task_version in df[
                            ["start time", "task version"]
                        ].values
                    ]
                )[0],
                stage=5,
            )
        )

    @property
    def is_first_block_aud(self) -> bool:
        if not self.is_task:
            raise AttributeError(f"{self.id} is not a session with behavior task")
        return "sound" in self.sam.blockStimRewarded[0]

    @property
    def is_first_block_vis(self) -> bool:
        if not self.is_task:
            raise AttributeError(f"{self.id} is not a session with behavior task")
        return "vis" in self.sam.blockStimRewarded[0]

    @property
    def is_context_naive(self) -> bool:
        if (v := getattr(self, "_is_context_naive", None)) is not None:
            return v
        return self.is_templeton

    @property
    def is_late_autorewards(self) -> bool:
        if not self.is_task:
            raise AttributeError(f"{self.id} is not a session with behavior task")
        return self.sam.autoRewardOnsetFrame == 60

    @property
    def is_engaged(self) -> bool:
        """4 or more blocks with at least 10 contingent rewards."""
        if not self.is_task or self.is_excluded_nwb_container("performance"):
            return False
        perf = pl.DataFrame(self.performance[:])
        return int((perf["n_contingent_rewards"] >= 10).sum()) >= 4

    @property
    def is_good_behavior(self) -> bool:
        """2 or more blocks of each modality (vis and aud) where cross_modality_dprime >= 1.0,
        n_trials >= 10, and n_contingent_rewards >= 10.
        For Templeton sessions: 4 or more blocks of either modality meeting the same criteria.
        """
        if not self.is_task or self.is_excluded_nwb_container("performance"):
            return False
        perf = pl.DataFrame(self.performance[:])
        qualified = perf.filter(
            (pl.col("cross_modality_dprime") >= 1.0)
            & (pl.col("n_trials") >= 10)
            & (pl.col("n_contingent_rewards") >= 10)
        )
        if self.is_templeton:
            return qualified.height >= 4
        n_vis = qualified.filter(pl.col("rewarded_modality") == "vis").height
        n_aud = qualified.filter(
            pl.col("rewarded_modality").is_in(["aud", "sound"])
        ).height
        return n_vis >= 2 and n_aud >= 2

    @property
    def is_bad_behavior(self) -> bool:
        """Engaged (4+ blocks with 10+ contingent rewards) but not meeting good behavior criteria."""
        if not self.is_task:
            return False
        return self.is_engaged and not self.is_good_behavior

    @property
    def is_templeton(self) -> bool:
        if (v := getattr(self, "_is_templeton", None)) is not None:
            return v
        if self.info is not None:
            return self.info.is_templeton
        if self.is_task and self.task_version is not None:
            return bool("templeton" in self.task_version)
        raise NotImplementedError(
            "Not enough information to tell if this is a Templeton session"
        )

    @cached_property
    def is_photodiode(self) -> bool:
        """Do frame times from sync use photodiode info for the task data?

        - in cases where diode signal is unreliable, we use vsync + constant
          monitor lag to estimate frame times
        """
        if not self.is_sync:
            raise AttributeError(f"{self.id} is not a session with sync data")
        if not self.is_task:
            raise AttributeError(
                f"{self.id} is not a session with behavior task (with usable frame times)"
            )
        task_display_times = next(
            v
            for k, v in self._stim_display_times.items()
            if self.task_stim_name in k and not isinstance(v, Exception)
        )
        return task_display_times.is_photodiode

    # helper properties -------------------------------------------------------- #

    @cached_property
    def _raw_upload_metadata_json_paths(self) -> tuple[upath.UPath, ...]:
        return tuple(
            file
            for file in npc_lims.get_raw_data_root(self.id).iterdir()
            if file.suffix == ".json"
        )

    @cached_property
    def sorting_vis(self) -> dict[str, dict | str]:
        """To open links:
        import webbrowser
        webbrowser.open(_)
        """
        if not self.is_ephys:
            raise AttributeError(f"{self.id} is not an ephys session")
        if not self.is_sorted:
            raise AttributeError(f"{self.id} has not been sorted")
        path = next(
            p for p in self.sorted_data_paths if p.name == "visualization_output.json"
        )
        return json.loads(path.read_text())

    @cached_property
    def _subject_aind_metadata(self) -> dict[str, Any]:
        try:
            file = next(
                f
                for f in self._raw_upload_metadata_json_paths
                if f.name == "subject.json"
            )
        except StopIteration as exc:
            raise FileNotFoundError(
                f"Could not find subject.json for {self.id} in {self._raw_upload_metadata_json_paths}"
            ) from exc
        return json.loads(file.read_text())

    @cached_property
    def _subject_training_sheet_metadata(self) -> dict[str, Any]:
        with contextlib.suppress(KeyError):
            return npc_lims.get_subjects_from_training_db()[self.id.subject]
        with contextlib.suppress(KeyError):
            return npc_lims.get_subjects_from_training_db(nsb=True)[self.id.subject]
        raise KeyError(
            f"Could not find {self.id.subject} in training sheets (NSB & non-NSB)"
        )

    def get_subject_from_training_sheet(self) -> pynwb.file.Subject:
        metadata = self._subject_training_sheet_metadata
        assert metadata["mouse_id"] == self.id.subject
        dob = utils.get_aware_dt(metadata["birthdate"])

        return pynwb.file.Subject(
            subject_id=metadata["mouse_id"],
            species="Mus musculus",
            sex=metadata["sex"][0].upper(),
            date_of_birth=dob,
            genotype=metadata["genotype"],
            description=None,
            age=f"P{(self.session_start_time - dob).days}D",
        )

    def get_subject_from_aind_metadata(self) -> pynwb.file.Subject:
        metadata = self._subject_aind_metadata
        assert metadata["subject_id"] == self.id.subject
        dob = utils.get_aware_dt(metadata["date_of_birth"])

        strain = metadata["background_strain"]
        if strain is None:
            strain = metadata.get("breeding_group", None)
        if strain is None:
            breeding_info = metadata.get("breeding_info", None) or {}
            with contextlib.suppress(KeyError):
                strain = breeding_info.get("breeding_group", None)

        return pynwb.file.Subject(
            subject_id=metadata["subject_id"],
            species="Mus musculus",
            sex=metadata["sex"][0].upper(),
            date_of_birth=dob,
            genotype=metadata["genotype"],
            description=None,
            strain=strain,
            age=f"P{(self.session_start_time - dob).days}D",
        )

    @property
    def stim_names(self) -> tuple[str, ...]:
        """Currently assumes TaskControl hdf5 files"""
        return tuple(
            name.split("_")[0]
            for name in sorted(
                [p.name for p in self.stim_paths], key=npc_session.DatetimeRecord
            )
        )

    @property
    def root_path(self) -> upath.UPath | None:
        """Assigned on init if session_or_path is a pathlike object.
        May also be assigned later when looking for raw data if Code Ocean upload is missing.
        """
        if (v := getattr(self, "_root_path", None)) is not None:
            return v
        self._root_path = None
        if self.info is not None and not self.info.is_uploaded:
            for path in (self.info.cloud_path, self.info.allen_path):
                if path is not None and path.exists():
                    self._root_path = path
                    break
        return self._root_path

    def get_raw_data_paths_from_root(
        self, root: upath.UPath | None = None
    ) -> tuple[upath.UPath, ...]:
        root = root or self.root_path
        if root is None:
            raise ValueError(f"{self.id} does not have a local root_path assigned yet")
        if root.is_file():
            return (root,)
        ephys_paths = itertools.chain(
            root.glob("Record Node *"),
            root.glob("*/Record Node *"),
        )
        root_level_paths = tuple(p for p in root.iterdir() if p.is_file())
        return root_level_paths + tuple(set(ephys_paths))

    def get_task_hdf5_from_s3_repo(self) -> upath.UPath:
        try:
            return next(
                file.path
                for file in npc_lims.get_hdf5_stim_files_from_s3(self.id)
                if self.task_stim_name in file.path.stem
            )
        except StopIteration:
            raise FileNotFoundError(
                f"Could not find file in {npc_lims.DR_DATA_REPO} for {self.id}"
            ) from None

    @cached_property
    def newscale_log_path(self) -> upath.UPath:
        if not self.is_ephys:
            raise AttributeError(
                f"{self.id} is not an ephys session: no NewScale logs available"
            )
        p = tuple(
            p
            for p in self.raw_data_paths
            if p.suffix == ".csv"
            and any(v in p.stem for v in ("log", "motor-locs", "motor_locs"))
        )
        if not p:
            raise FileNotFoundError("Cannot find .csv with motor locs")
        if len(p) > 1:
            raise ValueError(f"Multiple NewScale log files found: {p}")
        return p[0]

    @cached_property
    def _manipulator_positions(self) -> pynwb.core.DynamicTable:
        if not self.is_ephys:
            raise AttributeError(
                f"{self.id} is not an ephys session: no manipulator coords available"
            )
        start_of_np3_logging = datetime.date(2023, 1, 30)
        if self.id.date.dt < start_of_np3_logging:
            raise AttributeError(
                f"{self.id} is an ephys session, but no NewScale log file available"
            ) from None

        try:
            _ = self.newscale_log_path
        except FileNotFoundError as exc:
            raise AttributeError(
                f"{self.id} has no log.csv file to get manipulator coordinates"
            ) from exc
        try:
            df = npc_ephys.get_newscale_coordinates(
                self.newscale_log_path,
                f"{self.id.date}_{self.ephys_settings_xml_data.start_time.isoformat()}",
            )
        except IndexError as exc:
            raise AttributeError(
                f"{self.id} has a log.csv file, but does not contain info for the session date (file may be empty)"
            ) from exc
        df = df.drop(columns="last_movement_dt")
        t = pynwb.core.DynamicTable(
            name="manipulator_positions",
            description="nominal positions of the motorized stages on each probe's manipulator assembly at the time of ecephys recording",
        )
        colnames = {
            "electrode_group_name": "name of probe mounted on the manipulator",
            "device_name": "serial number of NewScale device",
            "last_movement_time": "time of last movement of the manipulator, in seconds, relative to `session_start_time`; should always be negative: manipulators do not move after recording starts; value includes at least 15 min for probe to settle before recording",
            "x": "horizontal position in microns (direction of axis varies)",
            "y": "horizontal position in microns (direction of axis varies)",
            "z": "vertical position in microns (+z is inferior, 0 is fully retracted)",
        }
        for name, description in colnames.items():
            t.add_column(name=name, description=description)
        for _, row in df.iterrows():
            t.add_row(data=dict(row))
        return t

    @cached_property
    def raw_data_paths(self) -> tuple[upath.UPath, ...]:
        def _filter(paths: tuple[upath.UPath, ...]) -> tuple[upath.UPath, ...]:
            return tuple(
                p
                for p in paths
                if not any(e in p.as_posix() for e in self.excluded_stim_file_names)
            )

        if self.root_path:
            return _filter(self.get_raw_data_paths_from_root())
        with contextlib.suppress(FileNotFoundError, ValueError):
            return _filter(npc_lims.get_raw_data_paths_from_s3(self.id))
        if (
            getattr(self, "_is_task", None) is not False
        ):  # using regular version will cause infinite recursion
            with contextlib.suppress(StopIteration):
                if stim_files := npc_lims.get_hdf5_stim_files_from_s3(self.id):
                    self._root_path = stim_files[0].path.parent
                    logger.warning(
                        f"Using {self._root_path} as root path for {self.id}"
                    )
                    return _filter(self.get_raw_data_paths_from_root())
        raise ValueError(
            f"{self.id} is either an ephys session with no Code Ocean upload, or a behavior session with no data in the synced s3 repo {npc_lims.DR_DATA_REPO}"
        )

    @cached_property
    def sorted_data_asset_id(self) -> str | None:
        return getattr(self, "_sorted_data_asset_id", None)

    @cached_property
    def sorted_data(self) -> npc_ephys.SpikeInterfaceKS25Data:
        return npc_ephys.SpikeInterfaceKS25Data(
            self.id,
            self.sorted_data_paths[0].parent,
        )

    @cached_property
    def sorted_data_paths(self) -> tuple[upath.UPath, ...]:
        if not self.is_ephys:
            raise ValueError(f"{self.id} is not a session with ephys")
        return npc_lims.get_sorted_data_paths_from_s3(
            self.id, self.sorted_data_asset_id
        )

    @cached_property
    def sync_path(self) -> upath.UPath:
        if path := getattr(self, "_sync_path", None):
            return path
        if not self.is_sync:
            raise ValueError(f"{self.id} is not a session with sync data")
        paths = self.get_sync_paths()
        if not len(paths) == 1:
            logger.warning(
                f"Expected 1 sync file, found {len(paths)}. Using the largest: {paths}"
            )
            paths = (sorted(paths, key=lambda p: p.stat().st_size, reverse=True)[0],)
        self._sync_path = paths[0]
        return self._sync_path

    def get_sync_paths(self) -> tuple[upath.UPath, ...]:
        return tuple(
            p
            for p in self.raw_data_paths
            if p.suffix == ".sync"
            or (
                p.suffix in (".h5",)
                and p.stem.startswith(f"{self.id.date.replace('-', '')}T")
            )
        )

    @cached_property
    def raw_data_asset_id(self) -> str:
        if not self.is_ephys:
            raise ValueError(
                f"{self.id} currently only ephys sessions have raw data assets"
            )
        return npc_lims.get_session_raw_data_asset(self.id)["id"]

    @cached_property
    def _raw_sync_data(self) -> npc_sync.SyncDataset:
        """The sync file as recorded, including any replayed (copied) buffers, on the
        recorded sample clock: only for metadata and building the patch. Use `sync_data`
        for events (true clock, see `npc_sessions.timing`)."""
        return npc_sync.SyncDataset(self.sync_path, on_invalid="ignore")

    @cached_property
    def sync_patch(self) -> npc_sync.SyncPatch | None:
        """Corrections to the sync file: photodiode phantom flicker and glitches removed (every
        session), the file's timebase (dropped and replayed acquisition buffers), and
        reconstructed/unknown edges inside the intervals whose data was lost (if any). See
        `npc_sessions.timing`.

        Raises `npc_sessions.timing.UnlocatedSyncDropError` if the file has replayed data
        whose dropped buffers couldn't be located (`timing.check_drops_located`)."""
        from npc_sessions import timing

        recording_dirs = None
        if self.is_ephys and (
            self._raw_sync_data.invalid_intervals
            or self._raw_sync_data.timebase_discontinuities
        ):
            # the NI-DAQ recording of the sound replaces the sync sound line there
            try:
                recording_dirs = self.ephys_recording_dirs
            except Exception as exc:
                logger.warning(
                    f"{self.id}: no ephys recording dirs for the sync patch: {exc!r}"
                )
        patch = timing.get_sync_patch(
            str(self.id),
            self._raw_sync_data,
            self.stim_paths,
            ephys_recording_dirs=recording_dirs,
        )
        # replayed runs whose drops weren't located (< 2 cameras): data before the run may be
        # displaced with nothing to detect it, so the session fails
        timing.check_drops_located(patch, str(self.id))
        return patch

    @cached_property
    def sync_data(self) -> npc_sync.SyncDataset:
        """Sync data with the session's `sync_patch` applied, on the true clock (the
        patch's timebase): edge queries return measured edges, plus reconstructed edges
        inside the intervals lost to dropped acquisition buffers; lines that can't be
        reconstructed return nothing there (see `get_unknown_intervals`)."""
        return npc_sync.SyncDataset(
            self._raw_sync_data, patch=self.sync_patch, on_invalid="raise"
        )

    @cached_property
    def sync_timing_report(self) -> pd.DataFrame:
        """One row per vsync block: matched stim, status (clean / patched / rejected), reason,
        patch gate values. See `npc_sessions.timing.get_block_report`."""
        from npc_sessions import timing

        display = tuple(
            v for v in self._stim_display_times.values() if not isinstance(v, Exception)
        )
        errors = {
            k: v
            for k, v in self._stim_display_times.items()
            if isinstance(v, Exception)
        }
        by_block = {d.block_index: d for d in display}
        blocks = npc_sync.SyncDataset(
            self.sync_data, on_invalid="ignore"
        ).vsync_times_in_blocks
        return timing.get_block_report(
            self.sync_data,
            self.stim_paths,
            display_times=[
                by_block.get(
                    i,
                    npc_stim.BlockDisplayTimes(
                        i,
                        None,
                        b,
                        None,
                        "unavailable",
                        reason="no display times for block",
                    ),
                )
                for i, b in enumerate(blocks)
            ],
            display_time_errors=errors,
        )

    @property
    def stim_path_root(self) -> upath.UPath:
        return npc_lims.DR_DATA_REPO / str(self.id.subject)

    @cached_property
    def stim_paths(self) -> tuple[upath.UPath, ...]:
        """Stim files used for the session. Stim files recorded during the session that
        aren't used are in `excluded_stim_paths`, with the reason."""
        return self._stim_paths_and_exclusions[0]

    @property
    def excluded_stim_paths(self) -> dict[upath.UPath, str]:
        """{stim file: reason} for stim files that started during the session's sync
        recording but aren't used (not in `stim_paths`): named in
        `excluded_stim_file_names`, cut short by the end of the sync recording, or an extra
        task file. They get an invalid row in `epochs` and an entry in `stim_validity`.

        Not included, as they aren't part of the recorded session: stim files of the same
        subject and day that started before the sync recording started or after it stopped,
        and, without sync (no common clock), any stim file other than the one task file
        used."""
        return self._stim_paths_and_exclusions[1]

    @cached_property
    def _stim_paths_and_exclusions(
        self,
    ) -> tuple[tuple[upath.UPath, ...], dict[upath.UPath, str]]:
        def get_exclusion(p: upath.UPath) -> str | None:
            """None: stim file is used. '': not a stim file of this session. Otherwise the
            reason a stim file recorded during the session isn't used."""
            if not utils.is_stim_file(
                p, subject_spec=self.id.subject, date_spec=self.id.date
            ):
                return ""
            is_excluded_name = any(
                e in p.as_posix() for e in self.excluded_stim_file_names
            )
            if not self.is_sync:
                if self.task_stim_name not in p.stem or is_excluded_name:
                    return ""  # only analyse the task stim file if we have no sync data
                return None
            dt = npc_session.DatetimeRecord(p.stem).dt
            if (
                dt < self._raw_sync_data.start_time
                or dt
                > self._raw_sync_data.stop_time  # this check first can save opening file
            ):
                return ""
            if is_excluded_name:
                return (
                    "stim file excluded by name (`excluded_stim_file_names`: files known "
                    "to be unusable, from the class or the session's config)"
                )
            if (
                dt + datetime.timedelta(seconds=npc_stim.get_stim_duration(p))
                > self._raw_sync_data.stop_time
            ):
                return "the sync recording stopped before the stim ended"
            return None

        # look for stim files in raw data folder, then in stim file repo if none
        # are found. Rationale is that raw data folder may have curated set,
        # with some unwanted stim files removed
        stim_paths: list[upath.UPath] = []
        excluded: dict[upath.UPath, str] = {}
        is_from_raw_data = True
        for raw_data_paths in (self.raw_data_paths, self.stim_path_root.iterdir()):
            exclusions = {p: get_exclusion(p) for p in raw_data_paths}
            stim_paths = [p for p, reason in exclusions.items() if reason is None]
            excluded = {p: reason for p, reason in exclusions.items() if reason}
            if stim_paths:
                break
            is_from_raw_data = False
        if not stim_paths:
            raise FileNotFoundError(
                f"Could not find stim files for {self.id} in raw data paths or {self.stim_path_root}"
            )
        if is_from_raw_data and self.is_sync:
            # stim files that started during the sync recording, but were left out of (or
            # removed from) the session's raw data: not used, but part of the record
            names = {p.name for p in (*stim_paths, *excluded)}
            try:
                for p in self.stim_path_root.iterdir():
                    if p.name in names:
                        continue
                    try:
                        reason = get_exclusion(p)
                    except Exception as exc:
                        reason = f"stim file can't be read ({exc!r})"
                    if reason == "":
                        continue
                    excluded[p] = (
                        "stim file isn't in the session's raw data (only in the stim file "
                        "repository): removed from the session, or not uploaded with it"
                        + (f"; {reason}" if reason else "")
                    )
            except Exception as exc:
                logger.warning(
                    f"{self.id}: could not list {self.stim_path_root} for stim files "
                    f"missing from the raw data: {exc!r}"
                )
        if len(tasks := [p for p in stim_paths if self.task_stim_name in p.stem]) > 1:
            # ensure only one task file (e.g. 676909_2023-11-09 has two)
            logger.warning(
                f"{self.id} has multiple {self.task_stim_name} stim files. Only the largest will be used."
            )
            if stim_paths[0].protocol == "s3":
                _size = lambda p: p.stat()["size"]
            else:
                _size = lambda p: p.stat().st_size
            tasks = sorted(tasks, key=_size, reverse=True)
            for extra_task in tasks[1:]:
                stim_paths.remove(extra_task)
                if not self.is_sync:
                    continue  # no common clock: not part of this session's record
                excluded[extra_task] = (
                    f"more than one {self.task_stim_name} stim file in the session: "
                    f"only the largest is used ({tasks[0].stem})"
                )
        return tuple(stim_paths), excluded

    @cached_property
    def rig(self) -> str:
        add_period = False  # sam's h5 files store "NP3" and "BEH.E"

        # sam probably relies on this format, but we might want to convert
        # to "NP.3" format at some point
        def _format(rig: str) -> str:
            if add_period and rig.startswith("NP") and rig[2] != ".":
                rig = ".".join(rig.split("NP"))
            return rig

        if (v := getattr(self, "_rig", None)) is not None:
            return _format(v)
        try:
            stim_names = tuple(self.stim_data.keys())
        except FileNotFoundError:
            stim_names = ()
        stim_names_task_first = (
            *(name for name in stim_names if self.task_stim_name in name),
            *(name for name in stim_names if self.task_stim_name not in name),
        )
        for stim_name in stim_names_task_first:
            hdf5 = self.stim_data[stim_name]
            if rigName := hdf5.get("rigName", None):
                rig: str = rigName.asstr()[()]
                return _format(rig)
        if self.is_ephys:
            return _format(
                {
                    "W10DT713842": "NP0",
                    "W10DT713843": "NP1",
                    "W10DT713844": "NP2",
                    "W10DTM714205": "NP3",
                    "W10DT05516": "NP3",
                    "DT703654": "NP2",
                }[self.ephys_settings_xml_data.hostname.upper()]
            )
        raise AttributeError(
            f"Could not find rigName for {self.id} in stim files or ephys files"
        )

    @property
    def sam(self) -> DynamicRoutingAnalysisUtils.DynRoutData:
        if getattr(self, "_sam", None) is None:
            self._sam = sam_utils.get_sam(self.task_data)
        return self._sam

    @property
    def task_path(self) -> upath.UPath:
        return next(
            path for path in self.stim_paths if self.task_stim_name in path.stem
        )

    @property
    def task_data(self) -> h5py.File:
        # don't check if self.is_task here, as this is used to determine that!
        # (only a task stim file with usable frame times counts: without, `is_task` is False,
        # so there is no trials/performance table and nothing derived from them)
        return self.stim_data[
            next(
                k
                for k in self.stim_data_without_timing_issues
                if self.task_stim_name in k
            )
        ]

    @property
    def task_version(self) -> str | None:
        return self.sam.taskVersion if isinstance(self.sam.taskVersion, str) else None

    @cached_property
    def stim_data(self) -> npc_io.LazyDict[str, h5py.File]:
        def h5_dataset(path: upath.UPath) -> h5py.File:
            return h5py.File(io.BytesIO(path.read_bytes()), "r")

        return npc_io.LazyDict(
            (path.stem, (h5_dataset, (path,), {})) for path in self.stim_paths
        )

    @cached_property
    def stim_data_without_timing_issues(
        self,
    ) -> dict[str, h5py.File] | npc_io.LazyDict[str, h5py.File]:
        """Checks stim files against sync (if available) and uses only those that have confirmed matches in number of vsyncs and order within the experiment"""
        if not self.is_sync:
            return self.stim_data
        return {
            k: v
            for k, v in self.stim_data.items()
            if not isinstance(self._stim_frame_times[k], Exception)
        }

    @cached_property
    def mvr(self) -> npc_mvr.MVRDataset:
        session_dir = self.root_path or self.stim_paths[0].parent
        sync = self.sync_data if self.is_sync else None
        task_data = (
            self.task_data if self.is_task else None
        )  # only needed for behavor box
        if not sync and not any(p.suffix == ".mp4" for p in self.raw_data_paths):
            # behavior session
            session_dir = upath.UPath(
                f"s3://aind-scratch-data/dynamic-routing/behaviorvideos/{self.id.subject}"
            )
        mvr = npc_mvr.MVRDataset(
            session_dir,
            sync_path=sync,
            video_name_filter=self.id.date.replace("-", ""),
            task_data_or_path=task_data,
        )
        if sync is not None:
            # exclude cameras whose frame times disagree with the camera's own record of
            # the lick sensor (must happen before `video_paths`/`frame_times` are cached)
            excluded = mvr.excluded_cameras
            for camera_name, check in self._camera_input_checks(mvr).items():
                if check.status == "fail" and camera_name not in excluded:
                    reason = f"frame times disagree with CameraInput lick record: {check.reason}"
                    logger.warning(
                        f"{self.id} excluding {camera_name} camera: {reason}"
                    )
                    excluded[camera_name] = reason  # type: ignore[index]
        return mvr

    def _camera_input_checks(
        self, mvr: npc_mvr.MVRDataset | None = None
    ) -> dict[str, video_validation.CameraInputCheck]:
        """Per camera: frame times vs the lick sensor as latched by the camera itself
        (MVR `CameraInput`, behavior camera from 2024). Cameras without a CameraInput
        record are 'untestable'. See `npc_sessions.video_validation`."""
        if mvr is None:
            mvr = self.mvr
        if not self.is_sync:
            return {}
        try:
            lick_onsets = self.sync_data.get_rising_edges(
                "lick_sensor", units="seconds"
            )
        except (IndexError, KeyError, ValueError):
            lick_onsets = np.array([])
        checks: dict[str, video_validation.CameraInputCheck] = {}
        for camera_name in mvr.all_video_paths:
            try:
                info = mvr.info_data[camera_name]
                frame_times = mvr.camera_frame_times[
                    camera_name
                ].corrected_frame_times()
            except (KeyError, AssertionError) as exc:
                checks[camera_name] = video_validation.CameraInputCheck(
                    "untestable", f"no frame times or info json: {exc!r}"
                )
                continue
            checks[camera_name] = video_validation.check_frame_times_with_camera_input(
                frame_times, info, lick_onsets
            )
        return checks

    @cached_property
    def camera_input_checks(self) -> dict[str, video_validation.CameraInputCheck]:
        """Results of validating each camera's frame times against its CameraInput lick
        record (failing cameras are in `mvr.excluded_cameras`)."""
        return self._camera_input_checks()

    @property
    def video_paths(self) -> tuple[upath.UPath, ...]:
        """Deprecated: use self.mvr instead. Kept for backwards compatibility."""
        return tuple(self.mvr.video_paths.values())

    @cached_property
    def video_data(self) -> npc_io.LazyDict[str, cv2.VideoCapture]:
        """Deprecated: use self.mvr instead. Kept for backwards compatibility."""
        return npc_io.LazyDict(
            (path.stem, (npc_mvr.get_video_data, (path,), {}))
            for path in self.video_paths
        )

    @property
    def video_info_paths(self) -> tuple[upath.UPath, ...]:
        """Deprecated: use self.mvr instead. Kept for backwards compatibility."""
        return npc_mvr.get_video_info_file_paths(*self.raw_data_paths)

    @cached_property
    def video_info_data(self) -> npc_io.LazyDict[str, npc_mvr.MVRInfoData]:
        """Deprecated: use self.mvr instead. Kept for backwards compatibility."""
        return npc_io.LazyDict(
            (
                npc_mvr.get_camera_name(path.stem),
                (npc_mvr.get_video_info_data, (path,), {}),
            )
            for path in self.video_info_paths
        )

    @cached_property
    def _stim_display_times(
        self,
    ) -> dict[str, Exception | npc_stim.BlockDisplayTimes]:
        """Display times with provenance (`source`, matched sync block) for all stims, or
        Exceptions.

        Every stim (not just the task) falls back to vsync + `npc_stim.CONSTANT_MONITOR_LAG`
        (`source='constant_lag'`) where the photodiode can't be used, as npc_sync <= 0.1.x
        (npc_sessions <= 0.0.274) always did: without it, one bad photodiode block removes
        the stim's epoch and intervals table (the whole trials table, for the task), although
        most of their columns don't use display times, and constant lag is within ~5 ms of
        the photodiode (block median latencies 27.2-32.5 ms across 1,899 blocks). The source
        is recorded in the epochs table (`display_time_source`, tag 'no_photodiode') and in
        `sync_timing_report`. Stims whose block overlaps a replayed sync interval that
        couldn't be reconstructed still get no display times."""
        display_times = npc_stim.get_stim_display_times(
            *self.stim_paths,  # no longer using cached data
            sync=self.sync_data,
            fallback="constant_lag",
        )
        return {npc_io.from_pathlike(k).stem: v for k, v in display_times.items()}

    @property
    def stim_frame_time_sources(self) -> dict[str, npt.NDArray[np.int8]]:
        """Per-frame timing source for each stim with frame times: 0 = measured, 1 =
        interpolated inside a replayed sync interval (see `sync_patch`), 2 = vsync + constant
        lag in a photodiode block (the frame's diode flip was misassigned), 3 = ambiguous: an
        unmeasured frame between diode flips in a box-N block, placed from a vsync that may be a
        refresh or more late (see `npc_stim.BlockDisplayTimes.frame_source`)."""
        return {
            k: (
                np.zeros(len(v.display_times), dtype=np.int8)
                if v.frame_source is None
                else v.frame_source
            )
            for k, v in self._stim_display_times.items()
            if not isinstance(v, Exception) and v.display_times is not None
        }

    @cached_property
    def stim_validity(self) -> dict[str, qc.StimValidity]:
        """{stim file stem: `npc_sessions.qc.StimValidity`} for every stim file of the
        session, including those that aren't used (`excluded_stim_paths`): whether the stim
        block can be used (`is_valid`), the `reason` if not, and the checks behind it. The
        `epochs` table has one row per entry, with `is_qc_pass` equal to its `is_valid`.

        Decided from the data, not from a list:

        - photodiode display times: valid, no checks (nothing extra is loaded)
        - no frame times on sync (see `_stim_display_times`), or not in `stim_paths`: invalid
        - vsync + constant lag display times (`source='constant_lag'`): valid if the block
          has no visual stims timed by display times (OptoTagging, Spontaneous,
          SpontaneousRewards, LuminanceTest), otherwise (the task, RFMapping) valid only if
          it passes the checks in `npc_sessions.qc.get_stim_validity`. They use the sorted
          spike times, loaded here for such blocks only (not via `units`, which needs
          `trials`). An invalid task block means `is_task` is False; an invalid RFMapping
          block only loses its visual table (`StimValidity.usable_intervals`)
        - the task stim of a session with `is_task=False` (config) is invalid: not checked
        """
        from npc_sessions import qc

        if self.__dict__.get("_is_evaluating_stim_validity"):
            raise RuntimeError(
                f"{self.id}: `stim_validity` needs itself: something used to check "
                "constant-lag display times depends on trials, `is_task` or frame times"
            )
        self.__dict__["_is_evaluating_stim_validity"] = True
        try:
            out: dict[str, qc.StimValidity] = {}
            display_times = (
                self._stim_display_times if self.stim_paths and self.is_sync else {}
            )
            for path in self.stim_paths:
                stim = path.stem
                if (
                    self.task_stim_name in stim
                    and getattr(self, "_is_task", None) is False
                ):
                    out[stim] = qc.StimValidity(
                        stim,
                        False,
                        "task disabled for the session (`is_task=False`, from the "
                        "session's config)",
                        (
                            "no_sync"
                            if not self.is_sync
                            else getattr(
                                display_times.get(stim), "source", "unavailable"
                            )
                        ),
                    )
                elif not self.is_sync:
                    out[stim] = qc.StimValidity(stim, True, "", "no_sync")
                elif (block := display_times.get(stim)) is None:
                    out[stim] = qc.StimValidity(
                        stim,
                        False,
                        "no usable frame times: stim file not matched to sync",
                    )
                elif isinstance(block, Exception):
                    out[stim] = qc.StimValidity(
                        stim, False, f"no usable frame times: {block}"
                    )
                else:
                    out[stim] = qc.get_stim_validity(self, stim, block)
                    if block.source == "constant_lag":
                        logger.log(
                            logging.INFO if out[stim].is_valid else logging.WARNING,
                            f"{self.id} {stim}: {out[stim].summary}",
                        )
            for path, reason in self.excluded_stim_paths.items():
                out[path.stem] = qc.StimValidity(path.stem, False, reason)
            return out
        finally:
            self.__dict__["_is_evaluating_stim_validity"] = False

    @cached_property
    def _stim_frame_times(self) -> dict[str, Exception | npt.NDArray[np.float64]]:
        """Frame times dict for all stims in `stim_paths`, containing time arrays or
        Exceptions: for stims without display times (`_stim_display_times`), and for stims
        with display times that are invalid (`stim_validity`: constant-lag display times that
        failed the checks, or the task with `is_task=False`) - except an invalid RFMapping
        block, which keeps its (constant-lag) display times here: they aren't used for its
        auditory table, the only one made."""
        out: dict[str, Exception | npt.NDArray[np.float64]] = {}
        for path in self.stim_paths:
            k = path.stem
            v = self._stim_display_times.get(k)
            validity = self.stim_validity[k]
            if v is None:
                out[k] = ValueError(validity.reason)
            elif isinstance(v, Exception):
                out[k] = v
            elif not validity.is_valid and not validity.usable_intervals:
                out[k] = ValueError(f"{k} is invalid: {validity.reason}")
            else:
                assert v.display_times is not None
                out[k] = v.display_times
        return out

    @property
    def stim_frame_times(self) -> dict[str, npt.NDArray[np.float64]]:
        """Frame (display) times for the stims that have them.

        Stims without usable frame times are left out (logged once, with the reason; see
        `sync_timing_report` and `stim_validity`): they get no intervals table or trials
        table, and an invalid row in `epochs`. Stims whose photodiode can't be used have
        vsync + constant lag (see `_stim_display_times`), if valid (`stim_validity`).
        """
        out: dict[str, npt.NDArray[np.float64]] = {}
        for k, v in self._stim_frame_times.items():
            if isinstance(v, Exception):
                logged = self.__dict__.setdefault(
                    "_logged_stims_without_frame_times", set()
                )
                if k not in logged:
                    logged.add(k)
                    logger.warning(
                        f"{self.id}: {k} left out (no usable frame times): {v!r}"
                    )
                continue
            out[k] = v
        return out

    @property
    def ephys_record_node_dirs(self) -> tuple[upath.UPath, ...]:
        if getattr(self, "_ephys_record_node_dirs", None) is None:
            all_ = tuple(
                p
                for p in self.raw_data_paths
                if re.match(r"^Record Node [0-9]+$", p.name)
            )
            # if data has been reuploaded and lives in a modality subfolder as
            # well as the root, we want to use the modality subfolder
            modality = tuple(
                p for p in all_ if "/ecephys/ecephys_clipped" in p.as_posix()
            )
            self.ephys_record_node_dirs = modality or all_
        return self._ephys_record_node_dirs

    @ephys_record_node_dirs.setter
    def ephys_record_node_dirs(self, v: Iterable[npc_io.PathLike]) -> None:
        if isinstance(v, str) or not isinstance(v, Iterable):
            v = (v,)
        paths = tuple(npc_io.from_pathlike(path) for path in v)
        assert all("Record Node" in path.name for path in paths)
        self._ephys_record_node_dirs = paths

    @cached_property
    def ephys_recording_dirs(self) -> tuple[upath.UPath, ...]:
        return tuple(
            p
            for record_node in self.ephys_record_node_dirs
            for p in record_node.glob("experiment*/recording*")
        )

    @cached_property
    def ephys_timing_qc(self) -> tuple[npc_ephys.EphysTimingInfo, ...]:
        """Timing on sync for every ephys device in use, each with its own `status` ('pass' or
        'fail'), `reason` and QC metrics - including devices that failed. Use
        `ephys_timing_data` for the devices that can be used."""
        pxi_data = (
            timing
            for timing in npc_ephys.get_ephys_timing_on_pxi(
                self.ephys_recording_dirs,
            )
            if (p := npc_session.extract_probe_letter(timing.device.name))
            is None  # nidaq
            or p in self.probe_letters_to_use
        )
        return tuple(
            npc_ephys.get_ephys_timing_on_sync(
                self.sync_data,
                devices=pxi_data,
            )
        )

    @cached_property
    def ephys_timing_data(self) -> tuple[npc_ephys.EphysTimingInfo, ...]:
        """Timing on sync for ephys devices that passed timing QC. Devices that failed are
        excluded (per device, never per session), with the reason logged and recorded in
        `ephys_timing_exclusions` (also written to the NWB file's `notes`)."""
        for timing in self.ephys_timing_qc:
            if not getattr(timing, "is_valid", True):
                logger.warning(
                    f"{self.id} {timing.device.name} excluded: ephys timing QC failed: {getattr(timing, 'reason', '')}"
                )
        return tuple(t for t in self.ephys_timing_qc if getattr(t, "is_valid", True))

    @property
    def ephys_timing_exclusions(self) -> dict[str, str]:
        """{device name: reason} for ephys devices excluded by timing QC"""
        if not (self.is_ephys and self.is_sync):
            return {}
        return {
            t.device.name: getattr(t, "reason", "")
            for t in self.ephys_timing_qc
            if not getattr(t, "is_valid", True)
        }

    @cached_property
    def drift_map_paths(self) -> tuple[upath.UPath, ...]:
        if npc_ephys.SpikeInterfaceKS25Data(self.id).is_pre_v0_99:
            return tuple(
                next(
                    d for d in self.sorted_data_paths if d.name == "drift_maps"
                ).iterdir()
            )

        return ()  # TODO: think about what to do, issue already open about making drift maps from scratch

    @cached_property
    def ephys_sync_messages_path(self) -> upath.UPath:
        return next(
            p
            for p in itertools.chain(
                *(record_node.iterdir() for record_node in self.ephys_recording_dirs)
            )
            if "sync_messages.txt" == p.name
        )

    @cached_property
    def ephys_nominal_start_time(self) -> datetime.datetime:
        """Start time from sync_messages.txt"""
        software_time_line = self.ephys_sync_messages_path.read_text().split("\n")[0]
        timestamp_value = float(
            software_time_line[software_time_line.index(":") + 2 :].strip()
        )
        timestamp = datetime.datetime.fromtimestamp(timestamp_value / 1e3)
        return timestamp

    @cached_property
    def ephys_structure_oebin_paths(self) -> tuple[upath.UPath, ...]:
        return tuple(
            p
            for p in itertools.chain(
                *(record_node.iterdir() for record_node in self.ephys_recording_dirs)
            )
            if "structure.oebin" == p.name
        )

    @cached_property
    def ephys_structure_oebin_data(
        self,
    ) -> dict[Literal["continuous", "events", "spikes"], list[dict[str, Any]]]:
        return npc_ephys.get_merged_oebin_file(self.ephys_structure_oebin_paths)

    @cached_property
    def ephys_sync_messages_data(
        self,
    ) -> dict[str, dict[Literal["start", "rate"], int]]:
        return npc_ephys.get_sync_messages_data(self.ephys_sync_messages_path)

    @cached_property
    def ephys_experiment_dirs(self) -> tuple[upath.UPath, ...]:
        return tuple(
            p
            for record_node in self.ephys_record_node_dirs
            for p in record_node.glob("experiment*")
        )

    @cached_property
    def ephys_settings_xml_paths(self) -> tuple[upath.UPath, ...]:
        if not self.is_ephys:
            raise ValueError(
                f"{self.id} is not an ephys session (required for settings.xml)"
            )
        paths = [
            next(record_node.glob("settings*.xml"), None)
            for record_node in self.ephys_record_node_dirs
        ]
        return tuple(p for p in paths if p is not None)

    @cached_property
    def ephys_settings_xml_path(self) -> upath.UPath:
        """Single settings.xml path, if applicable"""
        if not self.ephys_settings_xml_paths:
            raise ValueError(
                f"settings.xml not found for {self.id} - check status of raw upload"
            )
        npc_ephys.assert_xml_files_match(*self.ephys_settings_xml_paths)
        return self.ephys_settings_xml_paths[0]

    @cached_property
    def ephys_settings_xml_data(self) -> npc_ephys.SettingsXmlInfo:
        return npc_ephys.get_settings_xml_data(self.ephys_settings_xml_path)

    @property
    def electrode_group_description(self) -> str:
        return f"Neuropixels 1.0 ({1 + self.electrode_channel_idx_offset}:{384 + self.electrode_channel_idx_offset})"

    @property
    def probe_letters_with_surface_channel_recording(
        self,
    ) -> tuple[npc_session.ProbeRecord, ...]:
        try:
            _ = self.surface_recording
        except AttributeError:
            return ()
        return self.surface_recording.probe_letters_to_use

    @property
    def probe_letters_with_sorted_data(self) -> tuple[npc_session.ProbeRecord, ...]:
        if not self.is_sorted:
            return ()
        return self.sorted_data.probes

    @property
    def probe_letters_skipped_by_sorting(self) -> tuple[npc_session.ProbeRecord, ...]:
        if not self.is_sorted:
            return ()
        return tuple(
            npc_session.ProbeRecord(p)
            for p in "ABCDEF"
            if p not in self.sorted_data.probes
        )

    @property
    def probe_letters_to_skip(self) -> tuple[npc_session.ProbeRecord, ...]:
        """Includes probes skipped by sorting"""
        if (v := getattr(self, "_probe_letters_to_skip", None)) is not None:
            probe_letters_to_skip = tuple(
                npc_session.ProbeRecord(letter) for letter in v
            )
        else:
            probe_letters_to_skip = ()
        return probe_letters_to_skip + self.probe_letters_skipped_by_sorting

    def remove_probe_letters_to_skip(
        self, letters: Iterable[str | npc_session.ProbeRecord]
    ) -> tuple[npc_session.ProbeRecord, ...]:
        return tuple(
            npc_session.ProbeRecord(letter)
            for letter in letters
            if npc_session.ProbeRecord(letter) not in self.probe_letters_to_skip
        )

    @cached_property
    def probe_insertions(self) -> dict[str, Any] | None:
        if self.probe_insertion_info:
            return self.probe_insertion_info["probes"]
        return None

    @cached_property
    def probe_insertion_info(self) -> dict[str, Any] | None:
        d = None
        with contextlib.suppress(ValueError):
            return npc_lims.get_probe_insertion_metadata(self.id)
        if d is None:
            path = next(
                (
                    path
                    for path in self.raw_data_paths
                    if path.name == "probe_insertions.json"
                ),
                None,
            )
            if path:
                d = json.loads(path.read_text())["probe_insertions"]
        if d is not None:
            key_to_probe = {}
            for k in d:
                with contextlib.suppress(ValueError):
                    key_to_probe[k] = npc_session.ProbeRecord(k)
            return {
                "probes": {key_to_probe[k]: d[k]["hole"] for k in key_to_probe},
                "notes": {key_to_probe[k]: d[k].get("notes") for k in key_to_probe},
                "implant": d["implant"],
            }
        path = next(
            (path for path in self.raw_data_paths if path.name == "insertions.json"),
            None,
        )
        if path:
            return json.loads(path.read_text())
        return None

    @cached_property
    def probes_inserted(self) -> tuple[str, ...]:
        """('probeA', 'probeB', ...)"""
        return tuple(probe.name for probe in self.probe_letters_to_use)

    @cached_property
    def probe_letters_annotated(self) -> tuple[npc_session.ProbeRecord, ...]:
        if not self.is_annotated:
            return ()
        return tuple(
            npc_session.ProbeRecord(probe)
            for probe in utils.get_electrodes_table(self.id).group_name.unique()
        )

    @cached_property
    def probe_letters_to_use(self) -> tuple[npc_session.ProbeRecord, ...]:
        """('A', 'B', ...)"""
        from_insertion_record = None
        from_annotation = self.remove_probe_letters_to_skip(
            self.probe_letters_annotated
        )
        if self.probe_insertions is not None:
            from_insertion_record = tuple(
                npc_session.ProbeRecord(k)
                for k, v in self.probe_insertions.items()
                if v is not None
            )
            from_insertion_record = self.remove_probe_letters_to_skip(
                from_insertion_record
            )
        if from_annotation and from_insertion_record:
            if set(from_annotation).symmetric_difference(set(from_insertion_record)):
                logger.warning(
                    f"probe_insertions.json and annotation info do not match for {self.id} - using annotation info"
                )
        if from_annotation:
            return from_annotation
        if from_insertion_record:
            return from_insertion_record
        logger.warning(
            f"No probe_insertions.json or annotation info found for {self.id} - defaulting to ABCDEF"
        )
        return self.remove_probe_letters_to_skip("ABCDEF")

    @property
    def implant(self) -> str | None:
        if self.probe_insertion_info is None:
            # TODO get from sharepoint
            return None
        return self.probe_insertion_info["shield"]["name"]

    @cached_property
    def _licks(self) -> pynwb.core.DynamicTable | None:
        """Table with at minimum a `timestamps` columns. If sync is available,
        raw rising/falling edges of the lick sensor are used to get lick duration,
        and we can add an indicator of likely licks below a certain duration threshold.

        If sync isn't available, we only have start frames of licks, so we can't
        filter by duration very accurately.

        Licks on sync don't depend on the task: they're kept without task data
        (`is_task` False), except those reconstructed from the task's lickFrames in
        replayed sync intervals. Without sync, licks come from the task file.
        """
        licks_on_sync: bool = False
        if self.is_sync:
            max_contact = (
                0.5  # must factor-in lick_sensor staying high after end of contact
            )
            # https://www.nature.com/articles/s41586-021-03561-9/figures/1

            try:
                rising = self.sync_data.get_rising_edges("lick_sensor", units="seconds")
                falling = self.sync_data.get_falling_edges(
                    "lick_sensor", units="seconds"
                )
            except IndexError:
                logger.debug(f"No licks on sync line for {self.id}")
            else:
                licks_on_sync = rising.size > 0 and falling.size > 0
            if licks_on_sync:
                from npc_sessions import timing

                # the sync patch keeps the line alternating across replayed intervals
                # (synthetic edges where needed); pair explicitly anyway, so an unexpected
                # missing edge only affects one lick
                rising_source = self.sync_data.get_edge_sources("lick_sensor", "rising")
                falling_source = self.sync_data.get_edge_sources(
                    "lick_sensor", "falling"
                )
                ri, fi = timing.pair_edge_indices(rising, falling)
                n_unpaired = len(rising) - len(ri)
                if (
                    n_unpaired > 1
                ):  # one can be a lick in progress at the end of the file
                    logger.warning(
                        f"{self.id}: {n_unpaired} lick sensor rising edges have no falling edge"
                    )
                rising, falling = rising[ri], falling[fi]
                is_interpolated_onset = rising_source[ri] != npc_sync.patch.MEASURED
                is_interpolated_edge = is_interpolated_onset | (
                    falling_source[fi] != npc_sync.patch.MEASURED
                )
                licks_on_sync = rising.size > 0
            if licks_on_sync:
                # durations involving a synthetic edge aren't measured
                lick_duration = np.where(is_interpolated_edge, np.nan, falling - rising)
                is_likely_lick = (lick_duration <= max_contact) | np.isnan(
                    lick_duration
                )

                # # remove licks that aren't part of a sequence of licks at at least ~3 Hz
                # max_interval = 0.5
                # for i, (r, f) in enumerate(rising_falling):
                #     prev_end = rising_falling[i-1, 1] if i > 0 else None
                #     next_start = rising_falling[i+1, 0] if i < len(rising_falling) - 1 else None
                #     if (
                #         (prev_end is None or r - prev_end > max_interval)
                #         and
                #         (next_start is None or next_start - f > max_interval)
                #     ):
                #         is_likely_lick[i] = False
        has_precise_timing = self.is_sync and licks_on_sync
        if not has_precise_timing and not self.is_task:
            return None  # licks would come from the task file
        column_descriptions = {
            "timestamps": "time of lick sensor event onset, in seconds relative to session start time",
        }
        if has_precise_timing:
            column_descriptions["is_likely_lick"] = (
                f"boolean flag indicating whether lick sensor event duration is <={max_contact}, making it likely to be a true lick"
                " (True where duration is unknown, e.g. licks reconstructed from the task's lickFrames, which the task registered as licks)"
            )
            column_descriptions["duration"] = (
                "duration of each lick sensor event, in seconds (NaN where either edge was reconstructed rather than measured, e.g. "
                "where `timing_source` is 'stim_frame', or for a lick in progress at the bound of a replayed sync interval)"
            )
            column_descriptions["timing_source"] = (
                "'sync': lick sensor edge on sync; 'stim_frame': inside a replayed sync interval (events on the lick line not recorded), "
                "reconstructed from the task's lickFrames at the midpoint of the frame interval before the frame's input read (error within +-1/2 frame)"
            )
            df = pd.DataFrame(
                dict(
                    timestamps=rising,
                    duration=lick_duration,
                    is_likely_lick=is_likely_lick,
                    timing_source=np.where(is_interpolated_onset, "stim_frame", "sync"),
                )
            )
            if self.sync_data.get_unknown_intervals("lick_sensor") and not self.is_task:
                logger.warning(
                    f"{self.id}: licks in replayed sync intervals not reconstructed: no task data "
                    f"({self.task_exclusion_reason or 'no task'})"
                )
            elif self.sync_data.get_unknown_intervals("lick_sensor"):
                from npc_sessions import timing

                reconstructed = timing.get_reconstructed_lick_times(
                    self.sync_data, self.task_path
                )
                df = (
                    pd.concat(
                        [
                            df,
                            pd.DataFrame(
                                dict(
                                    timestamps=reconstructed,
                                    duration=np.nan,
                                    is_likely_lick=True,
                                    timing_source="stim_frame",
                                )
                            ),
                        ]
                    )
                    .sort_values("timestamps")
                    .reset_index(drop=True)
                )
        else:
            df = pd.DataFrame(dict(timestamps=self.sam.lickTimes))
        licks = _dynamic_table_from_dataframe(
            name="licks",
            table_description="times at which the subject made contact with a combined lick sensor + water spout: putatively the starts of licks, but may include other events such as grooming",
            df=df,
            column_descriptions=column_descriptions,
        )
        return licks

    @cached_property
    def _running_speed(self) -> pynwb.TimeSeries:
        name = "running_speed"
        description = (
            "linear forward running speed on a rotating disk, low-pass filtered "
            f"at {npc_stim.RUNNING_LOWPASS_FILTER_HZ} Hz with a 3rd order Butterworth filter"
        )
        unit = npc_stim.RUNNING_SPEED_UNITS
        # comments = f'Assumes mouse runs at `radius = {npc_stim.RUNNING_DISK_RADIUS}
        # {npc_stim.RUNNING_SPEED_UNITS.split("/")[0]}` on disk.'
        stim_paths = []
        for stim_name in self.stim_data_without_timing_issues:
            stim_paths.append(next(p for p in self.stim_paths if p.stem == stim_name))
        data, timestamps = npc_stim.get_running_speed_from_stim_files(
            *stim_paths,
            sync=self.sync_data if self.is_sync else None,
            filt=npc_stim.lowpass_filter,
        )
        return pynwb.TimeSeries(
            name=name,
            description=description,
            data=data,
            timestamps=timestamps,
            unit=unit,
        )

    def get_all_spike_histogram(
        self, electrode_group_name: str | npc_session.ProbeRecord
    ) -> pynwb.TimeSeries:
        probe = npc_session.ProbeRecord(electrode_group_name)
        units: pd.DataFrame = (
            self.units[:]
            .query("is_qc_pass")
            .query("electrode_group_name == @electrode_group_name")
        )
        units_description = "all good units"
        if units.empty:
            units = self.units[:].query("electrode_group_name == @electrode_group_name")
            units_description = "all units"
        bin_interval = 1  # seconds
        if not units.empty:
            hist, bin_edges = npc_ephys.bin_spike_times(
                units["spike_times"].to_numpy(), bin_interval=bin_interval
            )
            timestamps = (bin_edges[:-1] + bin_edges[1:]) / 2
        else:
            hist = np.array([])
            timestamps = np.array([])
        return pynwb.TimeSeries(
            name=probe.name,
            description=f"joint spike rate across {units_description} on {probe.name}, binned at {bin_interval} second intervals",
            data=hist,
            timestamps=timestamps,
            unit="spikes/s",
            resolution=1.0,
        )

    @cached_property
    def all_spike_histograms(self) -> pynwb.core.MultiContainerInterface:
        ## using this as a generic multi-timeseries container
        # class BehavioralEvents(MultiContainerInterface):
        #     __clsconf__ = {
        #         'add': 'add_timeseries',
        #         'get': 'get_timeseries',
        #         'create': 'create_timeseries',
        #         'type': pynwb.TimeSeries,
        #         'attr': 'time_series'
        #     }
        module = pynwb.behavior.BehavioralEvents(
            name="all_spike_histograms",
        )
        for probe in sorted(set(self.units.electrode_group_name[:])):
            module.add_timeseries(self.get_all_spike_histogram(probe))
        return module

    @cached_property
    def _video_frame_times(
        self,
    ) -> tuple[pynwb.core.DynamicTable, ...]:
        cam_to_frametimes = self.mvr.frame_times
        return tuple(
            _dynamic_table_from_dataframe(
                df=pd.DataFrame(dict(timestamps=timestamps)),
                name=f"frametimes_{self.mvr_to_nwb_camera_name[camera_name]}",
                table_description=f"start time of each frame exposure in {self.mvr.video_paths[camera_name].stem}",
                column_descriptions={
                    "timestamps": f"start time of each frame exposure for {camera_name}, relative to session start time"
                },
            )
            for camera_name, timestamps in cam_to_frametimes.items()
        )

    @cached_property
    def _lp(self) -> tuple[pynwb.core.DynamicTable, ...]:
        """
        Stores the lightning pose output as a dynamic table for each of the relevant cameras (side, face)
        For each camera, 3 tables - the predictions, the pca error, and the temporal norm
        """
        LP_face_parts_dynamic_tables = []
        if not self.is_video:
            return ()

        for video_path in self.video_paths:
            camera_name = npc_mvr.get_camera_name(video_path.name)
            if camera_name == "eye":
                continue

            nwb_camera_name = self.mvr_to_nwb_camera_name[camera_name]
            if self.is_excluded_nwb_container(f"lp_{nwb_camera_name}"):
                continue
            if camera_name not in utils.LP_MAPPING:
                logger.info(
                    f"{self.id} camera {camera_name!r} not in LP_MAPPING, skipping LP"
                )
                continue
            _matching_ts = next(
                (t for t in self._video_frame_times if nwb_camera_name in t.name), None
            )
            if _matching_ts is None:
                logger.warning(
                    f"{self.id} no video frame times found for {nwb_camera_name}, skipping LP"
                )
                continue
            timestamps = utils.get_timestamps_from_dynamic_table(_matching_ts)
            assert len(timestamps) == npc_mvr.get_total_frames_in_video(video_path)

            df = pd.DataFrame()
            for result_name in utils.LP_RESULT_TYPES:
                try:
                    result_df = utils.get_LPFaceParts_result_dataframe(
                        self.id, utils.LP_MAPPING[camera_name], result_name
                    )
                except (FileNotFoundError, ValueError) as exc:
                    logging.info(repr(exc))
                    return ()
                if len(timestamps) != len(result_df):
                    logger.warning(
                        f"{self.id} {camera_name} {result_name} lightning pose face parts output has wrong shape {len(df)}, expected {len(timestamps)} frames."
                        "\nLightning pose face parts capsule was likely run with an additional data asset attached"
                    )
                    continue
                result_df = result_df.add_suffix(
                    {
                        "predictions": "",
                        "error": "_pca_error",
                        "temporal_norm": "_temporal_norm",
                    }[result_name]
                )
                df = pd.concat([df, result_df], axis=1)
            df = df.sort_index(axis=1)
            df["timestamps"] = timestamps

            name = f"lp_{nwb_camera_name}"
            table_description = (
                f"Lightning Pose tracking model fit to {len(utils.LP_VIDEO_FEATURES_MAPPING[utils.LP_MAPPING[camera_name]])} facial features for each frame of {nwb_camera_name.replace('_', ' ')} video. "
                "Output for every frame includes: "
                "`timestamps`: start time of frame exposure, in seconds"
                " | `<bodypart>_x` and `<bodypart>_y`: coordinates in pixels, with (0, 0) at top-left of frame"
                " | `<bodypart>_likelihood`: keypoint prediction likelihood between 0 and 1, with higher values representing greater confidence of the model"
                " | `<bodypart>_pca_error`: Euclidean distance in pixels between the original keypoint prediction and its prediction after projection to and from PCA space"
                " | `<bodypart>_temporal_norm`: Euclidean distance in pixels between keypoint predictions on successive time bins"
                ". See original publication for further details: https://doi.org/10.1038/s41592-024-02319-1"
            )
            LP_face_parts_dynamic_tables.append(
                _dynamic_table_from_dataframe(
                    name=name, table_description=table_description, df=df
                )
            )
        return tuple(LP_face_parts_dynamic_tables)

    @cached_property
    def _eye_tracking(self) -> pynwb.core.DynamicTable:
        if not self.is_video:
            raise ValueError(f"{self.id} is not a session with video")
        timestamps = utils.get_timestamps_from_dynamic_table(
            next(t for t in self._video_frame_times if "eye" in t.name)
        )
        df = utils.get_ellipse_session_dataframe_from_h5(self.id)
        df["timestamps"] = timestamps
        name = "eye_tracking"
        table_description = (
            "Ellipses fit to three features in each frame of the eye video: "
            "pupil: perimeter of the pupil | eye: inner perimeter of the eyelid | cr: corneal reflection, a bright spot near the center of the eye which is always smaller than the pupil"
        )
        column_descriptions = {}
        for feature in ("cr", "eye", "pupil"):
            # column names use the abbreviated feature (`cr_*`); descriptions use the full name
            feature_name = "corneal reflection" if feature == "cr" else feature
            for column_name, description in {
                f"{feature}_center_x": f"center of {feature_name} ellipse in pixels, with (0, 0) at top-left of frame",
                f"{feature}_center_y": f"center of {feature_name} ellipse in pixels, with (0, 0) at top-left of frame",
                f"{feature}_area": f"area of {feature_name} in pixels^2, computed as pi * {feature}_width^2 (assumes a circle with radius equal to the semi-major axis of the fitted ellipse)",
                f"{feature}_width": f"length of semi-major axis of {feature_name} ellipse in pixels",
                f"{feature}_height": f"length of semi-minor axis of {feature_name} ellipse in pixels",
                f"{feature}_phi": f"counterclockwise rotation of major-axis of {feature_name} ellipse, relative to horizontal-axis of video, in radians",
                f"{feature}_average_confidence": f"mean DLC likelihood [0-1] across the 12 tracked {feature_name} points",
                f"is_{feature}_fit_high_confidence": f"[bool] frames with a valid {feature_name} ellipse: at least 6 points with likelihood > 0.2 and the fit passed validity checks (e.g. center within the eye ellipse, not within 2 frames of an invalid eye ellipse, which filters out blinks). Ellipse parameters are NaN where False",
            }.items():
                column_descriptions[column_name] = description

        return _dynamic_table_from_dataframe(
            name=name,
            df=df,
            columns=None,
            table_description=table_description,
            column_descriptions=column_descriptions,
        )

    @cached_property
    def _facemap(self) -> tuple[pynwb.TimeSeries, ...]:
        if not self.is_video:
            return ()
        facemap_series = []
        for video_path in self.video_paths:
            camera_name = npc_mvr.get_camera_name(video_path.name)
            if camera_name == "eye":
                continue
            nwb_camera_name = self.mvr_to_nwb_camera_name[camera_name]
            if self.is_excluded_nwb_container(f"facemap_{nwb_camera_name}"):
                continue
            try:
                timestamps = utils.get_timestamps_from_dynamic_table(
                    next(
                        t for t in self._video_frame_times if nwb_camera_name in t.name
                    )
                )
            except StopIteration:
                logger.info(f"Could not compute frametimes for {camera_name}")
                continue  # some sessions have face videos with no line events on sync
            assert len(timestamps) == npc_mvr.get_total_frames_in_video(video_path)
            try:
                face_motion_svd = utils.get_facemap_output_from_s3(
                    self.id, camera_name=camera_name, array_name="motSVD"
                )
            except FileNotFoundError:
                logger.warning(f"{camera_name} Facemap has not been run for {self.id}")
                continue
            if face_motion_svd.shape[0] != len(timestamps):
                logger.warning(
                    f"{self.id} {camera_name} Facemap output has wrong shape {face_motion_svd.shape}, expected {len(timestamps)} frames."
                    "\nFacemap capsule was likely run with an additional data asset attached"
                )
                continue
            facemap_series.append(
                pynwb.TimeSeries(
                    name=f"facemap_{nwb_camera_name}",
                    data=face_motion_svd,
                    unit="pixels",
                    timestamps=timestamps,
                    description=f"motion SVD for video from {nwb_camera_name.replace('_', ' ')}; shape is number of frames by number of components ({face_motion_svd.shape[1]})",
                )
            )
        return tuple(facemap_series)

    @cached_property
    def _dlc(self) -> tuple[pynwb.core.DynamicTable, ...]:
        as_pose_estimation = False
        if not self.is_video:
            return ()
        camera_to_dlc_model = {
            "eye": "dlc_eye",
            "face": "dlc_face",
            "behavior": "dlc_side",
        }
        pose_estimations = []
        for video_path in self.video_paths:
            camera_name = npc_mvr.get_camera_name(video_path.name)
            #! skip all but eye dlc as results from others are currently unreliable
            if camera_name != "eye":
                continue
            nwb_camera_name = self.mvr_to_nwb_camera_name[camera_name]
            if self.is_excluded_nwb_container(f"dlc_{nwb_camera_name}"):
                continue
            try:
                df = utils.get_dlc_session_model_dataframe_from_h5(
                    self.id,
                    model_name=camera_to_dlc_model[camera_name],
                )
            except FileNotFoundError:
                logger.warning(f"{camera_name} DLC has not been run for {self.id}")
                continue
            try:
                timestamps = utils.get_timestamps_from_dynamic_table(
                    next(
                        t for t in self._video_frame_times if nwb_camera_name in t.name
                    )
                )
            except StopIteration:
                logger.info(f"Could not compute frametimes for {camera_name}")
                continue  # some sessions have face videos with no line events on sync
            assert len(timestamps) == npc_mvr.get_total_frames_in_video(video_path)

            if as_pose_estimation:
                try:
                    import ndx_pose
                except ImportError:
                    raise ImportError(
                        "Optional dependencies are required to use pose estimation extension: install `npc_sessions[ndx_pose]`"
                    )
                pose_estimation_series = utils.get_pose_series_from_dataframe(
                    self.id, df, timestamps
                )
                pose_estimations.append(
                    ndx_pose.pose.PoseEstimation(
                        name=f"dlc_{nwb_camera_name}",
                        pose_estimation_series=pose_estimation_series,
                        description=f"DeepLabCut analysis of video from {nwb_camera_name.replace('_', ' ')}",
                        original_videos=[video_path.as_posix()],
                        source_software="DeepLabCut",
                    )
                )
            else:
                # Get rid of unecessary column "scorer"
                df = df.droplevel(level=0, axis=1)
                # give the index an informative name
                df.index.name = "frame_index"
                # Turn the multi-index column 'bodyparts' into a row value and reset index
                df = df.stack(level=0, future_stack=True).reset_index()
                # # Get rid of unnecessary name "coords" from previous multiindex
                df.columns.name = None
                # create wide format
                df = df.pivot(index="frame_index", columns=["bodyparts"])
                # replace multiindex with suffixed column names
                df.columns = [
                    "_".join(reversed(col)).strip() for col in df.columns.values
                ]
                # add
                timestamps_df = pd.DataFrame({"timestamps": timestamps})
                timestamps_df.index.name = "frame_index"
                df = df.merge(timestamps_df, on="frame_index")
                df = (
                    df.sort_values("frame_index")
                    .reset_index()
                    .drop("frame_index", axis=1)
                )
                table = _dynamic_table_from_dataframe(
                    name=f"dlc_{nwb_camera_name}",
                    df=df,
                    columns=None,
                    table_description=(
                        f"DeepLabCut tracking model fit to each frame of {nwb_camera_name.replace('_', ' ')} video. "
                        "Output for every frame includes: "
                        " `timestamps`: start time of frame exposure, in seconds"
                        " | `<bodypart>_x` and `<bodypart>_y`: coordinates in pixels, with (0, 0) at top-left of frame"
                        " | `<bodypart>_likelihood`: likelihood of the model (softmax output of the deep neural network)"
                    ),
                )
                pose_estimations.append(table)
        return tuple(pose_estimations)

    @cached_property
    def _reward_frame_times(
        self,
    ) -> pynwb.core.DynamicTable:
        """As interpreted from task stim files, with timing corrected with sync if
        available.

        - includes manualRewardFrames
        """

        def get_reward_frames(data: h5py.File) -> tuple[list[int], list[bool]]:
            frame_idx = []
            is_manual = []
            for key in ("rewardFrames", "manualRewardFrames"):
                if (v := data.get(key, None)) is not None:
                    frame_idx.extend(v[:])
                    is_manual.extend([key == "manualRewardFrames"] * len(v))
            return frame_idx, is_manual

        column_descriptions = {
            "timestamps": "time at which the stimulus script triggered water rewards to be delivered to the subject",
            "is_solenoid_time": "boolean flag indicating that `timestamps` reflect solenoid opening times, rather than stimulus script trigger times (which do not account for all latencies in the reward delivery system)",
        }
        if self.is_sync and self.id.date.dt >= datetime.date(2024, 4, 1):
            rising = self.sync_data.get_rising_edges(15, units="seconds")
            falling = self.sync_data.get_falling_edges(15, units="seconds")
            if falling.size != 0 and rising.size != 0:
                from npc_sessions import timing

                # don't assume edges alternate: an edge can be lost in a replayed sync
                # interval (e.g. 714748_2024-06-28: solenoid opened 6 ms before a replayed
                # interval, its falling edge lost). Unpaired falling edges are dropped (the
                # onset is lost - rewards inside unknown intervals are reconstructed below);
                # unpaired rising edges are real onsets, kept with NaN duration
                ri, fi = timing.pair_edge_indices(rising, falling)
                duration = np.full(rising.size, np.nan)
                duration[ri] = falling[fi] - rising[ri]
                unpaired = np.isnan(duration)
                if unpaired.any():
                    logger.warning(
                        f"{self.id} reward line: {unpaired.sum()} rising edge(s) with no "
                        f"falling edge at {rising[unpaired].round(3).tolist()} s: kept with "
                        "NaN duration"
                    )
                df = pd.DataFrame(
                    dict(
                        timestamps=rising,
                        duration=duration,
                        is_solenoid_time=True,
                        timing_source="sync",
                    )
                )
                column_descriptions["duration"] = (
                    "length of time the solenoid valve controlling water reward delivery to the subject was opened, in seconds"
                    " (NaN where `timing_source` is 'stim_frame', or where the closing edge was not recorded on sync)"
                )
                column_descriptions["timing_source"] = (
                    "'sync': solenoid line edge on sync; 'stim_frame': inside a replayed sync interval (solenoid line unknown), "
                    "reconstructed from the stim file's reward frames + the session's median measured frame-to-solenoid latency"
                )
                if self.sync_data.get_unknown_intervals(15):
                    extra: list[float] = []
                    for stim_file in self.stim_data_without_timing_issues:
                        if any(
                            name in stim_file.lower() for name in ("mapping", "tagging")
                        ):
                            continue
                        stim_path = next(
                            p for p in self.stim_paths if p.stem == stim_file
                        )
                        t, _, _ = timing.get_reconstructed_reward_times(
                            self.sync_data, stim_path, rising
                        )
                        extra.extend(t)
                    if extra:
                        df = (
                            pd.concat(
                                [
                                    df,
                                    pd.DataFrame(
                                        dict(
                                            timestamps=extra,
                                            duration=np.nan,
                                            is_solenoid_time=True,
                                            timing_source="stim_frame",
                                        )
                                    ),
                                ]
                            )
                            .sort_values("timestamps")
                            .reset_index(drop=True)
                        )
            else:
                df = pd.DataFrame(dict(timestamps=[], duration=[], is_solenoid_time=[]))
        else:
            timestamps: list[npt.NDArray[np.floating]] = []
            for stim_file, stim_data in self.stim_data_without_timing_issues.items():
                if any(name in stim_file.lower() for name in ("mapping", "tagging")):
                    continue
                stim_path = next(p for p in self.stim_paths if p.stem == stim_file)
                frame_idx, manual_flags = get_reward_frames(stim_data)
                timestamps.extend(
                    npc_stim.safe_index(
                        npc_stim.get_flip_times(
                            stim=stim_path,
                            sync=self.sync_data if self.is_sync else None,
                        ),
                        frame_idx,
                    )
                )
            df = pd.DataFrame(dict(timestamps=timestamps, is_solenoid_time=False))
        if df.empty:
            return pynwb.core.DynamicTable(
                name="rewards",
                description="water rewards delivered to the subject",
            )
        return _dynamic_table_from_dataframe(
            df=df,
            name="rewards",
            table_description="water rewards delivered to the subject",
            column_descriptions=column_descriptions,
        )

    @cached_property
    def _quiescent_interval_violations(
        self,
    ) -> pynwb.core.DynamicTable:
        frames: npt.NDArray[np.int32] = self.sam.quiescentViolationFrames
        times: npt.NDArray[np.floating] = npc_stim.safe_index(
            npc_stim.get_input_data_times(
                stim=self.task_path,
                sync=self.sync_data if self.is_sync else None,
            ),
            frames,
        )
        sorted_unique_times = np.sort(np.unique(times))
        name = "quiescent_interval_violations"
        table_description = "times at which the subject made contact with the lick spout during a pre-trial quiescent interval, triggering a restart of the trial"
        column_description = "time at which the subject made contact with the lick spout during a pre-trial quiescent interval, triggering a restart of the trial"
        if len(sorted_unique_times) == 0:
            # DynamicTable.from_dataframe fails on an empty dataframe
            table = pynwb.core.DynamicTable(name=name, description=table_description)
            table.add_column(
                name="timestamps",
                description=column_description,
                data=np.array([], dtype=np.float64),
            )
            return table
        return _dynamic_table_from_dataframe(
            df=pd.DataFrame(dict(timestamps=sorted_unique_times)),
            name=name,
            table_description=table_description,
            column_descriptions={"timestamps": column_description},
        )

    @cached_property
    def surface_root_path(self) -> upath.UPath:
        if self.root_path:
            surface_channel_root = (
                self.root_path.parent / f"{self.root_path.name}_surface_channels"
            )
            if not surface_channel_root.exists():
                raise FileNotFoundError(
                    f"Could not find surface channel root at expected {surface_channel_root}"
                )
        else:
            surface_channel_root = npc_lims.get_surface_channel_root(self.id)
        return surface_channel_root

    @cached_property
    def surface_recording(self) -> DynamicRoutingSurfaceRecording:
        if not self.is_surface_channels:
            raise AttributeError(
                f"{self.id} is not a session with a surface channel recording"
            )
        return DynamicRoutingSurfaceRecording(
            self.surface_root_path,
            **self.kwargs,
        )


class DynamicRoutingSurfaceRecording(DynamicRoutingSession):
    is_sync = False
    is_task = False
    is_waveforms = False

    @cached_property
    def session_type(self) -> DynamicRoutingSession._SessionType:
        return DynamicRoutingSession._SessionType.SURFACE

    @cached_property
    def main_recording(self) -> DynamicRoutingSession:
        if self.root_path and self.root_path.protocol in ("", "file"):
            return DynamicRoutingSession(
                self.root_path.parent
                / self.root_path.name.removesuffix("_surface_channels")
            )
        return DynamicRoutingSession(self.id)

    @cached_property
    def raw_data_paths(self) -> tuple[upath.UPath, ...]:
        if self.root_path and self.root_path.protocol in ("", "file"):
            return self.get_raw_data_paths_from_root()
        return npc_lims.get_raw_data_paths_from_s3(self.id.with_idx(1))

    @cached_property
    def sorted_data_paths(self) -> tuple[upath.UPath, ...]:
        return npc_lims.get_sorted_data_paths_from_s3(self.id.with_idx(1))

    @cached_property
    def ephys_timing_data(self) -> tuple[npc_ephys.EphysTimingInfo, ...]:
        """Sync data not available, so timing info is not accurate"""
        return tuple(
            timing
            for timing in npc_ephys.get_ephys_timing_on_pxi(self.ephys_recording_dirs)
            if (p := npc_session.extract_probe_letter(timing.device.name)) is None
            or p in self.probe_letters_to_use
        )

    @property
    def electrode_channel_idx_offset(self) -> int:
        """Can be overloaded for surface channels with incorrect xml data"""
        return 384

    @cached_property
    def is_annotated(self) -> bool:
        """CCF annotation data accessible"""
        if self.is_excluded_nwb_container("electrodes"):
            return False
        try:
            df = utils.electrodes.get_electrodes_table(self.id)
        except (FileNotFoundError, ValueError):
            return False
        else:
            return (
                pl.from_pandas(df)
                .filter(pl.col("channel") > self.electrode_channel_idx_offset)
                .height
                > 0
            )

    def get_obs_intervals(
        self, probe: str | npc_session.ProbeRecord
    ) -> tuple[tuple[float, float], ...]:
        """Surface recordings do not have sync data, so use coarse ephys timing."""
        timing_data = next(
            (
                t
                for t in self.ephys_timing_data
                if npc_session.extract_probe_letter(t.device.name)
                == npc_session.ProbeRecord(probe)
            ),
            None,
        )
        if timing_data is None:
            raise ValueError(f"no ephys timing data for {self.id} {probe}")
        return ((float(timing_data.start_time), float(timing_data.stop_time)),)

    @property
    def probe_letters_to_skip(self) -> tuple[npc_session.ProbeRecord, ...]:
        probes_with_tip_channel_bank = {
            npc_session.ProbeRecord(letter)
            for letter, is_tip_channel_bank in zip(
                self.ephys_settings_xml_data.probe_letters,
                self.ephys_settings_xml_data.is_tip_channel_bank,
                strict=True,
            )
            if is_tip_channel_bank
        }
        # from tracked_sessions.yaml `surface_recording_probe_letters_to_skip`, e.g. probes whose
        # channel bank didn't switch, so the surface recording is a repeat of the tip bank, even
        # though settings.xml says it switched (699847_2024-04-16)
        # (session kwargs are set as plain attributes: the underscore name is kept for back compat)
        manual_skip = {
            npc_session.ProbeRecord(letter)
            for letter in (
                getattr(self, "surface_recording_probe_letters_to_skip", None)
                or getattr(self, "_surface_recording_probe_letters_to_skip", None)
                or ""
            )
        }
        try:
            main_rec_probes_to_skip = set(self.main_recording.probe_letters_to_skip)
        except Exception as exc:
            logger.warning(
                f"Could not get probes to skip from main recording, likely has not been sorted yet: {exc!r}"
            )
            main_rec_probes_to_skip = set()
        return tuple(
            sorted(main_rec_probes_to_skip | probes_with_tip_channel_bank | manual_skip)
        )

    @property
    def session_description(self) -> str:
        return "short ephys recording of spontaneous activity using probe channels at brain surface, to aid probe localization"

    @property
    def session_start_time(self) -> datetime.datetime:
        return utils.get_aware_dt(self.ephys_nominal_start_time)

    @cached_property
    def stim_paths(self) -> tuple[upath.UPath, ...]:
        return ()

    @property
    def excluded_stim_paths(self) -> dict[upath.UPath, str]:
        return {}

    class AP(DynamicRoutingSession.AP):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs | {"name": "surface_AP"})


if __name__ == "__main__":
    import doctest

    import dotenv

    dotenv.load_dotenv(dotenv.find_dotenv(usecwd=True))
    doctest.testmod(
        optionflags=(doctest.IGNORE_EXCEPTION_DETAIL | doctest.NORMALIZE_WHITESPACE)
    )
