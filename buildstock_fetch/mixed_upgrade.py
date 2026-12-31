"""Mixed upgrade scenario orchestration for multi-year adoption trajectories.

This module provides the MixedUpgradeScenario class for defining and reading
heterogeneous upgrade mixes where buildings progressively adopt different
upgrades over time.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping
from functools import cached_property
from pathlib import Path
from random import Random

import polars as pl
from cloudpathlib import S3Path
from typing_extensions import final, override

from buildstock_fetch.bulk import LOAD_CURVE_FILE_TYPES
from buildstock_fetch.explore import DownloadedData, filter_downloads
from buildstock_fetch.read import (
    BuildStockRead,
    DataNotFoundError,
    _bldg_ids_in_metadata,
    _listed_states,
    _metadata_filename,
    _states_without_text,
)
from buildstock_fetch.releases import BuildstockRelease, BuildstockReleases
from buildstock_fetch.scenarios import validate_scenario
from buildstock_fetch.types import (
    FileType,
    ReleaseKey,
    UpgradeID,
    USStateCode,
    is_s3_path,
    is_valid_state_code,
    normalize_upgrade_id,
)


def _resolve_path(path: Path | S3Path | str) -> Path | S3Path:
    """Normalize path to Path or S3Path for local or S3 backend.

    Note: Pass S3 URLs as strings (e.g., "s3://bucket/key") not Path objects,
    since pathlib normalizes "s3://" to "s3:/" which breaks S3Path.
    """
    from typing import cast

    if isinstance(path, S3Path):
        return path

    if is_s3_path(path):
        return S3Path(cast(str, path))

    return Path(cast(str, path))


@final
class ScenarioDataNotFoundError(DataNotFoundError):
    """Raised when data for scenario upgrades is not found on disk."""

    def __init__(
        self,
        file_type: FileType,
        missing_upgrades: Collection[UpgradeID],
        states_without: Mapping[UpgradeID, Collection[str]] | None = None,
    ) -> None:
        """
        Args:
            file_type: The file type that was to be read.
            missing_upgrades: The upgrades that at least one state of the scenario lacks.
            states_without: For each of those upgrades, the states that lack it, if known.
        """
        self.file_type = file_type
        self.missing_upgrades = missing_upgrades
        self.states_without = {upgrade: sorted(states) for upgrade, states in (states_without or {}).items()}
        super().__init__()

    @override
    def __str__(self) -> str:
        message = f"Missing {self.file_type} data for upgrades: {sorted(self.missing_upgrades, key=int)}. "
        if where := _states_without_text(self.states_without):
            message += f"States without it: {where}. "
        return message + "Please download the required upgrades using bsf."


@final
class ScenarioParameterRequiredError(ValueError):
    """Raised when scenario parameter is not provided to MixedUpgradeScenario."""

    @override
    def __str__(self) -> str:
        return "scenario parameter is required for MixedUpgradeScenario"


@final
class BaselineMetadataNotFoundError(DataNotFoundError):
    """Raised when baseline metadata is not found on disk, at all or for some states of the scenario."""

    def __init__(self, states: Collection[str] = ()) -> None:
        """
        Args:
            states: The states of the scenario that have no baseline metadata, when some states have it.
        """
        self.states = sorted(states)
        super().__init__()

    @override
    def __str__(self) -> str:
        where = f" for {_listed_states(self.states)}" if self.states else ""
        return f"No baseline (upgrade 0) metadata found{where}. Please download baseline data using bsf."


@final
class NoBuildingsAvailableError(ValueError):
    """Raised when no buildings are available for sampling."""

    @override
    def __str__(self) -> str:
        return "No buildings available for sampling. Please check that metadata exists."


@final
class NoCompleteBuildingsError(DataNotFoundError):
    """Raised when no building of a state has a load curve at every upgrade the scenario needs."""

    def __init__(self, file_type: FileType, buildings_by_state: dict[str, int], how_to_download: str) -> None:
        self.file_type = file_type
        self.buildings_by_state = buildings_by_state
        self.how_to_download = how_to_download
        super().__init__()

    @override
    def __str__(self) -> str:
        states = ", ".join(
            f"{state} ({_count_buildings(buildings)})" for state, buildings in self.buildings_by_state.items()
        )
        return (
            f"{self.file_type}: no building of {states} has a load curve stored at upgrade 0 and at every upgrade"
            f" the scenario uses, so no building is left to stand for the homes of that state.\n"
            f"{self.how_to_download}\n"
            "To keep every building, and get no rows for a building in the years it has no load curve,"
            " pass load_curve_type=None."
        )


def _count_buildings(count: int) -> str:
    return f"{count:,} building" if count == 1 else f"{count:,} buildings"


# The columns of `MixedUpgradeScenario.incomplete_buildings`.
_INCOMPLETE_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "state": pl.String,
    "bldg_id": pl.Int64,
    "missing_upgrades": pl.List(pl.Int64),
}

# The columns of `BuildStockRead.stored_buildings` the scenario uses.
_STORED_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "state": pl.String,
    "upgrade": pl.Int64,
    "bldg_id": pl.Int64,
}


@final
class YearOutOfRangeError(ValueError):
    """Raised when a year index is out of range."""

    def __init__(self, year_idx: int, max_year: int) -> None:
        self.year_idx = year_idx
        self.max_year = max_year
        super().__init__()

    @override
    def __str__(self) -> str:
        return f"Year index {self.year_idx} is out of range. Valid range: [0, {self.max_year}]"


@final
class MixedUpgradeScenario:
    """Class for orchestrating multi-year adoption trajectories across multiple upgrade scenarios.

    This class enables defining and reading heterogeneous upgrade mixes where buildings
    progressively adopt different upgrades over time. Buildings are sampled once from a
    baseline upgrade, then allocated to different upgrades according to adoption fractions
    per year. Monotonic adoption is enforced: buildings can only move from baseline to
    an upgrade, never backwards.

    A scenario is built for one load curve type, hourly unless `load_curve_type` says
    otherwise. A building stays in the scenario only if it has a load curve of that type
    stored at upgrade 0 and at every upgrade of the scenario. The other buildings are left
    out before upgrades are assigned, so every year and every read holds the same buildings.
    A warning says which buildings were left out and how to download them, and `weight` in
    the metadata is scaled up so that each state's weights add up to what they did before.
    See "Buildings with incomplete load curves" in the mixed upgrade guide.

    Args:
        data_path: Path to the data directory (local path or S3 path).
        scenario_name: Name of the pathway scenario. will be used to create subdirectories when writing out the metadata and load curves.
        release: A BuildstockRelease or release key string specifying the release.
        states: Optional state code or list of state codes to filter data.
            If None, auto-detects states present on disk.
        sample_n: Optional number of buildings to sample from baseline. If None, the scenario
            starts from every building in the baseline metadata (`metadata.parquet`) of its states.
        random: Optional Random instance or seed for reproducible sampling and allocation.
        scenario: Dict mapping upgrade IDs to adoption fractions per year.
            Example: {4: [0.06, 0.18, 0.30], 8: [0.04, 0.12, 0.20]}
            represents 3 years where upgrade 4 grows from 6% to 30% adoption
            and upgrade 8 grows from 4% to 20% adoption.
        load_curve_type: The load curve type the scenario is built for: "load_curve_15min",
            "load_curve_hourly", "load_curve_daily" or "load_curve_monthly". Buildings that
            lack a load curve of this type at upgrade 0 or at an upgrade of the scenario
            are left out. If None, no building is left out and no weight is changed.

    Attributes:
        sampled_bldgs: The buildings sampled from baseline, before any is left out.
        scenario_bldgs: The buildings in the scenario: the sampled ones that have a load
            curve of the scenario's type at every upgrade it needs. Worked out on first use.

    Example:
        >>> from buildstock_fetch.mixed_upgrade import MixedUpgradeScenario
        >>> from buildstock_fetch.scenarios import uniform_adoption
        >>> scenario = uniform_adoption(
        ...     upgrade_ids=[4, 8],
        ...     weights={4: 0.6, 8: 0.4},
        ...     adoption_trajectory=[0.1, 0.3, 0.5],
        ... )
        >>> mus = MixedUpgradeScenario(
        ...     data_path="./data",
        ...     scenario_name="rapid_adoption",
        ...     release="res_2024_tmy3_2",
        ...     states="NY",
        ...     sample_n=1000,
        ...     random=42,
        ...     scenario=scenario,
        ... )
        >>> metadata = mus.read_metadata().collect()
        >>> mus.export_scenario_to_cairo("./scenario.csv")
        >>> mus.save_metadata_parquet() # writes to disk or S3
        >>> mus.save_hourly_load_parquet() # writes to disk or S3
    """

    def __init__(
        self,
        data_path: Path | S3Path | str,
        scenario_name: str,
        release: ReleaseKey | BuildstockRelease,
        states: USStateCode | Collection[USStateCode] | None = None,
        sample_n: int | None = None,
        random: Random | int | None = None,
        scenario: dict[int, list[float]] | None = None,
        load_curve_type: FileType | None = "load_curve_hourly",
    ) -> None:
        if scenario is None:
            raise ScenarioParameterRequiredError()
        if load_curve_type is not None and load_curve_type not in LOAD_CURVE_FILE_TYPES:
            msg = f"load_curve_type must be one of {', '.join(LOAD_CURVE_FILE_TYPES)}, or None, got {load_curve_type!r}"
            raise ValueError(msg)

        validate_scenario(scenario)
        self.load_curve_type: FileType | None = load_curve_type
        self.scenario = scenario
        self.scenario_name = scenario_name
        self._upgrade_ids = tuple(scenario)
        self.num_years = len(next(iter(scenario.values())))

        self.release = release if isinstance(release, BuildstockRelease) else BuildstockReleases.load()[release]

        if states is None:
            self.states: list[USStateCode] | None = None
        elif is_valid_state_code(states):
            self.states = [states]
        else:
            self.states = list(states)

        self.random = random if isinstance(random, Random) else Random(random)

        self.sample_n = sample_n
        # What stored_buildings returned for each load curve type, and the incomplete buildings found from it.
        self._stored_cache: dict[str, pl.DataFrame] = {}
        self._incomplete_cache: dict[str, pl.DataFrame] = {}

        # Normalize the path first so BuildStockRead recognizes S3 URLs in Path objects
        normalized_data_path = _resolve_path(data_path)

        # Baseline reader handles state detection and optional sampling.
        self.baseline_reader = BuildStockRead(
            data_path=normalized_data_path,
            release=self.release,
            states=self.states,
            sample_n=sample_n,
            random=self.random,
            metadata_variant="standard",  # Always use standard variant for mixed upgrades
        )
        # Reuse the normalized path from BuildStockRead (supports both local and S3)
        self.data_path = self.baseline_reader.data_path

        sampled = self.baseline_reader.sampled_buildings
        if sampled is not None:
            self.sampled_bldgs: frozenset[int] = sampled
        else:
            # No sampling: every building in the baseline metadata of every state of the scenario.
            # A state's folder can hold two versions of the metadata. The buildings are taken from
            # the version that the scenario reads, so that each of them has metadata.
            metadata_filename = _metadata_filename(self.baseline_reader.metadata_variant)
            metadata_files = [
                file
                for file in self.downloaded_metadata.filter(suffix=".parquet", upgrade=normalize_upgrade_id("0"))
                if file.filename == metadata_filename
            ]
            if not metadata_files:
                raise BaselineMetadataNotFoundError()
            self.sampled_bldgs = frozenset(_bldg_ids_in_metadata(metadata_files))

        if not self.sampled_bldgs:
            raise NoBuildingsAvailableError()

        # A state the scenario was given and that has no baseline metadata has no building
        # in the scenario. The reads would name it later; saying so here is clearer.
        if self.states is not None:
            with_baseline = {state for state, upgrades in self._stored_upgrades("metadata").items() if 0 in upgrades}
            if without_baseline := set(self.states) - with_baseline:
                raise BaselineMetadataNotFoundError(without_baseline)

        num_upgrades = len(scenario)
        print(f"Sampled {len(self.sampled_bldgs)} buildings from baseline (upgrade 0)")
        print(f"Materialized {self.num_years} years of adoption across {num_upgrades} upgrades")

    @cached_property
    def downloaded_metadata(self) -> DownloadedData:
        """Cached property for metadata file discovery only."""
        return DownloadedData(
            filter_downloads(
                self.data_path,
                release_key=(self.release.key,),
                state=self.states,
                file_type="metadata",
            )
        )

    def _needed_upgrades(self) -> list[int]:
        """Baseline and the upgrades of the scenario: where a building of the scenario needs a load curve."""
        return sorted({0, *self._upgrade_ids})

    def _stored_at_needed_upgrades(self, file_type: FileType) -> pl.DataFrame:
        """What `stored_buildings` reports for baseline and the scenario's upgrades. Asked once per load curve type.

        Raises as `stored_buildings` does when one of those upgrades isn't stored for every state.
        """
        if file_type not in self._stored_cache:
            upgrades = [str(uid) for uid in self._needed_upgrades()]
            self._stored_cache[file_type] = self.baseline_reader.stored_buildings(file_type, upgrades=upgrades)
        return self._stored_cache[file_type]

    def _stored_upgrades(self, file_type: FileType) -> dict[str, set[int]]:
        """The upgrades the reader finds stored for each state that has any, for one file type.

        Asked again each time: files can be downloaded between two reads of a scenario.
        """
        upgrades_of: dict[str, set[int]] = {}
        for state, upgrade in self.baseline_reader.stored_upgrades(file_type).iter_rows():
            upgrades_of.setdefault(state, set()).add(upgrade)
        return upgrades_of

    def _states_without(self, file_type: FileType, upgrades_of: dict[str, set[int]]) -> dict[int, list[str]]:
        """For each needed upgrade that isn't stored for every state of the scenario, the states that lack it.

        The states of the scenario are the ones it was given and the ones that have files
        of this type, and for load curves also the ones that have a building of the
        scenario: a state with buildings and no load curves lacks every upgrade. (A
        building of the scenario is always in a state that has metadata.) When no state
        was given and nothing is stored, every needed upgrade is returned with no state.

        Args:
            upgrades_of: What `_stored_upgrades` returned for this file type.
        """
        states = set(upgrades_of) | set(self.states or [])
        if upgrades_of and file_type != "metadata":
            states |= set(self._pool["state"].unique())
        if not states:
            return {uid: [] for uid in self._needed_upgrades()}
        without = {
            uid: sorted(state for state in states if uid not in upgrades_of.get(state, ()))
            for uid in self._needed_upgrades()
        }
        return {uid: lacking for uid, lacking in without.items() if lacking}

    def _stored_where_judged(self, file_type: FileType) -> pl.DataFrame:
        """The buildings stored at the needed upgrades that buildings can be judged against.

        An upgrade that isn't stored for every state of the scenario is left out, and so is
        every upgrade when no load curve of this type is stored. Reading this load curve
        type raises an error then, so judging buildings against such an upgrade would only
        take them out of the reads that still work, such as the metadata.
        """
        upgrades_of = self._stored_upgrades(file_type)
        if not upgrades_of:
            # Nothing is stored. The baseline metadata isn't read for this.
            return pl.DataFrame(schema=_STORED_SCHEMA)
        without = self._states_without(file_type, upgrades_of)
        needed = self._needed_upgrades()
        # An upgrade the release doesn't have is reported when its data is read, as before.
        judged = [
            str(uid) for uid in needed if uid not in without and normalize_upgrade_id(str(uid)) in self.release.upgrades
        ]
        if not judged:
            return pl.DataFrame(schema=_STORED_SCHEMA)
        if len(judged) == len(needed):
            stored = self._stored_at_needed_upgrades(file_type)
        else:
            stored = self.baseline_reader.stored_buildings(file_type, upgrades=judged)
        return stored.select(list(_STORED_SCHEMA))

    @cached_property
    def _pool(self) -> pl.DataFrame:
        """The state of every sampled building, and its `weight` if the metadata has one, from the baseline metadata."""
        try:
            baseline = self.baseline_reader.read_metadata(upgrades="0", building_ids=sorted(self.sampled_bldgs))
            columns = ["state", "bldg_id"]
            if "weight" in baseline.collect_schema().names():
                columns.append("weight")
            return baseline.select(columns).unique(["state", "bldg_id"]).sort("state", "bldg_id").collect()
        except DataNotFoundError as error:
            raise BaselineMetadataNotFoundError() from error

    def _incomplete(self, file_type: FileType) -> pl.DataFrame:
        """The sampled buildings that lack a load curve of this type at a needed upgrade. Worked out once per type.

        A building is judged against the needed upgrades at which its state has at least
        one building stored, so a state with no load curves at an upgrade loses no building
        for it.
        """
        if file_type not in self._incomplete_cache:
            stored = self._stored_where_judged(file_type)
            if stored.is_empty():
                # Nothing to judge against. The baseline metadata isn't read for this.
                incomplete = pl.DataFrame(schema=_INCOMPLETE_SCHEMA)
            else:
                judged = stored.select("state", "upgrade").unique()
                needed = self._pool.select("state", "bldg_id").join(judged, on="state")
                incomplete = (
                    needed.join(stored, on=["state", "upgrade", "bldg_id"], how="anti")
                    .group_by("state", "bldg_id")
                    .agg(pl.col("upgrade").sort().alias("missing_upgrades"))
                    .sort("state", "bldg_id")
                    .select(list(_INCOMPLETE_SCHEMA))
                )
            self._incomplete_cache[file_type] = incomplete
        return self._incomplete_cache[file_type]

    def incomplete_buildings(self, file_type: FileType | None = None) -> pl.DataFrame:
        """The sampled buildings that lack a load curve of one type at an upgrade the scenario needs.

        A scenario needs a building's load curve at upgrade 0 and at every upgrade of the
        scenario, because upgrades are assigned after incomplete buildings are left out.
        For the scenario's own load curve type, these are the buildings that were left out
        of it. For another type, they are the buildings whose rows are missing from a read
        of that type in the years they are on an upgrade they lack.

        Nothing is read but the list of stored buildings (`BuildStockRead.stored_buildings`)
        and three columns of the baseline metadata.

        Args:
            file_type: The load curve type to check: "load_curve_15min", "load_curve_hourly",
                "load_curve_daily" or "load_curve_monthly". If None, the scenario's own type.

        Returns:
            One row for each incomplete building, sorted by state and building, with the
            columns `state`, `bldg_id` and `missing_upgrades`, the list of the needed
            upgrades at which the building has no load curve stored. No rows when every
            building is complete.

        A building is checked against the needed upgrades at which its state has at least
        one building stored, and only against upgrades that are stored for every state of
        the scenario. So no rows also come back when no load curves of the type are stored.

        Raises:
            ValueError: If the type is not one of the four above, or if none is given and
                the scenario was built with `load_curve_type=None`.
        """
        if file_type is None:
            file_type = self.load_curve_type
        if file_type is None:
            msg = "Give a file_type: the scenario was built with load_curve_type=None, so it has no type of its own"
            raise ValueError(msg)
        if file_type not in LOAD_CURVE_FILE_TYPES:
            msg = f"incomplete_buildings is for {', '.join(LOAD_CURVE_FILE_TYPES)}, not {file_type}"
            raise ValueError(msg)
        return self._incomplete(file_type)

    @cached_property
    def _left_out(self) -> pl.DataFrame:
        """The buildings left out of the scenario, as `incomplete_buildings` lists them."""
        if self.load_curve_type is None:
            return pl.DataFrame(schema=_INCOMPLETE_SCHEMA)
        return self._incomplete(self.load_curve_type)

    @cached_property
    def _weight_factors(self) -> pl.DataFrame:
        """Per state, how many sampled buildings were left out and the factor that makes up for their weight."""
        left_out = self._left_out.select("state", "bldg_id", pl.lit(True).alias("left_out"))
        pool = self._pool.join(left_out, on=["state", "bldg_id"], how="left").with_columns(
            pl.col("left_out").fill_null(False)
        )
        if "weight" in pool.columns:
            before = pl.col("weight").sum()
            after = pl.col("weight").filter(~pl.col("left_out")).sum()
            # No building left out: exactly 1. No building left, or no weight left: there is no factor.
            factor = (
                pl.when(pl.col("left_out").sum() == 0)
                .then(pl.lit(1.0))
                .when(after > 0)
                .then(before / after)
                .otherwise(pl.lit(None, dtype=pl.Float64))
            )
        else:
            factor = pl.lit(None, dtype=pl.Float64)
        return (
            pool.group_by("state")
            .agg(
                pl.len().cast(pl.Int64).alias("buildings"),
                pl.col("left_out").sum().cast(pl.Int64).alias("left_out"),
                factor.alias("weight_factor"),
            )
            .with_columns((pl.col("left_out") / pl.col("buildings")).alias("share_left_out"))
            .select("state", "buildings", "left_out", "share_left_out", "weight_factor")
            .sort("state")
        )

    def weight_factors(self) -> pl.DataFrame:
        """For each state, how many sampled buildings were left out of the scenario and what that does to `weight`.

        The weights of the buildings left out are made up for state by state, so a state
        that loses many buildings does not change another state's weights.

        Returns:
            One row for each state, sorted by state, with the columns `state`, `buildings`
            (the sampled buildings of the state), `left_out` (how many of them are not in
            the scenario), `share_left_out` and `weight_factor`.

        `weight_factor` is the sum of `weight` over the state's sampled buildings, divided
        by the same sum over the ones that are in the scenario. `read_metadata` multiplies
        `weight` by it, so the weights of a state still add up to the homes its sampled
        buildings stood for. It is exactly 1 for a state that lost no building, and null
        when the metadata has no `weight` column.

        Raises:
            NoCompleteBuildingsError: If every building of a state was left out.
        """
        # As any first use of the scenario's buildings does, this warns about the ones left out, or raises.
        _ = self.scenario_bldgs
        return self._weight_factors

    @cached_property
    def scenario_bldgs(self) -> frozenset[int]:
        """The buildings in the scenario: the sampled ones, without those that are incomplete for its load curve type.

        The first use finds the incomplete buildings, and logs one warning if there are any.
        """
        left_out = self._left_out
        if left_out.is_empty():
            return self.sampled_bldgs
        assert self.load_curve_type is not None  # noqa: S101
        by_state = self._weight_factors
        emptied = by_state.filter(pl.col("left_out") == pl.col("buildings"))
        if not emptied.is_empty():
            raise NoCompleteBuildingsError(
                self.load_curve_type,
                dict(emptied.select("state", "buildings").iter_rows()),
                self._how_to_download(left_out.join(emptied, on="state", how="semi")),
            )
        logging.getLogger(__name__).warning(self._describe_left_out(left_out, by_state))
        dropped = set(left_out["bldg_id"].to_list())
        return frozenset(bldg_id for bldg_id in self.sampled_bldgs if bldg_id not in dropped)

    def _how_to_download(self, left_out: pl.DataFrame) -> str:
        """The `bsf` command that downloads the load curves these buildings lack."""
        states = " ".join(left_out["state"].unique().sort().to_list())
        missing_upgrades = {uid for missing in left_out["missing_upgrades"].to_list() for uid in missing}
        upgrades = " ".join(str(uid) for uid in sorted(missing_upgrades))
        release = self.release
        fetch = (
            f"bsf --product {release.product} --release_year {release.year} --weather_file {release.weather}"
            f' --release_version {release.version} --states "{states}" --file_type {self.load_curve_type}'
            f' --upgrade_id "{upgrades}" --sample 0 --output_directory'
        )
        if isinstance(self.data_path, S3Path):
            # bsf downloads to a disk, so the files have to be copied to the bucket afterwards.
            folder = f"{release.key}/{self.load_curve_type}"
            how = (
                "To get the missing load curves, download them to a folder on your disk and copy them to the bucket:\n"
                f"  {fetch} ./data\n"
                f"  aws s3 sync ./data/{folder}/ {self.data_path / release.key / str(self.load_curve_type)}/"
            )
        else:
            how = (
                "To get the missing load curves, run the download again."
                " Per-building files that are already there are left alone:\n"
                f"  {fetch} {self.data_path}"
            )
        return f"{how}\nA building that NREL has no load curve for stays left out after that."

    def _describe_left_out(self, left_out: pl.DataFrame, by_state: pl.DataFrame, examples: int = 5) -> str:
        """The warning about the buildings left out: how many, where, what it does to the weights, and what to download."""
        total = len(self.sampled_bldgs)
        lines = [
            f"{self.load_curve_type}: {len(left_out):,} of the {total:,} buildings sampled for the scenario"
            f" ({len(left_out) / total:.1%}) have no load curve stored at upgrade 0 or at an upgrade the scenario"
            " uses. They are left out of every year, so that each year holds the same buildings."
        ]
        # The buildings come sorted by state and building, so the examples are the lowest IDs.
        missing_at: dict[tuple[str, int], list[int]] = {}
        for state, bldg_id, missing_upgrades in left_out.iter_rows():
            for upgrade in missing_upgrades:
                missing_at.setdefault((state, upgrade), []).append(bldg_id)
        for (state, upgrade), bldg_ids in sorted(missing_at.items()):
            lines.append(
                f"  {state}, upgrade {upgrade}: {_count_buildings(len(bldg_ids))} (example IDs: {bldg_ids[:examples]})"
            )
        changed = by_state.filter(pl.col("left_out") > 0)
        factors = ", ".join(
            f"{state} by {factor:.4f}"
            for state, factor in changed.select("state", "weight_factor").iter_rows()
            if factor is not None
        )
        if "weight" not in self._pool.columns:
            lines.append("The metadata has no weight column, so no weight is changed.")
        elif factors:
            lines.append(
                "In the metadata, the weights of the buildings that remain are multiplied by a factor for each"
                f" state, so that they still add up to the homes the state's sampled buildings stood for: {factors}."
            )
        lines.append(self._how_to_download(left_out))
        lines.append(
            "incomplete_buildings() lists them. To keep them in the scenario, with no rows in the years they have"
            " no load curve, pass load_curve_type=None."
        )
        return "\n".join(lines)

    @cached_property
    def _weight_factor_by_state(self) -> dict[str, float]:
        """The factor `weight` is multiplied by, for the states where it isn't 1. Empty when no weight changes."""
        if self.scenario_bldgs is self.sampled_bldgs:
            return {}
        changed = self._weight_factors.filter(pl.col("weight_factor").is_not_null() & (pl.col("weight_factor") != 1.0))
        return dict(changed.select("state", "weight_factor").iter_rows())

    @cached_property
    def _allocation_plan(self) -> tuple[list[int], dict[int, list[int]]]:
        # The sampled buildings in the order of their set, without the ones left out. With none
        # left out it is the list that has always been shuffled, so the same buildings adopt.
        in_scenario = self.scenario_bldgs
        bldgs = [bldg_id for bldg_id in self.sampled_bldgs if bldg_id in in_scenario]
        self.random.shuffle(bldgs)
        allocations: dict[int, list[int]] = {uid: [] for uid in self._upgrade_ids}
        next_idx = 0
        total = len(bldgs)

        for year_idx in range(self.num_years):
            for uid in self._upgrade_ids:
                target = int(self.scenario[uid][year_idx] * total)
                new = target - len(allocations[uid])
                if new > 0:
                    # Assign contiguous slices once; yearly targets take prefixes.
                    end = next_idx + new
                    allocations[uid].extend(bldgs[next_idx:end])
                    next_idx = end

        return bldgs, allocations

    @cached_property
    def materialized_scenario(self) -> dict[int, dict[int, int]]:
        """Materialize building allocations for all years in the scenario."""
        bldgs, allocations = self._allocation_plan
        total = len(bldgs)
        materialized: dict[int, dict[int, int]] = {}

        for year_idx in range(self.num_years):
            # Start from baseline, then overlay upgrades for this year.
            year_map = dict.fromkeys(bldgs, 0)
            for uid in self._upgrade_ids:
                target = int(self.scenario[uid][year_idx] * total)
                if target:
                    for bldg_id in allocations[uid][:target]:
                        year_map[bldg_id] = uid
            materialized[year_idx] = year_map

        return materialized

    def _validate_years(self, years: list[int] | None) -> list[int]:
        """Validate and resolve years parameter.

        Args:
            years: List of year indices, or None for all years.

        Returns:
            List of valid year indices.

        Raises:
            ValueError: If any year index is out of range.
        """
        if years is None:
            return list(range(self.num_years))

        for year_idx in years:
            if not 0 <= year_idx < self.num_years:
                raise YearOutOfRangeError(year_idx, self.num_years - 1)

        return years

    def _validate_data_availability(self, file_type: FileType) -> None:
        """Validate that baseline and every upgrade of the scenario is stored for every state of the scenario.

        `BuildStockRead.stored_upgrades` is asked which upgrades each state has, so for load
        curves an upgrade counts when either layout holds it.

        Args:
            file_type: Type of data to check (e.g., 'metadata', 'load_curve_15min').

        Raises:
            ScenarioDataNotFoundError: If a state lacks the data of baseline or of a scenario upgrade.
        """
        without = self._states_without(file_type, self._stored_upgrades(file_type))
        if without:
            states_without = {normalize_upgrade_id(str(uid)): states for uid, states in without.items()}
            raise ScenarioDataNotFoundError(file_type, set(states_without), states_without)

    def _available_bldg_ids_by_upgrade(self, file_type: FileType) -> dict[int, frozenset[int]]:
        """The buildings that have load curves of this type stored, for each upgrade the scenario uses.

        The reader is asked, so a building counts when either layout holds it. Empty for a
        file type that isn't stored per building: nothing is checked for those.
        """
        if file_type not in LOAD_CURVE_FILE_TYPES:
            return {}

        stored = self._stored_at_needed_upgrades(file_type)
        return {
            uid: frozenset(stored.filter(pl.col("upgrade") == uid)["bldg_id"].to_list())
            for uid in self._needed_upgrades()
        }

    def _warn_on_missing_ids(
        self,
        file_type: FileType,
        upgrade_id: int,
        year_idx: int,
        requested_ids: list[int],
        available_ids: frozenset[int],
        sample_size: int = 10,
    ) -> None:
        """Warn about the buildings on an upgrade in a year that have no load curve stored at that upgrade."""
        missing = [bldg_id for bldg_id in requested_ids if bldg_id not in available_ids]
        if not missing:
            return
        logger = logging.getLogger(__name__)
        logger.warning(
            "%s: %s of the %s buildings on upgrade %s in year_idx %s have no load curve stored at that upgrade,"
            " so their rows are missing%s",
            file_type,
            len(missing),
            len(requested_ids),
            upgrade_id,
            year_idx,
            f" (example IDs: {missing[:sample_size]})" if sample_size else "",
        )

    def _buildings_by_year(self, years: list[int]) -> list[tuple[int, dict[int, list[int]]]]:
        """The buildings on each upgrade of the scenario, and then the ones at baseline, in each of these years."""
        bldgs, allocations = self._allocation_plan
        total = len(bldgs)
        on_upgrade: dict[int, dict[int, list[int]]] = {uid: {} for uid in self._upgrade_ids}
        at_baseline: dict[int, list[int]] = {}
        for year_idx in years:
            total_adopted = 0
            for uid in self._upgrade_ids:
                target = int(self.scenario[uid][year_idx] * total)
                total_adopted += target
                on_upgrade[uid][year_idx] = allocations[uid][:target]
            # Baseline = remaining buildings after all upgrade allocations.
            at_baseline[year_idx] = bldgs[total_adopted:]
        return [*on_upgrade.items(), (0, at_baseline)]

    def _read_upgrade(
        self, file_type: FileType, upgrade_id: int, bldg_ids_by_year: dict[int, list[int]]
    ) -> pl.LazyFrame | None:
        """Read an upgrade once, for every building that is on it in one of the years.

        A building's rows come back once for each year it is on the upgrade, with that year in `year`.

        Args:
            bldg_ids_by_year: The buildings on the upgrade in each year that is asked for.
        """
        on_upgrade = {year_idx: bldg_ids for year_idx, bldg_ids in bldg_ids_by_year.items() if bldg_ids}
        if not on_upgrade:
            return None
        years_of_building = pl.concat([
            pl.DataFrame({"bldg_id": bldg_ids}, schema={"bldg_id": pl.Int64}).with_columns(
                pl.lit(year_idx, dtype=pl.Int32).alias("year")
            )
            for year_idx, bldg_ids in on_upgrade.items()
        ])
        # A building that stays on the upgrade is in the list of every year, and is read once.
        bldg_ids = years_of_building["bldg_id"].unique(maintain_order=True).to_list()
        lf = self.baseline_reader.read_parquets(file_type, upgrades=str(upgrade_id), building_ids=bldg_ids)
        if file_type == "metadata":
            lf = lf.rename({"upgrade": "upgrade_id"})
            factors = self._weight_factor_by_state
            if factors:
                # Make up for the weight of the buildings left out of the scenario, state by state.
                factor = pl.col("state").replace_strict(factors, default=1.0, return_dtype=pl.Float64)
                lf = lf.with_columns(pl.col("weight") * factor)
        else:
            lf = lf.with_columns(pl.lit(upgrade_id).alias("upgrade_id"))
        if len(on_upgrade) == 1:
            # One year: every building read is in it, so there is nothing to join.
            return lf.with_columns(pl.lit(next(iter(on_upgrade)), dtype=pl.Int32).alias("year"))
        # The join repeats a building's rows once for each year it is on the upgrade.
        columns = lf.collect_schema()
        years_of_building = years_of_building.cast({"bldg_id": columns["bldg_id"]})
        if "year" not in columns:
            return lf.join(years_of_building.lazy(), on="bldg_id", how="inner")
        # NREL's load curves have a `year` column, the calendar year. The scenario's year takes its place.
        return lf.drop("year").join(years_of_building.lazy(), on="bldg_id", how="inner").select(columns.names())

    def _read_data_for_scenario(self, file_type: FileType, years: list[int] | None = None) -> pl.LazyFrame:
        """Read data across upgrades and years without full materialization.

        Each upgrade is read once, however many years are asked for: an upgrade's rows are
        joined to the years in which each building is on it. The rows come upgrade by
        upgrade, baseline last, in no particular order within an upgrade.
        """
        years = sorted(self._validate_years(years))
        self._validate_data_availability(file_type)
        available_ids_by_upgrade = self._available_bldg_ids_by_upgrade(file_type)
        by_upgrade = self._buildings_by_year(years)

        if available_ids_by_upgrade:
            for year_idx in years:
                for upgrade_id, bldg_ids_by_year in by_upgrade:
                    available_ids = available_ids_by_upgrade.get(upgrade_id, frozenset())
                    on_upgrade = bldg_ids_by_year[year_idx]
                    self._warn_on_missing_ids(file_type, upgrade_id, year_idx, on_upgrade, available_ids)

        frames = [
            lf
            for upgrade_id, bldg_ids_by_year in by_upgrade
            if (lf := self._read_upgrade(file_type, upgrade_id, bldg_ids_by_year)) is not None
        ]
        if not frames:
            return pl.LazyFrame({"bldg_id": [], "upgrade_id": [], "year": []})

        return pl.concat(frames, how="vertical_relaxed")

    def read_metadata(self, years: list[int] | None = None) -> pl.LazyFrame:
        """Read metadata for specified years in the scenario.

        Returns a LazyFrame containing metadata for all buildings and years in the
        scenario. Each row represents one building in one year.

        The buildings are the ones in the scenario (`scenario_bldgs`), the same in every
        year. Where buildings were left out of the scenario for incomplete load curves,
        `weight` is multiplied by the factor of the building's state, so that the weights
        of each state add up to what they did with every sampled building: see
        `weight_factors`.

        Each upgrade is read once, however many years are asked for, so one call for
        several years reads less than one call for each year. The rows are in no
        particular order.

        Args:
            years: List of year indices to include (0-indexed), or None for all years.
                Example: [0, 1, 2] or None

        Returns:
            A Polars LazyFrame with columns:
                - bldg_id: Building ID (from sampled baseline)
                - upgrade_id: Upgrade ID for this building in this year (0 or scenario upgrade)
                - year: Year index (0-indexed)
                - ...: Original metadata columns (e.g., in.state, in.vintage, etc.)

        Raises:
            ValueError: If any year index is out of range.
            ScenarioDataNotFoundError: If metadata for scenario upgrades is not on disk.

        Example:
            >>> # Read metadata for all years
            >>> metadata = mus.read_metadata()
            >>> df = metadata.collect()
            >>>
            >>> # Read metadata for specific years
            >>> metadata_early = mus.read_metadata(years=[0, 1])
        """
        return self._read_data_for_scenario("metadata", years)

    def read_load_curve_15min(self, years: list[int] | None = None) -> pl.LazyFrame:
        """Read 15-minute load curve data for specified years in the scenario.

        Each upgrade is read once, however many years are asked for, so one call for
        several years reads less than one call for each year. The rows are in no
        particular order.

        Args:
            years: List of year indices to include, or None for all years.

        Returns:
            A Polars LazyFrame with columns:
                - bldg_id: Building ID
                - upgrade_id: Upgrade ID
                - year: Year index
                - timestamp: Timestamp of the load data
                - ...: Energy columns (e.g., out.electricity.total.energy_consumption)

        Raises:
            ValueError: If any year index is out of range.
            ScenarioDataNotFoundError: If load curve data for scenario upgrades is not on disk.
        """
        return self._read_data_for_scenario("load_curve_15min", years)

    def read_load_curve_hourly(self, years: list[int] | None = None) -> pl.LazyFrame:
        """Read hourly load curve data for specified years in the scenario.

        Each upgrade is read once, however many years are asked for, so one call for
        several years reads less than one call for each year. The rows are in no
        particular order.

        Args:
            years: List of year indices to include, or None for all years.

        Returns:
            A Polars LazyFrame with columns:
                - bldg_id: Building ID
                - upgrade_id: Upgrade ID
                - year: Year index
                - timestamp: Timestamp of the load data
                - ...: Energy columns

        Raises:
            ValueError: If any year index is out of range.
            ScenarioDataNotFoundError: If load curve data for scenario upgrades is not on disk.
        """
        return self._read_data_for_scenario("load_curve_hourly", years)

    def read_load_curve_daily(self, years: list[int] | None = None) -> pl.LazyFrame:
        """Read daily load curve data for specified years in the scenario.

        Each upgrade is read once, however many years are asked for, so one call for
        several years reads less than one call for each year. The rows are in no
        particular order.

        Args:
            years: List of year indices to include, or None for all years.

        Returns:
            A Polars LazyFrame with columns:
                - bldg_id: Building ID
                - upgrade_id: Upgrade ID
                - year: Year index
                - timestamp: Timestamp of the load data
                - ...: Energy columns

        Raises:
            ValueError: If any year index is out of range.
            ScenarioDataNotFoundError: If load curve data for scenario upgrades is not on disk.
        """
        return self._read_data_for_scenario("load_curve_daily", years)

    def read_load_curve_annual(self, years: list[int] | None = None) -> pl.LazyFrame:
        """Read annual load curve data for specified years in the scenario.

        Each upgrade is read once, however many years are asked for, so one call for
        several years reads less than one call for each year. The rows are in no
        particular order.

        Args:
            years: List of year indices to include, or None for all years.

        Returns:
            A Polars LazyFrame with columns:
                - bldg_id: Building ID
                - upgrade_id: Upgrade ID
                - year: Year index
                - ...: Annual energy totals

        Raises:
            ValueError: If any year index is out of range.
            ScenarioDataNotFoundError: If load curve data for scenario upgrades is not on disk.
        """
        return self._read_data_for_scenario("load_curve_annual", years)

    def export_scenario_to_cairo(self, output_path: str | Path | S3Path) -> None:
        """Export scenario to CAIRO-compatible CSV format.

        Creates a CSV file with one row per building of the scenario (`scenario_bldgs`)
        and one column per year. Each cell contains the upgrade ID for that building in
        that year.

        Args:
            output_path: Path where the CSV file should be written (local or S3).

        Output format:
            bldg_id,year_0,year_1,year_2
            405821,0,0,0
            612547,0,4,4
            789234,0,0,8

        Raises:
            ScenarioDataNotFoundError: If data for scenario upgrades is not on disk.

        Example:
            >>> mus.export_scenario_to_cairo("./scenario.csv")
            Exported scenario for 1000 buildings across 3 years to ./scenario.csv
        """
        self._validate_data_availability("metadata")
        bldgs, allocations = self._allocation_plan
        sorted_bldg_ids = sorted(self.scenario_bldgs)
        # Index once for stable, low-overhead column fills.
        idx = {bid: i for i, bid in enumerate(sorted_bldg_ids)}
        total = len(bldgs)

        year_cols = {f"year_{year_idx}": [0] * len(sorted_bldg_ids) for year_idx in range(self.num_years)}
        for year_idx in range(self.num_years):
            col = year_cols[f"year_{year_idx}"]
            # Fill each year column from the precomputed adopter slices.
            for uid in self._upgrade_ids:
                target = int(self.scenario[uid][year_idx] * total)
                if target:
                    for bldg_id in allocations[uid][:target]:
                        col[idx[bldg_id]] = uid

        df = pl.DataFrame({"bldg_id": sorted_bldg_ids, **year_cols})
        resolved = _resolve_path(output_path)
        df.write_csv(str(resolved))

        print(f"Exported scenario for {len(sorted_bldg_ids)} buildings across {self.num_years} years to {resolved}")

    def _resolve_scenario_root(self, path: Path | S3Path | str | None) -> Path | S3Path:
        """Resolve scenario root directory based on optional base path."""
        base_path = self.data_path / self.release.key if path is None else _resolve_path(path)
        return base_path / "mixed_upgrade" / self.scenario_name

    def save_metadata_parquet(self, path: Path | S3Path | str | None = None) -> None:
        """Save mixed upgrade metadata to a partitioned parquet dataset.

        Output structure:
            <path>/<scenario_name>/year=<year_int>/metadata.parquet

        Args:
            path: Optional base path to write to. Defaults to data_path/release/mixed_upgrade.
        """
        scenario_root = self._resolve_scenario_root(path)
        for year_idx in range(self.num_years):
            year_dir = scenario_root / f"year={year_idx}"
            if isinstance(year_dir, Path):
                year_dir.mkdir(parents=True, exist_ok=True)
            output_file = year_dir / "metadata.parquet"
            self.read_metadata(years=[year_idx]).sink_parquet(str(output_file))

    def save_hourly_load_parquet(self, path: Path | S3Path | str | None = None) -> None:
        """Save mixed upgrade hourly load curves to partitioned parquet datasets.

        Output structure:
            <path>/mixed_upgrade/<scenario_name>/year=<year_int>/<bldg_id>-<upgrade_id>.parquet

        Args:
            path: Optional base path to write to. Defaults to the release path.
        """
        scenario_root = self._resolve_scenario_root(path)
        for year_idx in range(self.num_years):
            year_dir = scenario_root / f"year={year_idx}"
            if isinstance(year_dir, Path):
                year_dir.mkdir(parents=True, exist_ok=True)
            df = self.read_load_curve_hourly(years=[year_idx]).collect()
            if df.is_empty():
                continue
            for key, group in df.partition_by(["bldg_id", "upgrade_id"], as_dict=True).items():
                bldg_id, upgrade_id = key
                output_file = year_dir / f"{int(bldg_id)}-{int(upgrade_id)}.parquet"
                group.write_parquet(str(output_file))
