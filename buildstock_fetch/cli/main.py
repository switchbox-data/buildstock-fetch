import contextlib
import importlib.metadata
import logging
import pprint
import re
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Literal, NamedTuple, cast, get_args

import polars as pl
import psutil
import questionary
import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TaskID, TextColumn, TimeElapsedColumn
from rich.table import Table
from typing_extensions import Never

from buildstock_fetch.building_ import Building
from buildstock_fetch.bulk import (
    BULK_FOLDER_SUFFIX,
    DEFAULT_ROWS_PER_FILE,
    DEFAULT_ROWS_PER_ROW_GROUP,
    BuildingsExistError,
    Conversion,
    ConversionError,
    ConvertTo,
    Location,
    TargetNotEmptyError,
    convert_load_curves,
)
from buildstock_fetch.main import FetchResult, fetch_bldg_data
from buildstock_fetch.main_new import DEFAULT_MAX_TASKS, list_buildings
from buildstock_fetch.releases import RELEASES, BuildstockReleases
from buildstock_fetch.shared import FailedDownload
from buildstock_fetch.types import (
    FileType,
    ReleaseVersion,
    ReleaseYear,
    ResCom,
    Sample,
    UpgradeID,
    USStateCode,
    Weather,
    is_valid_state_code,
)

from .inputs import InputsFinal, InputsMaybe

# File types that haven't been implemented yet
UNAVAILABLE_FILE_TYPES: list[str] = []
console = Console()


app = typer.Typer(
    name="buildstock-fetch",
    help="A CLI tool to fetch data from the BuildStock API",
    rich_markup_mode="rich",
    no_args_is_help=False,
)


def _show_app_version(value: bool) -> None:
    if not value:
        return
    try:
        version = importlib.metadata.version("buildstock-fetch")
    except importlib.metadata.PackageNotFoundError:
        console.print("Package not found")
    else:
        console.print(f"buildstock-fetch version {version}")
    raise typer.Exit()


class BuildingsGroup(NamedTuple):
    state: USStateCode
    upgrade_id: UpgradeID
    buildings: list[Building]


LogLevelStr = Literal["critical", "error", "warning", "info", "debug"]


@app.callback(invoke_without_command=True)
def main(  # noqa: C901
    ctx: typer.Context,
    _: Annotated[bool | None, typer.Option("--version", callback=_show_app_version)] = None,
    product: Annotated[ResCom | None, typer.Option("--product", "-p", help='"resstock" or "comstock"')] = None,
    release_year: Annotated[
        ReleaseYear | None, typer.Option("--release_year", "-y", help="Release year (typically 2021 or later)")
    ] = None,
    release_version: Annotated[
        ReleaseVersion | None,
        typer.Option(
            "--release_version",
            "-r",
        ),
    ] = None,
    weather_file: Annotated[Weather | None, typer.Option("--weather_file", "-w")] = None,
    states_raw: Annotated[
        str | None,
        typer.Option(
            "--states",
            "-st",
            help="List of states (multiple can be provided, inside quotes and separated by spaces)",
        ),
    ] = None,
    file_types_raw: Annotated[
        str | None,
        typer.Option(
            "--file_type",
            "-f",
            help="List of file types (multiple can be provided, inside quotes and separated by spaces)",
        ),
    ] = None,
    upgrade_id_raw: Annotated[
        str | None,
        typer.Option(
            "--upgrade_id", "-u", help="Upgrade IDs (multiple can be provided, inside quotes and separated by spaces)"
        ),
    ] = None,
    output_directory: Annotated[
        Path | None, typer.Option("--output_directory", "-o", help='e.g., "data" or "../output"')
    ] = None,
    sample_raw: Annotated[
        int | None,
        typer.Option(
            "--sample",
            "-sm",
            help="Number of building IDs to download across all upgrades. Use 0 for all buildings.",
        ),
    ] = None,
    bldg_ids_file: Annotated[
        Path | None,
        typer.Option(
            "--bldg_ids_file",
            "-b",
            help=(
                "Only download these building IDs: a CSV or Parquet file with a 'bldg_id' column,"
                " or a text file with one ID per line"
            ),
            exists=True,
            dir_okay=False,
            readable=True,
        ),
    ] = None,
    tasks: Annotated[
        int, typer.Option("--tasks", "-t", help="Number of files to download at the same time", min=1, max=100)
    ] = DEFAULT_MAX_TASKS,
    connections: Annotated[int | None, typer.Option("--connections", help="Number of http connections")] = None,
    processing_tasks: Annotated[
        int | None, typer.Option("--processing_tasks", help="Number of processing tasks")
    ] = None,
    redownload: Annotated[
        bool,
        typer.Option(
            "--redownload",
            help=(
                "Download every load curve again. Without it, a load curve that is already in the"
                " output directory is left alone, so running a command again downloads only what is missing"
            ),
        ),
    ] = False,
    loglevel: LogLevelStr = "error",
    logmem: Annotated[bool, typer.Option("--logmem", help="Log memory usage")] = False,
) -> None:
    log_levels: dict[LogLevelStr, int] = {
        "critical": logging.CRITICAL,
        "error": logging.ERROR,
        "warning": logging.WARNING,
        "info": logging.INFO,
        "debug": logging.DEBUG,
    }
    logging.basicConfig(level=log_levels[loglevel], handlers=[RichHandler()])

    if ctx.invoked_subcommand is not None:
        # A subcommand such as `bsf convert` was given: it does the work, not the download below.
        return

    states = _parse_and_validate_states(states_raw) if states_raw else None
    file_types = _parse_and_validate_file_types(file_types_raw) if file_types_raw else None
    upgrade_ids = _parse_and_validate_upgrade_ids(upgrade_id_raw) if upgrade_id_raw else None
    sample = _validate_sample(sample_raw) if sample_raw is not None else None
    bldg_ids = read_bldg_ids_file(bldg_ids_file) if bldg_ids_file is not None else None

    inputs = InputsMaybe(
        product=product,
        release_year=release_year,
        release_version=release_version,
        weather_file=weather_file,
        states=states,
        file_types=file_types,
        upgrade_ids=upgrade_ids,
        output_directory=output_directory,
    )

    inputs_finalized = inputs.is_finalized()

    if not (inputs_finalized or sample):
        console.print(Panel("BuildStock Fetch Interactive CLI", title="BuildStock Fetch CLI", border_style="blue"))
        console.print("Welcome to the BuildStock Fetch CLI!")
        console.print("This tool allows you to fetch data from the NREL BuildStock API.")
        console.print("Please select the release information and file type you would like to fetch:")

    releases = BuildstockReleases.load()

    if inputs.product is None:
        inputs.product = select_product(releases, inputs)

    if inputs.release_year is None:
        inputs.release_year = select_release_year(releases, inputs)

    if inputs.weather_file is None:
        inputs.weather_file = select_weather_file(releases, inputs)

    if inputs.release_version is None:
        inputs.release_version = select_release_version(releases, inputs)

    if inputs.upgrade_ids is None:
        inputs.upgrade_ids = select_upgrade_ids(releases, inputs)

    if inputs.states is None:
        inputs.states = select_states()

    if inputs.file_types is None:
        inputs.file_types = select_file_types(releases, inputs)

    if inputs.output_directory is None:
        inputs.output_directory = select_output_directory()

    inputs_final = InputsFinal.from_finalized_maybe(inputs)

    if not inputs_finalized:
        if not verify_inputs(inputs_final):
            cancel()
        display_cli_args(inputs_final, tasks, connections, processing_tasks, sample, bldg_ids_file, redownload)

    display_download_parameters(inputs_final)
    release = releases.filter_one(**inputs.as_filter())

    if "trip_schedules" in inputs.file_types:
        for state in inputs.states:
            if state not in release.trip_schedule_states:
                console.print(f"[yellow]The following state is not available for trip schedules: {state}[/yellow]")

    if "weather" in inputs.file_types:
        for state in sorted(inputs.states):
            if state not in release.weather_map_available_states:
                console.print(f"[yellow]The following state is not available for weather files: {state}[/yellow]")

    building_groups = fetch_building_groups(inputs_final)
    if bldg_ids is not None:
        building_groups = filter_building_groups_by_id(building_groups, bldg_ids)
    if sample is not None:
        buildings: set[Building] = set()
        for group in building_groups:
            buildings |= set(select_buildings_for_sample(group.buildings, sample))
    else:
        buildings = get_buildings_sample(building_groups)

    # The command only collects the request. fetch_bldg_data, the Python API, does the download.
    with log_memory_every(10) if logmem else contextlib.nullcontext():
        result = fetch_bldg_data(
            buildings,
            inputs_final.file_types,
            inputs_final.output_directory,
            max_tasks=tasks,
            max_connections=connections,
            max_processing_tasks=processing_tasks,
            redownload=redownload,
        )
    display_download_summary(result)
    if not result.ok:
        # A script that runs bsf has only the exit code to tell that files are missing.
        # Files NREL does not have are not an error: no run can get them, and they are
        # warned about above.
        raise typer.Exit(1)


@app.command("convert")
def convert(
    data_directory: Annotated[
        str,
        typer.Argument(
            help='The folder that holds the release folders: e.g. "data", or "s3://my-bucket/data"',
        ),
    ],
    release: Annotated[
        str,
        typer.Argument(
            help=(
                'The name of the release folder inside the data folder, which holds "load_curve_hourly" and the'
                ' other file types: e.g. "res_2024_amy2018_2", or "res_2024_amy2018_2_sb"'
            ),
        ),
    ],
    to: Annotated[
        ConvertTo,
        typer.Option(
            "--to",
            help=(
                'The layout to write: "bulk" (a few large files, sorted by PUMA), "per_building" (one file per'
                ' building), or "both" (whichever of the two each file type, state and upgrade does not have yet)'
            ),
        ),
    ] = "bulk",
    metadata: Annotated[
        str | None,
        typer.Option(
            "--metadata",
            help=(
                "When writing the bulk layout, where each building's PUMA is read from, as a path inside the data"
                ' folder: a metadata folder, or one Parquet file. Default: the release\'s own "metadata" folder'
            ),
        ),
    ] = None,
    file_types_raw: Annotated[
        str | None,
        typer.Option(
            "--file_type",
            "-f",
            help="Load curve types to convert (multiple can be provided, inside quotes and separated by spaces). Default: all found",
        ),
    ] = None,
    states_raw: Annotated[
        str | None,
        typer.Option(
            "--states",
            "-st",
            help="States to convert (multiple can be provided, inside quotes and separated by spaces). Default: all found",
        ),
    ] = None,
    upgrade_id_raw: Annotated[
        str | None,
        typer.Option(
            "--upgrade_id",
            "-u",
            help="Upgrade IDs to convert (multiple can be provided, inside quotes and separated by spaces). Default: all found",
        ),
    ] = None,
    bldg_ids_file: Annotated[
        Path | None,
        typer.Option(
            "--bldg_ids_file",
            "-b",
            help=(
                "With --to per_building, only write these building IDs: a CSV or Parquet file with a"
                " 'bldg_id' column, or a text file with one ID per line"
            ),
            exists=True,
            dir_okay=False,
            readable=True,
        ),
    ] = None,
    bsf_version: Annotated[
        str | None,
        typer.Option(
            "--bsf_version",
            help="When writing the bulk layout, the bsf version that downloaded the files, e.g. 1.6.7. Left empty if not given",
        ),
    ] = None,
    rows_per_row_group: Annotated[
        int,
        typer.Option("--rows_per_row_group", help="When writing the bulk layout, the most rows in a row group", min=1),
    ] = DEFAULT_ROWS_PER_ROW_GROUP,
    rows_per_file: Annotated[
        int, typer.Option("--rows_per_file", help="When writing the bulk layout, the most rows in a file", min=1)
    ] = DEFAULT_ROWS_PER_FILE,
    replace: Annotated[
        bool,
        typer.Option(
            "--replace",
            help=(
                "When writing the bulk layout: delete what a target folder already holds, and write the converted"
                " data there. When writing per-building files: overwrite the files of the buildings being converted"
            ),
        ),
    ] = False,
    workers: Annotated[
        int | None,
        typer.Option(
            "--workers",
            help="Number of files to work on at the same time. Each needs about 1.5 GB of memory at the default sizes. Default: 4",
            min=1,
        ),
    ] = None,
) -> None:
    """Convert the load curves of one release between the per-building and the bulk layout, on disk or in S3.

    Give the folder that holds the release folders, then the name of the release folder.

    The bulk layout holds each state and upgrade in a few large files, sorted by PUMA.

    It is written to a folder next to the per-building one: load_curve_hourly_bulk next to load_curve_hourly.

    The source files are left as they are.
    """
    columns = (
        TextColumn("{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("{task.fields[unit]}"),
        TimeElapsedColumn(),
    )
    with Progress(*columns, console=console) as progress:
        tasks: dict[Location, TaskID] = {}

        def show_progress(folder: Location, done: int, total: int) -> None:
            if folder not in tasks:
                # The last three parts: file type, state and upgrade.
                parts = re.split(r"[/\\]", str(folder).rstrip("/\\"))[-3:]
                # Writing the bulk layout counts buildings; writing per-building files counts row groups.
                unit = "buildings" if parts[0].endswith(BULK_FOLDER_SUFFIX) else "row groups"
                tasks[folder] = progress.add_task("/".join(parts), total=total, unit=unit)
            progress.update(tasks[folder], completed=done)

        try:
            conversion = convert_load_curves(
                data_directory,
                release,
                to,
                metadata=metadata,
                file_types=re.split(" +", file_types_raw.strip()) if file_types_raw else None,
                states=_parse_and_validate_states(states_raw) if states_raw else None,
                upgrades=_parse_and_validate_upgrade_ids(upgrade_id_raw) if upgrade_id_raw else None,
                bldg_ids=read_bldg_ids_file(bldg_ids_file) if bldg_ids_file is not None else None,
                bsf_version=bsf_version,
                rows_per_row_group=rows_per_row_group,
                rows_per_file=rows_per_file,
                replace=replace,
                max_workers=workers,
                on_progress=show_progress,
            )
        except (TargetNotEmptyError, BuildingsExistError, ConversionError, ValueError, OSError) as error:
            # OSError covers a file that can't be read or written, on disk or in S3.
            progress.stop()
            console.print(str(error), style="red", markup=False, highlight=False)
            raise typer.Exit(1) from None
    display_conversion_summary(conversion, to)


def display_conversion_summary(conversion: Conversion, to: ConvertTo) -> None:
    titles = {
        "bulk": "Converted to the bulk layout",
        "per_building": "Converted to per-building files",
        "both": "Converted to the layout that was missing or incomplete",
    }
    written_as = {"bulk": "Bulk layout", "per_building": "Per-building files"}
    table = Table(title=titles[to])
    for heading in ("File type", "State", "Upgrade", "Written as", "Buildings", "Files"):
        table.add_column(heading)
    for folder in conversion.folders:
        table.add_row(
            folder.file_type,
            folder.state,
            folder.upgrade,
            written_as[folder.layout],
            str(folder.buildings),
            str(folder.files),
        )
    console.print(table)
    if conversion.folders:
        console.print("Written to:")
    for folder in conversion.folders:
        console.print(f"  {folder.target}", markup=False, highlight=False, soft_wrap=True)
    if conversion.already_in_both:
        console.print(
            f"{len(conversion.already_in_both)} folder(s) were already stored in both layouts, with the same buildings"
            " in both, so nothing was written for them."
        )
    if conversion.differences:
        console.print(
            f"{len(conversion.differences)} folder(s) were stored in both layouts, but not with the same buildings."
            " Both layouts now hold every building of either:"
        )
        for difference in conversion.differences:
            console.print(f"  {difference}", markup=False, highlight=False, soft_wrap=True)
    elif not conversion.folders and not conversion.already_in_both:
        console.print("[yellow]None of the requested buildings were found, so nothing was written.[/yellow]")
    not_found = sorted(conversion.bldg_ids_not_found)
    if not_found:
        shown = ", ".join(str(bldg_id) for bldg_id in not_found[:MAX_FAILED_DOWNLOADS_LISTED])
        more = (
            f" and {len(not_found) - MAX_FAILED_DOWNLOADS_LISTED} more"
            if len(not_found) > MAX_FAILED_DOWNLOADS_LISTED
            else ""
        )
        console.print(f"[yellow]{len(not_found)} requested building(s) were not found: {shown}{more}[/yellow]")


@contextlib.contextmanager
def log_memory_every(seconds: float) -> Iterator[None]:
    """Print this process's memory use every `seconds` seconds, until the block ends."""
    done = threading.Event()

    def report() -> None:
        while not done.wait(seconds):
            print_memory_info()

    reporter = threading.Thread(target=report, name="buildstock-fetch-logmem", daemon=True)
    reporter.start()
    try:
        yield
    finally:
        done.set()
        reporter.join()


def select_product(releases: BuildstockReleases, inputs: InputsMaybe) -> ResCom:
    available_releases = releases.filter_at_least_one(**inputs.as_filter())
    products = sorted(available_releases.products)
    products.reverse()
    result = cast(ResCom | None, questionary.select("Select product type", choices=products).ask())
    return cast(ResCom, result) or cancel()


def select_release_year(releases: BuildstockReleases, inputs: InputsMaybe) -> ReleaseYear:
    available_releases = releases.filter_at_least_one(**inputs.as_filter())
    years = sorted(available_releases.years)
    years.reverse()
    result = cast(ReleaseYear | None, questionary.select("Select release year:", choices=years).ask())
    return cast(ReleaseYear, result) or cancel()


def select_weather_file(releases: BuildstockReleases, inputs: InputsMaybe) -> Weather:
    available_releases = releases.filter_at_least_one(**inputs.as_filter())
    desired_order = ["tmy3", "amy2018", "amy2012"]
    weathers = sorted(available_releases.weathers, key=lambda _: desired_order.index(_))
    result = cast(Weather | None, questionary.select("Select weather file", choices=weathers).ask())
    return cast(Weather, result) or cancel()


def select_release_version(releases: BuildstockReleases, inputs: InputsMaybe) -> ReleaseVersion:
    available_releases = releases.filter_at_least_one(**inputs.as_filter())
    versions = set(available_releases.versions)
    if (
        inputs.product == "resstock"
        and inputs.weather_file == "tmy3"
        and inputs.release_year == "2024"
        and "1" in versions
    ):
        versions.remove("1")
    desired_order = ["2", "1.1", "1"]
    versions_sorted = sorted(versions, key=lambda _: desired_order.index(_))
    result = cast(ReleaseVersion | None, questionary.select("Select release version:", choices=versions_sorted).ask())
    return cast(ReleaseVersion, result) or cancel()


def select_upgrade_ids(releases: BuildstockReleases, inputs: InputsMaybe) -> set[UpgradeID]:
    release = releases.filter_one(**inputs.as_filter())
    upgrades_sorted = sorted(release.upgrades_with_descriptions, key=lambda _: int(_.id))
    choices = [
        questionary.Choice(
            title=f"{upgrade.id}: {upgrade.description}" if upgrade.description else str(upgrade.id), value=upgrade.id
        )
        for upgrade in upgrades_sorted
    ]
    result = cast(
        list[UpgradeID],
        questionary.checkbox(
            "Select upgrade ids:",
            choices=choices,
            instruction="Use spacebar to select/deselect options, 'a' to select all, 'i' to invert selection, enter to confirm",
            validate=lambda answer: "You must select at least one upgrade id" if len(answer) == 0 else True,
        ).ask(),
    )
    if not result:
        cancel()
    return set(result)


def select_states() -> set[USStateCode]:
    states = sorted(get_args(USStateCode))
    result = cast(
        list[USStateCode],
        questionary.checkbox(
            "Select states:",
            choices=states,
            instruction="Use spacebar to select/deselect options, enter to confirm",
            validate=lambda answer: "You must select at least one state" if len(answer) == 0 else True,
        ).ask(),
    )
    if not result:
        cancel()
    return set(result)


def select_file_types(releases: BuildstockReleases, inputs: InputsMaybe) -> set[FileType]:
    available_releases = releases.filter_at_least_one(**inputs.as_filter())
    choices: list[questionary.Choice] = []
    if "metadata" in available_releases.file_types:
        choices.append(_category_choice("Metadata"))
        choices.append(_filetype_choice("metadata"))

    end_use_load_curves = (
        "load_curve_15min",
        "load_curve_hourly",
        "load_curve_daily",
        "load_curve_monthly",
        "load_curve_annual",
    )
    if set(end_use_load_curves) & available_releases.file_types:
        choices.append(_category_choice("End Use Load Curves"))
        choices.extend(_filetype_choice(ft) for ft in end_use_load_curves if ft in available_releases.file_types)

    simulation_files = (
        "hpxml",
        "schedule",
    )
    if set(simulation_files) & available_releases.file_types:
        choices.append(_category_choice("Simulation Files"))
        choices.extend(_filetype_choice(ft) for ft in simulation_files if ft in available_releases.file_types)

    if "weather" in available_releases.file_types:
        choices.append(_category_choice("Weather"))
        choices.append(_filetype_choice("weather"))

    result = cast(
        list[FileType],
        questionary.checkbox(
            "Select file type:",
            choices=choices,
            instruction="Use spacebar to select/deselect options, enter to confirm",
            validate=lambda answer: "You must select at least one file type" if len(answer) == 0 else True,
        ).ask(),
    )
    if not result:
        cancel()
    return set(result)


def select_output_directory() -> Path:
    result = cast(
        str,
        questionary.path(
            "Select output directory:",
            default=str(Path.cwd() / "data"),
            only_directories=True,
            validate=_validate_output_directory,
        ).ask(),
    )
    return Path(result)


def verify_inputs(inputs: InputsFinal) -> bool:
    console = Console()
    table = Table(title="Please verify your selections:")
    table.add_column("Field", style="cyan", no_wrap=True)
    table.add_column("Value", style="magenta")

    table.add_row("product", pprint.pformat(inputs.product))
    table.add_row("release_year", pprint.pformat(inputs.release_year))
    table.add_row("weather_file", pprint.pformat(inputs.weather_file))
    table.add_row("release_version", pprint.pformat(inputs.release_version))
    table.add_row("upgrade_ids", pprint.pformat(sorted(str(_) for _ in inputs.upgrade_ids)))
    table.add_row("states", pprint.pformat(sorted(inputs.states)))
    table.add_row("file_type", pprint.pformat(sorted(inputs.file_types, key=get_args(FileType).index)))
    table.add_row("output_directory", pprint.pformat(inputs.output_directory))

    console.print(Panel(table, border_style="green"))

    try:
        result = cast(bool | None, questionary.confirm("Are these selections correct?", default=True).ask())
    except KeyboardInterrupt:
        cancel()

    if result is False:
        cancel(1)

    if result is None:
        cancel()

    return bool(result)


def get_buildings_sample(building_groups: list[BuildingsGroup]) -> set[Building]:
    total_buildings = sum(len(_.buildings) for _ in building_groups)
    console.print(f"\nThere are {total_buildings} files for this release")
    for group in building_groups:
        console.print(f"  • State {group.state}, Upgrade {group.upgrade_id}: {len(group.buildings)} buildings")

    choice = cast(
        str | None,
        questionary.select(
            "Would you like to download all files or a sample of them?",
            choices=["Download all files", "Download a sample"],
        ).ask(),
    )

    if not choice:
        cancel()

    result: set[Building] = set()
    if choice == "Download all files":
        for group in building_groups:
            result |= set(group.buildings)
        return result

    for group in building_groups:
        total_for_state_upgrade = len(group.buildings)
        sample_size_str = cast(
            str | None,
            questionary.text(
                f"Enter the number of files to download for State {group.state}, Upgrade {group.upgrade_id} (0-{total_for_state_upgrade}):",
                validate=lambda text, max_val=total_for_state_upgrade: (
                    (text.isdigit() and 0 <= int(text) <= max_val)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
                    or f"Please enter a number between 0 and {max_val}"
                ),
            ).ask(),
        )

        if sample_size_str is None:
            cancel()

        sample_size = int(sample_size_str)
        if sample_size == 0:
            console.print(
                f"[yellow]No files will be downloaded for State {group.state}, Upgrade {group.upgrade_id}.[/yellow]"
            )
            continue
        selected_for_state_upgrade = group.buildings[:sample_size]
        result |= set(selected_for_state_upgrade)
        console.print(
            f"[green]Selected {sample_size} buildings for State {group.state}, Upgrade {group.upgrade_id}.[/green]"
        )
    if not result:
        console.print("[yellow]No files selected for download.[/yellow]")
    return result


def display_cli_args(
    inputs: InputsFinal,
    tasks: int,
    connections: int | None,
    processing_tasks: int | None,
    sample: Sample | None,
    bldg_ids_file: Path | None = None,
    redownload: bool = False,
) -> None:
    console.print("[blue]Paste this in the command line to launch the script again with the same arguments[/]")
    display = (
        "bsf \\\n\t"
        f"--product {inputs.product}\\\n\t"
        f"--release_year {inputs.release_year}\\\n\t"
        f"--weather_file {inputs.weather_file}\\\n\t"
        f"--release_version {inputs.release_version}\\\n\t"
        f'--states "{" ".join(sorted(inputs.states))}"\\\n\t'
        f'--file_type "{" ".join(sorted(inputs.file_types, key=get_args(FileType).index))}"\\\n\t'
        f'--upgrade_id "{" ".join(map(str, sorted(inputs.upgrade_ids)))}"\\\n\t'
        f'--output_directory "{inputs.output_directory.as_posix()}"\\\n\t'
        f"--tasks {tasks}"
    )
    if connections is not None:
        display += f"\\\n\t--connections {connections}"
    if processing_tasks is not None:
        display += f"\\\n\t--processing-tasks {processing_tasks}"
    if sample is not None:
        display += f"\\\n\t--sample {0 if sample == 'all' else sample}"
    if bldg_ids_file is not None:
        display += f'\\\n\t--bldg_ids_file "{bldg_ids_file.resolve().as_posix()}"'
    if redownload:
        display += "\\\n\t--redownload"
    console.print(display)
    questionary.press_any_key_to_continue().ask()


def display_download_parameters(inputs: InputsFinal) -> None:
    display = (
        "Downloading data for:\n"
        f"Product: {inputs.product}\n"
        f"Release year: {inputs.release_year}\n"
        f"Weather file: {inputs.weather_file}\n"
        f"Release version: {inputs.release_version}\n"
        f"States: {sorted(inputs.states)}\n"
        f"File type: {sorted(inputs.file_types, key=get_args(FileType).index)}\n"
        f"Upgrade ids: {[str(_) for _ in sorted(inputs.upgrade_ids)]}\n"
        f"Output directory: {inputs.output_directory}\n"
    )
    console.print(display)


MAX_FAILED_DOWNLOADS_LISTED = 20


def display_download_summary(result: FetchResult) -> None:
    paths, _ = result
    console.print(f"\n[green]Downloaded {len(paths)} files.[/green]")
    if result.already_there:
        console.print(
            f"{len(result.already_there)} load curve files were already there and were not downloaded again."
            " To download them again, add --redownload."
        )
    not_found = result.not_found_failures
    if not_found:
        console.print(
            f"[yellow]{len(not_found)} files are missing because NREL does not have them."
            " Running the command again will not get them:[/yellow]"
        )
        _display_paths(not_found, "yellow")
    processing = result.processing_failures
    if processing:
        console.print(
            f"[red]{len(processing)} files were downloaded but could not be built."
            " Running the command again will give the same error:[/red]"
        )
        _display_paths(processing, "red")
    # Network failures of load curves, and the failures of the other file types, which have no kind.
    not_downloaded = [failure for failure in result.failures if failure.kind in ("network", None)]
    if not_downloaded:
        console.print(
            f"[red]{len(not_downloaded)} files could not be downloaded."
            " Run the same command again to download only what is missing:[/red]"
        )
        _display_paths(not_downloaded, "red")
    for log in result.error_logs:
        console.print("The load curves that are missing are listed in:")
        console.print(f"  {log}", markup=False, highlight=False)


def _display_paths(failures: list[FailedDownload], style: str) -> None:
    for failure in failures[:MAX_FAILED_DOWNLOADS_LISTED]:
        console.print(f"  {failure.path}", style=style, markup=False, highlight=False)
    if len(failures) > MAX_FAILED_DOWNLOADS_LISTED:
        console.print(f"  and {len(failures) - MAX_FAILED_DOWNLOADS_LISTED} more", style=style, markup=False)


def fetch_building_groups(inputs: InputsFinal) -> list[BuildingsGroup]:
    release = RELEASES.filter_one(**inputs.as_filter())
    return [
        BuildingsGroup(
            state,
            upgrade,
            list_buildings(release.key, state, upgrade),
        )
        for state in sorted(inputs.states)
        for upgrade in sorted(inputs.upgrade_ids)
    ]


class InvalidBldgIdsFileError(typer.BadParameter):
    def __init__(self, path: Path, problem: str) -> None:
        super().__init__(f"{path}: {problem}", param_hint="--bldg_ids_file")


def read_bldg_ids_file(path: Path) -> set[int]:
    """Read the building IDs to download from a file.

    CSV and Parquet files must have a `bldg_id` column; other columns are ignored.
    Any other file is read as plain text with one ID per line; blank lines and
    lines starting with `#` are skipped.

    Raises:
        InvalidBldgIdsFileError: if the file has no IDs, or an ID is not an integer.
    """
    suffix = path.suffix.lower()
    if suffix in (".csv", ".parquet"):
        frame = pl.scan_parquet(path) if suffix == ".parquet" else pl.scan_csv(path)
        if "bldg_id" not in frame.collect_schema().names():
            raise InvalidBldgIdsFileError(path, "no 'bldg_id' column")
        try:
            column = frame.select(pl.col("bldg_id").cast(pl.Int64)).collect()["bldg_id"]
        except pl.exceptions.InvalidOperationError as e:
            raise InvalidBldgIdsFileError(path, "'bldg_id' values must be integers") from e
        bldg_ids = set(column.drop_nulls().to_list())
    else:
        lines = (line.strip() for line in path.read_text().splitlines())
        try:
            bldg_ids = {int(line) for line in lines if line and not line.startswith("#")}
        except ValueError as e:
            raise InvalidBldgIdsFileError(path, str(e)) from e

    if not bldg_ids:
        raise InvalidBldgIdsFileError(path, "contains no building IDs")
    return bldg_ids


def filter_building_groups_by_id(building_groups: list[BuildingsGroup], bldg_ids: set[int]) -> list[BuildingsGroup]:
    """Keep only the buildings whose ID is in `bldg_ids`, and warn about IDs not found in any group."""
    filtered = [
        group._replace(buildings=[building for building in group.buildings if building.id in bldg_ids])
        for group in building_groups
    ]
    missing = bldg_ids - {building.id for group in filtered for building in group.buildings}
    if missing:
        preview = ", ".join(map(str, sorted(missing)[:10])) + (", ..." if len(missing) > 10 else "")
        console.print(
            f"[yellow]{len(missing)} of {len(bldg_ids)} building IDs were not found in the selected"
            f" release, states, and upgrades: {preview}[/yellow]"
        )
    return filtered


def select_buildings_for_sample(buildings: list[Building], sample: Sample) -> list[Building]:
    # --sample 0 is validated to "all"; that must mean the full list, not all-but-last.
    if sample == "all":
        return buildings
    return buildings[:sample]


def _category_choice(name: str) -> questionary.Choice:
    return questionary.Choice(title=f"--- {name} ---", value=None, disabled=True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]


def _filetype_choice(file_type: FileType) -> questionary.Choice:
    return questionary.Choice(title=file_type, value=file_type)


def _validate_output_directory(output_directory: str) -> bool | str:
    try:
        path = Path(output_directory)
        _ = path.resolve()
    except (OSError, ValueError):
        return "Please enter a valid directory path"
    else:
        return True


def _parse_and_validate_states(value: str) -> set[USStateCode]:
    states = [v for _ in re.split(" +", value) if (v := _.upper().strip())]
    bad_states = [state for state in states if not is_valid_state_code(state)]
    if bad_states:
        raise typer.BadParameter(message=", ".join(bad_states), param_hint="states")
    return set(cast(list[USStateCode], states))


def _parse_and_validate_file_types(value: str) -> set[FileType]:
    allowed_values = get_args(FileType)
    file_types_raw = [_.strip() for _ in re.split(" +", value)]
    bad_file_types = [_ for _ in file_types_raw if _ not in allowed_values]
    if bad_file_types:
        raise typer.BadParameter(message=", ".join(bad_file_types), param_hint="file_type")
    return cast(set[FileType], set(file_types_raw))


def _parse_and_validate_upgrade_ids(value: str) -> set[UpgradeID]:
    return {UpgradeID(_.strip()) for _ in re.split(" +", value)}


def _validate_sample(value: int) -> Sample:
    if value < 0:
        raise typer.BadParameter(message=str(value), param_hint="sample")
    if value == 0:
        return "all"
    return value


def cancel(result: int = 0, message: str = "Operation cancelled by user.") -> Never:
    console.print(f"\n[red]{message}[/red]")
    raise typer.Exit(result) from None


def print_memory_info() -> None:
    process = psutil.Process()
    rss_mb = cast(int, process.memory_info().rss) / (1024 * 1024)
    print(f"RSS Memory Usage = {rss_mb:.2f} MB")


if __name__ == "__main__":
    app()
