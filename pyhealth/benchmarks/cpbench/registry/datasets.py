"""Dataset registry for CPBench: declared specs, data-root resolution, cached loading.

Which datasets CPBench knows about, and how each one is built, is declared in
``configs/datasets.yaml`` (structure only: dataset class, tables, constructor
arguments, a file that proves a root is the right one, and the shift axes the data
supports). Where the data lives is never part of the package. Roots are looked up,
in order, from an explicit ``roots`` mapping, a ``CPBENCH_ROOT_<NAME>`` environment
variable, and a local YAML file named by ``CPBENCH_DATA_ROOTS``.

Every load goes through a persistent, explicit cache directory
(``cache_root`` or ``CPBENCH_CACHE_DIR``). PyHealth keys the cache on the dataset
root, tables, config and ``dev`` flag, so the expensive event table of a large dataset
is built once and reused by every later run.

Two profiles are defined. ``smoke`` loads PyHealth's ``dev=True`` subset (a few
hundred to a thousand patients) and exists to exercise the whole pipeline without
paying for a full load. ``full`` loads everything.

Examples:
    >>> from pyhealth.benchmarks.cpbench.registry import list_datasets
    >>> "mimic4" in list_datasets()
    True
"""

from __future__ import annotations

import glob
import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

PROFILES: tuple[str, ...] = ("smoke", "full")
ROOTS_FILE_ENV = "CPBENCH_DATA_ROOTS"
ROOT_ENV_PREFIX = "CPBENCH_ROOT_"
CACHE_ENV = "CPBENCH_CACHE_DIR"

_SPEC_REQUIRED = {"dataset_class", "modality", "root_marker"}
# a pooled entry has no root of its own: each member is found as its own entry
_POOLED_REQUIRED = {"dataset_class", "modality", "pooled"}
_POOLED_OPTIONAL = {"num_workers", "description"}
_SPEC_OPTIONAL = {
    "root_kwarg",
    "tables_kwarg",
    "tables",
    "init_kwargs",
    "shift_axes",
    "axis_sources",
    "num_workers",
    "description",
}


class UnknownDatasetError(KeyError):
    """Raised when a dataset name is not declared in the registry.

    Examples:
        >>> issubclass(UnknownDatasetError, KeyError)
        True
    """


class DatasetRootError(FileNotFoundError):
    """Raised when a dataset root is missing, unset, or not the expected dataset.

    Examples:
        >>> issubclass(DatasetRootError, FileNotFoundError)
        True
    """


@dataclass(frozen=True)
class DatasetSpec:
    """Declarative description of one benchmark dataset.

    Attributes:
        name: Registry key, for example ``"mimic4"``.
        dataset_class: Name of the class in ``pyhealth.datasets``.
        modality: One of ``ecg``, ``eeg``, ``ehr``, ``ehr_timeseries``, ``imaging``,
            ``omics``, ``sleep``, ``text``.
        root_marker: Glob, relative to the root, that must match at least one file
            or directory. It catches a wrong or partially mounted path early.
        root_kwarg: Constructor argument that receives the root.
        tables_kwarg: Constructor argument that receives ``tables``, or ``None`` for
            datasets that take no table list.
        tables: Default tables to load.
        init_kwargs: Extra constructor arguments. String values may use
            ``{cache_root}``, replaced by the resolved cache root.
        shift_axes: Shift axes the data supports, each mapped to the
            ``table.column`` it is derived from.
        axis_sources: For each shift axis, where to read each patient's group:
            the ``file`` under the root (``.gz`` optional), its ``patient_id``
            column and the ``column`` holding the group. With ``lookup``
            (``file`` and ``column``), that value is looked up in a second table
            keyed by the same column name, as an eICU hospital id gives its region.
        num_workers: Default worker count for dataset construction.
        description: Free-text note.

    Examples:
        >>> spec = get_spec("mimic3")  # doctest: +SKIP
    """

    name: str
    dataset_class: str
    modality: str
    root_marker: str
    root_kwarg: str = "root"
    tables_kwarg: str | None = None
    tables: tuple[str, ...] = ()
    init_kwargs: Mapping[str, Any] = field(default_factory=dict)
    shift_axes: Mapping[str, str] = field(default_factory=dict)
    axis_sources: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    num_workers: int = 4
    description: str = ""
    pooled: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


class _UniqueKeyLoader(yaml.SafeLoader):
    """A safe YAML loader that rejects duplicate mapping keys."""


def _construct_unique_mapping(loader: yaml.SafeLoader, node: yaml.Node, deep=False):
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise ValueError(f"duplicate key {key!r} at line {key_node.start_mark.line + 1}")
        seen.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep)


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


def default_config_path() -> Path:
    """Return the path of the packaged ``datasets.yaml``.

    Examples:
        >>> default_config_path().name
        'datasets.yaml'
    """
    return Path(
        str(resources.files("pyhealth.benchmarks.cpbench").joinpath("configs"))
    ) / "datasets.yaml"


def _build_spec(name: str, raw: Mapping[str, Any]) -> DatasetSpec:
    if not isinstance(raw, Mapping):
        raise ValueError(f"dataset {name!r}: expected a mapping, got {type(raw).__name__}")  # noqa: TRY004 - a bad config value is a ValueError here
    if "pooled" in raw:
        return _build_pooled_spec(name, raw)
    missing = _SPEC_REQUIRED - set(raw)
    if missing:
        raise ValueError(f"dataset {name!r}: missing required keys {sorted(missing)}")
    unknown = set(raw) - _SPEC_REQUIRED - _SPEC_OPTIONAL
    if unknown:
        raise ValueError(f"dataset {name!r}: unknown keys {sorted(unknown)}")
    tables = tuple(raw.get("tables") or ())
    if tables and not raw.get("tables_kwarg"):
        raise ValueError(f"dataset {name!r}: 'tables' given without 'tables_kwarg'")
    if raw.get("tables_kwarg") and not tables:
        raise ValueError(f"dataset {name!r}: 'tables_kwarg' given without 'tables'")
    shift_axes = dict(raw.get("shift_axes") or {})
    sources = dict(raw.get("axis_sources") or {})
    for axis, source in sources.items():
        if axis not in shift_axes:
            raise ValueError(f"dataset {name!r}: axis_sources names {axis!r}, which is not a shift axis")
        required = {"file", "patient_id", "column"}
        if not isinstance(source, Mapping) or not required <= set(source) <= required | {"lookup"}:
            raise ValueError(
                f"dataset {name!r}: axis_sources[{axis!r}] needs file, patient_id and column, "
                "and optionally lookup"
            )
        lookup = source.get("lookup")
        if "lookup" in source and (
            not isinstance(lookup, Mapping) or set(lookup) != {"file", "column"}
        ):
            raise ValueError(
                f"dataset {name!r}: axis_sources[{axis!r}].lookup needs exactly file and column"
            )
    return DatasetSpec(
        name=name,
        dataset_class=str(raw["dataset_class"]),
        modality=str(raw["modality"]),
        root_marker=str(raw["root_marker"]),
        root_kwarg=str(raw.get("root_kwarg", "root")),
        tables_kwarg=raw.get("tables_kwarg"),
        tables=tables,
        init_kwargs=dict(raw.get("init_kwargs") or {}),
        shift_axes=shift_axes,
        axis_sources={axis: dict(src) for axis, src in sources.items()},
        num_workers=int(raw.get("num_workers", 4)),
        description=str(raw.get("description", "")),
    )


def _build_pooled_spec(name: str, raw: Mapping[str, Any]) -> DatasetSpec:
    missing = _POOLED_REQUIRED - set(raw)
    unknown = set(raw) - _POOLED_REQUIRED - _POOLED_OPTIONAL
    if missing or unknown:
        raise ValueError(
            f"dataset {name!r}: pooled entries need {sorted(_POOLED_REQUIRED)} and may give "
            f"{sorted(_POOLED_OPTIONAL)}"
        )
    members = raw["pooled"]
    valid = isinstance(members, Mapping) and len(members) >= 2 and all(
        isinstance(m, Mapping) and set(m) == {"dataset", "tables"} for m in members.values()
    )
    if not valid:
        raise ValueError(
            f"dataset {name!r}: 'pooled' maps two or more registered datasets to "
            "their dataset class and tables"
        )
    return DatasetSpec(
        name=name,
        dataset_class=str(raw["dataset_class"]),
        modality=str(raw["modality"]),
        root_marker="",
        pooled={site: {"dataset": str(m["dataset"]), "tables": tuple(m["tables"])}
                for site, m in members.items()},
        num_workers=int(raw.get("num_workers", 4)),
        description=str(raw.get("description", "")),
    )


def load_specs(path: os.PathLike | None = None) -> dict[str, DatasetSpec]:
    """Read and validate dataset specs from a YAML file.

    Args:
        path: YAML file to read. Defaults to the packaged ``datasets.yaml``.

    Returns:
        Mapping from dataset name to its spec.

    Raises:
        ValueError: If the file is malformed, a spec has missing or unknown keys,
            or a name is declared twice.

    Examples:
        >>> specs = load_specs()
        >>> specs["mimic4"].modality
        'ehr'
    """
    path = Path(path) if path is not None else default_config_path()
    with open(path, "r", encoding="utf-8") as handle:
        document = yaml.load(handle, Loader=_UniqueKeyLoader)
    if not isinstance(document, Mapping) or "datasets" not in document:
        raise ValueError(f"{path}: expected a top-level 'datasets' mapping")
    raw_datasets = document["datasets"]
    if not isinstance(raw_datasets, Mapping) or not raw_datasets:
        raise ValueError(f"{path}: 'datasets' must be a non-empty mapping")
    return {name: _build_spec(name, raw) for name, raw in raw_datasets.items()}


def list_datasets(specs: Mapping[str, DatasetSpec] | None = None) -> tuple[str, ...]:
    """Return the registered dataset names in declaration order.

    Examples:
        >>> "mimic3" in list_datasets()
        True
    """
    return tuple((specs if specs is not None else load_specs()).keys())


def get_spec(
    name: str, specs: Mapping[str, DatasetSpec] | None = None
) -> DatasetSpec:
    """Look up one spec.

    Raises:
        UnknownDatasetError: If ``name`` is not registered.

    Examples:
        >>> get_spec("mimic3").name
        'mimic3'
    """
    specs = specs if specs is not None else load_specs()
    if name not in specs:
        raise UnknownDatasetError(
            f"unknown dataset {name!r}; registered: {sorted(specs)}"
        )
    return specs[name]


def _roots_from_file() -> dict[str, str]:
    path = os.environ.get(ROOTS_FILE_ENV)
    if not path:
        return {}
    if not os.path.isfile(path):
        raise DatasetRootError(f"{ROOTS_FILE_ENV}={path!r} is not a file")
    with open(path, "r", encoding="utf-8") as handle:
        document = yaml.safe_load(handle) or {}
    if not isinstance(document, Mapping):
        raise ValueError(f"{path}: expected a mapping of dataset name to root path")  # noqa: TRY004 - a bad config value is a ValueError here
    return {str(key): str(value) for key, value in document.items()}


def resolve_root(
    spec: DatasetSpec, roots: Mapping[str, os.PathLike] | None = None
) -> Path:
    """Find and validate the data root for ``spec``.

    Lookup order: ``roots`` argument, ``CPBENCH_ROOT_<NAME>`` environment variable,
    then the YAML file named by ``CPBENCH_DATA_ROOTS``.

    Raises:
        DatasetRootError: If no root is configured, the path does not exist, or the
            ``root_marker`` is absent under it.

    Examples:
        >>> root = resolve_root(get_spec("mimic3"), {"mimic3": "/data/mimic3"})  # doctest: +SKIP
    """
    source = None
    value: str | None = None
    if roots and spec.name in roots:
        value, source = str(roots[spec.name]), "roots argument"
    if value is None:
        env_name = ROOT_ENV_PREFIX + spec.name.upper()
        if os.environ.get(env_name):
            value, source = os.environ[env_name], f"${env_name}"
    if value is None:
        from_file = _roots_from_file()
        if spec.name in from_file:
            value, source = from_file[spec.name], f"${ROOTS_FILE_ENV} file"
    if value is None:
        raise DatasetRootError(
            f"no data root configured for {spec.name!r}. Pass roots={{'{spec.name}': ...}}, "
            f"set ${ROOT_ENV_PREFIX}{spec.name.upper()}, or list it in the YAML file "
            f"named by ${ROOTS_FILE_ENV}."
        )
    root = Path(value).expanduser()
    if not root.is_dir():
        raise DatasetRootError(
            f"{spec.name}: root {str(root)!r} (from {source}) is not a directory"
        )
    if not glob.glob(os.path.join(glob.escape(str(root)), spec.root_marker)):
        raise DatasetRootError(
            f"{spec.name}: root {str(root)!r} (from {source}) has nothing matching "
            f"{spec.root_marker!r}; this does not look like the expected dataset"
        )
    return root


def resolve_cache_root(cache_root: os.PathLike | None = None) -> Path:
    """Return the persistent cache root, creating it if needed.

    There is deliberately no default: PyHealth would otherwise place the cache under
    the user's home directory, which fills up and is not shared between machines.

    Raises:
        ValueError: If neither ``cache_root`` nor ``CPBENCH_CACHE_DIR`` is set.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     resolve_cache_root(d).is_dir()
        True
    """
    value = cache_root if cache_root is not None else os.environ.get(CACHE_ENV)
    if not value:
        raise ValueError(
            f"no cache root: pass cache_root=... or set ${CACHE_ENV} so dataset "
            "caches persist outside the home directory"
        )
    path = Path(value).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def check_roots(
    names: tuple[str, ...] | None = None,
    roots: Mapping[str, os.PathLike] | None = None,
    specs: Mapping[str, DatasetSpec] | None = None,
) -> dict[str, tuple[bool, str]]:
    """Report, for each dataset, whether its root resolves and validates.

    Returns:
        Mapping from name to ``(ok, detail)``, where ``detail`` is the resolved path
        or the reason it failed.

    Examples:
        >>> report = check_roots(("mimic3",))  # doctest: +SKIP
    """
    specs = specs if specs is not None else load_specs()
    report: dict[str, tuple[bool, str]] = {}
    for name in names if names is not None else tuple(specs):
        try:
            spec = get_spec(name, specs)
            if spec.pooled:
                found = [f"{site}={resolve_root(get_spec(site, specs), roots)}" for site in spec.pooled]
                report[name] = (True, ", ".join(found))
            else:
                report[name] = (True, str(resolve_root(spec, roots)))
        except (DatasetRootError, UnknownDatasetError, ValueError) as error:
            report[name] = (False, str(error))
    return report


def _format_init_kwargs(spec: DatasetSpec, cache_base: Path | None) -> dict[str, Any]:
    formatted: dict[str, Any] = {}
    for key, value in spec.init_kwargs.items():
        if isinstance(value, str) and "{cache_root}" in value:
            if cache_base is None:
                raise ValueError(
                    f"{spec.name}: init kwarg {key!r} needs a cache root; "
                    f"pass cache_root=... or set ${CACHE_ENV}"
                )
            value = value.format(cache_root=str(cache_base))
        formatted[key] = value
    return formatted


def _resolve_class(spec: DatasetSpec):
    import pyhealth.datasets as datasets_module

    try:
        return getattr(datasets_module, spec.dataset_class)
    except AttributeError as error:
        raise UnknownDatasetError(
            f"{spec.name}: pyhealth.datasets has no class {spec.dataset_class!r}"
        ) from error


def dataset_block(
    name: str,
    *,
    profile: str = "smoke",
    roots: Mapping[str, os.PathLike] | None = None,
    cache_root: os.PathLike | None = None,
    num_workers: int | None = None,
    specs: Mapping[str, DatasetSpec] | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Return the ``{"class", "params"}`` dataset block of an Evaluation.

    The block has no ``cache_dir``: ``CPBench().evaluate(..., cache_dir=...)`` already
    gives a ``BaseDataset`` that directory as its dataset cache. Without a
    ``cache_dir`` there, add one to ``params`` yourself or PyHealth uses its default
    cache under the home directory. The resolved root does appear in
    ``params``, so the same dataset mounted at different paths yields different
    Evaluation ids; the run manifest, not the raw id, is the portable identity.

    Args:
        name: Registered dataset name.
        profile: ``"smoke"`` (PyHealth ``dev=True`` subset) or ``"full"``.
        roots: Optional name-to-path overrides; see :func:`resolve_root`.
        cache_root: Only needed when the spec's init kwargs use ``{cache_root}``.
        num_workers: Overrides the spec's default worker count.
        specs: Specs to use instead of the packaged registry.
        **overrides: Extra constructor arguments, applied last.

    Returns:
        ``{"class": <dataset class>, "params": {...}}``.

    Raises:
        UnknownDatasetError: If the name or its class is unknown.
        DatasetRootError: If the root cannot be resolved or validated.
        ValueError: If ``profile`` is invalid or a needed cache root is missing.

    Examples:
        >>> block = dataset_block("mimic3", roots={"mimic3": "/data/mimic3"})  # doctest: +SKIP
        >>> sorted(block)  # doctest: +SKIP
        ['class', 'params']
    """
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}, got {profile!r}")
    spec = get_spec(name, specs)
    dataset_class = _resolve_class(spec)
    if spec.pooled:
        params = {
            "sources": {
                site: {
                    "dataset": member["dataset"],
                    "root": str(resolve_root(get_spec(site, specs), roots)),
                    "tables": list(member["tables"]),
                }
                for site, member in spec.pooled.items()
            },
            "dev": profile == "smoke",
            "num_workers": num_workers if num_workers is not None else spec.num_workers,
        }
        params.update(overrides)
        return {"class": dataset_class, "params": params}
    root = resolve_root(spec, roots)
    needs_cache = any(
        isinstance(v, str) and "{cache_root}" in v for v in spec.init_kwargs.values()
    )
    if cache_root is None and not needs_cache and not os.environ.get(CACHE_ENV):
        cache_base = None
    else:
        cache_base = resolve_cache_root(cache_root)
    params = _format_init_kwargs(spec, cache_base)
    params[spec.root_kwarg] = str(root)
    if spec.tables_kwarg:
        params[spec.tables_kwarg] = list(spec.tables)
    params["dev"] = profile == "smoke"
    params["num_workers"] = num_workers if num_workers is not None else spec.num_workers
    params.update(overrides)
    return {"class": dataset_class, "params": params}


def load_dataset(
    name: str,
    *,
    profile: str = "smoke",
    roots: Mapping[str, os.PathLike] | None = None,
    cache_root: os.PathLike | None = None,
    num_workers: int | None = None,
    specs: Mapping[str, DatasetSpec] | None = None,
    **overrides: Any,
):
    """Build a registered PyHealth dataset with a persistent cache.

    Args:
        name: Registered dataset name.
        profile: ``"smoke"`` (PyHealth ``dev=True`` subset) or ``"full"``.
        roots: Optional name-to-path overrides; see :func:`resolve_root`.
        cache_root: Persistent cache root; falls back to ``CPBENCH_CACHE_DIR``.
        num_workers: Overrides the spec's default worker count.
        specs: Specs to use instead of the packaged registry.
        **overrides: Extra constructor arguments, applied last (a ``cache_dir``
            given here replaces the default one).

    Returns:
        The constructed dataset. Its cache lives under
        ``<cache_root>/<name>/<profile>``.

    Raises:
        UnknownDatasetError: If ``name`` is not registered.
        DatasetRootError: If the root cannot be resolved or validated.
        ValueError: If ``profile`` is invalid or no cache root is configured.

    Examples:
        >>> ds = load_dataset("mimic4", profile="smoke")  # doctest: +SKIP
    """
    cache_base = resolve_cache_root(cache_root)
    block = dataset_block(
        name,
        profile=profile,
        roots=roots,
        cache_root=cache_base,
        num_workers=num_workers,
        specs=specs,
        **overrides,
    )
    params = dict(block["params"])
    params.setdefault("cache_dir", str(cache_base / name / profile))
    logger.info(
        "Loading %s (%s profile) with cache %s", name, profile, params["cache_dir"]
    )
    return block["class"](**params)
