"""Registries of the datasets CPBench can run on."""

from .datasets import (
    CACHE_ENV,
    PROFILES,
    ROOT_ENV_PREFIX,
    ROOTS_FILE_ENV,
    DatasetRootError,
    DatasetSpec,
    UnknownDatasetError,
    check_roots,
    dataset_block,
    default_config_path,
    get_spec,
    list_datasets,
    load_dataset,
    load_specs,
    resolve_cache_root,
    resolve_root,
)

__all__ = [
    "CACHE_ENV",
    "PROFILES",
    "ROOTS_FILE_ENV",
    "ROOT_ENV_PREFIX",
    "DatasetRootError",
    "DatasetSpec",
    "UnknownDatasetError",
    "check_roots",
    "dataset_block",
    "default_config_path",
    "get_spec",
    "list_datasets",
    "load_dataset",
    "load_specs",
    "resolve_cache_root",
    "resolve_root",
]
