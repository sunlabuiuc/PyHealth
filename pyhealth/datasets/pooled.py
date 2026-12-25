"""Several EHR datasets read as one, for training on some sites and testing on others."""

from collections.abc import Mapping
from typing import Any

import polars as pl

from .base_dataset import BaseDataset


class PooledDataset(BaseDataset):
    """The events of several datasets, with each patient id prefixed by its site.

    Patient ``"123"`` of the site ``"eicu"`` becomes ``"eicu:123"``. Each site keeps
    its own tables and columns, so a task sees which kind of record it was given
    from the event types. A split on the id prefix holds out whole sites.

    The events come from the member datasets, so their sources and access terms
    apply, for example MIMIC-IV (https://physionet.org/content/mimiciv/) and eICU
    (https://eicu-crd.mit.edu/).

    Args:
        sources: Site name to its dataset: ``{"dataset": <class name in
            pyhealth.datasets>, **constructor arguments}``. At least two. A name
            that is not a dataset class there raises ``ValueError``.
        dataset_name: Name used in the cache.
        dev: Keep about 1000 patients, split evenly between the sites.
        cache_dir: Cache directory, shared with the sites' datasets.
        num_workers: Workers of every dataset.

    Examples:
        >>> from pyhealth.datasets import PooledDataset
        >>> dataset = PooledDataset({
        ...     "mimic4": {"dataset": "MIMIC4EHRDataset", "root": "/data/mimiciv",
        ...                "tables": ["diagnoses_icd"]},
        ...     "eicu": {"dataset": "eICUDataset", "root": "/data/eicu",
        ...              "tables": ["diagnosis"]},
        ... })
    """

    def __init__(
        self,
        sources: Mapping[str, Mapping[str, Any]],
        dataset_name: str = "pooled",
        dev: bool = False,
        cache_dir: str | None = None,
        num_workers: int = 1,
    ):
        from pyhealth import datasets

        if len(sources) < 2:
            raise ValueError("sources must name at least two sites")
        known = {name for name, value in vars(datasets).items() if isinstance(value, type) and issubclass(value, BaseDataset)}
        for site, source in sources.items():
            if not site or ":" in site:
                raise ValueError(f"site names must be nonempty without ':', got {site!r}")
            if "dataset" not in source or "root" not in source:
                raise ValueError(f"site {site!r} needs a dataset and a root")
            if source["dataset"] not in known:
                raise ValueError(f"site {site!r}: {source['dataset']!r} is not a dataset class in pyhealth.datasets")
        # The members are built first: each one's cache directory is named after everything that shapes its events
        # (arguments, config contents, source files), so the pooled cache is rebuilt when any member's would be.
        members = {}
        for site, source in sources.items():
            arguments = {key: value for key, value in source.items() if key != "dataset"}
            # a member that fixes its own tables (ChestXray14Dataset) must not be given any
            if arguments.get("tables"):
                arguments["tables"] = list(arguments["tables"])
            else:
                arguments.pop("tables", None)
            members[site] = getattr(datasets, source["dataset"])(
                cache_dir=cache_dir, dev=dev, num_workers=num_workers, **arguments
            )
        super().__init__(
            root="|".join(
                f"{site}={source['dataset']}@{source['root']}#{members[site].cache_dir.name}"
                f"{sorted((key, str(value)) for key, value in source.items())}"
                for site, source in sources.items()
            ),
            tables=[f"{s}.{t}" for s, v in sources.items() for t in v.get("tables", [])],
            dataset_name=dataset_name,
            config_path=None,
            dev=dev,
            cache_dir=cache_dir,
            num_workers=num_workers,
        )
        self.sub_datasets = members

    def load_data(self) -> pl.LazyFrame:
        """Every site's events, patient ids prefixed with the site name."""
        frames = []
        for site, dataset in self.sub_datasets.items():
            events = dataset.load_data().filter(pl.col("patient_id").is_not_null())
            if self.dev:  # the later limit on all patients could drop a whole site
                share = 1000 // len(self.sub_datasets)
                kept = (
                    events.select("patient_id").unique().sort("patient_id").head(share).collect().get_column("patient_id").to_list()
                )
                events = events.filter(pl.col("patient_id").is_in(kept))
            frames.append(
                events.with_columns(
                    (pl.lit(f"{site}:") + pl.col("patient_id").cast(pl.Utf8)).alias("patient_id")
                )
            )
        return pl.concat(frames, how="diagonal")
