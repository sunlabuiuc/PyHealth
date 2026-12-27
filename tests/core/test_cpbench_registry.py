"""Tests for the CPBench dataset registry."""

import inspect
import os
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

import pyhealth.datasets as datasets_module
from pyhealth.benchmarks.cpbench.scenarios import SiteSplit
from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import load_splits
from pyhealth.datasets import BaseDataset, PatientSplit
from pyhealth.benchmarks.cpbench.registry import (
    CACHE_ENV,
    PROFILES,
    ROOT_ENV_PREFIX,
    ROOTS_FILE_ENV,
    DatasetRootError,
    DatasetSpec,
    UnknownDatasetError,
    check_roots,
    dataset_block,
    get_spec,
    list_datasets,
    load_dataset,
    load_specs,
    resolve_cache_root,
    resolve_root,
)

DEMO_ROOT = Path(__file__).resolve().parents[2] / "test-resources" / "core"
DEMO_FOR = {
    "mimic3": "mimic3demo",
    "mimic4": "mimic4demo",
    "eicu": "eicudemo",
    "chestxray14": "chestxray14",
    "ptbxl": "ptbxl",
}


def _clean_env():
    cleared = {
        key: value
        for key, value in os.environ.items()
        if not (key.startswith(ROOT_ENV_PREFIX) or key in (ROOTS_FILE_ENV, CACHE_ENV))
    }
    return mock.patch.dict(os.environ, cleared, clear=True)


def _write(path: Path, text: str) -> Path:
    path.write_text(textwrap.dedent(text))
    return path


def _spec(**overrides) -> DatasetSpec:
    fields = dict(
        name="stub",
        dataset_class="StubDataset",
        modality="ehr",
        root_marker="marker.csv",
    )
    fields.update(overrides)
    return DatasetSpec(**fields)


class StubDataset:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class TestPackagedRegistry(unittest.TestCase):
    def test_expected_datasets_registered(self):
        self.assertEqual(
            set(list_datasets()),
            {"mimic3", "mimic4", "eicu", "tuev", "tuab", "chestxray14", "ptbxl", "covid19cxr", "isic2019", "rotterdam", "pbc_r", "mgus2", "flchain", "nwtco", "sleepedf", "isruc", "chbmit", "medical_transcriptions", "support2", "rsna_pneumonia", "msd_spleen", "physionet2012", "acdc", "chaos", "retinamnist", "tcga_rna_seq", "msd_braintumour", "msd_heart", "msd_liver", "msd_lung", "msd_pancreas", "msd_prostate", "mimic4_icu", "metabric", "gbsg", "msd_hippocampus", "nsrr_shhs", "mimic4_eicu", "mimic_cxr", "chestxray14_mimic_cxr", "ehrshot"},
        )

    def test_every_dataset_class_exists_and_accepts_the_kwargs_we_pass(self):
        for name, spec in load_specs().items():
            if spec.pooled:
                continue  # see TestPooled
            with self.subTest(dataset=name):
                cls = getattr(datasets_module, spec.dataset_class, None)
                self.assertIsNotNone(cls, f"{spec.dataset_class} not in pyhealth.datasets")
                params = inspect.signature(cls.__init__).parameters
                takes_var_kwargs = any(
                    p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
                explicit = {spec.root_kwarg} | set(spec.init_kwargs)
                if spec.tables_kwarg:
                    explicit.add(spec.tables_kwarg)
                self.assertLessEqual(explicit, set(params))
                for generic in ("cache_dir", "dev", "num_workers"):
                    self.assertTrue(generic in params or takes_var_kwargs, generic)

    def test_root_marker_matches_real_layout_for_each_available_demo(self):
        for name, demo in DEMO_FOR.items():
            with self.subTest(dataset=name):
                spec = get_spec(name)
                path = DEMO_ROOT / demo
                self.assertTrue(path.is_dir(), f"missing demo {path}")
                with _clean_env():
                    self.assertEqual(resolve_root(spec, {name: path}), path)

    def test_shift_axes_reference_table_dot_column(self):
        for name, spec in load_specs().items():
            for axis, source in spec.shift_axes.items():
                with self.subTest(dataset=name, axis=axis):
                    self.assertEqual(source.count("."), 1)

    def test_unknown_dataset(self):
        with self.assertRaises(UnknownDatasetError):
            get_spec("not_a_dataset")


class TestPooled(unittest.TestCase):
    """Entries that read two registered datasets as one."""

    def setUp(self):
        self.pooled = {name: spec for name, spec in load_specs().items() if spec.pooled}
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.roots = {}
        for spec in self.pooled.values():
            for site in spec.pooled:
                root = Path(tmp.name) / site
                marker = root / get_spec(site).root_marker.replace("*", "")
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.touch()
                self.roots[site] = str(root)

    def test_members_are_registered_datasets_with_real_classes(self):
        self.assertTrue(self.pooled)
        for name, spec in self.pooled.items():
            for site, member in spec.pooled.items():
                with self.subTest(dataset=name, site=site):
                    self.assertIn(site, load_specs())
                    self.assertTrue(hasattr(datasets_module, member["dataset"]), member["dataset"])

    def test_the_block_takes_each_members_root_and_tables(self):
        for name, spec in self.pooled.items():
            with self.subTest(dataset=name):
                block = dataset_block(name, profile="full", roots=self.roots)
                self.assertIs(block["class"], getattr(datasets_module, spec.dataset_class))
                sources = block["params"]["sources"]
                self.assertEqual(set(sources), set(spec.pooled))
                for site, member in spec.pooled.items():
                    self.assertEqual(Path(sources[site]["root"]).resolve(), Path(self.roots[site]).resolve())
                    self.assertEqual(sources[site]["tables"], list(member["tables"]))
                self.assertFalse(block["params"]["dev"])

    def test_a_pooled_dataset_is_built_from_the_demos_and_split_by_site(self):
        roots = {"mimic4": str(DEMO_ROOT / "mimic4demo"), "eicu": str(DEMO_ROOT / "eicudemo")}
        with tempfile.TemporaryDirectory() as tmp:
            block = dataset_block("mimic4_eicu", roots=roots, num_workers=1)
            dataset = block["class"](**block["params"], cache_dir=tmp)
            patients = {p: [i] for i, p in enumerate(dataset.unique_patient_ids)}
        self.assertEqual({p.split(":", 1)[0] for p in patients}, {"mimic4", "eicu"})
        parts = SiteSplit(("eicu",)).split_indices(patients)
        ids = list(patients)
        self.assertEqual({ids[i].split(":", 1)[0] for i in parts[-1]}, {"eicu"})
        self.assertEqual({ids[i].split(":", 1)[0] for part in parts[:-1] for i in part}, {"mimic4"})

    def test_a_root_with_pattern_characters_is_still_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "eicu [v2.0]"
            root.mkdir()
            (root / get_spec("eicu").root_marker.replace("*", "")).touch()
            ok, detail = check_roots(("eicu",), roots={"eicu": str(root)})["eicu"]
        self.assertTrue(ok, detail)

    def test_check_roots_names_every_members_root_or_fails(self):
        name = sorted(self.pooled)[0]
        ok, detail = check_roots((name,), roots=self.roots)[name]
        self.assertTrue(ok, detail)
        for site in self.pooled[name].pooled:
            self.assertIn(f"{site}=", detail)
        with mock.patch.dict(os.environ, {}, clear=True):
            ok, _ = check_roots((name,), roots={})[name]
        self.assertFalse(ok)


class TestManagedCache(unittest.TestCase):
    def test_cpbench_gives_a_registry_block_its_cache_directory(self):
        class Built(Exception):
            pass

        class Capturing(BaseDataset):
            def __init__(self, **kwargs):
                raise Built(kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            block = dataset_block("mimic3", roots={"mimic3": str(DEMO_ROOT / "mimic3demo")})
            self.assertNotIn("cache_dir", block["params"])
            with self.assertRaises(Built) as raised:
                load_splits(
                    {**block, "class": Capturing},
                    {"class": dict},
                    {"class": PatientSplit, "params": {"ratios": [0.5, 0.25, 0.25]}},
                    cache_dir=tmp,
                )
        self.assertEqual(raised.exception.args[0]["cache_dir"], tmp)


class TestSpecValidation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _load(self, text):
        return load_specs(_write(Path(self.tmp.name) / "d.yaml", text))

    def test_valid_minimal_spec(self):
        specs = self._load(
            """
            datasets:
              demo: {dataset_class: X, modality: ehr, root_marker: a.csv}
            """
        )
        self.assertEqual(specs["demo"].root_kwarg, "root")
        self.assertEqual(specs["demo"].tables, ())

    def test_unknown_key_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown keys"):
            self._load(
                """
                datasets:
                  demo: {dataset_class: X, modality: ehr, root_marker: a, tabels: [a]}
                """
            )

    def test_missing_required_key_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing required"):
            self._load("datasets:\n  demo: {dataset_class: X, modality: ehr}\n")

    def test_tables_need_kwarg_and_vice_versa(self):
        with self.assertRaisesRegex(ValueError, "without 'tables_kwarg'"):
            self._load(
                "datasets:\n  d: {dataset_class: X, modality: ehr, root_marker: a, tables: [t]}\n"
            )
        with self.assertRaisesRegex(ValueError, "without 'tables'"):
            self._load(
                "datasets:\n  d: {dataset_class: X, modality: ehr, root_marker: a, tables_kwarg: tables}\n"
            )

    def test_duplicate_keys_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate key"):
            self._load(
                """
                datasets:
                  demo: {dataset_class: X, modality: ehr, root_marker: a}
                  demo: {dataset_class: Y, modality: ehr, root_marker: b}
                """
            )

    def test_missing_top_level_rejected(self):
        with self.assertRaisesRegex(ValueError, "top-level 'datasets'"):
            self._load("other: 1\n")
        with self.assertRaisesRegex(ValueError, "non-empty"):
            self._load("datasets: {}\n")


class TestRootResolution(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.spec = _spec()

    def _root(self, name, marker=True):
        path = self.base / name
        path.mkdir()
        if marker:
            (path / "marker.csv").write_text("x")
        return path

    def test_no_root_configured(self):
        with _clean_env():
            with self.assertRaisesRegex(DatasetRootError, "no data root configured"):
                resolve_root(self.spec)

    def test_argument_beats_env_beats_file(self):
        arg, env, file_root = (self._root(n) for n in ("arg", "env", "file"))
        roots_file = _write(self.base / "roots.yaml", f"stub: {file_root}\n")
        with _clean_env():
            os.environ[ROOTS_FILE_ENV] = str(roots_file)
            self.assertEqual(resolve_root(self.spec), file_root)
            os.environ[ROOT_ENV_PREFIX + "STUB"] = str(env)
            self.assertEqual(resolve_root(self.spec), env)
            self.assertEqual(resolve_root(self.spec, {"stub": arg}), arg)

    def test_missing_directory(self):
        with _clean_env():
            with self.assertRaisesRegex(DatasetRootError, "not a directory"):
                resolve_root(self.spec, {"stub": self.base / "nope"})

    def test_marker_absent_means_wrong_dataset(self):
        wrong = self._root("wrong", marker=False)
        with _clean_env():
            with self.assertRaisesRegex(DatasetRootError, "does not look like"):
                resolve_root(self.spec, {"stub": wrong})

    def test_marker_supports_globs(self):
        path = self.base / "g"
        path.mkdir()
        (path / "ADMISSIONS.csv.gz").write_text("x")
        spec = _spec(root_marker="ADMISSIONS.csv*")
        with _clean_env():
            self.assertEqual(resolve_root(spec, {"stub": path}), path)

    def test_roots_file_must_exist(self):
        with _clean_env():
            os.environ[ROOTS_FILE_ENV] = str(self.base / "missing.yaml")
            with self.assertRaisesRegex(DatasetRootError, "is not a file"):
                resolve_root(self.spec)

    def test_check_roots_reports_each_dataset(self):
        good = self._root("good")
        specs = {"stub": self.spec, "other": _spec(name="other")}
        with _clean_env():
            report = check_roots(roots={"stub": good}, specs=specs)
        self.assertTrue(report["stub"][0])
        self.assertEqual(report["stub"][1], str(good))
        self.assertFalse(report["other"][0])
        self.assertIn("no data root", report["other"][1])
        with _clean_env():
            self.assertFalse(check_roots(("ghost",), specs=specs)["ghost"][0])


class TestCacheRoot(unittest.TestCase):
    def test_no_default(self):
        with _clean_env():
            with self.assertRaisesRegex(ValueError, "no cache root"):
                resolve_cache_root()

    def test_argument_and_env_create_the_directory(self):
        with tempfile.TemporaryDirectory() as tmp, _clean_env():
            made = resolve_cache_root(Path(tmp) / "a" / "b")
            self.assertTrue(made.is_dir())
            os.environ[CACHE_ENV] = str(Path(tmp) / "c")
            self.assertTrue(resolve_cache_root().is_dir())


class TestLoadDataset(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.data = self.base / "data"
        self.data.mkdir()
        (self.data / "marker.csv").write_text("x")
        self.cache = self.base / "cache"
        patcher = mock.patch.object(datasets_module, "StubDataset", StubDataset, create=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _load(self, spec, **kwargs):
        with _clean_env():
            return load_dataset(
                "stub",
                roots={"stub": self.data},
                cache_root=self.cache,
                specs={"stub": spec},
                **kwargs,
            ).kwargs

    def test_smoke_profile_sets_dev_and_profile_cache_dir(self):
        kwargs = self._load(_spec(), profile="smoke")
        self.assertTrue(kwargs["dev"])
        self.assertEqual(kwargs["root"], str(self.data))
        self.assertEqual(kwargs["cache_dir"], str(self.cache / "stub" / "smoke"))
        self.assertEqual(kwargs["num_workers"], 4)

    def test_full_profile_disables_dev(self):
        kwargs = self._load(_spec(), profile="full")
        self.assertFalse(kwargs["dev"])
        self.assertEqual(kwargs["cache_dir"], str(self.cache / "stub" / "full"))

    def test_custom_root_and_tables_kwargs(self):
        spec = _spec(root_kwarg="ehr_root", tables_kwarg="ehr_tables", tables=("a", "b"))
        kwargs = self._load(spec)
        self.assertEqual(kwargs["ehr_root"], str(self.data))
        self.assertNotIn("root", kwargs)
        self.assertEqual(kwargs["ehr_tables"], ["a", "b"])

    def test_no_tables_kwarg_for_tableless_datasets(self):
        self.assertNotIn("tables", self._load(_spec()))

    def test_init_kwargs_template_cache_root(self):
        spec = _spec(init_kwargs={"metadata_cache_dir": "{cache_root}/metadata/x", "sampling_rate": 100})
        kwargs = self._load(spec)
        self.assertEqual(kwargs["metadata_cache_dir"], f"{self.cache}/metadata/x")
        self.assertEqual(kwargs["sampling_rate"], 100)

    def test_num_workers_and_overrides_win(self):
        kwargs = self._load(_spec(num_workers=16), num_workers=2, dev=False)
        self.assertEqual(kwargs["num_workers"], 2)
        self.assertFalse(kwargs["dev"])
        self.assertEqual(self._load(_spec(num_workers=16))["num_workers"], 16)

    def test_invalid_profile(self):
        with self.assertRaisesRegex(ValueError, "profile must be one of"):
            self._load(_spec(), profile="medium")

    def test_unknown_class(self):
        with self.assertRaises(UnknownDatasetError):
            self._load(_spec(dataset_class="NoSuchClass"))

    def test_requires_a_cache_root(self):
        with _clean_env():
            with self.assertRaisesRegex(ValueError, "no cache root"):
                load_dataset("stub", roots={"stub": self.data}, specs={"stub": _spec()})

    def test_profiles_constant(self):
        self.assertEqual(PROFILES, ("smoke", "full"))


class TestDatasetBlock(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name) / "data"
        self.data.mkdir()
        (self.data / "marker.csv").write_text("x")
        patcher = mock.patch.object(datasets_module, "StubDataset", StubDataset, create=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _block(self, spec, **kwargs):
        with _clean_env():
            return dataset_block(
                "stub", roots={"stub": self.data}, specs={"stub": spec}, **kwargs
            )

    def test_block_has_class_and_params_and_no_cache_dir(self):
        block = self._block(_spec(tables_kwarg="tables", tables=("a",)))
        self.assertEqual(set(block), {"class", "params"})
        self.assertIs(block["class"], StubDataset)
        self.assertNotIn("cache_dir", block["params"])
        self.assertEqual(block["params"]["tables"], ["a"])
        self.assertTrue(block["params"]["dev"])
        self.assertEqual(block["params"]["root"], str(self.data))

    def test_full_profile_and_overrides(self):
        params = self._block(_spec(), profile="full", num_workers=3, dev=True)["params"]
        self.assertTrue(params["dev"])
        self.assertEqual(params["num_workers"], 3)

    def test_templated_kwargs_need_a_cache_root(self):
        spec = _spec(init_kwargs={"metadata_cache_dir": "{cache_root}/m"})
        with self.assertRaisesRegex(ValueError, "no cache root"):
            self._block(spec)
        params = self._block(spec, cache_root=self.tmp.name)["params"]
        self.assertEqual(params["metadata_cache_dir"], f"{self.tmp.name}/m")

    def test_block_runs_through_the_class(self):
        block = self._block(_spec())
        self.assertEqual(block["class"](**block["params"]).kwargs, block["params"])

    def test_invalid_profile_and_unknown_dataset(self):
        with self.assertRaisesRegex(ValueError, "profile must be one of"):
            self._block(_spec(), profile="x")
        with self.assertRaises(UnknownDatasetError):
            dataset_block("ghost", specs={"stub": _spec()})

    def test_cache_dir_override_replaces_default_in_load_dataset(self):
        with _clean_env():
            dataset = load_dataset(
                "stub",
                roots={"stub": self.data},
                cache_root=Path(self.tmp.name) / "c",
                specs={"stub": _spec()},
                cache_dir="/explicit",
            )
        self.assertEqual(dataset.kwargs["cache_dir"], "/explicit")


class TestRealDemoLoad(unittest.TestCase):
    def test_mimic3_demo_smoke_load_builds_a_persistent_cache(self):
        with tempfile.TemporaryDirectory() as tmp, _clean_env():
            dataset = load_dataset(
                "mimic3",
                profile="smoke",
                roots={"mimic3": DEMO_ROOT / "mimic3demo"},
                cache_root=tmp,
                num_workers=1,
            )
            self.assertTrue(dataset.dev)
            self.assertEqual(len(dataset.unique_patient_ids) > 0, True)
            self.assertIn(str(Path(tmp) / "mimic3" / "smoke"), str(dataset.cache_dir))
            self.assertTrue(any(dataset.cache_dir.iterdir()))


if __name__ == "__main__":
    unittest.main()
