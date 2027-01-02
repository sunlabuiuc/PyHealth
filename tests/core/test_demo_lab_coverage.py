# Zhaojie Chai (ZhaojieC)
"""In-memory controls. No patient examples or source files are printed."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from examples import demo_lab_coverage as m


def verify(source=None):
    if source is None:
        source = [{"pid": str(i // 2)} for i in range(250)]
    # Preserve only the in-memory grouping, never clinical values or outcomes.
    rows = [
        {"pid": w["pid"], "end": 0, "events": [(0, "lab/mock", "1", "synthetic")]}
        for w in source
    ]
    for seed in m.SEEDS:
        for fraction in m.FRACTIONS:
            m.check(
                m.aligned(source, seed, fraction) == m.aligned(rows, seed, fraction)
            )
    original = m.LabelEfficiencySplit.split_indices

    def contamination(self, idx):
        train, val, test = original(self, idx)
        return m.np.append(train, test[:1]), val, test

    with patch.object(m.LabelEfficiencySplit, "split_indices", contamination):
        try:
            m.aligned(rows, m.SEEDS[0], m.FRACTIONS[0])
        except ValueError:
            pass
        else:
            raise AssertionError

    def leak(records, selected):
        return m.Support(records)

    with patch.object(m, "fit", leak):
        try:
            m.panel(rows)
        except ValueError:
            pass
        else:
            raise AssertionError

    from pyhealth.benchmarks.label_efficiency import subsample_patient_count

    for n in (50, 150):
        # Exercise opposite nearest-even ties for the native subsample rule.
        m.check(subsample_patient_count(n, 0.05) == round(n * 0.05))

    check = m.check
    # No identifiable inputs. The mapping artifacts below are artificial.
    with TemporaryDirectory() as folder:
        path = Path(folder) / "vocab"
        contract = Path(folder) / "contract"
        check(m.local("HFEHR", path, contract)[0] == "unavailable_no_file")
        path.write_text("{}")
        check(m.local("HFEHR", path, contract)[0] == "unavailable_no_contract")
        try:
            m.verified(Path(folder), path)
        except ValueError:
            pass
        else:
            raise AssertionError
        try:
            import msgpack as packer
        except ImportError:
            import ormsgpack as packer
        for kind in ("CLMBR", "HFEHR"):
            if kind == "CLMBR":
                path.write_bytes(
                    packer.packb(
                        {
                            "vocab": [
                                {
                                    "code_string": "mock",
                                    "type": "numeric",
                                    "val_start": 0,
                                    "val_end": 2,
                                }
                            ]
                        }
                    )
                )
            else:
                path.write_text(
                    json.dumps(
                        {
                            "tokens": [
                                {
                                    "type": "numerical_range",
                                    "code": "mock",
                                    "tokenization": {
                                        "range_start": 0,
                                        "range_end": 2,
                                        "unit": "synthetic",
                                    },
                                }
                            ]
                        }
                    )
                )
            spec = {
                "kind": kind,
                "sha256": m.digest(path),
                "items": {"lab/mock": {"code": "mock", "unit": "synthetic"}},
            }
            contract.write_text(json.dumps(spec))
            status, tok, special = m.local(kind, path, contract)
            check(status == "local_file_user_attested")
            check(
                tok.event_to_id("lab/mock", ("1", "synthetic")) not in (None, *special)
            )
            for unit in (None, "other"):
                check(tok.event_to_id("lab/mock", ("1", unit)) is None)
            check(tok.event_to_id("lab/unmapped", ("1", "synthetic")) is None)
            check(
                (tok.event_to_id("lab/mock", ("2", "synthetic")) is None)
                == (kind == "CLMBR")
            )
            # Same split and endpoint as the demo, solely artificial event content.
            result = m.evaluate(rows, {}, {kind: (path, contract)})
            lookup = result[kind]["local_lookup"]
            pairs = m.score(rows, tok, special)
            check(m.np.array_equal(pairs[:, 0], pairs[:, 1]))
            check(len(lookup) == len(m.FRACTIONS) * 2)
            for cell in lookup:
                for key in m.METRICS:
                    if key == "distinct_codes":
                        check(cell[key] == {"status": "suppressed"})
                        continue
                    check(
                        cell[key]["seed_mean"] == 1 and cell[key]["population_sd"] == 0
                    )
            spec["items"]["lab/mock"]["unit"] = "other"
            contract.write_text(json.dumps(spec))
            wrong = m.local(kind, path, contract)
            check(
                wrong[1] is None
                or wrong[1].event_to_id("lab/mock", ("1", "synthetic")) is None
            )
            contract.write_text(
                json.dumps(
                    {
                        **spec,
                        "items": {"lab/mock": {"code": "mock", "unit": "synthetic"}},
                    }
                )
            )
            path.write_bytes(b"")
            check(
                m.local(kind, path, contract)[0] == "unavailable_invalid_or_unsupported"
            )
    check(m.redact(0) == 0 and m.redact(1) == "suppressed")
    check(m.Support([]).event_to_id("absent") is None)
    return {
        "same_split_probe": True,
        "contaminated_split_rejected": True,
        "all_row_fit_rejected": True,
        "nearest_even_ties": True,
        "synthetic_control": "passed",
        "manifest_rejection": True,
        "local_parsers_verified": ["CLMBR", "HFEHR"],
        "units_and_boundary": True,
        "no_real_dictionary_claim": True,
    }


def test_controls():
    verify()
