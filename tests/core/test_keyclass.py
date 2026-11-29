"""Unit tests for the KeyClass model and the ICD-9 category prediction task.

Run from the project root: python -m unittest tests.test_keyclass -v

Layout:
    FakeClinicalBertEncoder   stand-in for ClinicalBERT
    BuildFakeMIMICData        builds synthetic patients, notes and a tiny model
    TestICD9CategoryPrediction  task file: category mapping, processor, task
    TestKeyClassHelperFunctions module-level helpers in keyclass.py
    TestKeyClassLabeler       KeyClassLabeler (keywords and weak labels)
    TestKeyClassModel         KeyClass (forward, targets, training, cache)

Test names follow test_<method_name>_<what_it_checks>. No real MIMIC data,
no BERT download and no network are used.
"""
import contextlib
import hashlib
import io
import os
import tempfile
import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest import mock

import numpy as np
import polars as pl
import torch
from scipy.sparse import csc_matrix
from torch import nn

from pyhealth.data import Patient
from pyhealth.datasets import create_sample_dataset
from pyhealth.models.keyclass import (
    KeyClass,
    KeyClassLabeler,
    _default_classifier,
    _sharpen_multilabel,
    mean_pooling,
    note_key,
    tfidf_trim,
)
from pyhealth.tasks.icd9_category_prediction import (
    FixedMultiLabelProcessor,
    ICD9CategoryPrediction,
    get_num_categories,
    icd9_to_category,
    set_category_scheme,
)


class FakeClinicalBertEncoder(nn.Module):
    """Substitute for ClinicalBERT: deterministic (embeddings, mask) per text."""

    def __init__(self, dim=16, tokens=3):
        """Sets the embedding size and the number of fake tokens per text."""
        super().__init__()
        self.dim = dim
        self.tokens = tokens

    def forward(self, texts):
        """Returns (embeddings, mask) seeded by each text, so equal texts match."""
        rows = []
        for text in texts:
            seed = int(hashlib.md5(str(text).encode("utf-8")).hexdigest()[:8], 16)
            generator = torch.Generator().manual_seed(seed)
            rows.append(torch.randn(self.tokens, self.dim, generator=generator))
        embeddings = torch.stack(rows)
        return embeddings, torch.ones(embeddings.shape[:2])


class BuildFakeMIMICData:
    """Builds the synthetic patients, notes, encoder and tiny model for the tests.

    Nothing here reads MIMIC. Every value is invented and small on purpose.
    """

    # PyHealth's Patient needs the "timestamp" and "event_type" columns.
    COLUMNS = {
        "timestamp": pl.Datetime,
        "event_type": pl.Utf8,
        "admissions/hadm_id": pl.Int64,
        "noteevents/hadm_id": pl.Int64,
        "noteevents/category": pl.Utf8,
        "noteevents/text": pl.Utf8,
        "diagnoses_icd/hadm_id": pl.Int64,
        "diagnoses_icd/icd9_code": pl.Utf8,
    }
    NOTE_TEXTS = [
        "note about pneumonia",
        "note about heart failure",
        "note about fracture",
    ]
    EMBEDDING_DIM = 8

    @staticmethod
    def build_event_row(event_type, values):
        """Returns one event row with every column null except the given values."""
        row = {name: None for name in BuildFakeMIMICData.COLUMNS}
        row.update(values, timestamp=datetime(2020, 1, 1), event_type=event_type)
        return row

    @staticmethod
    def build_admission_row(hadm_id):
        """Returns an admissions row for one hospital visit."""
        return BuildFakeMIMICData.build_event_row(
            "admissions", {"admissions/hadm_id": hadm_id}
        )

    @staticmethod
    def build_note_row(hadm_id, text, category="Discharge summary"):
        """Returns a noteevents row; the category defaults to a discharge summary."""
        return BuildFakeMIMICData.build_event_row(
            "noteevents",
            {
                "noteevents/hadm_id": hadm_id,
                "noteevents/category": category,
                "noteevents/text": text,
            },
        )

    @staticmethod
    def build_diagnosis_row(hadm_id, code):
        """Returns a diagnoses_icd row holding one ICD-9 code."""
        return BuildFakeMIMICData.build_event_row(
            "diagnoses_icd",
            {"diagnoses_icd/hadm_id": hadm_id, "diagnoses_icd/icd9_code": code},
        )

    @staticmethod
    def build_patient(*rows):
        """Builds a PyHealth Patient "p1" from the given event rows."""
        data = pl.DataFrame(list(rows), schema=BuildFakeMIMICData.COLUMNS)
        return Patient(patient_id="p1", data_source=data)

    @staticmethod
    def build_encoder(dim=16, tokens=3):
        """Returns the fake ClinicalBERT encoder."""
        return FakeClinicalBertEncoder(dim=dim, tokens=tokens)

    @staticmethod
    def build_keyclass_model():
        """Builds a tiny KeyClass whose notes are pre-cached, so BERT never runs.

        Call this after set_category_scheme, because the output width follows the
        active scheme.
        """
        texts = BuildFakeMIMICData.NOTE_TEXTS
        samples = [
            {"patient_id": f"p{i}", "visit_id": i, "text": text, "labels": [i]}
            for i, text in enumerate(texts)
        ]
        dataset = create_sample_dataset(
            samples=samples,
            input_schema={"text": "raw"},
            output_schema={"labels": FixedMultiLabelProcessor},
        )
        model = KeyClass(
            dataset,
            encoder=nn.Identity(),
            labeler=SimpleNamespace(),
            embedding_dim=BuildFakeMIMICData.EMBEDDING_DIM,
            hidden_dims=(4,),
        )
        torch.manual_seed(0)
        model.embedding_cache = {
            note_key(t): torch.randn(BuildFakeMIMICData.EMBEDDING_DIM) for t in texts
        }
        return model, dataset


class ResetSchemeTestCase(unittest.TestCase):
    """Always restore the default (19 category) scheme after each test."""

    def setUp(self):
        """Registers a reset to the 19-category scheme that runs after the test."""
        self.addCleanup(set_category_scheme, False)


class TestICD9CategoryPrediction(ResetSchemeTestCase):
    """Tests for everything in icd9_category_prediction.py."""

    SPOT_CHECKS_19 = [
        ("0389", 0), ("25000", 2), ("4019", 7), ("8001", 16),
        ("E8490", 17), ("V053", 18),
        ("7890", None), ("78060", None), ("9101", None), ("99591", None),
    ]
    SPOT_CHECKS_45 = [
        ("0389", 0), ("1983", 4), ("2875", 10), ("25000", 8), ("3449", 14),
        ("3659", 16), ("4019", 18), ("486", 23), ("5990", 28), ("66401", 30),
        ("6826", 31), ("7330", 32), ("8001", 35), ("9101", 36), ("99859", 38),
        ("99591", 38), ("E8798", 39), ("E9300", 40), ("V053", 42), ("V3000", 43),
        ("V4581", 44),
        ("7890", None), ("7802", None), ("78060", None),
    ]

    def test_set_category_scheme_changes_get_num_categories(self):
        """The default scheme has 19 categories and the ablation has 45."""
        set_category_scheme(False)
        self.assertEqual(get_num_categories(), 19)
        set_category_scheme(True)
        self.assertEqual(get_num_categories(), 45)

    def test_icd9_to_category_spot_checks_19_scheme(self):
        """Hand-picked codes map to the expected 19-scheme ids."""
        set_category_scheme(False)
        for code, expected in self.SPOT_CHECKS_19:
            with self.subTest(code=code):
                self.assertEqual(icd9_to_category(code), expected)

    def test_icd9_to_category_spot_checks_45_scheme(self):
        """Hand-picked codes map to the expected 45-scheme ids."""
        set_category_scheme(True)
        for code, expected in self.SPOT_CHECKS_45:
            with self.subTest(code=code):
                self.assertEqual(icd9_to_category(code), expected)

    def test_icd9_to_category_decimal_and_plain_codes_agree(self):
        """MIMIC stores '0389'; PyHealth's ICD9CM table uses '038.9'."""
        pairs = [("0389", "038.9"), ("E8490", "E849.0"), ("V053", "V05.3")]
        for ablation in (False, True):
            set_category_scheme(ablation)
            for plain, dotted in pairs:
                with self.subTest(ablation=ablation, code=plain):
                    self.assertEqual(
                        icd9_to_category(plain), icd9_to_category(dotted)
                    )

    def test_icd9_to_category_numeric_coverage_and_exclusions(self):
        """Numbers 1-999 map, except 780-799 (both schemes) and 900-999 (19 only)."""
        for ablation in (False, True):
            set_category_scheme(ablation)
            for n in range(1, 1000):
                category = icd9_to_category(f"{n:03d}0")
                excluded = 780 <= n <= 799 or (not ablation and n >= 900)
                with self.subTest(ablation=ablation, n=n):
                    if excluded:
                        self.assertIsNone(category)
                    else:
                        self.assertIsNotNone(category)

    def test_icd9_to_category_ids_are_ordered_and_all_used(self):
        """Ids rise with the code number and every id 0..N-1 is reachable."""
        for ablation in (False, True):
            set_category_scheme(ablation)
            total = get_num_categories()
            numeric = [icd9_to_category(f"{n:03d}0") for n in range(1, 1000)]
            numeric = [c for c in numeric if c is not None]
            self.assertEqual(numeric, sorted(numeric))
            letters = [icd9_to_category(f"E{n:03d}0") for n in range(0, 1000)]
            letters += [icd9_to_category(f"V{n:02d}0") for n in range(1, 100)]
            used = {c for c in numeric + letters if c is not None}
            self.assertEqual(used, set(range(total)))

    def test_icd9_to_category_letter_codes_always_map(self):
        """Every E code and every V code used in MIMIC gets a category."""
        for ablation in (False, True):
            set_category_scheme(ablation)
            for n in range(0, 1000):
                self.assertIsNotNone(icd9_to_category(f"E{n:03d}0"))
            for n in range(1, 92):
                self.assertIsNotNone(icd9_to_category(f"V{n:02d}0"))

    def test_icd9_to_category_malformed_code_raises_value_error(self):
        """The task catches ValueError and skips the code."""
        with self.assertRaises(ValueError):
            icd9_to_category("XYZ")

    def test_fixed_multilabel_processor_fit_and_process_keep_full_width(self):
        """A sample using two labels still gives a full-width vocab and vector."""
        for ablation in (False, True):
            set_category_scheme(ablation)
            processor = FixedMultiLabelProcessor()
            processor.fit([{"labels": [0, 1]}], "labels")
            size = get_num_categories()
            self.assertEqual(processor.label_vocab, {i: i for i in range(size)})
            vector = processor.process([0, 5])
            self.assertEqual(len(vector), size)
            self.assertEqual(int(vector.sum().item()), 2)

    def test_call_turns_one_visit_into_one_labeled_sample(self):
        """One visit gives one sample with sorted unique labels and clean text."""
        set_category_scheme(False)
        build = BuildFakeMIMICData
        patient = build.build_patient(
            build.build_admission_row(1),
            build.build_note_row(1, "Pt [**Name 1**] has pneumonia."),
            build.build_diagnosis_row(1, "486"),
            build.build_diagnosis_row(1, "4019"),
            build.build_diagnosis_row(1, "4019"),
        )
        samples = ICD9CategoryPrediction()(patient)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["patient_id"], "p1")
        self.assertEqual(samples[0]["visit_id"], 1)
        self.assertEqual(samples[0]["labels"], [7, 8])
        self.assertIn("pneumonia", samples[0]["text"])
        self.assertNotIn("[**", samples[0]["text"])

    def test_call_changes_labels_when_scheme_changes(self):
        """The same codes get 45-scheme ids after switching schemes."""
        build = BuildFakeMIMICData
        patient = build.build_patient(
            build.build_admission_row(1),
            build.build_note_row(1, "some text"),
            build.build_diagnosis_row(1, "486"),
            build.build_diagnosis_row(1, "4019"),
        )
        set_category_scheme(False)
        self.assertEqual(ICD9CategoryPrediction()(patient)[0]["labels"], [7, 8])
        set_category_scheme(True)
        self.assertEqual(ICD9CategoryPrediction()(patient)[0]["labels"], [18, 23])

    def test_call_skips_visits_that_cannot_be_labeled(self):
        """No discharge summary, no codes or only 780-799 codes gives no sample."""
        build = BuildFakeMIMICData
        cases = {
            "no discharge summary": build.build_patient(
                build.build_admission_row(1),
                build.build_note_row(1, "x", category="Nursing"),
                build.build_diagnosis_row(1, "486"),
            ),
            "no diagnoses": build.build_patient(
                build.build_admission_row(1), build.build_note_row(1, "x")
            ),
            "only 780-799 codes": build.build_patient(
                build.build_admission_row(1),
                build.build_note_row(1, "x"),
                build.build_diagnosis_row(1, "78650"),
            ),
        }
        for name, patient in cases.items():
            with self.subTest(case=name):
                self.assertEqual(ICD9CategoryPrediction()(patient), [])

    def test_call_ignores_unmapped_and_malformed_codes(self):
        """Excluded and malformed codes are dropped but valid ones still count."""
        build = BuildFakeMIMICData
        patient = build.build_patient(
            build.build_admission_row(1),
            build.build_note_row(1, "x"),
            build.build_diagnosis_row(1, "78650"),
            build.build_diagnosis_row(1, "ABC"),
            build.build_diagnosis_row(1, "486"),
        )
        self.assertEqual(ICD9CategoryPrediction()(patient)[0]["labels"], [8])

    def test_init_task_name_differs_between_schemes(self):
        """Each scheme gets its own task name, so their caches never mix."""
        set_category_scheme(False)
        name_19 = ICD9CategoryPrediction().task_name
        set_category_scheme(True)
        name_45 = ICD9CategoryPrediction().task_name
        self.assertNotEqual(name_19, name_45)


class TestKeyClassHelperFunctions(unittest.TestCase):
    """Tests for the module-level helper functions in keyclass.py."""

    def test_keywords_go_to_the_most_similar_category(self):
        """Each keyword joins its closest category and top_k keeps the best one."""
        labeler = KeyClassLabeler(
            class_descriptions=["a", "b", "c"], encoder=nn.Identity(), top_k=1, min_lfs=0)
        vocab = np.array(["cardiac", "heart", "lung", "kidney"])
        keywords = torch.tensor([[1.0, 0, 0], [0.6, 0.4, 0], [0, 1.0, 0], [0, 0, 1.0]])
        mapping = labeler._assign_keywords(vocab, keywords, torch.eye(3))
        self.assertEqual(mapping, {"cardiac": 0, "lung": 1, "kidney": 2})  # top_k=1 drops "heart"
      
    def test_note_key_same_text_gives_same_key(self):
        """Equal texts share a 32-character key and different texts do not."""
        self.assertEqual(note_key("abc"), note_key("abc"))
        self.assertNotEqual(note_key("abc"), note_key("abd"))
        self.assertEqual(len(note_key("abc")), 32)

    def test_mean_pooling_ignores_padding_tokens(self):
        """Masked tokens do not count toward the average."""
        embeddings = torch.tensor([[[1.0, 1.0], [3.0, 3.0], [100.0, 100.0]]])
        mask = torch.tensor([[1.0, 1.0, 0.0]])
        pooled = mean_pooling(embeddings, mask)
        self.assertTrue(torch.allclose(pooled, torch.tensor([[2.0, 2.0]])))

    def test_sharpen_multilabel_pushes_probabilities_away_from_half(self):
        """A confident yes gets more confident and a confident no does too."""
        p = torch.tensor([[0.9], [0.1]])
        q = _sharpen_multilabel(p)
        self.assertEqual(q.shape, p.shape)
        self.assertGreater(q[0, 0].item(), 0.9)
        self.assertLess(q[1, 0].item(), 0.1)

    def test_default_classifier_builds_expected_layers_and_output_width(self):
        """Dimensions (8, 4, 3) give Linear, activation, Dropout, Linear."""
        classifier = _default_classifier((8, 4, 3))
        self.assertEqual(len(classifier), 4)
        self.assertEqual(classifier(torch.zeros(2, 8)).shape, (2, 3))

    def test_tfidf_trim_returns_small_corpus_unchanged(self):
        """Fewer than 100 notes are returned as they are."""
        texts = ["first note", "second note"]
        self.assertEqual(tfidf_trim(texts), texts)

    def test_tfidf_trim_keeps_only_the_highest_scoring_word_per_note(self):
        """With keep=1, each note keeps its rare word and drops common words and numbers."""
        rare = ["alpha", "bravo", "charlie", "delta", "echo",
                "foxtrot", "golf", "hotel", "india", "juliet"]
        texts = [f"zebra apple 325 {rare[i % 10]}" for i in range(120)]
        trimmed = tfidf_trim(texts, keep=1)
        self.assertEqual(trimmed, [rare[i % 10] for i in range(120)])


class TestKeyClassLabeler(ResetSchemeTestCase):
    """Tests for KeyClassLabeler: keyword assignment and weak labels."""

    def build_labeler(self, **kwargs):
        """Builds a KeyClassLabeler with its setup prints hidden."""
        with contextlib.redirect_stdout(io.StringIO()):
            return KeyClassLabeler(**kwargs)

    def test_assign_keywords_ranks_by_margin_not_raw_similarity(self):
        """The keyword that clearly belongs wins, not the one with highest similarity."""
        labeler = self.build_labeler(
            class_descriptions=["a", "b"], encoder=nn.Identity(), top_k=1, min_lfs=1
        )
        vocab = np.array(["heart", "cardiac", "lung", "breath"])
        keywords = torch.tensor(
            [[1.0, 0.0], [0.9, 0.3], [0.0, 1.0], [0.2, 0.9]]
        )
        mapping = labeler._assign_keywords(vocab, keywords, torch.eye(2))
        # "lung" has the highest raw similarity to class 1, but "breath" has the
        # bigger margin over class 0, so it is kept when top_k=1.
        self.assertEqual(mapping, {"heart": 0, "breath": 1})

    def test_assign_keywords_tops_up_categories_below_min_lfs(self):
        """A category with too few keywords borrows the closest unclaimed ones."""
        labeler = self.build_labeler(
            class_descriptions=["a", "b"], encoder=nn.Identity(), top_k=1, min_lfs=2
        )
        vocab = np.array(["heart", "cardiac", "lung", "breath"])
        keywords = torch.tensor(
            [[1.0, 0.0], [0.9, 0.3], [0.0, 1.0], [0.2, 0.9]]
        )
        mapping = labeler._assign_keywords(vocab, keywords, torch.eye(2))
        self.assertEqual(
            mapping, {"heart": 0, "cardiac": 0, "breath": 1, "lung": 1}
        )

    def test_fit_label_models_marks_absent_keywords_as_abstain(self):
        """A keyword that is absent from a note votes -1, a present one votes its class."""
        labeler = self.build_labeler(
            class_descriptions=["only category"], encoder=nn.Identity()
        )
        labeler.keyword_to_class = {"a": 0, "b": 0, "c": 0}
        counts = csc_matrix(
            np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 0]])
        )
        probs = labeler._fit_label_models(counts, np.array(["a", "b", "c"]))
        self.assertEqual(probs.shape, (4, 1))
        self.assertEqual(
            labeler.L.tolist(),
            [[0, -1, -1], [-1, 0, -1], [0, 0, -1], [-1, -1, -1]],
        )
        self.assertEqual(labeler.n_votes.tolist(), [1, 1, 2, 0])

    def test_fit_transform_returns_one_probability_column_per_category(self):
        """fit_transform gives one probability in [0, 1] per text and category."""
        texts = [
            "fever and cough", "chest pain and fever", "broken leg after fall",
            "kidney failure and fever", "cough with chest pain",
            "fall and broken arm",
        ]
        for ablation in (False, True):
            set_category_scheme(ablation)
            size = get_num_categories()
            labeler = self.build_labeler(
                class_descriptions=[f"stub description {i}" for i in range(size)],
                encoder=BuildFakeMIMICData.build_encoder(dim=16),
                min_df=1, top_k=20, batch_size=16, label_model_epochs=5,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                probs = labeler.fit_transform(texts)
            with self.subTest(categories=size):
                self.assertEqual(labeler.num_classes, size)
                self.assertEqual(probs.shape, (len(texts), size))
                self.assertTrue(np.isfinite(probs).all())
                self.assertTrue(((probs >= 0) & (probs <= 1)).all())


class TestKeyClassModel(ResetSchemeTestCase):
    """Tests for the KeyClass model: forward, training targets, training, cache."""

    def test_init_sets_classifier_output_size_from_active_scheme(self):
        """The classifier has one output per category in the active scheme."""
        for ablation in (False, True):
            set_category_scheme(ablation)
            model, _ = BuildFakeMIMICData.build_keyclass_model()
            with self.subTest(categories=get_num_categories()):
                self.assertEqual(model.num_labels, get_num_categories())
                self.assertEqual(
                    model.classifier[-1].out_features, get_num_categories()
                )

    def test_forward_returns_logits_probabilities_and_loss_for_both_schemes(self):
        """Outputs have one column per category and valid probabilities and loss."""
        texts = BuildFakeMIMICData.NOTE_TEXTS
        for ablation in (False, True):
            set_category_scheme(ablation)
            size = get_num_categories()
            model, _ = BuildFakeMIMICData.build_keyclass_model()
            labels = torch.zeros(len(texts), size)
            labels[range(len(texts)), range(len(texts))] = 1.0
            out = model(text=texts, labels=labels)
            with self.subTest(categories=size):
                self.assertEqual(out["logit"].shape, (len(texts), size))
                self.assertEqual(out["y_prob"].shape, (len(texts), size))
                self.assertEqual(out["y_true"].shape, (len(texts), size))
                self.assertTrue(torch.isfinite(out["loss"]).item())
                self.assertTrue(((out["y_prob"] >= 0) & (out["y_prob"] <= 1)).all())

    def test_forward_omits_loss_and_y_true_when_labels_are_missing(self):
        """Without labels, only the logits and probabilities are returned."""
        set_category_scheme(False)
        model, _ = BuildFakeMIMICData.build_keyclass_model()
        out = model(text=BuildFakeMIMICData.NOTE_TEXTS)
        self.assertIn("y_prob", out)
        self.assertNotIn("loss", out)
        self.assertNotIn("y_true", out)

    def test_forward_backward_gives_every_classifier_weight_a_gradient(self):
        """Backpropagating the logits gives every classifier weight a gradient."""
        set_category_scheme(False)
        model, _ = BuildFakeMIMICData.build_keyclass_model()
        model.train()
        model(text=BuildFakeMIMICData.NOTE_TEXTS)["logit"].sum().backward()
        for name, param in model.classifier.named_parameters():
            self.assertIsNotNone(param.grad, name)

    def test_confident_targets_marks_top_and_bottom_30_percent_of_scores(self):
        """Top 30% become 1, bottom 30% become 0 and the middle is masked out."""
        set_category_scheme(False)
        model, _ = BuildFakeMIMICData.build_keyclass_model()
        scores = np.array(
            [0.01, 0.02, 0.02, 0.03, 0.05, 0.10, 0.15, 0.40, 0.80, 0.95]
        )
        targets, mask = model._confident_targets(scores[:, None])
        self.assertEqual(targets[:, 0].tolist(), [0, 0, 0, 0, 0, 0, 0, 1, 1, 1])
        self.assertEqual(mask[:, 0].tolist(), [1, 1, 1, 0, 0, 0, 0, 1, 1, 1])

    def test_confident_targets_cuts_each_category_independently(self):
        """Each category is ranked on its own scores."""
        set_category_scheme(False)
        model, _ = BuildFakeMIMICData.build_keyclass_model()
        scores = np.array(
            [0.01, 0.02, 0.02, 0.03, 0.05, 0.10, 0.15, 0.40, 0.80, 0.95]
        )
        targets, _ = model._confident_targets(np.stack([scores, scores[::-1]], 1))
        self.assertEqual(targets[:, 0].tolist(), [0, 0, 0, 0, 0, 0, 0, 1, 1, 1])
        self.assertEqual(targets[:, 1].tolist(), [1, 1, 1, 0, 0, 0, 0, 0, 0, 0])

    def test_confident_targets_skips_category_with_constant_scores(self):
        """A category where every note scores the same gets no targets at all."""
        set_category_scheme(False)
        model, _ = BuildFakeMIMICData.build_keyclass_model()
        targets, mask = model._confident_targets(np.full((10, 1), 0.5))
        self.assertEqual(float(targets.sum()), 0.0)
        self.assertEqual(float(mask.sum()), 0.0)

    def test_confident_targets_uses_tie_fallback_when_top_scores_are_equal(self):
        """Ties at the top still produce positives instead of none."""
        set_category_scheme(False)
        model, _ = BuildFakeMIMICData.build_keyclass_model()
        scores = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=float)
        targets, mask = model._confident_targets(scores[:, None])
        self.assertEqual(targets[:, 0].tolist(), [0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        self.assertEqual(mask[:, 0].tolist(), [1] * 10)

    def test_masked_bce_ignores_entries_where_mask_is_zero(self):
        """Masked-out entries add nothing to the loss."""
        logits = torch.tensor([[0.0, 10.0]])
        y = torch.tensor([[1.0, 0.0]])
        only_first = KeyClass._masked_bce(logits, y, torch.tensor([[1.0, 0.0]]))
        both = KeyClass._masked_bce(logits, y, torch.tensor([[1.0, 1.0]]))
        self.assertAlmostEqual(only_first.item(), 0.6931, places=3)
        self.assertGreater(both.item(), only_first.item())

    def test_masked_bce_returns_zero_when_mask_is_all_zero(self):
        """An all-zero mask gives a loss of 0, not NaN."""
        loss = KeyClass._masked_bce(
            torch.zeros(2, 3), torch.ones(2, 3), torch.zeros(2, 3)
        )
        self.assertEqual(loss.item(), 0.0)

    def test_train_top_confident_updates_classifier_weights(self):
        """Training on separable data changes the classifier's weights."""
        set_category_scheme(False)
        model, _ = BuildFakeMIMICData.build_keyclass_model()
        torch.manual_seed(0)
        X = torch.randn(60, BuildFakeMIMICData.EMBEDDING_DIM)
        y = torch.zeros(60, get_num_categories())
        mask = torch.zeros(60, get_num_categories())
        y[:, 0] = (X[:, 0] > 0).float()
        mask[:, 0] = 1.0
        before = [p.detach().clone() for p in model.classifier.parameters()]
        model.warmup_epochs = 3
        model._train_top_confident(X, y, mask)
        changed = any(
            not torch.equal(old, new)
            for old, new in zip(before, model.classifier.parameters())
        )
        self.assertTrue(changed)

    def test_self_train_keeps_classifier_outputs_finite(self):
        """Self-training runs on a few notes and leaves finite predictions."""
        set_category_scheme(False)
        model, _ = BuildFakeMIMICData.build_keyclass_model()
        torch.manual_seed(0)
        X = torch.randn(10, BuildFakeMIMICData.EMBEDDING_DIM)
        model._self_train(X)
        model.eval()
        with torch.no_grad():
            self.assertTrue(torch.isfinite(model.classifier(X)).all())

    def test_fit_stores_weak_labels_and_trains_classifier(self):
        """fit saves the labeler's output, trains the classifier and returns the model."""
        set_category_scheme(False)
        model, dataset = BuildFakeMIMICData.build_keyclass_model()
        weak = np.zeros((3, get_num_categories()))
        weak[:, 0] = [0.1, 0.5, 0.9]
        model.labeler = SimpleNamespace(fit_transform=lambda texts: weak)
        before = [p.detach().clone() for p in model.classifier.parameters()]
        # The cache load/save are replaced so the test never touches the real
        # note_embeddings_cache.pt file.
        model.warmup_epochs = 2
        with mock.patch.object(KeyClass, "load_embedding_cache"), \
                mock.patch.object(KeyClass, "save_embedding_cache"):
            result = model.fit(dataset, seed=0)
        self.assertIs(result, model)
        self.assertTrue(np.array_equal(model.weak_labels, weak))
        changed = any(
            not torch.equal(old, new)
            for old, new in zip(before, model.classifier.parameters())
        )
        self.assertTrue(changed)

    def test_embed_uses_cache_without_calling_encoder(self):
        """Notes that are already cached are never sent to the encoder."""
        set_category_scheme(False)
        model, _ = BuildFakeMIMICData.build_keyclass_model()
        with mock.patch.object(model, "embed_notes") as fake_embed_notes:
            out = model._embed(BuildFakeMIMICData.NOTE_TEXTS)
        fake_embed_notes.assert_not_called()
        self.assertEqual(out.shape, (3, BuildFakeMIMICData.EMBEDDING_DIM))

    def test_embed_computes_and_caches_missing_notes(self):
        """Missing notes are embedded once, stored in the cache and saved to disk."""
        set_category_scheme(False)
        model, _ = BuildFakeMIMICData.build_keyclass_model()
        model.embedding_cache = {}
        dim = BuildFakeMIMICData.EMBEDDING_DIM
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "cache.pt")
            with mock.patch.object(
                model, "embed_notes", side_effect=lambda batch: torch.ones(len(batch), dim)
            ), contextlib.redirect_stdout(io.StringIO()):
                out = model._embed(BuildFakeMIMICData.NOTE_TEXTS, path=path)
            self.assertTrue(os.path.exists(path))
        self.assertEqual(out.shape, (3, dim))
        self.assertEqual(len(model.embedding_cache), 3)

    def test_embed_notes_mean_pools_encoder_chunks(self):
        """embed_notes averages the encoder's token vectors for each note."""
        set_category_scheme(False)
        model, _ = BuildFakeMIMICData.build_keyclass_model()
        model.encoder = BuildFakeMIMICData.build_encoder(
            dim=BuildFakeMIMICData.EMBEDDING_DIM, tokens=3
        )
        texts = BuildFakeMIMICData.NOTE_TEXTS
        expected = model.encoder(texts)[0].mean(dim=1)
        self.assertTrue(torch.allclose(model.embed_notes(texts), expected))

    def test_save_embedding_cache_and_load_embedding_cache_round_trip(self):
        """A saved cache can be loaded into a fresh model unchanged."""
        set_category_scheme(False)
        model, _ = BuildFakeMIMICData.build_keyclass_model()
        other, _ = BuildFakeMIMICData.build_keyclass_model()
        other.embedding_cache = {}
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "cache.pt")
            model.save_embedding_cache(path)
            with contextlib.redirect_stdout(io.StringIO()):
                other.load_embedding_cache(path)
        self.assertEqual(set(other.embedding_cache), set(model.embedding_cache))
        for key, vector in model.embedding_cache.items():
            self.assertTrue(torch.equal(other.embedding_cache[key], vector))


if __name__ == "__main__":
    unittest.main()
