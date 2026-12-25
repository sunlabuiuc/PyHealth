"""Tests for MOTOR (femr 0.2 time-to-event foundation model) in plain PyTorch.

Runs completely offline using tiny random configs, synthetic flat and
hierarchical femr dictionaries, and synthetic safetensors checkpoints with
published femr key names.
"""

import json
import math
import os
import tempfile
import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

import msgpack
import torch
from safetensors.torch import save_file

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import (
    MOTOR,
    MOTORConfig,
    MOTORTaskConfig,
    MOTORTaskHead,
    MOTORTimeline,
    MOTORTokenizer,
    MOTORTransformer,
)
from pyhealth.models.motor import (
    compute_motor_targets,
    load_motor_weights,
    normalize_unit,
)
from pyhealth.trainer import Trainer

T0 = datetime(2012, 6, 1, 8, 0)
INF = float("inf")

FLAT_DICTIONARY = {
    "is_hierarchical": False,
    "age_stats": {"mean": 1.0e9, "std": 5.0e8},
    "vocab": [
        {"type": "code", "code_string": "SNOMED/3950001"},  # 0
        {"type": "code", "code_string": "Gender/F"},  # 1
        {"type": "numeric", "code_string": "LOINC/2236-8",  # 2
         "val_start": -INF, "val_end": 4.0},
        {"type": "numeric", "code_string": "LOINC/2236-8",  # 3
         "val_start": 4.0, "val_end": INF},
        {"type": "text", "code_string": "SNOMED/228490006",  # 4
         "text_string": "N"},
        {"type": "unused", "code_string": "X/1"},  # 5
        {"type": "code", "code_string": "ICD10CM/E11.9"},  # 6
        {"type": "code", "code_string": "LOINC/2236-8"},  # 7
    ],
}

HIER_DICTIONARY = {
    "is_hierarchical": True,
    "age_stats": {"mean": 1.0e9, "std": 5.0e8},
    "vocab": [
        {"type": "code", "code_string": "SNOMED/3950001"},  # 0
        {"type": "code", "code_string": "ICD10CM/E11"},  # 1 (parent)
        {"type": "code", "code_string": "ICD10CM/E11.9"},  # 2 (child)
        {"type": "code", "code_string": "SNOMED/ROOT"},  # 3 (grandparent)
        {"type": "code", "code_string": "LOINC/2236-8"},  # 4
        {"type": "numeric", "val_start": -INF, "val_end": 4.0},  # 5
        {"type": "numeric", "val_start": 4.0, "val_end": 8.0},  # 6
        {"type": "numeric", "val_start": 8.0, "val_end": INF},  # 7
        {"type": "text", "text_string": "mg/dl"},  # 8
        {"type": "text", "text_string": "N"},  # 9
        {"type": "unused", "code_string": "X/1"},  # 10
    ],
}

ONTOLOGY = {
    "ICD10CM/E11.9": ["ICD10CM/E11"],
    "ICD10CM/E11": ["SNOMED/ROOT"],
}

TASK_CONFIG = MOTORTaskConfig(
    pretraining_task_info=[
        ("ICD10CM/E11.9", 1.0e-7),
        ("SNOMED/3950001", 4.0e-7),
        ("LOINC/2236-8", 2.0e-7),
    ],
    time_bins=[0.0, 86400.0, 7 * 86400.0, INF],
    final_layer_size=8,
)


def _config(is_hierarchical=False, **kwargs):
    base = {
        "vocab_size": len(HIER_DICTIONARY["vocab"]) if is_hierarchical
        else len(FLAT_DICTIONARY["vocab"]),
        "is_hierarchical": is_hierarchical,
        "hidden_size": 16,
        "intermediate_size": 24,
        "n_heads": 2,
        "n_layers": 2,
        "attention_width": 3,
    }
    return MOTORConfig(**{**base, **kwargs})


def _timeline(n, start=T0, code="ICD10CM/E11.9"):
    return [(start + timedelta(days=i), code, None, None) for i in range(n)]


def _dataset(output_type="binary"):
    if output_type == "binary":
        labels = [1, 0, 1, 0]
    elif output_type == "multiclass":
        labels = ["a", "b", "c", "a"]
    else:
        labels = [1.5, 0.2, 2.3, 0.7]
    samples = [
        {
            "patient_id": "p0",
            "label": labels[0],
            "birth_datetime": T0,
            "events": [
                (T0, "SNOMED/3950001", None, None),
                (T0 + timedelta(days=2), "ICD10CM/E11.9", None, None),
                (T0 + timedelta(days=9), "LOINC/2236-8", "5.5", "mg / dL"),
                (T0 + timedelta(days=9), "LOINC/9999-9", None, None),
            ],
        },
        {
            "patient_id": "p1",
            "label": labels[1],
            "birth_datetime": T0,
            "events": [
                (T0, "SNOMED/3950001", None, None),
                (T0 + timedelta(days=3), "SNOMED/228490006", "N", None),
            ],
        },
        {
            "patient_id": "p2",
            "label": labels[2],
            "birth_datetime": T0,
            "events": _timeline(6),
        },
        {
            "patient_id": "p3",
            "label": labels[3],
            "birth_datetime": T0,
            "events": [],
        },
    ]
    return create_sample_dataset(
        samples,
        input_schema={"events": "raw", "birth_datetime": "raw"},
        output_schema={"label": output_type},
    )


def _batch(dataset, n=4):
    return next(iter(get_dataloader(dataset, batch_size=n, shuffle=False)))


def _model(dataset, is_hierarchical=True, mode="frozen", config=None, **kwargs):
    torch.manual_seed(0)
    dictionary = HIER_DICTIONARY if is_hierarchical else FLAT_DICTIONARY
    ontology = ONTOLOGY if is_hierarchical else None
    return MOTOR(
        dataset,
        mode=mode,
        config=config or _config(is_hierarchical=is_hierarchical),
        dictionary=dictionary,
        ontology=ontology,
        random_init=True,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Literal reference ports of femr 0.2.3 / 0.2.4 packed transformer & MOTOR head
# ---------------------------------------------------------------------------
def _femr_rotate_every_two(x):
    flat = x.reshape(-1, x.shape[-1])
    return torch.stack((-flat[:, 1::2], flat[:, ::2]), dim=-1).reshape(x.shape)


def _femr_pos_embed(ages, dim, dtype):
    inv_freq = 1.0 / (10000 ** torch.linspace(0, 2, steps=dim // 2))
    t = inv_freq.reshape(1, 1, dim // 2) * ages.reshape(ages.shape[0], 1)
    sin = torch.stack((t.sin(), t.sin()), dim=-1).reshape(ages.shape[0], 1, dim)
    cos = torch.stack((t.cos(), t.cos()), dim=-1).reshape(ages.shape[0], 1, dim)
    return sin.to(dtype), cos.to(dtype)


def _femr_block_local_bias(lengths, width):
    total = sum(lengths)
    bias = torch.full((total, total), float("-inf"))
    start = 0
    for n in lengths:
        mask = torch.triu(torch.tril(torch.ones(n, n)), diagonal=-width + 1)
        bias[start:start + n, start:start + n] = torch.log(mask)
        start += n
    return bias


def _femr_packed_forward(model, x_in, ages, normed_ages, lengths):
    cfg = model.config
    x = model.in_norm(x_in)
    head_size = cfg.hidden_size // cfg.n_heads
    sin, cos = _femr_pos_embed(ages, head_size, x.dtype)
    bias = _femr_block_local_bias(lengths, cfg.attention_width)
    for layer in model.layers:
        h = layer.norm(x)
        if cfg.use_normed_ages:
            h = h.clone()
            h[:, -2] = normed_ages.to(h.dtype)
            h[:, -1] = (normed_ages ** 2).to(h.dtype)
        transformed = layer.input_proj(h)
        ff = transformed[:, : -cfg.hidden_size * 3]
        qkv = transformed[:, -cfg.hidden_size * 3 :].reshape(
            h.shape[0], 3, cfg.n_heads, head_size
        )
        q = qkv[:, 0] * cos + _femr_rotate_every_two(qkv[:, 0]) * sin
        k = qkv[:, 1] * cos + _femr_rotate_every_two(qkv[:, 1]) * sin
        v = qkv[:, 2]
        q, k, v = (t.permute(1, 0, 2) for t in (q, k, v))
        scores = (q * (1.0 / head_size ** 0.5)) @ k.transpose(-2, -1) + bias
        attn = (scores.softmax(-1) @ v).permute(1, 0, 2).reshape(h.shape)
        if cfg.hidden_act == "gelu":
            ff = torch.nn.functional.gelu(ff)
        else:
            x1, x2 = ff.chunk(2, dim=-1)
            ff = torch.nn.functional.silu(x1) * x2
        x = x + layer.output_proj(torch.cat((attn, ff), dim=-1))
    return model.out_norm(x)


def _femr_motor_cleanup_ref(event_times, censor_times, time_bins):
    """Literal port of femr 0.2.3 MOTORTask.cleanup."""
    num_bins = len(time_bins) - 1
    n, m = event_times.shape
    log_time = torch.zeros((num_bins, n, m), dtype=torch.float32)
    is_event = torch.zeros((num_bins, n, m), dtype=torch.bool)
    is_event_global = event_times != 0
    for i, (start, end) in enumerate(zip(time_bins, time_bins[1:])):
        censor_in = torch.clip(censor_times - start, 0, float(end - start)).unsqueeze(-1)
        event_in = torch.clip(event_times - start, 0, float(end - start))
        t_in = torch.where(is_event_global, event_in, censor_in)
        arr = t_in.clone()
        mask = arr != 0
        arr[mask] = torch.log2(arr[mask])
        arr[~mask] = float("-inf")
        log_time[i] = arr
        is_event[i] = is_event_global & (start <= event_times) & (event_times < end)
    return log_time.transpose(0, 1).contiguous(), is_event.transpose(0, 1).contiguous()


def _published_state_dict(config, task_config=None, seed=2):
    """Creates random weights with femr FEMRModel's exact key names and shapes."""
    torch.manual_seed(seed)
    backbone = MOTORTransformer(config)
    out = {
        f"transformer.{k}": torch.randn_like(v)
        for k, v in backbone.state_dict().items()
    }
    if task_config is not None:
        head = MOTORTaskHead.from_config(config.hidden_size, task_config)
        for k, v in head.state_dict().items():
            out[f"task_model.{k}"] = torch.randn_like(v)
    return out


class TestMOTORTokenizer(unittest.TestCase):
    def test_normalize_unit(self):
        self.assertEqual(normalize_unit(" mg / dL "), "mg/dl")
        self.assertIsNone(normalize_unit(""))
        self.assertIsNone(normalize_unit("   "))
        self.assertIsNone(normalize_unit(None))

    def test_flat_lookup_and_same_day_dedup(self):
        tok = MOTORTokenizer(FLAT_DICTIONARY)
        self.assertEqual(tok.event_to_features("LOINC/2236-8", -3.0), ([2], None))
        self.assertEqual(tok.event_to_features("LOINC/2236-8", "4.0"), ([3], None))
        self.assertEqual(tok.event_to_features("SNOMED/228490006", "N"), ([4], None))
        self.assertEqual(tok.event_to_features("X/1"), ([], None))
        self.assertEqual(tok.event_to_features("ICD10CM/E11.9"), ([6], None))

        events = [
            (T0, "ICD10CM/E11.9", None, None),
            (T0 + timedelta(hours=2), "ICD10CM/E11.9", None, None),
            (T0 + timedelta(days=1), "ICD10CM/E11.9", None, None),
            (T0 + timedelta(days=1), "UNKNOWN/0", None, None),
        ]
        tl = tok.encode_timeline(events, birth=T0 - timedelta(days=2))
        self.assertEqual(tl.ids, [6, 6])
        self.assertEqual(tl.ages, [2.0, 3.0])
        self.assertIsNone(tl.bag_ids)
        self.assertEqual(tl.unknown_codes, ["UNKNOWN/0"])

    def test_hierarchical_ontology_weights_units_numeric_and_text(self):
        tok = MOTORTokenizer(HIER_DICTIONARY, ontology=ONTOLOGY)
        # Child -> [child=2, parent=1, grandparent=3] each weight 1/3
        codes, weights = tok.event_to_features("ICD10CM/E11.9")
        self.assertEqual(codes, [2, 1, 3])
        for w in weights:
            self.assertAlmostEqual(w, 1.0 / 3.0)

        # Code + numeric (5.5 -> bin [4, 8) = id 6) + unit ("mg / dL" -> id 8)
        codes, weights = tok.event_to_features("LOINC/2236-8", "5.5", "mg / dL")
        self.assertEqual(codes, [4, 8, 6])
        self.assertEqual(weights, [1.0, 1.0, 1.0])

        # Boundary checks for global numeric bisect: <4 -> 5, ==4 -> 6, >=8 -> 7
        self.assertEqual(tok.event_to_features("LOINC/2236-8", 3.99)[0], [4, 5])
        self.assertEqual(tok.event_to_features("LOINC/2236-8", 4.0)[0], [4, 6])
        self.assertEqual(tok.event_to_features("LOINC/2236-8", 8.0)[0], [4, 7])

        # Text value without known code still produces text token
        self.assertEqual(
            tok.event_to_features("UNKNOWN/CODE", "N"), ([9], [1.0])
        )

    def test_hierarchical_ontology_interfaces_and_cycle_safety(self):
        class FakeFemrOntology:
            def get_all_parents(self, code):
                if code == "ICD10CM/E11.9":
                    return ["ICD10CM/E11.9", "ICD10CM/E11", "SNOMED/ROOT"]
                return [code]

        tok_obj = MOTORTokenizer(HIER_DICTIONARY, ontology=FakeFemrOntology())
        tok_fn = MOTORTokenizer(
            HIER_DICTIONARY,
            ontology=lambda c: ["ICD10CM/E11.9", "ICD10CM/E11", "SNOMED/ROOT"]
            if c == "ICD10CM/E11.9"
            else [c],
        )
        cyclic = {"ICD10CM/E11.9": ["ICD10CM/E11"], "ICD10CM/E11": ["ICD10CM/E11.9"]}
        tok_cyc = MOTORTokenizer(HIER_DICTIONARY, ontology=cyclic)

        self.assertEqual(
            tok_obj.event_to_features("ICD10CM/E11.9"),
            tok_fn.event_to_features("ICD10CM/E11.9"),
        )
        self.assertEqual(tok_cyc.event_to_features("ICD10CM/E11.9"), ([2, 1], [0.5, 0.5]))

    def test_hierarchical_same_day_dedup_and_truncation(self):
        tok = MOTORTokenizer(HIER_DICTIONARY, ontology=ONTOLOGY)
        events = [
            (T0, "ICD10CM/E11.9", None, None),  # [2, 1, 3]
            (T0 + timedelta(hours=1), "ICD10CM/E11", None, None),  # [1, 3] all seen -> drop
            (T0 + timedelta(hours=2), "LOINC/2236-8", "5.5", "mg/dl"),  # [4, 8, 6] kept
            (T0 + timedelta(days=1), "ICD10CM/E11.9", None, None),  # new day -> kept
            (T0 + timedelta(days=2), "SNOMED/3950001", None, None),  # [0] kept
        ]
        full = tok.encode_timeline(events, birth=T0)
        self.assertEqual(len(full.ids), 4)
        self.assertEqual(full.bag_offsets, [0, 3, 6, 9, 10])

        trunc = tok.encode_timeline(events, birth=T0, max_length=2)
        self.assertEqual(len(trunc.ids), 2)
        self.assertEqual(trunc.ages, [1.0, 2.0])
        self.assertEqual(trunc.bag_ids, [2, 1, 3, 0])
        self.assertEqual(trunc.bag_offsets, [0, 3, 4])

    def test_hierarchical_requires_ontology_and_rejects_unknown_entry(self):
        with self.assertRaisesRegex(ValueError, "ontology"):
            MOTORTokenizer(HIER_DICTIONARY)
        bad = {
            **HIER_DICTIONARY,
            "vocab": [*HIER_DICTIONARY["vocab"], {"type": "bogus", "code_string": "A"}],
        }
        with self.assertRaisesRegex(ValueError, "bogus"):
            MOTORTokenizer(bad, ontology={})

    def test_from_file_msgpack(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "dictionary.msgpack")
            with open(p, "wb") as f:
                msgpack.dump(HIER_DICTIONARY, f)
            tok = MOTORTokenizer.from_file(p, ontology=ONTOLOGY)
            self.assertTrue(tok.is_hierarchical)
            self.assertEqual(
                tok.event_to_features("ICD10CM/E11.9"),
                ([2, 1, 3], [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
            )


class TestMOTORTransformer(unittest.TestCase):
    def _check_flat_against_femr(self, config):
        torch.manual_seed(1)
        model = MOTORTransformer(config).eval()
        lengths = [5, 2, 4]
        tokens = [torch.randint(0, config.vocab_size, (n,)) for n in lengths]
        ages = [torch.cumsum(torch.rand(n) * 300, 0) + 1000 for n in lengths]
        normed = [torch.randn(n) for n in lengths]
        with torch.no_grad():
            x_packed = model.embed(torch.cat(tokens))
            packed = _femr_packed_forward(
                model, x_packed, torch.cat(ages), torch.cat(normed), lengths
            )
            width = max(lengths)

            def pad(xs, v):
                return torch.stack(
                    [
                        torch.cat(
                            [x, torch.full((width - len(x),), v, dtype=x.dtype)]
                        )
                        for x in xs
                    ]
                )

            batched = model(
                pad(tokens, 0), pad(ages, 0.0), pad(normed, 0.0), torch.tensor(lengths)
            )
        start = 0
        for row, n in enumerate(lengths):
            torch.testing.assert_close(
                batched[row, :n], packed[start : start + n], rtol=1e-5, atol=1e-5
            )
            start += n

    def _check_hierarchical_against_femr(self, config):
        torch.manual_seed(3)
        model = MOTORTransformer(config).eval()
        lengths = [4, 2, 3]
        bag_ids = []
        bag_weights = []
        bag_offsets = [0]
        for _ in range(sum(lengths)):
            k = int(torch.randint(1, 4, (1,)).item())
            bag_ids.extend(torch.randint(0, config.vocab_size, (k,)).tolist())
            bag_weights.extend([1.0 / k] * k)
            bag_offsets.append(len(bag_ids))
        ages = [torch.cumsum(torch.rand(n) * 200, 0) + 500 for n in lengths]
        normed = [torch.randn(n) for n in lengths]
        t_ids = torch.tensor(bag_ids, dtype=torch.long)
        t_off = torch.tensor(bag_offsets, dtype=torch.long)
        t_w = torch.tensor(bag_weights, dtype=torch.float32)

        with torch.no_grad():
            x_packed = model.embed_bag(t_ids, t_off, per_sample_weights=t_w)
            packed = _femr_packed_forward(
                model, x_packed, torch.cat(ages), torch.cat(normed), lengths
            )
            width = max(lengths)

            def pad(xs):
                return torch.stack(
                    [
                        torch.cat([x, torch.zeros(width - len(x), dtype=x.dtype)])
                        for x in xs
                    ]
                )

            batched = model.forward_hierarchical(
                t_ids, t_off, t_w, pad(ages), pad(normed), torch.tensor(lengths)
            )
        start = 0
        for row, n in enumerate(lengths):
            torch.testing.assert_close(
                batched[row, :n], packed[start : start + n], rtol=1e-5, atol=1e-5
            )
            start += n

    def test_flat_matches_femr_gelu_and_swiglu(self):
        self._check_flat_against_femr(_config(is_hierarchical=False))
        self._check_flat_against_femr(
            _config(
                is_hierarchical=False,
                hidden_act="swiglu",
                use_bias=False,
                use_normed_ages=True,
                attention_width=2,
            )
        )

    def test_hierarchical_matches_femr_gelu_and_swiglu(self):
        self._check_hierarchical_against_femr(_config(is_hierarchical=True))
        self._check_hierarchical_against_femr(
            _config(
                is_hierarchical=True,
                hidden_act="swiglu",
                use_bias=False,
                use_normed_ages=True,
                attention_width=2,
            )
        )


class TestMOTORTaskHeadAndTargets(unittest.TestCase):
    def test_targets_and_loss_match_femr_023_and_024(self):
        torch.manual_seed(7)
        time_bins = [0.0, 10.0, 50.0, INF]
        event_times = torch.tensor(
            [[5.0, 0.0, 60.0], [0.0, 25.0, 10.0], [100.0, 0.0, 0.0]]
        )
        censor_times = torch.tensor([40.0, 30.0, 120.0])

        log_t, is_ev = compute_motor_targets(event_times, censor_times, time_bins)
        ref_log_t, ref_is_ev = _femr_motor_cleanup_ref(
            event_times, censor_times, time_bins
        )
        torch.testing.assert_close(log_t, ref_log_t, equal_nan=False)
        self.assertTrue(torch.equal(is_ev, ref_is_ev))

        features = torch.randn(3, 16, requires_grad=True)
        for use_norm, use_time_bias in ((False, False), (True, True)):
            head = MOTORTaskHead(
                hidden_size=16,
                pretraining_task_info=TASK_CONFIG.pretraining_task_info,
                time_bins=time_bins,
                final_layer_size=8,
                use_norm=use_norm,
                use_time_bias=use_time_bias,
            )
            # Bias initialized to log2(base_rate)
            expected_bias = torch.log2(
                torch.tensor([r for _, r in TASK_CONFIG.pretraining_task_info])
            )
            torch.testing.assert_close(head.task_layer.bias, expected_bias)

            loss, extra = head(features, log_t, is_ev, return_logits=True)
            logits = extra["time_dependent_logits"]
            ref_loss = (
                torch.exp2(logits + ref_log_t).mean()
                - math.log(2.0) * torch.where(ref_is_ev, logits, 0.0).mean()
            )
            torch.testing.assert_close(loss, ref_loss, rtol=1e-6, atol=1e-6)
            loss.backward()
            self.assertIsNotNone(features.grad)
            features.grad.zero_()

    def test_log_hazards_and_survival_match_femr_023_and_024_random_weights(self):
        torch.manual_seed(17)
        time_bins = [0.0, 10.0, 50.0, INF]
        horizons = [0.0, 4.0, 10.0, 35.0, 75.0]
        features = torch.randn(5, 16)
        num_bins = len(time_bins) - 1
        final_size = 8

        for use_norm, use_time_bias in ((False, False), (True, True)):
            head = MOTORTaskHead(
                hidden_size=16,
                pretraining_task_info=TASK_CONFIG.pretraining_task_info,
                time_bins=time_bins,
                final_layer_size=final_size,
                use_norm=use_norm,
                use_time_bias=use_time_bias,
            ).eval()
            with torch.no_grad():
                head.final_layer.weight.copy_(torch.randn_like(head.final_layer.weight))
                head.final_layer.bias.copy_(torch.randn_like(head.final_layer.bias))
                head.task_layer.weight.copy_(torch.randn_like(head.task_layer.weight))
                head.task_layer.bias.copy_(torch.randn_like(head.task_layer.bias))
                if use_norm:
                    head.norm.weight.copy_(torch.randn_like(head.norm.weight))
                if use_time_bias:
                    head.task_time_bias.copy_(torch.randn_like(head.task_time_bias))

            # Literal femr 0.2.3 / 0.2.4 MOTORTask.forward head computation
            with torch.no_grad():
                x = torch.nn.functional.linear(
                    features, head.final_layer.weight, head.final_layer.bias
                )
                x = x.view(features.shape[0], num_bins, final_size)
                if use_norm:
                    rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                    x = x * rms * head.norm.weight
                ref_logits = torch.nn.functional.linear(
                    x, head.task_layer.weight, head.task_layer.bias
                )
                if use_time_bias:
                    ref_logits = ref_logits + head.task_time_bias

                ref_haz = torch.exp2(ref_logits.to(torch.float64))
                ref_cum = torch.zeros(
                    features.shape[0], len(horizons), head.num_tasks, dtype=torch.float64
                )
                for k_idx, horizon in enumerate(horizons):
                    for b_idx in range(num_bins):
                        lo, hi = time_bins[b_idx], time_bins[b_idx + 1]
                        dur = max(0.0, min(horizon, hi) - lo)
                        ref_cum[:, k_idx, :] += dur * ref_haz[:, b_idx, :]
                ref_cum = ref_cum.to(features.dtype)
                ref_surv = torch.exp(-ref_cum)

                torch.testing.assert_close(
                    head.log_hazards(features), ref_logits, rtol=1e-5, atol=1e-5
                )
                torch.testing.assert_close(
                    head.cumulative_hazard(features, horizons),
                    ref_cum,
                    rtol=1e-5,
                    atol=1e-5,
                )
                torch.testing.assert_close(
                    head.survival_probability(features, horizons),
                    ref_surv,
                    rtol=1e-5,
                    atol=1e-5,
                )

    def test_analytical_piecewise_exponential_survival_curves(self):
        # 2 bins: [0, 10) and [10, inf), 2 tasks
        head = MOTORTaskHead(
            hidden_size=4,
            pretraining_task_info=[("A", 0.25), ("B", 0.5)],
            time_bins=[0.0, 10.0, INF],
            final_layer_size=2,
        )
        # Zero all linear weights so logits equal task_layer.bias = [log2(0.25), log2(0.5)]
        with torch.no_grad():
            head.final_layer.weight.zero_()
            head.final_layer.bias.zero_()
            head.task_layer.weight.zero_()

        features = torch.zeros(1, 4)
        horizons = [0.0, 4.0, 10.0, 16.0]
        cum_haz = head.cumulative_hazard(features, horizons)
        surv = head.survival_probability(features, horizons)
        event_p = head.event_probability(features, horizons)

        # Constant hazard 0.25 for task A and 0.5 for task B across both bins
        expected_h = torch.tensor([[[t * 0.25, t * 0.5] for t in horizons]])
        torch.testing.assert_close(cum_haz, expected_h, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(surv, torch.exp(-expected_h), rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(surv + event_p, torch.ones_like(surv), rtol=1e-6, atol=1e-6)
        # Monotonically non-increasing survival with horizon
        self.assertTrue(bool((surv[:, 1:] <= surv[:, :-1]).all()))
        # Scalar horizon returns [N, M]
        self.assertEqual(head.survival_probability(features, 10.0).shape, (1, 2))
        with self.assertRaises(ValueError):
            head.cumulative_hazard(features, -1.0)


class TestWeightsAndLocalCheckpoint(unittest.TestCase):
    def test_published_keys_flat_and_hierarchical(self):
        cfg_flat = _config(is_hierarchical=False, n_layers=1)
        sd_flat = _published_state_dict(cfg_flat, TASK_CONFIG)
        self.assertIn("transformer.embed.weight", sd_flat)
        self.assertNotIn("transformer.embed_bag.weight", sd_flat)
        self.assertIn("task_model.final_layer.weight", sd_flat)
        self.assertIn("task_model.task_layer.bias", sd_flat)

        cfg_hier = _config(is_hierarchical=True, n_layers=1)
        tc_024 = MOTORTaskConfig(
            pretraining_task_info=TASK_CONFIG.pretraining_task_info,
            time_bins=TASK_CONFIG.time_bins,
            final_layer_size=TASK_CONFIG.final_layer_size,
            use_norm=True,
            use_time_bias=True,
        )
        sd_hier = _published_state_dict(cfg_hier, tc_024)
        self.assertIn("transformer.embed_bag.weight", sd_hier)
        self.assertIn("task_model.norm.weight", sd_hier)
        self.assertIn("task_model.task_time_bias", sd_hier)

    def test_loads_local_repo_with_and_without_survival_head(self):
        cfg = _config(is_hierarchical=True)
        tc_024 = MOTORTaskConfig(
            pretraining_task_info=TASK_CONFIG.pretraining_task_info,
            time_bins=TASK_CONFIG.time_bins,
            final_layer_size=TASK_CONFIG.final_layer_size,
            use_norm=True,
            use_time_bias=True,
        )
        published = _published_state_dict(cfg, tc_024)
        with tempfile.TemporaryDirectory() as d:
            save_file(published, os.path.join(d, "model.safetensors"))
            with open(os.path.join(d, "config.json"), "w") as f:
                json.dump(
                    {
                        "architectures": ["FEMRModel"],
                        "transformer_config": vars(cfg),
                        "task_config": {
                            "task_type": "motor",
                            "task_kwargs": {
                                "pretraining_task_info": tc_024.pretraining_task_info,
                                "time_bins": [0.0, 86400.0, 7 * 86400.0, "Infinity"],
                                "final_layer_size": tc_024.final_layer_size,
                            },
                        },
                    },
                    f,
                )
            with open(os.path.join(d, "dictionary.msgpack"), "wb") as f:
                msgpack.dump(HIER_DICTIONARY, f)

            m_probe = MOTOR(_dataset(), model_name=d, ontology=ONTOLOGY)
            self.assertIsNone(m_probe.survival_head)
            for k, v in m_probe.encoder.state_dict().items():
                torch.testing.assert_close(v, published[f"transformer.{k}"])

            # Auto-detects 0.2.4 norm & task_time_bias keys from safetensors
            m_surv = MOTOR(
                _dataset(),
                model_name=d,
                ontology=ONTOLOGY,
                load_survival_head=True,
            )
            self.assertIsNotNone(m_surv.survival_head)
            self.assertTrue(m_surv.survival_head.use_norm)
            self.assertTrue(m_surv.survival_head.use_time_bias)
            for k, v in m_surv.survival_head.state_dict().items():
                torch.testing.assert_close(v, published[f"task_model.{k}"])

    def test_mismatched_weights_rejected(self):
        cfg = _config(is_hierarchical=True)
        model = MOTORTransformer(cfg)
        published = _published_state_dict(cfg, TASK_CONFIG)
        del published["transformer.embed_bag.weight"]
        with self.assertRaisesRegex(ValueError, "missing"):
            load_motor_weights(model, published)
        bad_shape = _published_state_dict(_config(is_hierarchical=True, intermediate_size=32))
        with self.assertRaisesRegex(ValueError, "shape"):
            load_motor_weights(model, bad_shape)


class TestMOTOR(unittest.TestCase):
    def setUp(self):
        self.dataset = _dataset()

    def test_frozen_trains_head_only_flat_and_hierarchical(self):
        for is_hier in (False, True):
            model = _model(
                self.dataset,
                is_hierarchical=is_hier,
                task_config=TASK_CONFIG,
                load_survival_head=True,
            )
            out = model(**_batch(self.dataset))
            self.assertEqual(out["y_prob"].shape, (4, 1))
            out["loss"].backward()
            self.assertIsNotNone(model.fc.weight.grad)
            self.assertFalse(any(k.startswith("backbone") for k in model.state_dict()))
            self.assertFalse(any(k.startswith("motor_head") for k in model.state_dict()))
            self.assertTrue(all(p.grad is None for p in model.encoder.parameters()))
            # Empty timeline embeds to exact zeros
            self.assertEqual(out["embed"][3].abs().sum().item(), 0.0)

    def test_finetune_trains_backbone_flat_and_hierarchical(self):
        for is_hier in (False, True):
            model = _model(self.dataset, is_hierarchical=is_hier, mode="finetune")
            model.train()
            model(**_batch(self.dataset))["loss"].backward()
            grads = [
                p.grad
                for n, p in model.named_parameters()
                if n.startswith("backbone.")
            ]
            self.assertTrue(grads and all(g is not None for g in grads))

    def test_embedding_caching_and_hierarchical_key_uniqueness(self):
        batch = _batch(self.dataset)
        expected = _model(self.dataset, is_hierarchical=True, memoize=False)(**batch)["embed"]
        with tempfile.TemporaryDirectory() as d:
            cached = _model(
                self.dataset, is_hierarchical=True, cache_dir=d, cache_name="motor_tiny"
            )
            torch.testing.assert_close(cached(**batch)["embed"], expected)
            with patch.object(cached, "encode", side_effect=AssertionError):
                torch.testing.assert_close(cached(**batch)["embed"], expected)
            reloaded = _model(
                self.dataset, is_hierarchical=True, cache_dir=d, cache_name="motor_tiny"
            )
            with patch.object(reloaded, "encode", side_effect=AssertionError):
                torch.testing.assert_close(reloaded(**batch)["embed"], expected)

        # Different hierarchical bag weights produce distinct cache keys
        t1 = MOTORTimeline(
            ids=[1], ages=[0.0], extra=[0.0],
            bag_ids=[1, 2], bag_weights=[0.5, 0.5], bag_offsets=[0, 2],
        )
        t2 = MOTORTimeline(
            ids=[1], ages=[0.0], extra=[0.0],
            bag_ids=[1, 2], bag_weights=[0.7, 0.3], bag_offsets=[0, 2],
        )
        self.assertNotEqual(t1.key(), t2.key())

    def test_embedding_does_not_depend_on_batch(self):
        batch = _batch(self.dataset)
        for is_hier in (False, True):
            model = _model(self.dataset, is_hierarchical=is_hier, memoize=False)
            together = model(**batch)["embed"]
            for i in range(4):
                alone = model(
                    events=[batch["events"][i]],
                    birth_datetime=[batch["birth_datetime"][i]],
                )["embed"]
                torch.testing.assert_close(alone[0], together[i], rtol=1e-5, atol=1e-5)

    def test_predict_survival_and_pretraining_loss(self):
        batch = _batch(self.dataset, n=3)
        # Frozen zero-shot survival prediction
        m_frozen = _model(
            self.dataset,
            is_hierarchical=True,
            mode="frozen",
            task_config=TASK_CONFIG,
            load_survival_head=True,
        )
        surv = m_frozen.predict_survival(
            events=batch["events"],
            births=batch["birth_datetime"],
            horizons=[86400.0, 30 * 86400.0],
            task_codes=["ICD10CM/E11.9", "LOINC/2236-8"],
        )
        self.assertEqual(surv["survival_prob"].shape, (3, 2, 2))
        self.assertEqual(surv["log_hazards"].shape, (3, 3, 2))
        torch.testing.assert_close(
            surv["survival_prob"] + surv["event_prob"],
            torch.ones_like(surv["survival_prob"]),
            rtol=1e-5,
            atol=1e-5,
        )
        with self.assertRaises(KeyError):
            m_frozen.predict_survival(
                events=batch["events"], horizons=86400.0, task_codes=["NO/SUCH"]
            )

        # Frozen pretraining_loss returns finite evaluation loss with no gradient path
        ev_times = torch.tensor(
            [[10000.0, 0.0, 200000.0], [0.0, 50000.0, 0.0], [900000.0, 0.0, 0.0]]
        )
        censor = torch.tensor([500000.0, 100000.0, 1000000.0])
        frozen_res = m_frozen.pretraining_loss(
            events=batch["events"],
            event_times=ev_times,
            censor_times=censor,
            births=batch["birth_datetime"],
        )
        self.assertTrue(bool(torch.isfinite(frozen_res["loss"])))
        self.assertFalse(frozen_res["loss"].requires_grad)

        # Finetune pretraining_loss flows gradients into both backbone and motor_head
        m_ft = _model(
            self.dataset,
            is_hierarchical=True,
            mode="finetune",
            task_config=TASK_CONFIG,
            load_survival_head=True,
        )
        m_ft.train()
        res = m_ft.pretraining_loss(
            events=batch["events"],
            event_times=ev_times,
            censor_times=censor,
            births=batch["birth_datetime"],
            return_logits=True,
        )
        self.assertEqual(res["time_dependent_logits"].shape, (3, 3, 3))
        res["loss"].backward()
        self.assertIsNotNone(m_ft.backbone.embed_bag.weight.grad)
        self.assertIsNotNone(m_ft.motor_head.task_layer.weight.grad)

    def test_trainer_end_to_end_and_label_types(self):
        for output_type, metrics in (
            ("binary", ["roc_auc"]),
            ("multiclass", ["accuracy"]),
            ("regression", ["mse"]),
        ):
            ds = _dataset(output_type)
            loader = get_dataloader(ds, batch_size=2, shuffle=False)
            for mode in ("frozen", "finetune"):
                model = _model(ds, is_hierarchical=True, mode=mode)
                trainer = Trainer(model=model, metrics=metrics, enable_logging=False)
                trainer.train(
                    train_dataloader=loader,
                    epochs=2,
                    optimizer_params={"lr": 1e-3},
                )
                scores = trainer.evaluate(loader)
                self.assertIn(metrics[0], scores)

    def test_coverage_and_validation_guards(self):
        model = _model(self.dataset, is_hierarchical=True)
        model(**_batch(self.dataset))
        report = model.coverage_report()
        self.assertEqual((report["events"], report["unknown_events"]), (12, 1))
        self.assertEqual(report["top_unknown"], [("LOINC/9999-9", 1)])

        # Mismatched hierarchical flag between config and dictionary
        with self.assertRaisesRegex(ValueError, "is_hierarchical"):
            MOTOR(
                self.dataset,
                config=_config(is_hierarchical=False),
                dictionary=HIER_DICTIONARY,
                ontology=ONTOLOGY,
                random_init=True,
            )
        # Missing age_stats when use_normed_ages=True
        bare = {k: v for k, v in FLAT_DICTIONARY.items() if k != "age_stats"}
        with self.assertRaisesRegex(ValueError, "age_stats"):
            MOTOR(
                self.dataset,
                config=_config(is_hierarchical=False, use_normed_ages=True),
                dictionary=bare,
                random_init=True,
            )
        # cache_dir without cache_name when random_init=True
        with self.assertRaises(ValueError):
            _model(self.dataset, cache_dir="x")
        # load_survival_head=True without task_config
        with self.assertRaisesRegex(ValueError, "task_config"):
            _model(self.dataset, load_survival_head=True)
        # predict_survival without loaded head
        with self.assertRaisesRegex(RuntimeError, "survival_head"):
            model.predict_survival(events=[], horizons=86400.0)

    def test_all_empty_batch_and_bfloat16_backbone(self):
        for is_hier in (False, True):
            model = _model(
                self.dataset,
                is_hierarchical=is_hier,
                dtype=torch.bfloat16,
                task_config=TASK_CONFIG,
                load_survival_head=True,
            )
            out = model(events=[[], []], birth_datetime=[T0, T0])
            self.assertEqual(out["embed"].shape, (2, 16))
            self.assertEqual(out["embed"].abs().sum().item(), 0.0)
            surv = model.predict_survival(
                events=[[(T0, "SNOMED/3950001", None, None)]],
                births=[T0],
                horizons=86400.0,
            )
            self.assertEqual(surv["survival_prob"].dtype, torch.float32)

        # predict_survival respects caller's torch.no_grad() in finetune mode
        m_ft = _model(
            self.dataset,
            is_hierarchical=True,
            mode="finetune",
            task_config=TASK_CONFIG,
            load_survival_head=True,
        )
        with torch.no_grad():
            surv = m_ft.predict_survival(
                events=[[(T0, "SNOMED/3950001", None, None)]],
                births=[T0],
                horizons=86400.0,
            )
            self.assertFalse(surv["survival_prob"].requires_grad)


if __name__ == "__main__":
    unittest.main()
