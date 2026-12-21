"""T5NLI tests with a tiny random T5 (1 layer, d_model 16) built in a temp
folder, so nothing is downloaded."""

import shutil
import tempfile
import unittest

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast, T5Config, T5ForConditionalGeneration

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import T5NLI
from pyhealth.models.t5_nli import replace_deid_tags
from pyhealth.trainer import Trainer

SAMPLES = [
    {"patient_id": "p0", "premise": "He has a fever.",
     "hypothesis": "He is febrile", "label": "entailment"},
    {"patient_id": "p1", "premise": "She denies pain.",
     "hypothesis": "She has pain.", "label": "contradiction"},
    {"patient_id": "p2", "premise": "BP is normal.",
     "hypothesis": "He smokes.", "label": "neutral"},
]  # fmt: skip


def save_tiny_t5(path: str) -> None:
    """A word-level tokenizer over our sample words + a tiny random T5."""
    text = " ".join(" ".join(s.values()) for s in SAMPLES)
    words = sorted(set(text.replace(".", " . ").split()) | {"mednli", "premise:"})
    vocab = {w: i for i, w in enumerate(["<pad>", "</s>", "<unk>", *words])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.post_processor = processors.TemplateProcessing(
        single="$A </s>", special_tokens=[("</s>", 1)]
    )
    PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="<pad>", eos_token="</s>", unk_token="<unk>"
    ).save_pretrained(path)
    torch.manual_seed(0)
    config = T5Config(
        vocab_size=len(vocab), d_model=16, d_kv=4, d_ff=32, num_layers=1,
        num_heads=2, decoder_start_token_id=0, pad_token_id=0, eos_token_id=1,
    )  # fmt: skip
    T5ForConditionalGeneration(config).save_pretrained(path)


class TestT5NLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = tempfile.mkdtemp()
        save_tiny_t5(cls.path)
        cls.dataset = create_sample_dataset(
            samples=SAMPLES,
            input_schema={"premise": "text", "hypothesis": "text"},
            output_schema={"label": "multiclass"},
            in_memory=True,
        )
        cls.batch = next(iter(get_dataloader(cls.dataset, batch_size=3)))

    @classmethod
    def tearDownClass(cls):
        cls.dataset.close()
        shutil.rmtree(cls.path)

    def setUp(self):
        torch.manual_seed(0)
        self.model = T5NLI(self.dataset, model_name=self.path)

    def test_label_words_follow_processor(self):
        vocab = self.dataset.output_processors["label"].label_vocab
        self.assertEqual([vocab[w] for w in self.model.label_words], [0, 1, 2])

    def test_needs_premise_and_hypothesis(self):
        other = create_sample_dataset(
            samples=[{"patient_id": "p", "text": "a", "label": "x"}],
            input_schema={"text": "text"},
            output_schema={"label": "multiclass"},
            in_memory=True,
        )
        with self.assertRaises(ValueError):
            T5NLI(other, model_name=self.path)
        other.close()

    def test_forward_and_backward(self):
        out = self.model.train()(**self.batch)
        self.assertEqual(out["loss"].dim(), 0)
        self.assertNotIn("y_prob", out)  # label scoring only runs in eval mode
        out["loss"].backward()
        self.assertTrue(any(p.grad is not None for p in self.model.parameters()))

    def test_eval_output_shapes(self):
        with torch.no_grad():
            out = self.model.eval()(**self.batch)
        self.assertEqual(out["y_prob"].shape, (3, 3))
        torch.testing.assert_close(out["y_prob"].sum(-1), torch.ones(3))

    def test_label_scores_equal_minus_loss(self):
        # the constrained score of a label = -(summed token loss of that label)
        model = self.model.eval()
        enc = model._encode(self.batch)
        with torch.no_grad():
            hidden = model.t5.get_encoder()(**enc).last_hidden_state
            scores = model._label_scores(hidden, enc.attention_mask)
            for c in range(3):
                ids = model.label_ids[c].repeat(3, 1)
                logits = model.t5(**enc, labels=ids).logits
                loss = torch.nn.functional.cross_entropy(
                    logits.transpose(1, 2), ids, reduction="none"
                ).sum(-1)
                torch.testing.assert_close(scores[:, c], -loss)

    def test_predict(self):
        model = self.model.eval()
        constrained = model.predict("constrained", **self.batch)
        self.assertTrue(set(constrained["text"]) <= set(model.label_words))
        greedy = model.predict("greedy", **self.batch)
        for pred, text in zip(greedy["pred"].tolist(), greedy["text"]):
            self.assertEqual(pred == -1, text.strip() not in model.label_words)

    def test_works_with_trainer(self):
        trainer = Trainer(model=self.model, device="cpu", enable_logging=False)
        trainer.train(train_dataloader=get_dataloader(self.dataset, 3), epochs=1)


class TestReplaceDeidTags(unittest.TestCase):
    def test_tags(self):
        out = replace_deid_tags("At [**Hospital1 18**] on [**2101-3-4**] [**123**]")
        self.assertEqual(out, "At  [Company]  on  2101-3-4   [Reg#]")


if __name__ == "__main__":
    unittest.main()
