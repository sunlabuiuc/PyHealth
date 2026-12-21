# Author: Zhaojie Chai
# Description: Offline, grammar-constrained neuron descriptions for RQ2.

"""Run a pinned local language model on public weight summaries.

The language model chooses feature indices, two levels per ReLU unit on
a 0.0 to 9.9 grid, rule arity and rule indices. Only grammar tokens and
field names are forced. This is constrained decoding, not free generation.
A new attention cache is created for each network. No label, example,
identifier, score, sample tool or Python execution reaches the model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
DIGITS = "0123456789"


def predict(model, tokenizer, system: str, user: str) -> dict:
    """Decode one constrained reply, measuring prompt and answer tokens."""
    import torch

    start = time.perf_counter()
    text = tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
    )

    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False)

    prefix = encode(text)
    pending = list(prefix)
    cache = None
    out = []
    choices = 0

    def append(ids):
        pending.extend(ids)
        out.extend(ids)

    def emit(s):
        append(encode(s))

    def choose(options):
        nonlocal cache, choices
        strings = list(options)
        tokens = [encode(c) for c in strings]
        if not strings or any(len(v) != 1 for v in tokens):
            raise ValueError("Expected single token alternatives")
        if len(strings) == 1:
            emit(strings[0])
            return strings[0]
        # Limit peak memory during CPU prefill.
        for i in range(0, len(pending), 512):
            value = model(
                input_ids=torch.tensor([pending[i : i + 512]], device="cpu"),
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = value.past_key_values
        pending.clear()
        scores = value.logits[0, -1, [v[0] for v in tokens]]
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite logits")
        j = int(scores.argmax())
        append(tokens[j])
        choices += 1
        return strings[j]

    def index(end, exclude=None):
        valid = [str(i) for i in range(34) if i != exclude]
        first = choose(sorted({s[0] for s in valid}))
        options = [s[1:] or end for s in valid if s.startswith(first)]
        second = choose(options)
        if second == end:
            return int(first)
        emit(end)
        return int(first + second)

    def level():
        choose(DIGITS)
        emit(".")
        choose(DIGITS)

    with torch.inference_mode():
        emit('{"descriptions":[')
        for i in range(8):
            if i:
                emit(",")
            emit('{"feature":')
            index(",")
            emit('"absent":')
            level()
            emit(',"present":')
            level()
            emit("}")
        emit('],"rule":{"kind":"')
        kind = choose(["single", "both"])
        emit('","features":[')
        first = index("]" if kind == "single" else ",")
        if kind == "both":
            index("]", first)
        emit("}}")
    raw = tokenizer.decode(out, clean_up_tokenization_spaces=False)
    return {
        "reply": raw,
        "prompt_tokens": len(prefix),
        "completion_tokens": len(out),
        "scored_choices": choices,
        "wall_seconds": time.perf_counter() - start,
    }


def main():
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    system = (args.root / "system.txt").read_text()
    inputs = sorted((args.root / "public_inputs").glob("*.json"))
    if len(inputs) != 6:
        raise ValueError("Expected six networks")
    args.output.mkdir(parents=True, exist_ok=False)
    tok = AutoTokenizer.from_pretrained(
        args.model_dir, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.float32,
        attn_implementation="sdpa",
    ).eval()
    print("Model loaded", torch.__version__, transformers.__version__, flush=True)
    results = {}
    for i, path in enumerate(inputs):
        msg = path.read_text()
        if hashlib.sha256(msg.encode()).hexdigest()[:16] != path.stem:
            raise ValueError("Input fingerprint mismatch")
        item = predict(model, tok, system, msg)
        results[path.stem] = item
        (args.output / path.name).write_text(json.dumps(item, indent=2))
        print("Frozen", i + 1, round(item["wall_seconds"], 2), flush=True)
    bundle = {
        "responses": results,
        "model": MODEL,
        "revision": REVISION,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    (args.output / "responses.json").write_text(json.dumps(bundle, indent=2))


if __name__ == "__main__":
    main()
