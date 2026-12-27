"""Offline converter and CLI smoke test. Needs NumPy and safetensors."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

try:
    import numpy as np
    from safetensors.numpy import save_file
except ImportError:
    sys.exit(77)  # Optional converter dependencies


def checkpoint(directory):
    config = {
        "audio_vocab_size": 5, "audio_mask_id": 4, "num_audio_codebook": 2,
        "llm_config": {
            "vocab_size": 14, "hidden_size": 32, "num_attention_heads": 2,
            "num_key_value_heads": 1, "num_hidden_layers": 1, "intermediate_size": 64,
        },
    }
    # Include both serialized merge formats and a gap in the added token IDs.
    tags = ["lang_start", "lang_end", "instruct_start", "instruct_end", "text_start", "text_end"]
    tokenizer = {
        "model": {
            "type": "BPE", "vocab": {"N": 0, "o": 1, "n": 2, "e": 3, "No": 4, "ne": 5, "None": 6},
            "merges": ["N o", ["n", "e"], ["No", "ne"]],
        },
        "added_tokens": [{"id": i + 8, "content": f"<|{tag}|>"} for i, tag in enumerate(tags)],
    }
    (directory / "config.json").write_text(json.dumps(config))
    (directory / "tokenizer.json").write_text(json.dumps(tokenizer))

    weights = {
        "llm.embed_tokens.weight": np.ones((14, 32), np.float32),
        "llm.norm.weight": np.ones(32, np.float32),
        "audio_embeddings.weight": np.ones((10, 32), np.float32),
        "audio_heads.weight": np.zeros((10, 32), np.float32),
    }
    # Mask scores dominate but must never be returned.
    weights["audio_heads.weight"][[4, 9]] = 2
    weights["audio_heads.weight"][[1, 8]] = 1
    for name, shape in {
        "input_layernorm": (32,), "post_attention_layernorm": (32,),
        "self_attn.q_norm": (32,), "self_attn.k_norm": (32,),
        "self_attn.q_proj": (64, 32), "self_attn.k_proj": (32, 32),
        "self_attn.v_proj": (32, 32), "self_attn.o_proj": (32, 64),
        "mlp.gate_proj": (64, 32), "mlp.up_proj": (64, 32), "mlp.down_proj": (32, 64),
    }.items():
        weights[f"llm.layers.0.{name}.weight"] = np.zeros(shape, np.float32)
    save_file(weights, str(directory / "model.safetensors"))


def main(cli):
    converter = Path(__file__).resolve().parents[1] / "models/convert-omnivoice-to-ggml.py"
    with TemporaryDirectory() as temp:
        directory = Path(temp)
        checkpoint(directory)
        model = directory / "model.bin"
        tokens = directory / "tokens.bin"
        for storage in ("0", "1"):
            subprocess.run([sys.executable, converter, "--model", directory,
                            "--output", model, "--ftype", storage], check=True)
            args = [cli, "-m", model, "-o", tokens, "-t", "None", "--num-step", "2", "--duration", "1"]
            subprocess.run(args, check=True)
            np.testing.assert_array_equal(np.fromfile(tokens, "<i4"), [2, 25] + [1] * 25 + [3] * 25)
            # A truncated payload must fail cleanly before inference.
            model.write_bytes(model.read_bytes()[:-1])
            assert subprocess.run(args).returncode == 1


if __name__ == "__main__":
    main(sys.argv[1])
