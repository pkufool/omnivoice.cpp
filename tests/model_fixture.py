"""Small deterministic OmniVoice checkpoints for offline inference tests."""

import json

import numpy as np
from safetensors.numpy import save_file


def checkpoint(directory, width=32):
    books, vocab = 8, 1025
    config = {
        "audio_vocab_size": vocab, "audio_mask_id": vocab - 1, "num_audio_codebook": books,
        "llm_config": {
            "vocab_size": 14, "hidden_size": width, "num_attention_heads": width // 16,
            "num_key_value_heads": 1, "num_hidden_layers": 1, "intermediate_size": 2 * width,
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
        "llm.embed_tokens.weight": np.ones((14, width), np.float32),
        "llm.norm.weight": np.ones(width, np.float32),
        "audio_embeddings.weight": np.ones((books * vocab, width), np.float32),
        "audio_heads.weight": np.zeros((books * vocab, width), np.float32),
    }
    # Mask scores dominate but must never be returned.
    for i in range(books):
        weights["audio_heads.weight"][(i + 1) * vocab - 1] = 2
        weights["audio_heads.weight"][i * vocab + 2 * i + 1] = 1
    for name, shape in {
        "input_layernorm": (width,), "post_attention_layernorm": (width,),
        "self_attn.q_norm": (32,), "self_attn.k_norm": (32,),
        "self_attn.q_proj": (2 * width, width), "self_attn.k_proj": (32, width),
        "self_attn.v_proj": (32, width), "self_attn.o_proj": (width, 2 * width),
        "mlp.gate_proj": (2 * width, width), "mlp.up_proj": (2 * width, width),
        "mlp.down_proj": (width, 2 * width),
    }.items():
        weights[f"llm.layers.0.{name}.weight"] = (np.ones(shape, np.float32) if len(shape) == 1
                                                 else np.eye(*shape, dtype=np.float32))
    save_file(weights, str(directory / "model.safetensors"))


def decoder_fixture(directory, frames):
    """Run a single active channel through all five stages, with a NumPy oracle."""
    directory.mkdir()
    channels = 64
    strides = [8, 5, 4, 2, 3]
    config = {
        "model_type": "higgs_audio_v2_tokenizer", "sample_rate": 24000,
        "codebook_size": 1024, "codebook_dim": 64,
        "acoustic_model_config": {"upsampling_ratios": strides, "hidden_size": 256,
                                  "decoder_hidden_size": channels},
    }
    (directory / "config.json").write_text(json.dumps(config))
    weights = {}

    def layer(name, shape, out):
        weights[name + ".bias"] = np.zeros(out, np.float32)
        weights[name + ".weight"] = np.zeros(shape, np.float32)
        return weights[name + ".weight"]

    def snake(name, width, x):
        weights[name + ".alpha"] = np.full((1, width, 1), 0.125, np.float32)
        return x + np.sin(x * 0.125)**2 / 0.125

    for i in range(8):
        prefix = f"quantizer.quantizers.{i}."
        embed = np.zeros((1024, 64), np.float32)
        embed[2 * i + 1, i] = 1 / 32
        weights[prefix + "codebook.embed"] = embed
        layer(prefix + "project_out", (1024, 64), 1024)[1, i] = 1
    layer("fc2", (256, 1024), 256)[2, 1] = 1
    layer("acoustic_decoder.conv1", (channels, 256, 7), channels)[0, 2, 3] = 1
    x = np.full(frames, 8 / 32, np.float32)
    for i, stride in enumerate(strides):
        prefix = f"acoustic_decoder.block.{i}."
        x = snake(prefix + "snake1", channels, x)
        taps = np.linspace(-0.2, 0.8, stride * 2, dtype=np.float32)
        layer(prefix + "conv_t1", (channels, channels // 2, 2 * stride), channels // 2)[0, 0] = taps
        channels //= 2
        # Independent transposed convolution by explicit zero insertion.
        up = np.zeros(len(x) * stride, np.float32)
        up[::stride] = x
        pad = (stride + 1) // 2
        x = np.convolve(up, taps)[pad:pad + len(up)]
        for j, dilation in enumerate((1, 3, 9), 1):
            unit = prefix + f"res_unit{j}."
            y = snake(unit + "snake1", channels, x)
            layer(unit + "conv1", (channels, channels, 7), channels)[0, 0, 4] = 1
            y = np.pad(y, (0, dilation))[dilation:]
            y = snake(unit + "snake2", channels, y)
            layer(unit + "conv2", (channels, channels, 1), channels)[0, 0, 0] = 0.03125
            x += y * 0.03125
    x = snake("acoustic_decoder.snake1", channels, x)
    layer("acoustic_decoder.conv2", (1, channels, 7), 1)[0, 0, 3] = 1
    save_file(weights, str(directory / "model.safetensors"))
    return np.floor(x / np.max(np.abs(x)) * 0.9 * 32768)
