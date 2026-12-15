# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

"""
GPT-2 weight exporter to custom .bin format
Reference: llama2.c convert.py style
Uses Hugging Face transformers
"""

import argparse
import os
import struct
from typing import BinaryIO

import numpy as np
import torch
from transformers import GPT2LMHeadModel

# ---------------------------
# Config
# ---------------------------

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

# ---------------------------
# Helpers
# ---------------------------


def _fp16(file: BinaryIO, tensor: torch.Tensor) -> None:
    data = tensor.detach().cpu().view(-1).numpy().astype(np.float16)
    file.write(data.tobytes())


# ---------------------------
# Load Model (HF)
# ---------------------------


def load_model(model_name: str = "openai-community/gpt2") -> GPT2LMHeadModel:
    print(f"Loading GPT-2 model: {model_name}")
    model = GPT2LMHeadModel.from_pretrained(model_name)
    model.eval()
    return model


# ---------------------------
# Convert
# ---------------------------


def convert_to_bin(model: GPT2LMHeadModel, filepath: str) -> None:
    print(f"Writing model to {filepath}")

    config = model.config

    assert model.transformer.wte.weight.shape[1] == config.n_embd
    assert config.n_embd % config.n_head == 0

    print("Model config:")
    print(f"n_embd={config.n_embd}")
    print(f"n_layer={config.n_layer}")
    print(f"n_head={config.n_head}")
    print(f"vocab={config.vocab_size}")
    print(f"seq={config.n_positions}")

    with open(filepath, "wb") as f:
        # ---------------------------
        # Header (match your runtime)
        # ---------------------------
        header = struct.pack(
            "iiiii",
            config.n_embd,
            config.n_layer,
            config.n_head,
            config.vocab_size,
            config.n_positions,  # block_size
        )
        f.write(header)

        # ---------------------------
        # Embeddings
        # ---------------------------
        print("Writing embeddings...")
        _fp16(f, model.transformer.wte.weight)  # token embeddings
        _fp16(f, model.transformer.wpe.weight)  # positional embeddings

        # ---------------------------
        # Transformer Blocks
        # ---------------------------
        for i, block in enumerate(model.transformer.h):
            print(f"Layer {i}")

            # LayerNorm 1
            _fp16(f, block.ln_1.weight)
            _fp16(f, block.ln_1.bias)

            # Attention QKV (fused)
            _fp16(f, block.attn.c_attn.weight)
            _fp16(f, block.attn.c_attn.bias)

            # Attention output projection
            _fp16(f, block.attn.c_proj.weight)
            _fp16(f, block.attn.c_proj.bias)

            # LayerNorm 2
            _fp16(f, block.ln_2.weight)
            _fp16(f, block.ln_2.bias)

            # MLP
            _fp16(f, block.mlp.c_fc.weight)
            _fp16(f, block.mlp.c_fc.bias)

            _fp16(f, block.mlp.c_proj.weight)
            _fp16(f, block.mlp.c_proj.bias)

        # ---------------------------
        # Final LayerNorm
        # ---------------------------
        print("Writing final layernorm...")
        _fp16(f, model.transformer.ln_f.weight)
        _fp16(f, model.transformer.ln_f.bias)

        # ---------------------------
        # LM Head
        # ---------------------------

        # Note: lm_head.weight is tied to wte.weight (same tensor),
        # so the reader should reuse the token embedding for the final projection.

        # print("Writing LM head...")
        # _fp16(f, model.lm_head.weight)

    print(f"Model successfully written to {filepath}")


# ---------------------------
# CLI
# ---------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="openai-community/gpt2",
        help="Hugging Face model name (gpt2, gpt2-medium, etc.)",
    )
    parser.add_argument(
        "--out", type=str, default="gpt2.bin", help="Output file name"
    )

    args = parser.parse_args()

    os.makedirs(MODEL_DIR, exist_ok=True)

    model = load_model(args.model)

    out_path = os.path.join(MODEL_DIR, args.out)
    convert_to_bin(model, out_path)
