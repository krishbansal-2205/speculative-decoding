"""Model loading utilities: Hugging Face auth, VRAM detection, and
auto-selection of a Llama target/draft pair from the pairing matrix.

All models are official `meta-llama/...` repos pulled from the Hugging Face
Hub. Llama repos are gated: the user must hold an HF token *and* have
accepted the license on each model card. This module fails loudly and
helpfully when either is missing — it never fabricates or hardcodes tokens.
"""

from __future__ import annotations

import logging
import os

log = logging.getLogger("specdec.models")

# ---- Pairing matrix (Section 2 of the project spec) ----------------------- #
# (min_vram_gb, target_repo, draft_repo, quantize_target)
# The 70B tier requires >= 48 GB: NF4 weights alone are ~35 GB, plus the
# bf16 3B draft (~6 GB), KV caches, and activations — a 24-40 GB card
# (RTX 4090, V100-32GB, A100-40GB) will OOM on this pair.
PAIRING_MATRIX = [
    (48.0, "meta-llama/Llama-3.1-70B-Instruct", "meta-llama/Llama-3.2-3B-Instruct", "4bit"),
    (16.0, "meta-llama/Llama-3.1-8B-Instruct", "meta-llama/Llama-3.2-1B-Instruct", None),
    (8.0,  "meta-llama/Llama-3.1-8B-Instruct", "meta-llama/Llama-3.2-1B-Instruct", "4bit"),
    (0.0,  "meta-llama/Llama-3.2-1B-Instruct", "meta-llama/Llama-3.2-1B-Instruct", None),
]
CROSS_VALIDATION_PAIR = (
    "meta-llama/Llama-3.1-8B-Instruct", "meta-llama/Llama-3.2-1B-Instruct")


def check_hf_auth() -> str:
    """Verify an HF token exists (env var or cached login). Returns username.

    Raises RuntimeError with actionable instructions if authentication is
    missing, halting model loading before any download is attempted (the
    hardware-independent parts of the pipeline do not call this).
    """
    try:
        from huggingface_hub import whoami
        info = whoami(token=os.environ.get("HF_TOKEN"))
        user = info.get("name", "<unknown>")
        log.info("Hugging Face auth OK (user: %s)", user)
        return user
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "No valid Hugging Face token found. Llama repos are gated.\n"
            "  1. Create a token at https://huggingface.co/settings/tokens\n"
            "  2. Run `huggingface-cli login` or export HF_TOKEN=<token>\n"
            "  3. Accept the Llama license on each meta-llama/* model page.\n"
            f"(underlying error: {exc})"
        ) from exc


def detect_vram_gb() -> float:
    """Available VRAM of GPU 0 in GiB; 0.0 when no CUDA device exists."""
    import torch
    if not torch.cuda.is_available():
        return 0.0
    props = torch.cuda.get_device_properties(0)
    return props.total_memory / (1024 ** 3)


def select_pair(force_pair=None):
    """Pick (target_repo, draft_repo, quantize) from detected VRAM."""
    vram = detect_vram_gb()
    if force_pair:
        if not isinstance(force_pair, (list, tuple)) or len(force_pair) != 2:
            raise ValueError(
                f"force_pair must be a [target, draft] list of exactly 2 model "
                f"repo IDs; got {force_pair!r}")
        target, draft = force_pair
        # an unquantized 70B needs ~140 GB of weights alone; quantize it
        # on anything smaller than a multi-GPU/H200-class budget
        quant = "4bit" if "70B" in target and vram < 150 else None
        reason = "forced via config"
    else:
        for min_vram, target, draft, quant in PAIRING_MATRIX:
            if vram >= min_vram:
                break
        reason = f"auto-selected for {vram:.1f} GiB VRAM"
    log.info("Model pair: target=%s draft=%s quant=%s (%s)",
             target, draft, quant, reason)
    return {"target": target, "draft": draft, "quantize": quant,
            "vram_gb": vram, "reason": reason}


def verify_tokenizer_compatibility(tok_a, tok_b) -> None:
    """Speculative decoding requires identical vocabularies. All Llama-3.x
    models share a tokenizer, but this is verified programmatically."""
    va, vb = tok_a.get_vocab(), tok_b.get_vocab()
    if va != vb:
        only_a = len(set(va) - set(vb))
        only_b = len(set(vb) - set(va))
        raise ValueError(
            "Target and draft tokenizers are NOT identical "
            f"({only_a} tokens only in target, {only_b} only in draft). "
            "Speculative decoding requires a shared vocabulary — pick models "
            "from the same tokenizer family (all Llama-3.x models qualify).")
    probe = "def fib(n):\n    return n if n < 2 else fib(n-1)+fib(n-2)  # 中文 🚀"
    if tok_a.encode(probe) != tok_b.encode(probe):
        raise ValueError("Tokenizers share a vocab but encode differently — "
                         "refusing to run speculative decoding.")
    log.info("Tokenizer compatibility verified (vocab size %d).", len(va))


def load_model(repo_id: str, quantize: str | None = None, dtype: str = "auto",
               revision: str | None = None, device_map="auto"):
    """Load a causal LM with sensible dtype/quantization fallbacks."""
    import torch
    from transformers import AutoModelForCausalLM

    kwargs = {"device_map": device_map, "revision": revision,
              "low_cpu_mem_usage": True}
    if quantize in ("4bit", "8bit"):
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=(quantize == "4bit"),
            load_in_8bit=(quantize == "8bit"),
            bnb_4bit_compute_dtype=torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float16,
        )
    else:
        if dtype == "auto":
            if torch.cuda.is_available():
                kwargs["torch_dtype"] = (torch.bfloat16
                                         if torch.cuda.is_bf16_supported()
                                         else torch.float16)
            else:
                kwargs["torch_dtype"] = torch.float32
        else:
            kwargs["torch_dtype"] = getattr(torch, dtype)
    try:
        model = AutoModelForCausalLM.from_pretrained(repo_id, **kwargs)
    except Exception as exc:  # noqa: BLE001
        msg = str(exc)
        if "401" in msg or "403" in msg or "gated" in msg.lower():
            raise RuntimeError(
                f"Access to gated repo '{repo_id}' was denied. Visit "
                f"https://huggingface.co/{repo_id} , accept the Llama "
                "license with the same account as your token, then retry."
            ) from exc
        raise
    model.eval()
    return model


def load_pair(config_models: dict):
    """Load (target, draft, tokenizer, pair_info) per configs/experiment_config.yaml."""
    from transformers import AutoTokenizer

    check_hf_auth()
    pair = select_pair(config_models.get("force_pair"))
    revision = config_models.get("revision")
    tok_t = AutoTokenizer.from_pretrained(pair["target"], revision=revision)
    tok_d = AutoTokenizer.from_pretrained(pair["draft"], revision=revision)
    verify_tokenizer_compatibility(tok_t, tok_d)
    target = load_model(pair["target"], pair["quantize"],
                        config_models.get("dtype", "auto"), revision)
    draft = load_model(pair["draft"], None,
                       config_models.get("dtype", "auto"), revision)
    if tok_t.pad_token is None:
        tok_t.pad_token = tok_t.eos_token
    return target, draft, tok_t, pair


def load_tiny_debug_pair(vocab_size: int = 512, seed: int = 0):
    """Tiny random-weight Llama-architecture models built locally from
    LlamaConfig — no download, no network. Used by unit/integration tests
    and by CPU-only smoke runs. NOT used for reported benchmark numbers.
    """
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    cfg_t = LlamaConfig(vocab_size=vocab_size, hidden_size=128,
                        intermediate_size=256, num_hidden_layers=4,
                        num_attention_heads=4, num_key_value_heads=2,
                        max_position_embeddings=1024)
    cfg_d = LlamaConfig(vocab_size=vocab_size, hidden_size=64,
                        intermediate_size=128, num_hidden_layers=2,
                        num_attention_heads=2, num_key_value_heads=1,
                        max_position_embeddings=1024)
    target = LlamaForCausalLM(cfg_t).eval()
    draft = LlamaForCausalLM(cfg_d).eval()
    return target, draft
