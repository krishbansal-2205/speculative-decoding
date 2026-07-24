"""KV-cache truncation correctness: a truncated cache must yield logits
identical to a fresh forward pass over the same prefix."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import pytest
    HAVE_PYTEST = True
except ImportError:
    HAVE_PYTEST = False


def _skip_no_torch():
    if HAVE_PYTEST:
        pytest.importorskip("torch")
        pytest.importorskip("transformers")


def test_truncate_legacy_tuple_format():
    _skip_no_torch()
    import torch
    from src.kv_cache_utils import kv_length, truncate_kv
    past = tuple((torch.randn(1, 2, 10, 8), torch.randn(1, 2, 10, 8))
                 for _ in range(3))
    out = truncate_kv(past, 6)
    assert kv_length(out) == 6
    assert out[0][0].shape == (1, 2, 6, 8)
    for (k, v), (k0, v0) in zip(out, past):
        assert torch.equal(k, k0[:, :, :6, :])
        assert torch.equal(v, v0[:, :, :6, :])


def test_truncate_rejects_growth():
    _skip_no_torch()
    import torch
    from src.kv_cache_utils import truncate_kv
    past = tuple((torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8))
                 for _ in range(2))
    try:
        truncate_kv(past, 5)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_truncated_cache_matches_fresh_forward():
    """Core rollback guarantee, verified on a tiny random Llama model."""
    _skip_no_torch()
    import torch
    from src.kv_cache_utils import new_cache, truncate_kv
    from src.models import load_tiny_debug_pair
    model, _ = load_tiny_debug_pair(vocab_size=128, seed=1)
    full = torch.randint(0, 128, (1, 12))
    prefix_len, next_tok = 7, torch.randint(0, 128, (1, 1))

    with torch.inference_mode():
        # process 12 tokens, roll back to 7, continue with one token
        out = model(input_ids=full, past_key_values=new_cache(),
                    use_cache=True)
        past = truncate_kv(out.past_key_values, prefix_len)
        cont = model(input_ids=next_tok, past_key_values=past, use_cache=True)
        # reference: fresh pass over prefix + token
        ref = model(input_ids=torch.cat([full[:, :prefix_len], next_tok], 1))
    torch.testing.assert_close(cont.logits[:, -1, :], ref.logits[:, -1, :],
                               rtol=1e-4, atol=1e-4)
