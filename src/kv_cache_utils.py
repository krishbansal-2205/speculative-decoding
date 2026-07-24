"""KV-cache truncation / rollback logic.

On rejection at draft position k < gamma, both models' KV caches must be
rolled back to the last accepted position instead of being recomputed from
scratch. HuggingFace has shipped several cache representations over time,
so this module handles all of them:

  * `transformers.DynamicCache` (and subclasses) — preferred; uses
    `cache.crop(max_length)` when available, otherwise slices the internal
    key/value tensor lists in place.
  * legacy tuple-of-tuples `past_key_values` — returns a sliced copy.

The sequence dimension of a KV tensor is dim 2: [batch, heads, seq, head_dim].
"""

from __future__ import annotations

SEQ_DIM = 2


def kv_length(past) -> int:
    """Number of token positions currently stored in the cache."""
    if past is None:
        return 0
    if hasattr(past, "get_seq_length"):
        return int(past.get_seq_length())
    return int(past[0][0].shape[SEQ_DIM])


def truncate_kv(past, length: int):
    """Roll a KV cache back so it holds exactly `length` token positions.

    Returns the (possibly same) cache object. `length` must not exceed the
    current cache length. No-op if the cache is already the right size.
    """
    if past is None:
        return None
    cur = kv_length(past)
    if length > cur:
        raise ValueError(f"cannot grow cache via truncation ({cur} -> {length})")
    if length == cur:
        return past
    if length < 0:
        raise ValueError("length must be >= 0")

    # Modern Cache objects ------------------------------------------------- #
    if hasattr(past, "crop"):
        past.crop(length)
        return past
    if hasattr(past, "key_cache") and hasattr(past, "value_cache"):
        for i in range(len(past.key_cache)):
            past.key_cache[i] = past.key_cache[i][:, :, :length, :]
            past.value_cache[i] = past.value_cache[i][:, :, :length, :]
        if hasattr(past, "_seen_tokens"):
            past._seen_tokens = length
        return past

    # Legacy tuple format --------------------------------------------------- #
    return tuple(
        (k[:, :, :length, :].contiguous(), v[:, :, :length, :].contiguous())
        for k, v in past
    )


def clone_kv(past):
    """Deep-copy a cache (used by the 'naive recompute' comparison arm and
    by tests that need to fork a cache state)."""
    if past is None:
        return None
    if hasattr(past, "key_cache"):
        import copy
        new = copy.copy(past)
        new.key_cache = [k.clone() for k in past.key_cache]
        new.value_cache = [v.clone() for v in past.value_cache]
        if hasattr(past, '_seen_tokens'):
            new._seen_tokens = past._seen_tokens  # int: immutable, but explicit copy for clarity
        return new
    return tuple((k.clone(), v.clone()) for k, v in past)


def new_cache():
    """Create an empty DynamicCache if available, else None (legacy path:
    passing None lets the model build a tuple cache)."""
    try:
        from transformers import DynamicCache
        return DynamicCache()
    except Exception:  # noqa: BLE001
        return None
