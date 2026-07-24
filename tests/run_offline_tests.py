#!/usr/bin/env python3
"""Minimal test runner for environments without pytest: executes every
test_* function, honoring missing-torch skips."""
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tests.test_kv_cache_utils as t_kv  # noqa: E402
import tests.test_metrics as t_m  # noqa: E402
import tests.test_speculative_decoder as t_s  # noqa: E402


def has_torch():
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


def main():
    passed, failed, skipped = [], [], []
    torch_ok = has_torch()
    for mod in (t_m, t_s, t_kv):
        for name in sorted(dir(mod)):
            if not name.startswith("test_"):
                continue
            if "torch" in name.lower() or "truncate" in name.lower():
                if not torch_ok:
                    skipped.append(f"{mod.__name__}.{name} (no torch)")
                    continue
            fn = getattr(mod, name)
            try:
                fn()
                passed.append(f"{mod.__name__}.{name}")
                print(f"PASS  {mod.__name__}.{name}")
            except ImportError as exc:
                # robust fallback: a test that imports an unavailable
                # optional dependency is a skip, not a failure (the name
                # filter above is just a fast path)
                skipped.append(f"{mod.__name__}.{name} ({exc})")
                print(f"SKIP  {mod.__name__}.{name} ({exc})")
            except Exception:  # noqa: BLE001
                failed.append(f"{mod.__name__}.{name}")
                print(f"FAIL  {mod.__name__}.{name}")
                traceback.print_exc()
    print(f"\n== {len(passed)} passed, {len(failed)} failed, "
          f"{len(skipped)} skipped ==")
    for s in skipped:
        print(f"  SKIP {s}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
