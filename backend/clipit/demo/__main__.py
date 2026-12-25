"""`make demo` (or `python -m clipit.demo`): build the demo game once. Add --new to build another one."""

from __future__ import annotations

import sys

from fastapi import HTTPException

from .. import config, signing
from ..errors import FriendlyError
from ..storage import get_storage
from .build import build_demo, saved_demo


def _say(message: str) -> None:
    print(f"\r\033[K{message}", end="", flush=True)  # rewrite the same line, like a progress bar


def main() -> int:
    store = get_storage()
    demo = None if "--new" in sys.argv[1:] else saved_demo(store)
    if demo:
        print("The demo is already here. (For a fresh one: make demo-new)")
    else:
        try:
            demo = build_demo(store, _say)
        except (FriendlyError, HTTPException, signing.MissingKey, signing.DamagedKey) as problem:
            print(f"\nThe demo couldn't be made: {getattr(problem, 'detail', None) or problem}")
            return 1
        _say("The demo is ready.\n")
    site = config.FRONTEND_ORIGIN
    print(f"  Start the website with `make dev`, then open {site}")
    print(f"  The demo reel's verify page: {site}/v/{demo['reel_id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
