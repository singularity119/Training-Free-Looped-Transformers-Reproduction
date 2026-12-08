#!/usr/bin/env python3
"""Reuse tested observer with the Gate E owner and explicit event wording."""
import sys
from pathlib import Path
repo = next(p for p in Path(__file__).resolve().parents if (p / "src/tflt").is_dir())
sys.path.insert(0, str(repo / "scripts/loopscope/phase13_2"))
import watch_acquisition as observer

observer.EXECUTOR = "01a1e770-1fbf-7452-9325-636ddff46680"
_notify = observer.notify


def notify(message):
    return _notify(message.replace("Gate C Phase13-2", "Gate E Gemma E4B [17,21) Phase13-2"))


if __name__ == "__main__":
    # Watch's default function was bound at definition time; use its globals
    # (EXECUTOR) for routing, and wrap constructor solely for event wording.
    original_init = observer.Watch.__init__
    def initialize(self, root, **kwargs):
        original_init(self, root, notifier=notify, **kwargs)
    observer.Watch.__init__ = initialize
    observer.main()
