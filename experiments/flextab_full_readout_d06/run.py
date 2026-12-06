"""Run isolated encoder/readout processes after the requested macOS work slot is free."""

from contextlib import closing
import json
import os
from pathlib import Path
import select
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def wait_for_exit(pid):
    with closing(select.kqueue()) as watch:
        event = select.kevent(
            pid,
            filter=select.KQ_FILTER_PROC,
            flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
            fflags=select.KQ_NOTE_EXIT,
        )
        try:
            msg = watch.control([event], 1, None)
        except ProcessLookupError:
            return
        if msg and msg[0].flags & select.KQ_EV_ERROR and msg[0].data not in (0, 3):
            raise OSError(msg[0].data, os.strerror(msg[0].data))


def run(env, file, *args):
    print(file, *args, flush=True)
    subprocess.run([str(ROOT / env / "bin/python"), "-B", str(HERE / file), *args], cwd=ROOT, check=True)


def fold(tag):
    run(".venv-tabpfn", "encode.py", tag)
    run(".venv", "readout.py", tag)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        wait_for_exit(int(sys.argv[1]))
    for k in (4, 0, 1, 2, 3):
        fold(f"fold{k}")
    run(".venv", "evaluate.py")
    if json.loads((ROOT / "reports/flextab_full_readout_d06/results.json").read_text())["eligible"]:
        fold("full")
        run(".venv", "evaluate.py", "export")
