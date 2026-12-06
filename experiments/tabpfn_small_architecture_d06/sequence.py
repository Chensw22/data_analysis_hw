"""Run the fixed two-fold pilot and qualifying full replay in one MPS slot."""

from contextlib import closing
import errno
import json
from pathlib import Path
import select
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPORT = ROOT / "reports/tabpfn_small_architecture_d06"


def after(pid):
    with closing(select.kqueue()) as watch:
        event = select.kevent(
            pid,
            filter=select.KQ_FILTER_PROC,
            flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
            fflags=select.KQ_NOTE_EXIT,
        )
        try:
            message = watch.control([event], 1, None)
        except ProcessLookupError:
            return
        if message and message[0].flags & select.KQ_EV_ERROR and message[0].data not in (0, errno.ESRCH):
            raise OSError(message[0].data, "Waiting for previous task")


def invoke(env, name, *args):
    print(name, *args, flush=True)
    subprocess.run([str(ROOT / env / "bin/python"), "-B", str(HERE / name), *args], cwd=ROOT, check=True)


def run_fold(tag):
    invoke(".venv-tabpfn", "run.py", tag, "mps")


if __name__ == "__main__":
    if sys.argv[1:]:
        after(int(sys.argv[1]))
    for t in ("fold4", "fold0"):
        run_fold(t)
    invoke(".venv", "evaluate.py", "screen")
    if json.loads((REPORT / "screen.json").read_text())["screen_passed"]:
        for t in ("fold1", "fold2", "fold3"):
            run_fold(t)
        invoke(".venv", "evaluate.py", "all")
        if json.loads((REPORT / "results.json").read_text())["eligible"]:
            run_fold("full")
            invoke(".venv", "evaluate.py", "export")
