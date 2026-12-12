"""December 12 continuation, with a separate ten-submission allowance."""
import argparse
from functools import partial
from online_iteration_d11 import freeze as _freeze, submit as _submit, snapshot as _snapshot
from online_iteration_d11 import odds, replay

freeze = partial(_freeze, batch='d12')
submit = partial(_submit, batch='d12')
snapshot = partial(_snapshot, batch='d12')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['submit', 'status'])
    parser.add_argument('proposal', nargs='?')
    args = parser.parse_args()
    if args.action == 'submit':
        submit(args.proposal)
    else:
        snapshot()
