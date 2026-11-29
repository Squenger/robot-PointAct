"""Wrapper around `scripts/run_server.py` patching PTv3 serialization to Hilbert-only."""
from __future__ import annotations

import sys
from pathlib import Path
import tyro

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
for p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_server import Policy, ServerArgs  # noqa: E402
from pointact.utils.server_client import PolicyServer  # noqa: E402
from pointact.utils.torch_utils import set_seed  # noqa: E402

ORDER_TOKENS = {"z", "z-trans", "hilbert", "hilbert-trans"}


def patch_ptv3_hilbert_only(model) -> int:
    patched = 0
    for name, mod in model.named_modules():
        order = getattr(mod, "order", None)
        if isinstance(order, (tuple, list)) and order and all(o in ORDER_TOKENS for o in order):
            new_order = tuple(("hilbert", "hilbert-trans")[i % 2] for i in range(len(order)))
            mod.order = new_order
            patched += 1
            print(f"[HILBERT-ONLY] Patched {name or mod.__class__.__name__}: {tuple(order)} -> {new_order}", flush=True)
    if patched == 0:
        raise RuntimeError("No PTv3 module with a valid `order` attribute found.")
    return patched


class HilbertPolicy(Policy):
    def __init__(self, args: ServerArgs):
        super().__init__(args)
        patch_ptv3_hilbert_only(self.model)


def main(args: ServerArgs) -> None:
    set_seed(args.seed)
    PolicyServer.start_server(HilbertPolicy(args), args.host, args.port)


if __name__ == "__main__":
    tyro.cli(main)
