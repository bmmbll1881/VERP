# VERP

VERP is a research workspace for shopping-agent training and evaluation. The
large experiment tree is documented by the live handoff at
`results/VERP-minimal/STATUS.md`.

## Minimal Python example

`s1_token_level_base.py` is a standalone PyTorch example for token masks,
per-token policy ratios, the PPO clipped objective, and DPO pair loss. It is a
teaching skeleton, not the training pipeline used by the experiment tree.

Run it with Python and PyTorch installed:

```powershell
python -B s1_token_level_base.py
```

The example includes assertions and prints a success message when they pass.
Check its style with the local Ruff installation:

```powershell
python -m ruff check --no-cache s1_token_level_base.py
python -m ruff format --check s1_token_level_base.py
```

The workspace root has no dependency manifest. The example itself imports only
PyTorch. Experiment-specific dependencies are pinned in their respective
scripts and in the upstream checkout; consult the handoff before running them.
