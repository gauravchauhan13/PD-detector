# Rebuild from the project root

Use an isolated Python 3.12 environment. The measured system used 3.12.6, Windows, CPU, three one-thread workers for tree fits and four Torch threads for frozen inference. Full versions and hardware are in run.json. No CUDA device was available. Public source and encoder downloads require internet access. Check [usage terms](../datasets/REGISTRY.md) first.

```powershell
python -m pip install -r configs/requirements-phase0.txt psutil==7.0.0
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install pillow==12.2.0 pytest
python -m datasets.acquire
python -m datasets.audit
python -m training.phase0 tap
python -m training.phase0 sst
python -m training.phase0 dst
python -m training.phase0 tap --variant all53
python -m training.phase0 tap --variant timing
python -m training.spatial
python -m evaluation.phase0
python -m evaluation.curves
python -m evaluation.pressure_windows
python -m evaluation.index_phase0
python -m evaluation.benchmark
python -m evaluation.confounds
python -m evaluation.model_cost
python -m pytest -q tests/test_phase0.py
```

Use a clean workspace for a new replication. Copy out the published aggregate outputs before rebuilding. Audit includes optional local HUBU and image assets only when available. Core manifests require the two public sources only. If source hashes change, stop for a provenance review. Each training invocation generates new IDs. Evaluation summarizes the latest completed run per configuration. The index records failures and recognizes byte-identical repeats. The curves command deserializes local models, so run only on your own trusted fits.

Individual labels, integer group codes, prediction rows, manifests and trained weights are local ignored outputs. Keep them under access control even though they omit original names. Commit only permitted aggregate outputs. Do not serve the research directory. The full application tests additionally use the existing dashboard dependencies.

