# Dependencies

`runtime.in` supplies the package's direct dependencies. `dev.in` adds build,
pytest, and Ruff. `quantization.in` adds optional bitsandbytes support. The
package metadata reads these files so their version pins stay in one place.

From the repository root, install into an isolated Python 3.12 environment:

```bash
python -m pip install -e '.[dev]'
python -m pip check
```

Use `'.[dev,quantization]'` when the target environment supports bitsandbytes.
The `gadsby` console command calls `cli.main:main`.

`linux-x86_64-python3.12.lock.txt` records all 80 distributions in the audited
Debian WSL2 environment on November 13, 2026. It includes development tools,
bitsandbytes, and CUDA 12 dependencies. It is an exact version snapshot for
Linux x86_64 and Python 3.12, without artifact hashes. Windows, macOS, other
Python versions, and CPU-only installations need their own resolution and
validation.

To reproduce those versions on a compatible platform:

```bash
python -m pip install -r requirements/linux-x86_64-python3.12.lock.txt \
  --extra-index-url https://download.pytorch.org/whl/cu128
python -m pip install --no-build-isolation --no-deps -e '.[dev,quantization]'
python -m pip check
```

The snapshot comes from `audit/requirements-environment-2026-11-13.txt`.
Regenerate it only from an environment whose imports and package consistency
have been checked. Installing these dependencies does not download pretrained
model weights or datasets.

Apache-2.0 covers the repository's original code. Models and source datasets
retain their own licenses and terms; the package license does not relicense
them.
