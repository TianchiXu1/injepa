# Installation

## CPU verification and figure rendering

Use Python 3.11 and install from the repository root.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r environment/requirements-verification.txt
```

On Linux, optionally install the CPU-only PyTorch wheel first.

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
```

The table aggregation command uses Python 3.10 or later and the standard library. NumPy and Matplotlib render Figure 3. The [verification workflow](.github/workflows/verification.yml) runs the table and figure commands and the test suite on CPU.

## CLEVRER and MOVi-C

The predictor trainers require a CUDA-enabled PyTorch environment for the paper workloads. Use the pinned PyTorch and NumPy versions above to check the release. For CLEVRER question answering, set up the MIT-licensed [SlotFormer runtime and Nerv](https://github.com/pairlab/SlotFormer/blob/10a6d9b7bc05ef2397ce2586da3fc0212f8c47aa/docs/install.md). The included evaluation command uses its ALOE model and data loader. The data-preparation stages for MOVi-C also require TensorFlow, TensorFlow Datasets, WebDataset, torchvision, timm, Lightning, OmegaConf, and SciPy. The repository includes the [MOVi-C encoder configuration](configs/movic_videosaur.yaml). The original CLEVRER and MOVi-C environment lockfiles are unavailable.

## Push-T

Use a separate Linux x86-64 environment with Python 3.10.20, a CUDA 12.8 compatible NVIDIA driver, and FFmpeg 4–7 shared libraries.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1 torchvision==0.22.1
python -m pip install -r environment/requirements-pusht.txt
python -m pip install --no-deps \
  -e 'git+https://github.com/galilai-group/stable-pretraining.git@92b584174e48a43644ac747a85db8e5599043a1d#egg=stable-pretraining' \
  -e 'git+https://github.com/galilai-group/stable-worldmodel.git@221ac820a1adea75bed99df45ab592bb5f42306c#egg=stable-worldmodel'
```

The editable installations retain the upstream subpackages. Install the pinned requirements before the two editable packages so that the PyArrow version matches the recorded `datasets` stack. See the [benchmark commands](REPRODUCIBILITY.md#push-t).
