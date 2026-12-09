#!/usr/bin/env bash
# Run inside a CPU Slurm allocation, from the target remote workspace.
set -euo pipefail
: "${AKV_UV_BIN:?Set AKV_UV_BIN to an existing uv executable}"
: "${AKV_PYTHON:?Set AKV_PYTHON to a Python 3.12 executable}"
export UV_CONCURRENT_DOWNLOADS=2 UV_CONCURRENT_BUILDS=1 UV_CONCURRENT_INSTALLS=1
export RAYON_NUM_THREADS=1 TOKIO_WORKER_THREADS=1 OMP_NUM_THREADS=4
"$AKV_UV_BIN" venv --python "$AKV_PYTHON" .venv
"$AKV_UV_BIN" pip install --python .venv/bin/python \
  'torch==2.13.0' 'transformers==5.12.1' 'sglang-kernel==0.4.7' \
  'flashinfer_python[cu13]==0.6.18' 'apache-tvm-ffi==0.1.11' \
  aiohttp fastapi uvicorn uvloop pyzmq requests httpx orjson psutil setproctitle \
  prometheus-client pillow sentencepiece einops ninja packaging scipy tqdm \
  python-multipart partial_json_parser msgspec pybase64 xxhash \
  'openai==2.6.1' 'openai-harmony==0.0.8' 'xgrammar==0.2.1' \
  'compressed-tensors==0.18.0' 'torch_memory_saver>=0.0.9.post1' \
  gguf 'llguidance>=1.7.6' interegular distro blobfile zstandard datasets \
  watchfiles tiktoken cloudpickle modelscope easydict build \
  torchvision 'cuda-python>=13.0' 'timm==1.0.16' \
  'soundfile==0.13.1' 'numba==0.65.1' nvidia-ml-py ipython anthropic \
  'outlines==0.1.11' 'mistral_common>=1.11.5' 'smg-grpc-servicer>=0.9.0' \
  'kernels>=0.14.1,<0.15' 'nvidia-cutlass-dsl[cu13]==4.6.2' \
  'quack-kernels==0.6.4' 'cuda-tile==1.6.0rc5'
"$AKV_UV_BIN" pip freeze --python .venv/bin/python > native-requirements.resolved.txt
.venv/bin/python -c 'import torch,transformers; print(torch.__version__,transformers.__version__)'
