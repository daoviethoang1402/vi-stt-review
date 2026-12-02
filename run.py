"""Single entry point of the survey.

    python run.py --manifest M                # run every model of registry.yaml on dataset M
    python run.py --manifest M --model a b    # run only these models
    python run.py --manifest M --check_data   # only check the dataset
    python run.py --list                      # list the models
    python run.py --help                      # every flag

Model parameters live in `registry.yaml`, never on the command line.
"""

from __future__ import annotations

import sys

from cuda_env import ensure_process_env
from harness.cli import main

if __name__ == "__main__":
    # Set `LD_LIBRARY_PATH` and re-exec this script before any CUDA library is loaded;
    # without it sherpa-onnx / CTranslate2 silently fall back to CPU.
    ensure_process_env([sys.argv[0]])
    sys.exit(main())
