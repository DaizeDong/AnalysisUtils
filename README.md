# AnalysisUtils for PyTorch Model Evaluation

Record model weights once and save per-batch inputs and outputs during PyTorch evaluation.

In your evaluation loop, put the tensors you want to inspect in the static and dynamic caches. Calling `save_analysis_cache()` writes the caches to separate `.pt` files and the run settings to JSON.

English | [简体中文](README_CN.md)

## Installation

Clone with submodules and install in editable mode.

```bash
git clone --recursive https://github.com/DaizeDong/AnalysisUtils.git
cd AnalysisUtils
pip install numpy tqdm
pip install -e . --no-build-isolation
```

## Usage

To use the caches in an evaluation script:

- Initialize at the entry point.
- Record information during forward.
- Save results when finished.

### Modify

Here is an example of how to modify your code to include the analysis module.

#### Original Code

```python
import torch

# load model
model = torch.nn.Linear(128, 256, device="cuda")
model.eval()

# forward inputs
for _ in range(100):
    inputs = torch.randn(1, 128, device="cuda")
    outputs = model(inputs)
```

#### Modified Code

```python
import torch
from analysis_utils import ANALYSIS_TYPE, ANALYSIS_CACHE_STATIC, ANALYSIS_CACHE_DYNAMIC, save_analysis_cache

# load model
model = torch.nn.Linear(128, 256, device="cuda")
model.eval()

if "weights" in ANALYSIS_TYPE:
    ANALYSIS_CACHE_STATIC["weights"] = model.weight.clone().cpu()

# forward inputs
for _ in range(100):
    ANALYSIS_CACHE_DYNAMIC.append({})

    inputs = torch.randn(1, 128, device="cuda")
    outputs = model(inputs)

    if "inputs" in ANALYSIS_TYPE and "inputs" not in ANALYSIS_CACHE_DYNAMIC[-1]:
        ANALYSIS_CACHE_DYNAMIC[-1]["inputs"] = inputs.clone().cpu()

    if "outputs" in ANALYSIS_TYPE and "outputs" not in ANALYSIS_CACHE_DYNAMIC[-1]:
        ANALYSIS_CACHE_DYNAMIC[-1]["outputs"] = outputs.clone().cpu()

# save results to `ANALYSIS_SAVE_DIR`
save_analysis_cache(compress=True)
```

### Launch

Set system variables to activate the analysis module before launching:

```bash
export ANALYSIS_TYPE="weights,inputs,outputs" # [required] will be converted into a str list if not empty (the analysis is enabled as long as the name `ANALYSIS_TYPE` is defined)
export ANALYSIS_SAVE_DIR="XXXXXXXXX"          # [required] path to save the analysis results
export ANALYSIS_ARGS="XXXX=XXXX,XXXX=XXXX"    # [optional] arguments to be passed to the analysis module (separate with ",")
export ANALYSIS_DEBUG="1"                     # [optional] default is "0" (no debug info)
export OVERWRITE_ANALYSIS_DATA="1"            # [optional] default is "0" (not overwrite)
export ENVIRON_SAVE_DIR="XXXXXXXXX"           # [optional] whether to save the system environs for debugging
```

Launch the script as usual:

```bash
python XXXXXXXXX.py
```
