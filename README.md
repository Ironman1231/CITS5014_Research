# Project Structure

```text
affordance-object-first/
|-- README.md
|-- requirements.txt
|-- .env                    # API_KEY=..., no real key
|-- configs/
|   `-- default.yaml        # theta, model names, paths
|-- data/                   # datasets (NOT in Git)
|   |-- 3doi/
|   |-- handal/
|   |-- reasonaff/
|   `-- umd/
|-- prompts/                # one file per question
|   |-- list_objects.md
|   |-- affordance.md
|   |-- object_score.md
|   |-- list_parts.md
|   `-- part_score.md
|-- src/
|   |-- models/
|   |   |-- vlm.py          # OpenAI client: ask() and p_yes()
|   |   |-- detector.py     # Rex-Omni wrapper
|   |   `-- segmenter.py    # SAM2 wrapper
|   |-- pipeline/
|   |   |-- propose.py      # step 1
|   |   |-- reason.py       # step 2
|   |   |-- score.py        # step 3
|   |   |-- ground.py       # step 4
|   |   `-- run_sample.py   # chains steps 1-4 for one sample
|   |-- data/               # your dataset readers
|   `-- utils/
|       `-- vis.py          # draw red boxes, highlight masks
|-- output/                 # results: masks, logs, cost.json (NOT in Git)
|-- scripts/
|   |-- run.py              # loop over a dataset, --resume
|   |-- evaluate.py         # your gIoU/cIoU script
|   `-- review_worst.py
`-- tests/
    `-- test_p_yes.py
```

# Environment Setup

## 1. Create the environment

```bash
conda create -n cits5014 python=3.10 -y
conda activate cits5014
```

## 2. Install PyTorch first

Install PyTorch on its own, choosing the CUDA build that matches the machine:

```bash
pip install torch==2.7.0 torchvision --index-url https://download.pytorch.org/whl/cu128
```

## 3. Install the remaining dependencies

```bash
pip install -r requirements.txt
```

## 4. Install Rex-Omni and SAM2

These two are installed from GitHub, pinned to specific commits:

```bash
pip install git+https://github.com/IDEA-Research/Rex-Omni.git@6508981c1e0c3fbb2dbe7b962a4bb745005f3e2e --no-deps
SAM2_BUILD_CUDA=0 pip install git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4
```

- `--no-deps`: Rex-Omni's own requirements include `vllm` and `flash-attn`, which are not needed here and would replace the installed PyTorch.
- `SAM2_BUILD_CUDA=0`: skips compiling SAM2's optional CUDA extension, which is only used for mask post-processing.

## 5. Add the API key

Create a `.env` file in the project root:

```text
API_KEY=sk-...
```

## 6. Check the installation

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -c "from rex_omni import RexOmniWrapper; from sam2.sam2_image_predictor import SAM2ImagePredictor; print('ok')"
```