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

# Datasets

All datasets live under `dataset/` (not tracked by Git). Run every command from the project root.

## UMD Part Affordance

The UMD Part Affordance Dataset (Myers et al., ICRA 2015) is available from its project page:
http://users.umiacs.umd.edu/~fer/affordance/part-affordance-dataset/

### 1. Download and extract

Download the **tools** archive from the project page into `dataset/`, extract it, and rename the extracted `tools/` folder to `umd_raw/`:

```bash
wget -P dataset https://obj.umiacs.umd.edu/part-affordance/part-affordance-dataset-tools.tar.gz
tar -xzf dataset/part-affordance-dataset-tools.tar.gz -C dataset
mv dataset/part-affordance-dataset/tools dataset/umd_raw
rm -rf dataset/part-affordance-dataset
```

### 2. Preprocess

Following A4-Agent, every 30th frame (starting from frame 2) is kept, and one ground-truth mask is generated per affordance from the `_label_rank.mat` files. This gives 2,004 samples in `dataset/umd/`:

```bash
python src/data/preprocess_umd_new.py
```

The script reads `dataset/umd_raw/` and writes `dataset/umd/`.

Note: the bowl, cup and pot "grasp" samples have empty ground-truth masks, because UMD labels grasping these objects as `wrap-grasp`.

### 3. Check

```bash
python -c "from src.data.umd import UMD; d = UMD('dataset/umd'); print(len(d)); s = d[0]; print(s['id'], '|', s['query'], '|', s['image'].size)"
```

It should print 2004.

## 3DOI (from RAGNet)

3DOI is a subset of RAGNet, which is released on Hugging Face as a single ~35 GB `data.zip` containing every subset. Make sure at least 50 GB of disk space is free.

### 1. Download

```bash
hf download wudongming/RAGNet data.zip --repo-type dataset --local-dir dataset/ragnet_zip
```

`--repo-type dataset` is required: RAGNet is a dataset repository, and the default type is `model`.

### 2. Extract only the 3DOI files

Check the paths inside the zip first:

```bash
unzip -l dataset/ragnet_zip/data.zip | grep 3doi | head -20
```

Then extract the images and the annotation file, and move them into `dataset/3doi/`:

```bash
unzip dataset/ragnet_zip/data.zip "data/3doi/*" "data/3doi_easy_reasoning_val.pkl" -d dataset/tmp
mv dataset/tmp/data/3doi dataset/3doi
mv dataset/tmp/data/3doi_easy_reasoning_val.pkl dataset/3doi/
rm -r dataset/tmp
```

`3doi_easy_reasoning_val.pkl` is the reasoning-instruction split used by A4-Agent; the plain `3doi_val.pkl` is not needed.

### 3. Link `data` to `dataset`

The image paths stored in the pkl start with `./data/3doi/...`. A symlink makes them resolve without changing the pkl:

```bash
ln -s dataset data
```

`data` is listed in `.gitignore`, so the link is not committed.

### 4. Check

```bash
python -c "from src.data.threedoi import ThreeDOI; d = ThreeDOI('dataset/3doi/3doi_easy_reasoning_val.pkl'); print(len(d)); s = d[0]; print(s['query'], s['image'].size)"
```

The zip can then be deleted to free space:

```bash
rm -r dataset/ragnet_zip
```
