# Local IDRiD Lesion Segmentation Guide (Conda)

This guide explains how to run `idrid_local.py` on your own computer using Conda. The program segments four lesion types and the optic disc (OD): microaneurysms (MA), hemorrhages (HE), hard exudates (EX), soft exudates (SE), and optic disc (OD).

## 1. Requirements

- Windows, Linux, or macOS.
- Conda or Miniconda installed.
- Python 3.10 or 3.11 is recommended.
- Internet access to install packages, download the dataset, and retrieve pretrained encoder weights.
- About 1 GB of free disk space for the dataset, plus additional space for model checkpoints and predictions.
- An NVIDIA GPU is optional. CPU execution is supported, but training on CPU can take a long time.

## 2. Open a terminal in the project folder

Open Anaconda Prompt or PowerShell, then change to the directory containing `idrid_local.py`. For example:

```powershell
cd D:\path\to\multi-segmentation
dir
```

Confirm that `idrid_local.py` appears in the listing. Run the commands below from this project directory.

## 3. Create and activate a Conda environment

Create a dedicated environment:

```bash
conda create -n idrid-seg python=3.11 -y
conda activate idrid-seg
```

The prompt should now begin with `(idrid-seg)`. If you already have a compatible Conda environment, activate it instead:

```bash
conda activate your-environment-name
```

## 4. Install PyTorch and dependencies

### CPU installation

For a CPU-only setup, install PyTorch and the remaining packages with:

```bash
python -m pip install --upgrade pip
python -m pip install torch segmentation-models-pytorch==0.3.4 Pillow numpy tqdm matplotlib
```

### NVIDIA GPU installation

PyTorch's CUDA install command depends on your operating system, driver, and CUDA runtime. Open the [official PyTorch installation selector](https://pytorch.org/get-started/locally/), choose your platform and package manager, and run the generated Conda-environment command. Then install the remaining packages:

```bash
python -m pip install segmentation-models-pytorch==0.3.4 Pillow numpy tqdm matplotlib
```

Check whether PyTorch can see your GPU:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

If the output says `CUDA available: False`, the script will use the CPU automatically. To use the GPU, install the PyTorch build that matches your system using the official selector.

## 5. Download the dataset

Run:

```bash
python idrid_local.py download
```

The segmentation archive is approximately 584 MB. The script downloads it, verifies its checksum, and extracts it under `idrid_data`. You only need to download the dataset once. The `train` command also downloads it automatically when it is missing.

If you already downloaded the original segmentation archive from IEEE DataPort, place it here:

```text
idrid_data/A. Segmentation.zip
```

The script checks the archive checksum before extracting it. Use the original pixel-level segmentation ZIP, not the grading or localization archive. The segmentation archive includes binary optic disc (OD) masks for all 81 images.

## 6. Train the model

Start training with the default settings:

```bash
python idrid_local.py train
```

The script splits the official 54-image training set into training and validation subsets, and keeps the official 27-image test set held out. The first run downloads ImageNet encoder weights. Training uses 30 epochs by default and may take hours or longer depending on your hardware. Keep the terminal open until training finishes.

Each local training run gets a unique `idrid_outputs/runs/<UTC timestamp>-<optional label>-<unique suffix>/` folder. Reusing a label never replaces an earlier run. For example:

```bash
python idrid_local.py train --run-name baseline
python idrid_local.py train --run-name lr-00005 --learning-rate 0.00005
```

Compare runs in `idrid_outputs/runs/index.json` (refreshed at start and finish). The [archived baseline](idrid_outputs/runs/001-baseline/گزارش_آموزش.md) has only 62 logged epochs and no checkpoint. Its reported Dice may use a different aggregation. New runs produce:

- `run_metadata.json`: settings, split counts, progress, status and best validation score.
- `training_metrics.csv`: loss, mean validation Dice and per-class Dice/IoU after each epoch.

- `best_model.pt`: checkpoint for the best validation result.
- `history.json`: training loss and validation metrics for each epoch.
- `test_metrics.json`: metrics on the held-out test images.
- `plots/`: PNG and SVG training curves refreshed each epoch. `validation/` shows the latest epoch; `test/` shows the best checkpoint. Both include per-class scores, pixel confusion matrices, probability maps for the first image, ROC, precision–recall, calibration, score distributions and threshold sweeps. Curves use 256 bins; tune thresholds on validation only. Re-evaluations have separate plots next to their metrics. Predictions include probability maps.

Keep `run_plots.py` beside `idrid_local.py`. Colab embeds the same code for standalone execution.

### Optional MLflow tracking

Run these commands from the same project directory in the activated environment:

```powershell
python -m pip install "mlflow>=3.7,<4"
python idrid_local.py train --run-name baseline
python idrid_local.py evaluate --threshold 0.4
mlflow ui --host 127.0.0.1 --port 5000
```

Open http://127.0.0.1:5000 and select `IDRiD-Multi-Lesion`. With MLflow installed, tracking is on by default. Use `--no-mlflow` to skip tracking. Without MLflow, ordinary local runs still work. Both commands accept `--mlflow-experiment` and `--mlflow-tracking-uri`. For a remote server, use the same URI for both commands and open that server's UI instead. Only use a trusted destination: plots include retinal image previews and the training artifacts include a copy of the best checkpoint.

Training logs settings, split counts, epoch loss, validation mean Dice, per-class Dice/IoU/approximate AUPRC, best epoch and held-out test scores. Download the checkpoint from `run/best_model.pt` in Artifacts. Each separate evaluation creates a new run. Filter by `tags.source_run` to compare thresholds for the same training folder. Colab also uses a separate run for its first test evaluation; its default MLflow store is temporary, independent of Drive backups.

### Common training options

Set the number of epochs:

```bash
python idrid_local.py train --epochs 10
```

Reduce GPU memory use by reducing the batch size:

```bash
python idrid_local.py train --batch-size 1
```

For a short smoke run with smaller patches and fewer sampled patches per image (which can also affect model quality):

```bash
python idrid_local.py train --patch-size 256 --stride 192 --patches-per-image 8 --batch-size 1 --epochs 2
```

Force CPU execution:

```bash
python idrid_local.py train --device cpu
```

If the computer has no internet access, provide the dataset ZIP manually and add `--no-pretrained` to skip downloading ImageNet weights. Training from random initialization may require more training and can produce lower-quality results:

```bash
python idrid_local.py train --no-pretrained
```

## 7. Evaluate a trained model again

`evaluate` and `predict` select the newest completed run with a checkpoint under `--output-dir` (default `idrid_outputs`), falling back to the legacy `best_model.pt` there. Select another model with `--checkpoint "idrid_outputs/runs/<run-id>/best_model.pt"`. To rerun evaluation:

```bash
python idrid_local.py evaluate
```

The script reports Dice, IoU, and approximate AUPRC for each lesion class. AUPRC is estimated using a 256-bin histogram. Re-evaluations go to `idrid_outputs/evaluations/<run-id>/` without changing the original test metrics.

## 8. Predict on a new fundus image

Pass the image path to the `predict` command. On Windows, quote paths that contain spaces:

```powershell
python idrid_local.py predict "C:\Users\YourName\Pictures\fundus.jpg"
```

On Linux or macOS:

```bash
python idrid_local.py predict "/home/yourname/Pictures/fundus.jpg"
```

Results are saved in a folder such as `idrid_outputs/predictions/<run-id>/fundus`:

- `MA.png`, `HE.png`, `EX.png`, `SE.png`, and `OD.png`: binary masks for each lesion class and the optic disc.
- `overlay.png`: input image with predicted lesion pixels colored on top.
- `probabilities.npy`: per-pixel probabilities for all five classes, ordered MA, HE, EX, SE, OD.

Overlay colors are red for MA, orange for HE, green for EX, blue for SE, and magenta for OD. The default mask threshold is 0.5. You can change it, for example:

```bash
python idrid_local.py predict "path/to/fundus.jpg" --threshold 0.35
```

## 9. Useful help commands

Show the available commands and options:

```bash
python idrid_local.py --help
python idrid_local.py train --help
python idrid_local.py predict --help
```

You can choose custom dataset and output folders:

```powershell
python idrid_local.py train --data-dir "D:\datasets\idrid" --output-dir "D:\results\idrid"
```

## 10. Troubleshooting

**`python` is not recognized:** Open Anaconda Prompt, activate the `idrid-seg` environment, and retry. Confirm activation with `conda info --envs`.

**PyTorch cannot use CUDA:** Install the correct PyTorch build using the [official PyTorch selector](https://pytorch.org/get-started/locally/). You can continue with CPU using `--device cpu`.

**GPU out-of-memory error:** Retry with `--batch-size 1`. If needed, also reduce patch size and stride, such as `--patch-size 256 --stride 192`. For prediction, `--batch-size 1` is supported too.

**Download or checksum error:** Check the internet connection. If the ZIP is incomplete or damaged, remove `idrid_data/A. Segmentation.zip` and rerun `python idrid_local.py download`.

**Unexpected image or mask count:** Make sure you downloaded the pixel-level segmentation archive. The expected contents include 54 training images, 27 test images, masks for MA, HE, EX, and OD on all 81 images, and SE masks on 40 images.

**Checkpoint not found during evaluation or prediction:** Confirm that `idrid_outputs/runs/<run-id>/best_model.pt` exists or pass its path with `--checkpoint`.

## Important note

The original IDRiD segmentation set contains only 81 labeled fundus images. This project is intended for research and education; its outputs are not a medical diagnosis or treatment recommendation.
