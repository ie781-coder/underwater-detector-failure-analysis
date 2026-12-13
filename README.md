# When Does an Underwater Detector Fail?
### Condition-Aware Evaluation of YOLO on Seafloor Imagery

Isaiah Evans - CIS 430 Data Mining & Knowledge Discovery

This project trains a YOLO11n object detector to find marine animals in underwater video, then uses data-mining methods (image-quality features, k-means clustering, PCA and a decision tree) to find **when and why the detector fails**.

**Main finding:** the detector scores mAP50 0.967 overall, but tiny small fish in bright, hazy water are missed **18.0%** of the time, compared with **3.7%** in clearer water (about 5× more often). That one group accounts for 60% of all test misses and 69% of all validation misses.

---

## Contents

| File | What it is |
| --- | --- |
| `brackish-yolo-baseline.ipynb` | Notebook 1: frame extraction, label fixes, YOLO11n training and evaluation (GPU) |
| `brackish-condition-mining.ipynb` | Notebook 2: condition features, k-means clustering, PCA, per-cluster evaluation, object-level miss analysis, decision tree (CPU) |
| `best.pt` | Trained YOLO11n weights (best validation checkpoint) |
| `CIS 430 Final Project.pdf` | Final report |
| `demo_detections.mp4` | Demo video: detections on the test clip with the most misses, labeled with each frame's cluster and haze value |
| `*.png` | Figures made by Notebook 2: `pca_clusters.png`, `cluster_examples.png`, `miss_tree.png`, `miss_examples.png` |

## Dataset

**Brackish Dataset** (Pedersen et al., CVPR Workshops 2019), Aalborg University.
Kaggle: [`aalborguniversity/brackish-dataset`](https://www.kaggle.com/datasets/aalborguniversity/brackish-dataset)

- 89 videos from cameras fixed at 9 m depth in Limfjorden, Denmark
- 6 classes: fish, small_fish, crab, shrimp, jellyfish, starfish
- 14,674 labeled frames: 11,739 train / 1,467 validation / 1,468 test (official split)

The dataset is **not included** in this repository because of its size. The notebooks read it directly from Kaggle.

## How to run

Both notebooks were run on **Kaggle** (free tier). No local setup is needed.

### Notebook 1: Train the detector (`brackish-yolo-baseline.ipynb`)

1. Create a new Kaggle notebook and import this `.ipynb` (**File → Import Notebook**).
2. Click **Add Input** and add the dataset `aalborguniversity/brackish-dataset`.
3. In **Settings**, set the accelerator to **GPU T4** and turn **Internet on** (needed to install Ultralytics).
4. Run all cells. The notebook:
   - extracts frames from the `.avi` videos with OpenCV and keeps only the frames listed in the official split files,
   - fixes the provided YOLO labels (class IDs 1–6 → 0–5, pixel coordinates on 960×540 → normalized 0–1, boxes past the frame edge clipped),
   - trains YOLO11n (50 epochs, 640 px, batch 32, COCO-pretrained, early stopping patience 15) and validates it at the end of training.

   Test-set evaluation is done in Notebook 2.

Training takes about **1.5 hours** on a T4. The best weights are saved to `runs/baseline_yolo11n/weights/best.pt`.

**To skip training:** use the included `best.pt` with Ultralytics directly:

```python
from ultralytics import YOLO
model = YOLO("best.pt")
results = model.predict("path/to/frame.jpg", conf=0.25)
```

### Notebook 2: Condition mining (`brackish-condition-mining.ipynb`)

1. Import the notebook into Kaggle the same way.
2. Add two inputs: the Brackish dataset, and the **output of Notebook 1** (for the extracted frames and `best.pt`).
3. CPU is enough. Run all cells (Cell 6b reloads saved results if the session restarts). The notebook:
   - computes 7 condition features per image (brightness, contrast, sharpness, haze, colorfulness, green cast, blue cast),
   - standardizes them and fits k-means on the training images (k = 5, chosen by silhouette score), then assigns validation and test images,
   - plots the clusters with PCA,
   - evaluates the detector on each cluster,
   - matches every prediction to ground truth (same class, IoU ≥ 0.5), marks each animal found or missed, and fits a depth-3 decision tree to explain the misses,
   - re-checks every decision-tree rule on the validation set,
   - saves the figures to `/kaggle/working/figs/` and the demo video to `/kaggle/working/demo_detections.mp4`.

## Requirements

All are preinstalled on Kaggle except Ultralytics (installed in the first cell).

- Python 3.10+
- `ultralytics` (tested with 8.4.220)
- `opencv-python`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`

For a local install: `pip install ultralytics opencv-python numpy pandas scikit-learn matplotlib`

## Key results

| Metric | Value |
| --- | --- |
| Test mAP50 / mAP50-95 | 0.967 / 0.776 |
| Inference speed (T4) | 2.2 ms per image |
| Weakest class | small_fish (validation recall 0.853, mAP50-95 0.639) |
| Worst condition cluster | Bright, hazy frames: recall 0.917 vs 0.983 in the best cluster |
| Most false alarms | Blurry frames: 0.123 per image, about 2× the best cluster |
| Tiny small fish, hazy frames | 18.0% missed (138 of 767, test + validation) |
| Tiny small fish, clearer frames | 3.7% missed (4 of 108) |

## Limitations

- The official split picks frames at random from the same videos, so near-identical frames appear in both train and test and scores are optimistic.
- Clusters partly follow the dataset's two camera views, not only the water conditions.
- Brightness and haze are strongly correlated (r = 0.97) in this dataset and cannot be separated.

## Reference

M. Pedersen, J. B. Haurum, R. Gade, T. B. Moeslund, and N. Madsen, "Detection of marine animals in a new underwater dataset with varying visibility," *Proc. IEEE/CVF CVPR Workshops*, 2019.
