# 3D Motion Action Recognition (Final Project)

Combat action recognition (Idle / Punch / Kick / Squat) based on MediaPipe 3D keypoints.

## Environment

- Python 3.10+
- Install dependencies:
  ```bash
  pip install -r requirements.txt
  ```

## Data

- Raw videos: `data/raw_videos/`
- Extracted keypoints: `data/raw_keypoints/`
- Post-processed data: `data/processed/`
- The test set is in `data/raw_videos/test/` and `data/processed/test/` and is **not used for training**

## Reproduction Steps

1. Keypoint extraction (already done; rebun if needed):
   ```bash
   python extract_keypoints.py
   ```

2. Post-processing (foot grounding + smoothing):
   ```bash
   python postprocess_keypoints.py
   ```

3. Train the baseline MLP (build the dataset first):
   ```bash
   python scripts\p2_create_dataset.py --input-dir data\processed --output-dir data\dataset
   python scripts\p3_train_mlp.py
   ```

4. Train the 1D-CNN and run the improvement experiments (training script: `train_experiments.py`):
   ```bash
   python train_experiments.py
   ```

5. Predict with the 1D-CNN (prediction script: `predict_cnn1d.py`, recommended):
   ```bash
   python predict_cnn1d.py          # predict on the test set
   python predict_cnn1d.py --video  # generate labeled demo videos
   ```

## Results Summary

| Model | Window Accuracy | Clip-Vote Accuracy |
|------|-----------|----------------|
| Baseline MLP | 0.486 | 0.54 |
| 1D-CNN | **0.662** | **0.746** |

- Best model: `models/cnn1d_all21_seed42.pth`
- Confusion matrix: `results/cm_cnn1d.png`
- Demo videos: `results/demo/`

## Notes

- Use the data under `data/processed/` for prediction
- The test videos were recorded separately from the training videos and were not used for training or validation
