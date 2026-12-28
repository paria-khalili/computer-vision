[README_CV_MiniProject2.md](https://github.com/user-attachments/files/36927827/README_CV_MiniProject2.md)

# Classical OCR of Short Equipment-Label Strings

Mini-Project 2 of the **Fundamentals of Computer Vision** course, University of Tehran, Fall 2026 (Instructor: Dr. Seyfipour).
**Authors:** Paria Khalili, Maryam Zolghadr

We built a complete optical character recognition (OCR) pipeline that reads short strings, such as `IP66`, from small, noisy crops of equipment labels. The pipeline uses only classical computer vision, with **no machine learning and no ready-made OCR library**. Template matching (NCC) and edit distance (Levenshtein) are implemented from scratch. We also followed a strict experimental protocol: every design choice was made on a development set, and the configuration was frozen before the evaluation set was processed.

## Pipeline

1. **Data analysis and corruption reproduction.** We reverse-engineered the dataset's degradation (an illumination change plus 1.2% salt-and-pepper noise) and reproduced it pixel-exactly for all 20 images.
2. **Preprocessing.** We compared three paths: no filter, a switching median filter, and Gaussian smoothing with unsharp masking. The path was selected on the development set with a label-free criterion: IoU with the mask of the clean image.
3. **Binarization and cleaning.** We implemented Otsu thresholding with automatic text polarity. Table lines and underlines were removed by morphological opening with line-shaped elements, and small specks were removed with a size-adaptive area threshold.
4. **Character segmentation.** We used connected components with rules for merging broken characters. Touching characters are split, and each split is checked by the recognizer before it is accepted.
5. **Recognition.** Each character is normalized to 32×32 and matched against a bank of 1,080 templates using hand-implemented zero-mean normalized cross-correlation (NCC) with a small shift search.
6. **Evaluation.** We measured exact-match accuracy, character error rate (CER) from a hand-implemented Levenshtein distance, and character-box precision and recall using optimal (Hungarian) matching.

## Experimental protocol

- The 20 samples were split into development (5) and evaluation (15) sets. Parameters were tuned only on development labels, using a grid of 30 configurations.
- The final configuration was frozen in `config.json` before any evaluation image was predicted. The prediction hashes were recorded before the evaluation labels were unlocked.
- Three control experiments separate the sources of error: the full pipeline, reference masks, and ground-truth character crops.

## Results

| Set | Samples | Exact-match accuracy | CER | Box precision / recall |
|---|---|---|---|---|
| Development | 5 | 0.60 | 0.069 | 1.00 / 1.00 |
| Evaluation | 15 | 0.33 | 0.155 | 1.00 / 1.00 |
| All | 20 | 0.40 | 0.130 | 1.00 / 1.00 |

**Main findings**
- Segmentation is error-free on all 20 samples. All three control experiments give exactly the same 13 character errors, so every remaining error comes from recognition, not from earlier stages.
- The errors are confusions between visually similar characters, such as `1` vs `I`/`J`, `0` vs `O` and `3` vs `8`. Font-based templates cannot fully separate these.
- Checking each split with the recognizer separated 40 of 43 touching-character pairs, compared with 10 of 43 using geometric cues alone.

## Contents

- **`CV_HW2_Student.ipynb`**: the full implementation of every pipeline stage, with all outputs, figures and analysis.
- **`CV_HW2_Report.pdf`**: a step-by-step written report (in Persian) that explains each design decision and the error analysis.
- **`outputs/config.json`**: the final configuration, frozen before evaluation.
- **`outputs/prediction_manifest.json`**: hashes and timestamps showing that the evaluation predictions were made after the configuration was frozen.
- **`outputs/*.csv`**:
  - the predicted string for each sample;
  - per-character results;
  - character boxes;
  - the development-set tuning table;
  - the dataset and corruption-reproduction checks.
- **`outputs/figures/`**: figures for each stage, such as the filtering comparisons, cleaned masks, segmentation overlays, template variants and error cases.

The course dataset is not included.

**Tools:** Python, NumPy, SciPy, Pillow, Matplotlib
