[README_CV_MiniProject1.md](https://github.com/user-attachments/files/36927880/README_CV_MiniProject1.md)

# Color Analysis, Image Restoration and Video Denoising

Mini-Project 1 of the **Fundamentals of Computer Vision** course, University of Tehran, Fall 2026 (Instructor: Dr. Seyfipour).
**Authors:** Paria Khalili, Maryam Zolghadr

This project studies three core image-processing problems: color-based segmentation under changing illumination, noise removal and edge detection on a scanned document, and denoising of a video corrupted by impulse noise. Convolution and median filtering are implemented from scratch and validated against OpenCV. Every result is evaluated both numerically and visually.

## What we did

**Part 1: Color analysis and segmentation**
- Inspected image properties, converted between color spaces (RGB, grayscale, HSV), and binarized the image with Otsu's method.
- Segmented green regions by thresholding in HSV space, and measured RMS contrast before and after linear contrast scaling.
- Simulated a low-light image and restored it with histogram equalization and histogram stretching on the V channel.
- Measured how well the green mask was recovered using IoU against the mask from the original image.

**Part 2: Document restoration and edge detection**
- Added salt-and-pepper and Gaussian noise to a scanned document.
- Implemented 2D convolution and a 3×3 median filter **from scratch** in NumPy, with no filtering library calls.
- Applied Mean, Gaussian and Median low-pass filters, and Sobel and Laplacian edge detectors.
- Validated every manual filter against OpenCV:
  - Mean, Sobel and Laplacian match exactly.
  - Gaussian differs by at most one gray level, due to rounding.
  - Median differences occur only on the one-pixel image border, which we traced to the two implementations handling borders differently.
- Compared the filters by PSNR, by an edge-preservation ratio, and by zoomed views of the text.

**Part 3: Video denoising**
- Added 5% salt-and-pepper noise to every frame of a 450-frame, 1280×720 video.
- Restored the video with a Median filter and a Gaussian filter, applied independently, and produced the three required MP4 files.
- Compared sample frames by PSNR and by edge preservation, both before and after MP4 compression.
- Verified that every output video keeps the frame count, resolution and frame rate of the input, by decoding every frame.

## Key results

| Experiment | Result |
|---|---|
| Green-mask recovery, IoU (dark image / equalization / stretching) | 26.9% / 41.9% / **73.7%** |
| Document, salt-and-pepper noise, PSNR (Mean / Gaussian / Median) | 23.8 / 24.6 / **36.6** dB |
| Document, Gaussian noise, PSNR (Mean / Gaussian / Median) | 28.0 / 28.4 / **30.8** dB |
| Video, mean PSNR over three sample frames (Noisy / Gaussian / Median) | 17.3 / 22.3 / **26.4** dB |
| Video, edge strength preserved (Gaussian / Median) | 52% / **82%** |

**Main findings**
- Histogram stretching restores the color mask far better than equalization, because it is a monotonic linear mapping of brightness.
- The median filter is the best choice for impulse noise. It also gives the highest PSNR on the document with Gaussian noise. This is because it preserves letter edges, not because it removes more noise in flat areas.
- A higher noise-reduction score does not guarantee better detail preservation. For this reason, every numerical comparison is paired with a visual inspection.

## Contents

- **`CV_HW1_Report_Final.ipynb`**: the full implementation together with every output, figure and analysis, organized question by question.
- **`CV_HW1.py`**: the same code as a single Python script.
- **`hw1_vision.pdf`**: the written report (in Persian), with the method, parameters, results and discussion for each question.
- **`outputs/`**:
  - Figures, such as the color masks, filter comparisons, edge maps, zoomed text regions and video frame comparisons.
  - CSV tables, such as the IoU values, PSNR and edge-preservation scores, the manual-vs-OpenCV checks and the video validation results.
- **Videos** (in Releases): the noisy video and the two filtered videos.

**Tools:** Python, NumPy, OpenCV, pandas, Matplotlib
