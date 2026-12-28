# Section 3: Semantic Segmentation

This section compares three segmentation models on separating pets from the background.

**Models:** U-Net (trained on Oxford-IIIT Pet), DeepLabV3-ResNet50 (COCO, VOC classes), and SegFormer-B0 (ADE20K)

**Data:** 12 test images from an Oxford-IIIT Pet dataset on Hugging Face. All images in the test split of this version are cats.

## What Was Done

- Found that the original sampling code returned only 6 of the 12 required images, because the test split has no dogs, and corrected the sampling with a fixed random seed
- Mapped the outputs of the three models to two classes: *Pet* and *Background*
- Measured IoU, mean IoU, and pixel accuracy, both pooled over all pixels and averaged per image
- Tested four input changes: low resolution, grayscale, low brightness, and Gaussian blur
- Built error maps and measured errors near and far from the object boundary

## Results

| Model | Pet IoU (pooled) | Pet IoU (mean per image) | Pixel accuracy (pooled) | Median time (ms, Tesla T4) |
|---|---|---|---|---|
| U-Net | **0.931** | 0.903 | **0.970** | **4.7** |
| DeepLabV3 | 0.879 | **0.932** | 0.940 | 173.3 |
| SegFormer-B0 | 0.252 | 0.452 | 0.667 | 17.4 |

![Predictions and error maps for one image: green is correct, red is a false positive, blue is a false negative](figures/error_map.jpg)

## Main Observations

- The two averaging methods gave different winners, because one very large image contained 64% of all pixels.
- DeepLabV3 was the most robust model: its mean IoU never dropped by more than 0.03. U-Net was about 37 times faster.
- Pixel accuracy can be misleading. In one image, SegFormer missed the cat completely, but pixel accuracy was still 0.812.
- The comparison is not fully controlled. U-Net was trained on the same type of data, while the other two models were trained on general scenes.

![Effect of input changes on IoU, pixel accuracy, and time](figures/scenarios.jpg)
