# Section 4: Instance and Panoptic Segmentation

This section compares models that separate individual objects, and tests how far classical image processing can support them.

**Models:** Mask R-CNN (ResNet50-FPN v2), YOLOv8m-seg, DeepLabV3 (as a semantic baseline), and Mask2Former (Swin-T)

**Data:** 6 images provided by the course, without ground-truth masks

## What Was Done

- Built a preprocessing pipeline (denoising, CLAHE, gamma correction, resizing) and measured its effect on the models
- Compared Mask R-CNN and YOLOv8m-seg on number of objects, confidence, and speed
- Compared semantic masks with instance masks for counting objects
- Used Watershed and Gaussian Mixture Models to split touching objects
- Tested robustness to noise, blur, low light, and JPEG compression, with and without restoration

## Results

| Image | Mask R-CNN | YOLOv8m-seg | Matched objects | Mean IoU of matches |
|---|---|---|---|---|
| Street with a dog and a bicycle | 5 objects, 0.177 s | 3 objects, 0.046 s | 3 | 0.937 |
| Highway with cars | 11 objects, 0.203 s | 9 objects, 0.020 s | 9 | 0.834 |
| Boats | 8 objects, 0.168 s | 5 objects, 0.025 s | 5 | 0.864 |

*Time is per image on a Tesla T4 GPU. The confidence threshold was 0.5 for Mask R-CNN and 0.25 for YOLOv8m-seg.*

![Input image, Mask R-CNN, and YOLOv8m-seg](figures/instance_comparison.jpg)

## Main Observations

- Mask R-CNN found more small and distant objects, but it also made more false detections. YOLOv8m-seg was 4 to 10 times faster.
- Preprocessing gave no clear improvement on clean images. It helped most on the JPEG-compressed image, where denoising raised the correct Mask R-CNN detections from 6 to 10.
- Watershed worked well on simple touching shapes, but it recovered only 3 of the 11 cars in the real traffic image.
- Mask2Former labelled both objects and background regions in one output, but it found fewer distant cars than Mask R-CNN.

![Panoptic segmentation with Mask2Former](figures/panoptic_mask2former.jpg)
