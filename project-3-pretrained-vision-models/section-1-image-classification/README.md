# Section 1: Image Classification

This section compares four pretrained image classifiers on accuracy, robustness, speed, and explainability.

**Models:** ResNet50, MobileNetV3-Large, ViT-B/16 (ImageNet weights), and CLIP ViT-B/32 (OpenAI weights, zero-shot)

**Data:** 12 course images (one per class) and 12 new images from Wikimedia Commons, used as a held-out set

## What Was Done

- Classified all images in two settings: the original label space of each model, and a shared 12-class space for a fair comparison
- Tested robustness to seven image corruptions, including blur, noise, low light, occlusion, and downscaling
- Measured inference time, model size, and number of parameters on a Tesla T4 GPU
- Visualised model decisions with Grad-CAM (CNNs) and Attention Rollout (ViT)
- Studied the effect of prompt wording on CLIP and of input resolution on ResNet50

## Results

| Model | Mean accuracy under corruption | Held-out accuracy (native) | Held-out accuracy (12 classes) | Latency (ms) | Parameters (M) |
|---|---|---|---|---|---|
| ResNet50 | 94.0% | 50.0% | 91.7% | 6.95 | 25.6 |
| MobileNetV3-Large | 86.9% | 50.0% | 100% | 6.68 | 5.5 |
| ViT-B/16 | 90.5% | 50.0% | 100% | 12.92 | 86.6 |
| CLIP ViT-B/32 | 98.8%* | 100%* | 100% | 6.30 | 151.3 |

*\*CLIP always chooses among 12 text labels, while the other models choose among 1000 ImageNet classes. These values are therefore not directly comparable.*

![Accuracy change under each corruption](figures/robustness.jpg)

## Main Observations

- All models were 100% correct on the clean images, but in their native label spaces they reacted differently to corruption. Downscaling caused the largest drop. In the shared 12-class setting, all four models gave the same accuracy.
- High confidence does not mean a correct prediction. MobileNetV3 labelled a sports car as a cab with 62.2% confidence.
- Many held-out errors were between very similar classes, such as *tabby* and *tiger cat*, or *notebook* and *laptop*.
- Models can reach the same answer from different image regions. ResNet50 focused on the face of the cat, while the strongest ViT attention was in the background.

![Grad-CAM for ResNet50](figures/gradcam_resnet50.jpg)

![Attention Rollout for ViT-B/16](figures/attention_rollout_vit.jpg)
