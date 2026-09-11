# Efficient CIFAR-100 Modelling: Image Classification and Generation

How much can a small neural network achieve with a limited training budget?

For this university coursework project, I implemented and trained two models in **PyTorch** on CIFAR-100: a lightweight classifier that recognises 100 image categories, and a generative adversarial network (GAN) that creates new 32 × 32 colour images from random noise.

The challenge was to balance model capacity, training stability and performance while meeting strict limits on parameter counts and optimisation steps.

Completed for **COMP3547: Deep Learning (2025–26)**, under the coursework title *Minimal Mastery: Efficient CIFAR-100 Modelling*.

**[Read the project report, including accuracy curves, generated samples and latent interpolations](cqst66-paper.pdf)**

## Results at a glance

The following results are recorded in the coursework report:

| Task | Model | Reported parameters | Training budget used | Reported result |
| --- | --- | ---: | ---: | --- |
| Image classification | Compact CNN with depthwise separable convolutions and a MobileNetV2-style bottleneck | 98,130 / 100,000 limit | 10,000 steps | **58.8% test accuracy** |
| Image generation | GAN with a spectrally normalised discriminator | 935,329 / 1,000,000 limit, generator + discriminator | 50,000 steps | **FID 60.47** |

Classifier test accuracy is reported as **58.8% ± 2.0 percentage points**, calculated across evaluation mini-batches. This is batch-to-batch variation, not uncertainty across repeated training runs. The reported training accuracy is 64.7%.

The GAN evaluation compares **10,000 generated images with 10,000 CIFAR-100 test images** using Clean-FID. Lower FID indicates a closer match under that evaluation metric. These are the original coursework results; training has not been rerun for this README.

## What I implemented

### 1. A classifier designed around a small parameter budget

The classifier combines a standard convolution with depthwise separable convolutions, which reduce the number of weights needed for spatial feature extraction. A MobileNetV2-style expansion and linear bottleneck block provides additional capacity.

The architecture follows:

```text
32 × 32 RGB image
  → 3 × 3 convolution: 3 → 32 channels
  → depthwise separable block: 32 → 64
  → inverted bottleneck: 64 → 128, expansion ratio 2.6
  → depthwise separable block: 128 → 256
  → global average pooling → dropout
  → 100 class scores
```

The three intermediate blocks downsample the image. The bottleneck uses stride 2 and changes channel dimensions, so it does not use a residual skip connection in this configuration.

I combined this architecture with random crops, horizontal flips, RandAugment, label smoothing, AdamW and a cosine learning-rate schedule. The script evaluates test accuracy every 1,000 steps and displays accuracy curves and example predictions.

### 2. A GAN for unconditional image generation

The generator transforms a **128-dimensional noise vector** into a 32 × 32 RGB image using a learned projection and transposed convolutions. It generates images without a requested class label.

The discriminator uses strided convolutions and **spectral normalisation** to score real and generated images. Training combines:

- **Hinge losses** for the generator and discriminator.
- **Differentiable colour augmentation** applied to real and generated images.
- **Separate learning rates** for the two networks.
- **An exponential moving average of the generator**, used for sampling and evaluation.

Each training step contains one discriminator update and one generator update. The script produces sample grids, loss curves, interpolations between eight pairs of latent vectors, and a Clean-FID evaluation.

## Skills demonstrated

**Python · PyTorch · torchvision · NumPy · Matplotlib · Clean-FID**

The work demonstrates neural-network architecture design under resource constraints, custom training loops, data augmentation and regularisation, adversarial optimisation, quantitative evaluation, and visual analysis of model outputs. The report explains the design choices and cites the established methods used.

## Limitations

The classifier has a remaining train–test performance gap, and the report does not include extensive hyperparameter tuning or repeated-run comparisons.

The GAN samples have limited fine detail and visible blur. Its FID and sample quality should be interpreted in the context of the small model and restricted training budget; the project does not establish which individual training technique contributed most to the result.

This repository contains the coursework source code and report. Trained checkpoints and standalone experiment logs are not included; the report is the main record of the completed experiments.

## Repository guide

| File | Purpose |
| --- | --- |
| [`cqst66-paper.pdf`](cqst66-paper.pdf) | Report covering both models, methods, results, visual examples and limitations. |
| [`cqst66-classifer.py`](cqst66-classifer.py) | Classifier architecture, training, evaluation and prediction visualisation. |
| [`cqst66-generative-model.py`](cqst66-generative-model.py) | GAN architecture, training, sampling, latent interpolation and FID evaluation. |
| [`Deep Learning Coursework.pdf`](Deep%20Learning%20Coursework.pdf) | Assignment specification and resource constraints. |

<details>
<summary>Execution notes</summary>

The scripts use Python with PyTorch, torchvision, NumPy and Matplotlib. The generative script additionally requires `clean-fid`.

Both download CIFAR-100 into a local `data/` directory and start training when executed:

```bash
python cqst66-classifer.py
python cqst66-generative-model.py
```

The classifier filename is spelled `classifer` in the repository.

A CUDA-capable GPU is recommended for the full training budgets. Both scripts select CUDA when available; the GAN's final Clean-FID call uses the library's default device configuration.

The GAN saves plots and exports real and generated images for FID. Its evaluation recreates the `real_images/` and `generated_images/` folders, replacing any existing contents in those folders.

</details>
