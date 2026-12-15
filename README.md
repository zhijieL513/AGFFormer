<div align="center">

# AGFFormer: Anatomy-Guided Graph Frequency Learning for 3D Dental Point Cloud Segmentation

![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C)
![Task](https://img.shields.io/badge/Task-3D_Dental_Segmentation-4682B4)
![Dataset](https://img.shields.io/badge/Dataset-Teeth3DS-389E75)

</div>

## Introduction

AGFFormer is an anatomy-guided graph frequency
learning framework for accurate 3D dental point
cloud segmentation.

To address the challenges of ambiguous tooth
boundaries and high morphological similarity
between different teeth, AGFFormer integrates
dynamic graph-frequency modulation with
anatomy-guided factorized attention to jointly
model fine-grained local geometry and global
anatomical relationships.

## Network Architecture

<p align="center">
  <img src="./assets/architecture.png"
       alt="Overall architecture of AGFFormer"
       width="100%">
</p>

<p align="center">
  <em>Overall architecture of the proposed AGFFormer framework.</em>
</p>

## Qualitative Results

The following demonstration presents the 3D dental
segmentation results of AGFFormer from multiple
viewpoints.

[**▶ Watch the 3D Dental Segmentation Demo**](./assets/segmentation_demo.mp4)

## Qualitative Comparisons

The following video presents qualitative comparisons
between AGFFormer and competing methods from multiple
viewpoints.

<div align="center">
  <video
    src="https://github.com/zhijieL513/AGFFormer/raw/refs/heads/main/assets/segmentation_demo.mp4"
    width="100%"
    controls
    autoplay
    loop
    muted
    playsinline>
  </video>
</div>

## Highlights

- **Dynamic Graph-Frequency Modulation (DGFM):**
  Enhances discriminative local geometric features
  through adaptive graph-frequency modeling.

- **Anatomy-Guided Factorized Attention (AGFA):**
  Models complementary anatomical dependencies
  along the dental-arch and occlusal-gingival axes.

- **Hierarchical Feature Propagation Decoder:**
  Progressively integrates high-level semantic
  context with fine-grained geometric details.

## Repository Structure

```text
AGFFormer/
├── AGFA.py
├── DGFM.py
├── dataset.py
├── losses_and_metrics_for_mesh.py
├── model.py
├── point_blocks.py
└── train.py
```

## Getting Started

Clone this repository:

```bash
git clone https://github.com/zhijieL513/AGFFormer.git
cd AGFFormer
```

## Dataset

The experiments are conducted on the Teeth3DS
dataset for 3D dental segmentation.

## Acknowledgments

We sincerely thank the authors of Teeth3DS and
related open-source projects for their valuable
contributions.
