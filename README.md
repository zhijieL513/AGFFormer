<div align="center">

# AGFFormer: Anatomy-Guided Graph Frequency Learning for 3D Dental Point Cloud Segmentation

![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C)
![Task](https://img.shields.io/badge/Task-3D_Dental_Segmentation-4682B4)
![Dataset](https://img.shields.io/badge/Dataset-Teeth3DS-389E75)

</div>

## Overall Framework

<p align="center">
  <img src="./assets/architecture.png"
       alt="Overall architecture of AGFFormer"
       width="100%">
</p>

<p align="center">
  <em>Overall architecture of the proposed AGFFormer framework.</em>
</p>

## Qualitative Comparisons

The following animation presents qualitative comparisons
between AGFFormer and competing methods for 3D dental
point cloud segmentation from multiple viewpoints.

<p align="center">
  <img src="./assets/segmentation_demo.gif"
       alt="Qualitative comparisons of AGFFormer and competing methods"
       width="100%">
</p>

<p align="center">
  <a href="./assets/segmentation_demo.mp4"><b>Download the full-resolution MP4 video</b></a>
</p>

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
