# Dataset Licensing and Legal Notice

## CelebAMask-HQ Dataset Compliance
This project uses the **CelebAMask-HQ** dataset strictly for academic research and educational purposes in accordance with its license terms.

- **Non-Commercial / Research-Only**: The CelebAMask-HQ dataset is available for non-commercial research purposes only.
- **No Redistribution**: In strict compliance with the dataset terms and project constraints (Section 0 and Section 8 of `IMPLEMENTATION_PLAN.md`), raw dataset images, segmentation masks, or any derived photos must **never** be committed or redistributed in this repository.
- **Gitignore Protection**: Raw images and generated run artifacts are excluded by `.gitignore`. The repository tracks the non-image benchmark specification `data/benchmarks/val_sparnethd_256.json` and the [project-trained checkpoints](docs/CHECKPOINTS.md) for non-commercial research and education.

## Obtaining the Dataset
Users must download and extract the dataset themselves from official sources:
1. CelebAMask-HQ repository: https://github.com/switchablenorms/CelebAMask-HQ
2. Original CelebA dataset page: https://mmlab.ie.cuhk.edu.hk/projects/CelebA/CelebAMask_HQ.html
3. Download the mapping file `CelebA-HQ-to-CelebA-mapping.txt` and partition file `list_eval_partition.txt`.

Place or symlink the extracted images and mappings into a local folder (e.g., `data/CelebAMask-HQ/`) and pass the path via configuration or `--images-root`.

## Pretrained Weights & Code Attribution
- **SPARNet**: Spatial-attention concepts in FaceAttnSR are inspired by SPARNet (https://arxiv.org/abs/2012.01211).
- **EDSR**: Residual architecture principles are inspired by EDSR (https://arxiv.org/abs/1707.02921).
- **BasicSR**: Metric evaluation reference implementations (https://basicsr.readthedocs.io/).
- Pretrained weights for ArcFace or LPIPS must adhere to their respective original licenses and must not be committed to Git.

