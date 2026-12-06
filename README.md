<h1 align="center">
<strong>BioReg: Biomarker-Preserving Registration of Whole-Body PSMA PET/CT</strong>
</h1>

<div align="center">

<a href="https://git.io/typing-svg">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&pause=1000&color=1540B3&center=true&width=600&lines=Align+the+anatomy%2C+keep+the+tumour+measurements.;Five+SITReg+networks%2C+one+label-driven+refinement.;Lesion+freezing+for+PET+biomarker+preservation."
alt="Typing SVG"
style="margin-bottom:-10px; display:block;" />
</a>

[![Challenge](https://img.shields.io/badge/Learn2Reg_2026-PSMAReg-214F5F?style=for-the-badge)](https://learn2reg.grand-challenge.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](#️-installation)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![Task](https://img.shields.io/badge/Task-Deformable_Registration-37CCB6?style=for-the-badge)](#overview)
[![License](https://img.shields.io/badge/License-Apache_2.0-1540B3?style=for-the-badge)](LICENSE)
[![Visitors](https://api.visitorbadge.io/api/combined?path=https%3A%2F%2Fgithub.com%2Fgovindakolli%2FBioReg-PSMAReg&label=Views&countColor=%231540b3&style=for-the-badge)](https://visitorbadge.io/status?path=https%3A%2F%2Fgithub.com%2Fgovindakolli%2FBioReg-PSMAReg)

<h3>🏁 <a href="https://learn2reg.grand-challenge.org/">Challenge</a> &nbsp;|&nbsp; 🧠 <a href="#-method">Method</a> &nbsp;|&nbsp; 🏆 <a href="#-results">Results</a> &nbsp;|&nbsp; ⚡ <a href="#-running-experiments">Run</a> &nbsp;|&nbsp; 📝 <a href="#-citation">Citation</a></h3>

<b><a href="https://github.com/govindakolli">Govinda Kolli</a>, <a href="https://github.com/adinathdukre">Adinath Madhavrao Dukre</a>, Imran Razzak</b>

MedOS, Abu Dhabi, UAE &nbsp;&nbsp; Mohamed bin Zayed University of Artificial Intelligence, Abu Dhabi, UAE

<img src="https://raw.githubusercontent.com/genmilab/VGS-Decoding/main/docs/assets/genmilab-logo.png" alt="GenMI Lab" height="60"/>

</div>

## 🔥 News
- **[Dec 2026]** 🚀 Code for BioReg is released. The trained weights will be released after publication.

## Overview
Official code for **BioReg**, our method for the **PSMAReg** task of the [Learn2Reg 2026](https://learn2reg.grand-challenge.org/) challenge.

PSMAReg asks for deformable registration of a follow-up whole-body PSMA PET/CT scan to the baseline scan of the same patient. The deformation has to align the anatomy **without changing the PET tumour measurements** that clinicians read: metabolic tumour volume (MTV) and total lesion glycolysis (TLG). BioReg combines a rigid initialisation, a weighted ensemble of five SITReg networks and a label-driven test-time refinement that is switched off inside high-uptake PET foci.

<p align="center">
<img src="./docs/overview.png" alt="BioReg overview" width="100%"/>
<em><b>Fig. 1.</b> Overview of BioReg. A rigid ANTs transform initialises five SITReg networks whose displacements are averaged with fixed weights. At test time, organ labels of the fixed CT and of the warped moving CT drive a ConvexAdam residual that maximises label overlap; the residual is set to zero inside high-uptake PET foci, composed with the ensemble field and passed through a half-resolution round-trip. Blue: components aimed at accuracy; orange: components aimed at PET biomarker preservation.</em>
</p>

## 📖 Contents
- [🧠 Method](#-method)
- [🏆 Results](#-results)
- [📊 Data](#-data)
- [⛏️ Installation](#️-installation)
- [⚡ Running experiments](#-running-experiments)
- [🗂️ Repository Structure](#️-repository-structure)
- [📝 Citation](#-citation)
- [📚 Acknowledgments](#-acknowledgments)
- [📨 Contact](#-contact)
- [⚖️ License](#️-license)

## 🧠 Method

- **Resolution-matched training.** Validation fields are submitted at half resolution and upsampled ×2 by the scorer. We apply the same down- and upsampling to the predicted field inside the training loss, so each network optimises the field that is evaluated.
- **Lesion-localised volume preservation.** A penalty on |det J − 1| inside dilated PET-lesion masks during training, and *lesion freezing* at test time: the test-time correction is removed inside high-uptake PET foci.
- **Label-driven test-time refinement.** ConvexAdam optimised on predicted organ labels instead of image intensities, which avoids fitting therapy-related appearance changes as motion.
- **Held-out evaluation.** Every component is measured against the organisers' baseline on the same 15 held-out pairs, including how much folding the ensemble average introduces.

### Pipeline

**1 · Rigid initialisation.** The scanner table is removed, CT is clipped to [−300, 300] HU and downsampled by two, and ANTsPy estimates a rigid transform (Mattes mutual information). A rigid rather than an affine model is used because scaling and shearing would change lesion volumes before deformable registration begins.

**2 · SITReg ensemble.** Five SITReg networks predict a residual displacement on the rigidly aligned CT pair. They are trained with MIND-SSC similarity, the IMPACT semantic loss on TotalSegmentator features, an organ Dice term, and a diffusion regulariser that is stiffer in bone than in soft tissue.

- *Resolution-matched training*: the predicted field $u$ is replaced by $\mathcal{U}(\mathcal{D}(u))$, the scorer's ×0.5 / ×2 trilinear round-trip, before warping and computing the loss (`--halfres-aware`).
- *Lesion-localised volume preservation* (three of the five members, `--w-volpres`), with $m$ the manual PET-lesion mask of the fixed scan dilated by two voxels:

$$\mathcal{L}_{\mathrm{vp}} = \frac{\sum_x m(x)\,\big|\det\big(I+\nabla u(x)\big)-1\big|}{\sum_x m(x)}$$

**3 · Label-driven refinement with lesion freezing.** Both CTs are segmented into 117 classes by a weighted vote of two SegResNets (weights 1.5 and 1) and TotalSegmentator (weight 1). The moving labels are warped by the ensemble field, and ConvexAdam on the one-hot label maps (regularisation 0.75, grid spacing 6, search radius 5, 150 Adam iterations) gives a residual $r$. Lesion freezing sets $\tilde r = r \odot (1-\ell)$. Here $\ell$ marks fixed-PET voxels with uptake above 10, outside organs with physiological uptake or excretion, dilated by three voxels. The final transform is

$$\varphi(x) = x + \tilde r(x) + u_{\mathrm{ens}}\big(x + \tilde r(x)\big),$$

which is written out as $\mathcal{U}(\mathcal{D}(\varphi))$ on the 192 × 192 × 288 grid.

## 🏆 Results

Held-out split: 15 paired training subjects, scored with the official PSMAReg metrics (`evaluate/score.py`, built on the organisers' scoring code). Mean ± std over subjects; MTV and TLG are absolute percentage errors; %NDV is the percentage of non-diffeomorphic volume (challenge tolerance 0.005%). Per-subject values for every row are in [`results/heldout_scores.json`](results/heldout_scores.json).

### Comparison with baselines

<p align="center"><em><b>Table 1.</b> BioReg against the organisers' baseline and single and ensembled SITReg on the 15 held-out pairs.</em></p>

| Method | CT Dice ↑ | HD95 (mm) ↓ | MTV % ↓ | TLG % ↓ | %NDV ↓ |
|:---|:---:|:---:|:---:|:---:|:---:|
| Rigid only | 0.544 ± 0.054 | 10.77 ± 1.78 | 2.49 ± 4.76 | 64.6 ± 22.3 | 0.0000 |
| ConvexAdam baseline | 0.616 ± 0.032 | 8.33 ± 1.62 | 4.66 ± 4.98 | 65.0 ± 22.0 | 0.0000 |
| SITReg (single) | 0.755 ± 0.033 | 6.09 ± 1.70 | 7.47 ± 9.82 | 65.2 ± 22.5 | 0.0000 |
| SITReg ensemble | 0.741 ± 0.033 | 6.32 ± 1.65 | 2.18 ± 2.05 | 64.9 ± 22.5 | 0.0000 |
| **BioReg** | **0.771 ± 0.031** | **5.45 ± 1.71** | **1.26 ± 1.28** | 64.5 ± 22.6 | 0.0029 ± 0.0077 |

*ConvexAdam baseline*: the organisers' ANTs affine + MIND ConvexAdam with default settings. *SITReg (single)*: one network before resolution-matched training.

> [!NOTE]
> **About the TLG column.** The TLG error is about 65% for every method, rigid alignment included. In the validation scoring program, the TLG after warping sums the *unwarped* follow-up PET under the *warped* lesion mask, so any displacement of a lesion changes it, whatever happens to the lesion volume. The column therefore cannot separate the methods; MTV is the informative biomarker column on this split.

### Contribution of each component

<p align="center"><em><b>Table 2.</b> Components added in turn. Each row is a separately trained or configured system; row (2) fine-tunes the network of row (1) with the resolution-matched loss.</em></p>

| Configuration | CT Dice ↑ | MTV % ↓ | %NDV ↓ |
|:---|:---:|:---:|:---:|
| (1) Rigid + SITReg | 0.755 | 7.47 | 0.0000 |
| (2) + resolution-matched training | 0.760 | 11.07 | 0.0000 |
| (3) 5-network ensemble incl. lesion volume loss | 0.741 | 2.18 | 0.0000 |
| (4) + label-driven refinement, no freezing | 0.772 | 2.82 | 0.0004 |
| (5) + lesion freezing (**BioReg**) | **0.771** | **1.26** | 0.0029 |

<p align="center">
<img src="./docs/ablation.png" alt="CT organ Dice against MTV error" width="70%"/>
<br/>
<em><b>Fig. 3.</b> CT organ Dice (higher is better) against MTV error (lower is better) for the rigid-only and ConvexAdam baselines and configurations (1) to (5) of Table 2. Arrows follow the order in which components are added.</em>
</p>

- **Resolution-matched training** raised Dice by 0.005 but increased the MTV error from 7.5% to 11.1%: the network learns a sharper field that survives the down- and upsampling.
- **Averaging with three volume-preserving networks** reduced the MTV error to 2.2%, at a cost of 0.019 Dice against the best single network.
- **Label-driven refinement** recovered this loss and more (Dice 0.741 → 0.772, HD95 6.32 → 5.42 mm), but raised the MTV error to 2.8%.
- **Lesion freezing** lowered the MTV error to 1.3% at a cost of 0.001 Dice. It raised %NDV from 0.0004 to 0.0029 because the residual changes abruptly at the mask boundary.

### Ensemble members and their average

<p align="center"><em><b>Table 3.</b> The five ensemble members, their fixed ensemble weights and their weighted average on the held-out pairs.</em></p>

| Member (ensemble weight) | CT Dice ↑ | MTV % ↓ | %NDV ↓ |
|:---|:---:|:---:|:---:|
| L<sub>vp</sub>, weight 2 (0.30) | 0.730 | 1.71 | 0.0000 |
| L<sub>vp</sub>, weight 3, resolution-matched (0.24) | 0.729 | 1.89 | 0.0000 |
| L<sub>vp</sub>, weight 3 (0.18) | 0.722 | 1.69 | 0.0000 |
| Resolution-matched, higher Dice weight (0.14) | 0.758 | 7.92 | 0.0000 |
| Resolution-matched, incompressibility (0.14) | 0.757 | 6.15 | 0.0000 |
| **Weighted average** | 0.741 | 2.18 | 0.0000 |

A weighted average of displacement fields is not a composition of diffeomorphisms, so the ensemble does not inherit SITReg's guarantee. We measured it instead: %NDV was 0.0000 for every member and for their average on every held-out subject. The small amount of folding in the final field comes from the test-time stage. We therefore call BioReg *near-diffeomorphic*.

### Qualitative example

<p align="center">
<img src="./docs/qualitative.png" alt="Held-out subject 0071" width="100%"/>
<em><b>Fig. 2.</b> Held-out subject 0071 (coronal), BioReg output. Top: fixed and moving CT, and checkerboards of fixed/moving before and fixed/warped after registration. Bottom: Jacobian determinant of the final field, a warped grid, displacement magnitude (including the rigid component), and the baseline PET next to the warped follow-up PET.</em>
</p>

> [!WARNING]
> **Limitations.** Model selection, ensemble weights and test-time settings were chosen on the same 15 held-out subjects that are reported, so these numbers are optimistic. The label-driven step is limited by the organ segmentation: the fused labels agree with the reference labels at a Dice of about 0.89, and refining with the reference labels instead raises held-out Dice to about 0.80.

## 📊 Data

| Split | Paired subjects | Modalities | Labels |
|---|:---:|:---:|:---|
| Training (rigidly pre-aligned) | 130 | CT + PET, baseline and follow-up | CT organs (117 classes), PET lesions |
| Held-out (reported) | 15 (16 drawn, 0359 excluded) | CT + PET, baseline and follow-up | CT organs (117 classes), PET lesions |

Download the PSMAReg training data from the [challenge page](https://learn2reg.grand-challenge.org/) and extract it to `data/`:

```text
data/
├── PSMAReg_dataset.json
├── imagesTr/   PSMARegPSMA_<id>_<0000|0001>_<00|01>.nii.gz   0000 = CT, 0001 = PET; 00 = baseline, 01 = follow-up
└── labelsTr/   PSMARegPSMA_<id>_<0000|0001>_<00|01>.nii.gz   0000 = CT organs (117 classes), 0001 = PET lesions
```

Other locations can be set with `BIOREG_DATA`, `BIOREG_OUTPUTS` and `BIOREG_WEIGHTS`. The held-out split (16 paired subjects) is drawn deterministically by `bioreg.data.subject_split`. Results are reported without subject 0359, whose scans are offset by 117 mm with a truncated field of view; it fails for every method.

## ⛏️ Installation

```bash
git clone https://github.com/govindakolli/BioReg-PSMAReg.git && cd BioReg-PSMAReg
conda create -n bioreg python=3.10 -y && conda activate bioreg
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # choose your CUDA build
pip install -r requirements.txt
./setup.sh
```

`setup.sh` fetches three repositories into `third_party/`, each pinned to the commit used for the paper: [MIR](https://github.com/junyuchen245/MIR) (SITReg, ConvexAdam), [ImpactLoss](https://github.com/vboussot/ImpactLoss) (IMPACT loss), and the organisers' [Learn2Reg26_PSMA](https://github.com/JHU-MedImage-Reg/Learn2Reg26_PSMA), whose baseline provides the ANTs preprocessing and whose scoring code provides the metrics. The IMPACT feature extractor (`TS/M258.pt`) is downloaded on first use.

## ⚡ Running experiments

### Trained weights

The trained networks will be released after publication. The scripts expect them in one folder:

| File | Role |
|:---|:---|
| `sitreg_vp1_nh.pth.tar` | member: L<sub>vp</sub> weight 2 · ensemble weight 0.30 |
| `sitreg_vp3_hr.pth.tar` | member: L<sub>vp</sub> weight 3, resolution-matched · 0.24 |
| `sitreg_vp2_nh.pth.tar` | member: L<sub>vp</sub> weight 3 · 0.18 |
| `sitreg_fulldice_hr_dsc.pth.tar` | member: resolution-matched, higher Dice weight · 0.14 |
| `sitreg_s3_hr_incomp.pth.tar` | member: resolution-matched, incompressibility · 0.14 |
| `seg_xl.pth`, `seg_big.pth` | SegResNets for the organ labels (`init_filters` 48 and 32) |
| `sitreg_impact_hi.pth.tar`, `sitreg_hr.pth.tar` | single-network rows (1) and (2) of Table 2 |

### Reproducing the held-out results (Tables 1 to 3)

This needs one CUDA GPU and TotalSegmentator 2.17.0:

```bash
scripts/reproduce_heldout.sh /path/to/weights   # all BioReg rows, scores in outputs/scores.json
scripts/heldout_baselines.sh                    # rigid-only and ConvexAdam baseline rows
```

The first script runs the seven networks, the weighted ensemble, the three segmentations and their fusion, the refinement without and with lesion freezing, and scores every row. Two steps are not bit-for-bit deterministic, so a rerun can move the last digit of a score. ANTs samples voxels at random when estimating the rigid transform, and ConvexAdam's label mode runs in half precision on the GPU (repeated runs differ by a few thousandths of a voxel on average). MTV errors are most sensitive on subjects with very small lesions: in the rigid-only row, subject 0152 moves between 0% and 20% across reruns. Compare a rerun per subject against `results/heldout_scores.json`.

To score any folder of fields:

```bash
python evaluate/score.py outputs/bioreg   # add --device cpu without a GPU
```

### Training from scratch

```bash
python train/make_split.py
python train/prealign.py
scripts/train_member.sh vp1_nh "--w-volpres 2.0 --resume <sitreg_impact_hi.pth.tar>"
scripts/train_member.sh vp2_nh "--w-volpres 3.0 --resume <sitreg_impact_hi.pth.tar>"
scripts/train_member.sh vp3_hr "--w-volpres 3.0 --halfres-aware --resume <sitreg_fulldice_hr_dsc.pth.tar>"
python train/train_segmentation.py --exclude-holdout --init-filters 48 --batch 1 --lr 2e-4 --epochs 200 --out outputs/seg_xl
python train/train_segmentation.py --exclude-holdout --init-filters 32 --batch 1 --lr 3e-4 --epochs 200 --out outputs/seg_big
```

All members are fine-tuned for 8 epochs on the rigidly pre-aligned training pairs (130 subjects), starting from earlier SITReg models as shown. The `fulldice_hr_dsc` and `s3_hr_incomp` members use `--halfres-aware`, the first with a higher Dice weight and the second with `--w-incomp`. The complete command lines of the original training runs were not archived. `train_member.sh` fixes the shared settings and the commands above give the distinguishing ones, so retraining is not guaranteed to reproduce the trained weights exactly.

### Inference on a new pair

```bash
BIOREG_WEIGHTS=/path/to/weights python inference/register_pair.py \
    fixed_ct.nii.gz fixed_pet.nii.gz moving_ct.nii.gz moving_pet.nii.gz disp.nii.gz
```

The inputs are preprocessed PSMAReg volumes (192 × 192 × 288, 2.7344 × 2.7344 × 3.27 mm). The output is a float32 `3 × 192 × 192 × 288` voxel displacement, moving → fixed, in the challenge's SpatialTransformer convention. To fit the challenge's time budget, this pipeline labels the CTs with SegResNet-xl alone, and it builds the freezing mask from the PET threshold without excluding physiological organs.

### Docker

The test-phase container runs the same script:

```bash
docker/prepare_context.sh /path/to/weights   # code, MIR and the six weight files -> docker/build/
docker build -t bioreg docker/build
docker run --gpus all --network=none -v $PWD/in:/app/input:ro -v $PWD/out:/app/output bioreg \
    /app/input/fixed_ct.nii.gz /app/input/fixed_pet.nii.gz /app/input/moving_ct.nii.gz /app/input/moving_pet.nii.gz /app/output/disp.nii.gz
```

## 🗂️ Repository Structure

```text
BioReg-PSMAReg/
├── bioreg/                       # shared library code
│   ├── paths.py                  # data, output, weight and third-party locations
│   ├── data.py                   # CT normalisation, stiffness map, held-out split, datasets
│   ├── rigid.py                  # ANTs rigid initialisation, field warping and composition
│   ├── sitreg.py                 # SITReg network for the PSMAReg grid
│   ├── losses.py                 # MIND-SSC, IMPACT, organ Dice, stiffness diffusion, L_vp, incompressibility
│   └── metrics.py                # official PSMAReg metrics for the held-out pairs
├── train/
│   ├── make_split.py             # 16 held-out pairs -> outputs/holdout16.json
│   ├── prealign.py               # rigidly pre-aligned training pairs (cache)
│   ├── train_sitreg.py           # one SITReg ensemble member
│   └── train_segmentation.py     # SegResNet organ segmentation
├── inference/
│   ├── sitreg_cascade.py         # rigid -> SITReg with one network
│   ├── ensemble.py               # weighted average of the member fields
│   ├── segment.py                # organ labels from a SegResNet
│   ├── fuse_labels.py            # weighted vote of label maps
│   ├── refine.py                 # label-driven refinement with lesion freezing
│   ├── register_pair.py          # the whole pipeline for one pair (container entry point)
│   └── members.json              # ensemble members and weights
├── evaluate/
│   └── score.py                  # score fields on the held-out pairs
├── scripts/
│   ├── reproduce_heldout.sh      # all BioReg rows of Tables 1–3
│   ├── heldout_baselines.sh      # rigid-only and ConvexAdam rows of Table 1
│   └── train_member.sh           # train and evaluate one ensemble member
├── results/heldout_scores.json   # per-subject scores behind Tables 1–3
├── docker/                       # inference container
├── docs/                         # README figures
└── setup.sh                      # fetches the third-party code into third_party/
```

## 📝 Citation

If you find BioReg useful in your research, please cite the repository. The entry will be updated once the paper is published.

```bibtex
@misc{kolli2026bioreg,
  title        = {BioReg: Biomarker-Preserving Registration of Whole-Body PSMA PET/CT},
  author       = {Kolli, Govinda and Dukre, Adinath Madhavrao and Razzak, Imran},
  year         = {2026},
  howpublished = {\url{https://github.com/govindakolli/BioReg-PSMAReg}}
}
```

## 📚 Acknowledgments

The ANTs preprocessing, the ConvexAdam baseline and the scoring code come from the organisers' repository [JHU-MedImage-Reg/Learn2Reg26_PSMA](https://github.com/JHU-MedImage-Reg/Learn2Reg26_PSMA), fetched by `setup.sh`. BioReg builds on [MIR](https://github.com/junyuchen245/MIR) (SITReg, ConvexAdam), [IMPACT](https://github.com/vboussot/ImpactLoss), [MONAI](https://monai.io/), [ANTsPy](https://github.com/ANTsX/ANTsPy) and [TotalSegmentator](https://github.com/wasserth/TotalSegmentator); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). We thank their authors for sharing their code. The PSMAReg data were adapted by the organisers from the autoPET PSMA PET/CT dataset (Jeblick et al., *Scientific Data* 2026; TCIA, [doi:10.7937/r7ep-3x37](https://doi.org/10.7937/r7ep-3x37)).

## 📨 Contact
For questions or collaboration, please open an [issue](https://github.com/govindakolli/BioReg-PSMAReg/issues) or reach out to [Govinda Kolli](https://github.com/govindakolli) or [Adinath Madhavrao Dukre](https://github.com/adinathdukre).

## ⚖️ License

BioReg is released under the [Apache License 2.0](LICENSE). Third-party code keeps its own license (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

> [!IMPORTANT]
> BioReg is intended for research only. It is not approved for clinical use and must not inform any diagnostic or treatment decision.
