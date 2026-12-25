---
license: cc-by-nc-sa-4.0
pipeline_tag: audio-classification
tags:
  - audio-classification
  - bioacoustics
  - perch
  - insects
  - orthoptera
  - cicadas
  - edge-ai
  - research
  - non-commercial
---

# InsectNet Research 0.4.0 — Perch 2

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25640404.svg)](https://doi.org/10.5281/zenodo.25640404)

A provenance-locked binary `insect_present` specialist head over frozen 1,536-dimensional Google Perch 2 embeddings.

> **Status: public noncommercial research artifact; selected spring field candidate with review threshold 0.85 locked in the bundle; NOT deployed.** The live listener is unchanged and this bundle is not installed. This is not a species classifier, a calibrated probability model, or evidence of ecological occurrence without human review. The prior `insectnet-research-0.3.0-perch2` release remains a historical artifact.

This repository contains only the InsectNet Perch 2 family. The preserved BirdNET-logit InsectNet v0.1 model is a distinct project at [vortexpjeff/insectnet-legacy](https://github.com/vortexpjeff/insectnet-legacy) and is not an ancestor bundle, embedding source, or runtime dependency of this model. This release publishes the exact safe JSON/NPZ candidate bundle with threshold 0.85, sanitized training/evaluation summaries, a dataset-level citation ledger, and checksums. It contains no source audio, coordinates, private observation locations, uploader identities, credentials, private paths, or pickled model objects.

## Release identity

```text
Public release:           insectnet-research-0.4.0-perch2
Internal candidate:       InsectNet 0.4.0 Candidate E
Runtime slug:             insectnet-dev3-field-probe
Bundle ID:                c83642d342cc7f8993172c0a24067601e653bb4b92c1a209cf1b569e5440dfa0
Selected threshold:       0.85
Source joblib SHA-256:    5a514be04f74d4264b4a6d011a62a60bb45def6a2e31a2ac253b44a7535e6bf3
Manifest JSONL SHA-256:   a80ca57b023b0a8b56006d90dbaca0c9343729322ca593e4d1211ffe24483462
Prior release:            insectnet-research-0.3.0-perch2 (historical)
Deployment status:        NOT deployed; live listener unchanged
```

The weights are the frozen Perch 2 linear head from Candidate E, re-sealed with the selected 0.85 event threshold. No pickle or joblib loader is required. The exact row-level private training manifest is retained privately; its SHA-256 is recorded above and in the bundle metadata.

## Inference contract

| Field | Value |
|---|---|
| Input audio to Perch | 5 seconds, 32 kHz, mono, float32 |
| Input to InsectNet | one 1,536-dimensional Perch 2 embedding |
| Output | uncalibrated ranking score for `insect_present` |
| Selected review threshold | `0.85` |
| Serialization | checked JSON metadata plus NPZ numeric arrays (`allow_pickle=False`) |
| Perch model-tree SHA-256 | `3fb2d54b3e34534f1130052b25737e54bbb5ebfd340ec040d4510772b64c81ff` |

The Perch weights are not included. This specialist head cannot score raw waveforms by itself. Threshold 0.85 was selected from local OOF and open-lane threshold sweeps, not calibrated on a prospective field block.

## Training sources

This release fits **11,775 training windows**: **4,139 positive** and **7,636 negative**. It adds local confirmed open positive/negative rows and selected open negatives to the public 0.3.0 base.

| Source lane | Rows fitted | Positive | Negative | Rights lane |
|---|---:|---:|---:|---|
| ESC-50 | 1409 | 0 | 1409 | `research_noncommercial` |
| InsectSet459 | 1441 | 1441 | 0 | `core_releasable` |
| Oxfordshire PAM | 1656 | 1033 | 623 | `core_releasable` |
| Ross-308 broiler | 150 | 0 | 150 | `core_releasable` |
| iNaturalist domestic cat | 18 | 0 | 18 | `core_releasable` |
| iNaturalist domestic chicken | 29 | 0 | 29 | `core_releasable` |
| Global iNaturalist Insecta (2026-12-25) | 239 | 239 | 0 | `core_releasable` |
| SmartEars poultry | 2028 | 0 | 2028 | `core_releasable` |
| Laying-hen control | 96 | 0 | 96 | `core_releasable` |
| Poultry-health | 79 | 0 | 79 | `core_releasable` |
| Zenodo 14636641 other-animal | 199 | 0 | 199 | `public_cc_by_auxiliary` |
| Private local insect-positive | 1426 | 1426 | 0 | `private_local_research` |
| Private local frog-only negative | 852 | 0 | 852 | `private_local_research` |
| Private local chicken negative | 1055 | 0 | 1055 | `private_local_research` |
| Private local other-animal negative | 962 | 0 | 962 | `private_local_research` |
| Private local no-other-head negative | 136 | 0 | 136 | `private_local_research` |
| **Total** | **11,775** | **4,139** | **7,636** | |

Local rows use human-confirmed archive curation decisions; local positives are concentrated Jul–Oct 2026 and local frog-only/chicken/other-animal/no-other-head negatives provide field-domain hard negatives. Public negative lanes carry source-taxon, site-annotation, controlled-recording, or weak-absence authorities rather than expert insect-absence truth. Source-family/group balancing is used; local date-grouped OOF is reported below, and no local audio or exact local manifest rows are redistributed.

## Research evidence at selected threshold 0.85

### Local date-grouped out-of-fold benchmark (4,431 confirmed windows; 5 folds)

Local OOF average precision **0.9123** / ROC-AUC **0.9517**.

| Threshold | Precision | Recall | F1 | FPR | FP / FN |
|---:|---:|---:|---:|---:|---:|
| 0.60 | 0.884 | 0.811 | 0.846 | 5.06% | 152 / 270 |
| 0.70 | 0.909 | 0.760 | 0.828 | 3.63% | 109 / 342 |
| 0.80 | 0.927 | 0.691 | 0.792 | 2.60% | 78 / 440 |
| 0.85 | 0.942 | 0.628 | 0.754 | 1.83% | 55 / 530 |
| 0.90 | 0.953 | 0.527 | 0.678 | 1.23% | 37 / 675 |
| 0.95 | 0.977 | 0.362 | 0.528 | 0.40% | 12 / 910 |

Local category performance at 0.85:

| Local category | n | Metric @0.85 |
|---|---:|---|
| Insect only | 494 | recall 89.3% |
| Insect + frog | 709 | recall 58.1% |
| Insect + chicken | 162 | recall 14.2% |
| Insect + other overlap | 61 | recall 32.8% |
| Frog-only negative | 820 | FPR 4.5% |
| Chicken-present negative | 1055 | FPR 0.6% |
| Other-animal negative | 962 | FPR 0.3% |
| No-other-head negative | 136 | FPR 6.6% |

For context, the public 0.3.0 bundle scored local AP **0.821** with recall **0.372** at its old 0.9995 field threshold; 0.4.0 improves local AP and overlap recall. Thresholds are not directly comparable across retrained models because probability calibration changed.

### Open and held-out challenge lanes at 0.85

| Lane | Result @0.85 |
|---|---:|
| InsectSet459 validation recall (419) | 89.5% |
| InsectSet459 test recall (236) | 83.9% |
| Oxfordshire locked test (591; 481 positive) | precision 99.7%, recall 61.1%, FPR 0.9% |
| iNaturalist Insecta held-out validation recall (60 clips / 30 species) | 86.7% |
| SmartEars validation/test FPR | 2.1% / 0.6% |
| Ross-308 validation/test FPR | 0.0% / 0.0% |
| iNaturalist cat test FPR | 3.8% |

These are aggregate benchmark/challenge diagnostics, not prevalence-adjusted field precision, abundance, species identity, or performance at a new recorder or site. Local positives include overlapping frog/chicken contexts; their confirmation is human review, not expert species truth.

## What this model is

- A binary review-routing head for whether an exact five-second window contains audible insect sound.
- A frozen Perch 2 specialist trained with public insect/frog/Oxfordshire positives, expanded open animal negatives, and local confirmed positives plus frog/chicken/other hard negatives.
- The selected InsectNet 0.4.0 spring candidate; it is **not deployed**.

## What it is not

- Not a calibrated probability or prevalence-adjusted detector.
- Not evidence of insect presence, absence, abundance, species identity, or ecological occurrence without human review.
- Not validated across seasons, recorders, sites, or spring field conditions; the selected threshold is provisional.
- Not a public release of local audio, coordinates, private manifests, or the source joblib.

## Known limits and caveats

- **Local labels are candidate-enriched:** the local archive rows are human-confirmed curation decisions from a review queue, not a random field sample; local OOF is date-grouped but not a prospective block.
- **Seasonal distribution:** local positives occur Jul–Oct 2026; Nov/Dec contain no positive windows; spring/future generalization is unverified.
- **No prospective field validation:** 0.85 is selected from frozen local/OOF and open-lane sweeps; monitor fresh field reviews before promotion.
- **Overlap performance remains unequal:** at 0.85 local insect+frog recall is 58.1% and insect+chicken recall is 14.2%, while insect-only recall is 89.3%.
- **Open lanes:** InsectSet459 validation/test are positive-only recall lanes (0.895 / 0.839 at 0.85); open non-insect lanes retain residual false positives (SmartEars validation/test 2.1% / 0.6%).
- **Species overlap in global iNat tranche:** 72 of 150 species names overlap InsectSet459 with different recordings; it is not an independently species-disjoint superset.
- Perch 2 weights are an external dependency and are not redistributed.
- The live listener is unchanged and this bundle is not installed.

## Load the checked bundle

```python
import numpy as np

w = np.load("bundle/weights.npz", allow_pickle=False)
z = (embedding.astype(np.float64) - w["scaler_mean"]) / w["scaler_scale"]
logit = float(w["coef"][0] @ z + w["intercept"][0])
score = 1.0 / (1.0 + np.exp(-np.clip(logit, -60, 60)))
assert score >= 0.85  # selected review threshold; score is uncalibrated
```

The input must be one finite, 1,536-dimensional Perch 2 embedding. Do not feed raw audio or BirdNET logits directly into this head.

## Verify the package

```bash
sha256sum --check SHA256SUMS
cd bundle && sha256sum --check SHA256SUMS
```

Load `bundle/weights.npz` only with `allow_pickle=False`. The root inventory covers every public payload file except itself, including the nested bundle inventory.

## Included files

- `bundle/model.json` — checked model metadata and inference contract (`event_threshold`: 0.85)
- `bundle/weights.npz` — numeric arrays; load with `allow_pickle=False`
- `bundle/SHA256SUMS` — bundle-member checksums
- `release/training-summary.json` — sanitized training counts, source roles, rights lanes, and caveats
- `release/evaluation-summary.json` — local OOF and open-lane evidence at 0.85
- `release/dataset-citations.json` — dataset-level citation and license ledger
- `release/release-manifest.json` — release identity, custody, and previous-release boundary
- `SHA256SUMS` — complete public payload inventory

## Rights and provenance

This release is distributed under **CC BY-NC-SA 4.0** for noncommercial research because ESC-50-derived material contributed to fitting. It is subject to all upstream terms.

| Component | License / boundary |
|---|---|
| This model release | CC BY-NC-SA 4.0 |
| ESC-50-derived material | CC BY-NC 3.0; research/noncommercial lane |
| InsectSet459 | CC BY 4.0; source items CC0–CC BY |
| Oxfordshire PAM | CC BY 4.0 |
| SmartEars / Poultry-health | CC BY 4.0 |
| Ross-308 | CC BY 4.0; attribution Aleix Ibars Minguella and Enric Bonay Giner |
| Laying-hen control | CC BY 4.0 |
| Zenodo 14636641 | CC BY 4.0 |
| iNaturalist media | per-observation CC0 or CC BY only; no blanket dataset license |
| Private local collection | private local research material; location withheld; no audio or exact manifests redistributed |
| Perch 2 weights | not included; see upstream terms |

No source audio is redistributed. No coordinates, private paths, uploader identities, or private observation locations are included.

## Dataset citations

1. Piczak, K. J. (2015). ESC: Dataset for Environmental Sound Classification. In Proceedings of the 23rd ACM International Conference on Multimedia (pp. 1015–1018). ACM. https://doi.org/10.1145/2733373.2806390 License: CC BY-NC 3.0.
2. Faiß, M., & Stowell, D. (2026). InsectSet459: A large dataset for automatic acoustic identification of insects (Orthoptera and Cicadidae) (Version 1.1) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.18554693 License: CC BY 4.0; source items CC0–CC BY.
3. Isupova, O., Browning, E., Kuzin, D., Mills, T., & Reece, S. (2026). Orthoptera Passive Acoustic Monitoring Dataset: Unlabelled and Active-Learning-Labelled UK Field Recordings [Data set]. Zenodo. https://doi.org/10.5281/zenodo.20625750 License: CC BY 4.0.
4. Ibars Minguella, A., & Bonay Giner, E. (2026). Vocalization Audio Dataset of Ross-308 Broiler Chickens [Data set]. CORA. https://doi.org/10.34810/DATA3437 License: CC BY 4.0. Attribution: Aleix Ibars Minguella and Enric Bonay Giner, as listed in the CORA record..
5. iNaturalist contributors (2026). Observation sound media accessed through the iNaturalist API; snapshot 2026-07-15, domestic cat. Per-observation licenses CC0 or CC BY only. License: Per-observation CC0 or CC BY; no blanket dataset license.
6. iNaturalist contributors (2026). Observation sound media accessed through the iNaturalist API; snapshot 2026-07-15, domestic chicken. Per-observation licenses CC0 or CC BY only. License: Per-observation CC0 or CC BY; no blanket dataset license.
7. iNaturalist contributors (2026). Research-grade Insecta observation sound media accessed through the iNaturalist API; global species-balanced tranche snapshot 2026-12-25. Per-observation licenses CC0 or CC BY only; per-record attribution retained in the private acquisition ledger. License: Per-observation CC0 or CC BY; no blanket dataset license.
8. Huang, J. (2025). SmartEars: A Practical Framework for Poultry Respiratory Monitoring via Spectrogram-Based Audio Classification and AI-Assisted Labeling (Version 2) [Data set]. Mendeley Data. https://doi.org/10.17632/dy6gtvt4mk.2 License: CC BY 4.0.
9. Neethirajan, S. (2023). Vocalization Patterns in Laying Hens - An Analysis of Stress-Induced Audio Responses [Data set]. Zenodo. https://doi.org/10.5281/zenodo.10433023 License: CC BY 4.0.
10. Aworinde, H., Adebayo, S., Akinwunmi, A., Alabi, O., Ayandiji, A., Oke, O., Oyebamiji, A., Adeyemo, A., Sakpere, A., & Echetama, K. (2023). Poultry Vocalization Signal Dataset for Early Disease Detection (Version 1) [Data set]. Mendeley Data. https://doi.org/10.17632/zp4nf2dxbh.1 License: CC BY 4.0.
11. Lefèvre, R. A., Sypherd, C. C.-R., & Mandel-Briefer, É. F. (2025). Machine Learning Algorithms Can Predict Emotional Valence Across Ungulate Vocalizations [Data set]. Zenodo. https://doi.org/10.5281/zenodo.14636641 License: CC BY 4.0.
12. The Vortex Project (2026). Private local acoustic research collection; location withheld. Human-confirmed local acoustic curation decisions; audio and exact local manifests are not redistributed. License: Private local research material; no redistribution.
13. van Merriënboer, B., Dumoulin, V., Hamer, J., Harrell, L., Burns, A., & Denton, T. (2025). Perch 2.0: The Bittern Lesson for Bioacoustics. arXiv:2508.04665. https://arxiv.org/abs/2508.04665 License: Not redistributed; see upstream Google Research model terms.

Machine-readable roles, rights lanes, DOIs, and row counts are in `release/dataset-citations.json`.

## Suggested citation

**Concept DOI:** [10.5281/zenodo.25640404](https://doi.org/10.5281/zenodo.25640404)  
**Version DOI:** [10.5281/zenodo.25640405](https://doi.org/10.5281/zenodo.25640405)  
**Zenodo record:** <https://zenodo.org/record/25640405>

The Vortex Project (2026). *InsectNet Research 0.4.0 — Perch 2: selected spring insect-presence specialist, threshold 0.85, not deployed* [Model]. Hugging Face. https://huggingface.co/TheVortexProject/insectnet-research-0.4.0-perch2

## Source

- Model release, runtime code, and tests: https://github.com/vortexpjeff/insectnet
- Public model mirror: https://huggingface.co/TheVortexProject/insectnet-research-0.4.0-perch2
- Prior historical Perch 2 release: https://huggingface.co/TheVortexProject/insectnet-research-0.3.0-perch2
- Legacy BirdNET-logit model: https://github.com/vortexpjeff/insectnet-legacy

The raw field archive, review ledger, sensor configuration, private exact manifests, and deployment configuration are intentionally not published.
