# InsectNet lineage

This repository contains only the **InsectNet** Perch 2 model family.

- Representation: frozen Google Perch 2, 1,536 dimensions.
- Audio contract into Perch: five-second, 32 kHz, mono windows.
- Field role: review selection only; model assertions require human review.
- BirdNET relationship: separate classifier and evidence lane; not the feature source.
- Active public release: `insectnet-research-0.4.0-perch2` (selected spring candidate, threshold 0.85; **not deployed**; bundle `insectnet-dev3-field-probe`).
- Historical releases: `insectnet-research-0.3.0-perch2` (dev2, threshold 0.9995) and `insectnet-research-0.2.0-perch2` preserved in git tags/history.

## Distinct old InsectNet

The preserved [`vortexpjeff/insectnet-legacy`](https://github.com/vortexpjeff/insectnet-legacy) v0.1 model consumes BirdNET logits. It is a separate Git repository and model lineage. Its name does not make it the embedding source for this InsectNet head.
