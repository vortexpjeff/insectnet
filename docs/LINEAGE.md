# InsectNet Perch 2 lineage

This repository contains only the **InsectNet Perch 2** model family.

- Representation: frozen Google Perch 2, 1,536 dimensions.
- Audio contract into Perch: five-second, 32 kHz, mono windows.
- Field role: review selection only; model assertions require human review.
- BirdNET relationship: separate classifier and evidence lane; not the feature source.
- Active release: `insectnet-research-0.3.0-perch2`.
- Historical releases: `insectnet-research-0.2.0-perch2`.

## Distinct old InsectNet

The preserved [`vortexpjeff/insectnet`](https://github.com/vortexpjeff/insectnet) v0.1 model consumes BirdNET logits. It is a separate Git repository and model lineage. Its name does not make it the embedding source for this Perch 2 head.
