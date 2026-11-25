# Third-party components and model provenance

This local prototype uses the following third-party projects and data sources.
Keep this file with the submitted source archive and cite the corresponding
papers in the final report.

## GANonymization

- Repository: https://github.com/hcmlab/GANonymization
- Paper: Hellmann et al., "GANonymization: A GAN-based Face Anonymization
  Framework for Preserving Emotional Expressions", ACM TOMM, 2024.
- DOI: https://doi.org/10.1145/3641107
- License: MIT.
- Local code: `vendor/GANonymization`.
- Local checkpoint: `.models/GANonymization/GANonymization_25.ckpt`.
- Checkpoint source: the official 25-epoch model linked by the repository.
- Role: high-fidelity landmark-to-face anonymization backend.

## DeepFace and model weights

- Repository: https://github.com/serengil/deepface
- Version used: 0.0.103.
- License: MIT.
- Role: ArcFace identity embeddings and seven-class facial expression inference.
- Local model cache: `.models/deepface/.deepface/weights`.

## OpenCV

- Version used: 4.10.0.84.
- License: Apache-2.0.
- Role: Unicode-safe image I/O, lightweight face detection and anonymization
  baselines.

## Dataset links for the course project

These datasets are not redistributed with this prototype.

- CelebAMask-HQ: https://github.com/switchablenorms/CelebAMask-HQ
  Non-commercial research use only; identity and attribute labels require a
  request to the CelebA team.
- FER-2013:
  https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data
- Pins Face Recognition:
  https://www.kaggle.com/datasets/hereisburak/pins-face-recognition

The sample image provenance is documented in `assets/ATTRIBUTION.md`.

## GenAI disclosure starter

Generative AI tools were used to assist with local environment setup, code
generation, debugging and documentation. The team should revise this statement
to accurately list every tool and prompt scope actually used, and state which
parts of the implementation and analysis were independently verified.
