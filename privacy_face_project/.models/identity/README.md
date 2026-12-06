# Identity model artifacts

Copied from the local project's `.models/identity/` directory.

- `artifacts/identity_model/model.joblib`: trained identity classifier.
- `artifacts/identity_model/threshold.json`: cosine verification threshold and calibration statistics.
- `models/buffalo_l/*.onnx`: five InsightFace buffalo_l model files.
- `FILES.sha256`: SHA-256 checksums of the seven original model files.

The ONNX files and classifier are stored with Git LFS. After cloning the repository:

```powershell
git lfs install
git lfs pull
```

Uploading these artifacts does not change the application's selected identity
backend. The current GitHub application still defaults to DeepFace ArcFace;
the local project's trained InsightFace classifier requires its corresponding
inference code and dependencies.
