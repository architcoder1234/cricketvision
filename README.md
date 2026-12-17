# Cricket Face Identification (CricketVision)

I built this to identify five Indian cricket players (Virat Kohli, Rohit Sharma, MS Dhoni, Jasprit Bumrah, and Hardik Pandya) from photos or a webcam feed using OpenCV on my laptop CPU. It does not train a deep neural network from scratch. Instead, it uses pretrained YuNet for face detection and SFace for 128-D face embeddings, then matches each face using cosine similarity.

## What is inside

- Live Analysis & Top-3 Confidence Chart: upload a JPG/PNG, pick from a bundled test dropdown, or use Quick-Pick test buttons to see bounding boxes, similarity bars, a top-3 candidate chart against the threshold, borderline warnings, and a 3D gallery PCA cluster preview.
- Live Webcam: uses `cv2.VideoCapture(0)` for real-time camera frames (plus a browser Camera Snapshot fallback if no webcam is connected).
- Similarity Explorer & Player Gallery: compares your detected face crop side-by-side with the top-3 candidate references, plus a 3D PCA embedding scatter plot, 5-player radar chart, and 3D tilt-on-hover player cards.

![CricketVision Live Analysis](reports/cricketvision_ui.png)

![CricketVision Similarity Explorer](reports/cricketvision_explorer.png)
- Dataset Lab & Validation: checks manifest provenance, unreadable files, SHA-256 duplicates, `dHash` near-duplicates, and image resolution/sharpness.
- Evaluation, Condition Testing & Failure Analysis: runs held-out tests, charts per-player precision/recall/F1, tests brightness, `+15°` rotation, blur, and resolution drops, and logs failure cases to SQLite.

## Things that didn't work on the first try

1. Calling `st.dataframe()` crashed with `ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.4` because OpenCV needs `numpy==1.26.4` here. I switched the summary tables to Markdown tables and Plotly charts so the app runs cleanly without upgrading NumPy.
2. Virat Kohli's held-out photo only scored `0.391` against the `0.363` threshold, which made me realize how sensitive a 1-photo gallery is to angle and expression changes. That's why I added borderline warnings and the Condition Testing + Failure Analysis pages.

## How to run

### Local setup

The dataset and ONNX model binaries are excluded from Git. From the repository root:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python download_models.py
python download_commons_dataset.py
streamlit run app.py
```

`download_commons_dataset.py` fetches the licensed starter images and writes their provenance
to `dataset_manifest.csv`. If you provide your own images instead, put them under
`dataset/<player_id>/`, add one manifest row per image, and keep both `train` and `test`
splits for each player. The checked-in manifest also references
`dataset/jasprit_bumrah/bumrah_pandya_site.jpg`, which is not part of the starter downloader;
provide that image yourself or remove its manifest row if you are not using it. Run
`python validate_dataset.py` before starting the app.

### Render deployment

The root `render.yaml` configures a Python 3.11.11 web service, installs `requirements.txt`,
downloads and verifies both ONNX models during the build, and starts Streamlit on Render's
`$PORT`. The dataset is not downloaded during deployment; without it, the app starts but
cannot identify players. To enable recognition on Render, include the licensed dataset and
matching manifest in the deployed source. Render's local filesystem is ephemeral on the free
plan, so failure-analysis entries in SQLite are not durable across instance replacement.

The OpenCV webcam uses a camera attached to the server and is not available on Render.
Use **Camera Snapshot** in a browser or upload an image instead.

Run validation, evaluation, and tests:

```bash
python validate_dataset.py
python evaluate_model.py --output reports/face_id_evaluation.csv
python -m unittest discover -s . -p "test_*.py" -v
```

<!-- Legacy Windows-only commands retained below for existing project environments. -->

```powershell
cd cricketvision
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py --server.port 8503
```

## Author
**Archit Srivastava** · GitHub: [architcoder1234](https://github.com/architcoder1234)
