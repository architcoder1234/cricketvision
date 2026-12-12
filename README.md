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

```powershell
cd cricket_face_id
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py --server.port 8503
```

Run validation, evaluation, and tests:

```powershell
.\.venv\Scripts\python.exe validate_dataset.py
.\.venv\Scripts\python.exe evaluate_model.py --output reports/face_id_evaluation.csv
.\.venv\Scripts\python.exe -m unittest discover -s . -p "test_*.py" -v
```

## Author
**Archit Srivastava** · GitHub: [architcoder1234](https://github.com/architcoder1234)
