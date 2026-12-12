# CricketVision — Live Demonstration Script

1. **Launch:** Run `python -m streamlit run app.py --server.port 8503` from `cricket_face_id/`.
2. **Live Analysis (Known Player):** Select a bundled test photo (e.g. `Test: Rohit Sharma`) to show YuNet bounding box, SFace similarity bar, top-3 matches, and threshold gap.
3. **Unknown Rejection:** Select `Unknown sample (unknown_person.jpg)` to show how CricketVision rejects an out-of-gallery face (`< 0.363`) and explains why.
4. **Similarity Explorer:** Open **Similarity Explorer** to compare the uploaded face crop side-by-side with the top-3 candidate reference crops, plus the 3D PCA embedding space and 5-player radar chart.
5. **Player Gallery & Dataset Lab:** Show the 3D flip cards in **Player Gallery**, then open **Dataset Lab** to show validation status (SHA-256 + dHash) and class balance.
6. **Condition Testing & Failure Analysis:** Open **Evaluation & Conditions** and click **Run Condition Experiments**, then open **Failure Analysis** to show SQLite failure logging.
