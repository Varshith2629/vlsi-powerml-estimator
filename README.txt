═══════════════════════════════════════════════════
  VLSI PowerML — Complete Setup Instructions
═══════════════════════════════════════════════════

FOLDER STRUCTURE (put all files in one folder):
  vlsi_app/
  ├── app.py                    ← Flask server
  ├── train_model.py            ← Train & save model
  ├── requirements.txt          ← Python packages
  ├── power consumption of ISCAS89 benchmark circuits.csv   ← YOUR DATASET
  ├── models/
  │   └── power_model.pkl       ← auto-created after training
  └── templates/
      └── index.html            ← 3D website

──────────────────────────────────────
STEP 1 — Install Python packages
──────────────────────────────────────
  pip install -r requirements.txt

──────────────────────────────────────
STEP 2 — Train the model (run ONCE)
──────────────────────────────────────
  python train_model.py

  Output will show:
    LOOCV R²  : 0.8800
    LOOCV MAE : 0.0640 mW
    Model saved to: models/power_model.pkl

──────────────────────────────────────
STEP 3 — Start the Flask server
──────────────────────────────────────
  python app.py

  Output will show:
    Model loaded | R2=0.88 | MAE=0.064 mW
    Open: http://localhost:5000

──────────────────────────────────────
STEP 4 — Open in your browser
──────────────────────────────────────
  http://localhost:5000

  You will see the 3D website with:
  ✅ Green "MODEL READY" indicator in nav bar
  ✅ Real R² and circuit count in stats
  ✅ Predictor calls your actual GradientBoosting model
  ✅ EDA charts show real LOOCV actual vs predicted

═══════════════════════════════════════════════════
