# Reproducibility and artifact handover

## Kaggle inputs

The final notebook was verified with three existing Kaggle Inputs:

1. Dataset_final_12week — the extracted AI_Image_Detection_Evidence_Light.zip or the ZIP itself. Its evidence index verifies exact artifacts.
2. w5_report — Week 5 frozen checkpoint dataset (archived ResNet-18 and locked CLIP/DINOv2 classifiers).
3. w9_w8 output — Week 8/9 output archives containing the control/crop weights and final web configuration.

Use equivalent owner-authorized datasets if names differ. The project owner can share the original light evidence ZIP and checkpoints separately. They are not duplicated in this source repository.

Import notebooks/AI_Image_Detection_Full_12_Weeks.ipynb in a new Kaggle notebook. Run All executes the 16 active verification steps; 130 archived research code cells are deliberately disabled. If the evidence folder cannot be discovered, set INPUT_ROOT in the first setup cell to the exact path containing project_evidence_index.json (or the evidence ZIP). The setup resolves checkpoints by SHA-256, not filename alone. If RUN_WEB_SMOKE is disabled, the output explicitly reports skipped live inference.

The default audit is not full retraining. Training requires the original raw datasets, exact revisions, compatible preprocessing and pretrained encoders, with separate working directories. Historical runtimes are recorded values. Model selection was completed before external evaluation.

## Local web checkpoint

Use final_model.pt from week9_web_final.zip. Alternatively use the exact cnn_resnet18_week4.pt from the Week 5 archive and name the verified copy final_model.pt.

Expected SHA-256:

bcabd6e5e45fce50bad37ce23b21575163e41bab29a6cd170fc8c06c9d645d9a

Verify in PowerShell from the repository root:

    Get-FileHash .\web\final_model.pt -Algorithm SHA256

Run:

    cd web
    python -m pip install -r requirements.txt
    python run_web.py

Open http://127.0.0.1:8000. If the port is occupied, run python run_web.py --port 8001 and use http://127.0.0.1:8001.

The loader checks the frozen model and exact checkpoint fingerprint. Original demo photographs are not included in this source package; use authorized samples for local demonstration.

## Results and reporting

The results folder contains Week 12 verified aggregate tables, logs and experiment protocols. The final XeLaTeX report, slides, model files and video should be submitted or shared separately as directed by the supervisor. Individual contribution statements should be confirmed by the members.
