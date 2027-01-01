# AI-Generated Image Detection: Generalization and Robustness Analysis

USTH — ICT Group Project | Weeks 1–12

https://www.kaggle.com/code/dungnt28/ai-image-detection-final-ver

The project compares three binary image detectors (real photograph vs fully AI-generated image): fine-tuned ResNet-18, frozen CLIP ViT-B/32 with logistic regression, and frozen DINOv2 ViT-S/14 with logistic regression. It studies generator holdout, preprocessing sensitivity, controlled training interventions and cross-dataset generalization. A local web demo uses the frozen ResNet-18 checkpoint.

## Key findings

| Frozen baseline | CommunityForensics internal test (600) | Tiny-GenImage development (1,000) | WildFake external test (1,000) |
| --- | ---: | ---: | ---: |
| ResNet-18 | 99.83% | 50.10% | 49.90% |
| CLIP | 99.50% | 50.20% | 50.40% |
| DINOv2 | 98.67% | 50.50% | 49.90% |

These are recorded accuracy values on different cohorts. The internal test has a strong resolution confound (all real originals are 1024×1024; all AI originals are 512×512). A width-only rule achieves 100% on that test. External results show limited generalization. Neither crop training nor the controlled multi-source study met its predefined success criteria.

![Cross-dataset baseline comparison](results/week12_cross_dataset.png)

## Repository structure

| Path | Purpose |
| --- | --- |
| notebooks/AI_Image_Detection_Full_12_Weeks.ipynb | Final notebook with archived research cells and 16 active verification steps |
| notebooks/AI_Image_Detection_Final.ipynb | Lightweight verification-only entry point |
| scripts/ | Standalone verification, manifest-building and evaluation source |
| web/ | Local upload, model inference, health and prediction APIs |
| results/ | Verified aggregate tables, evaluation protocols, cross-dataset plot and logs |
| docs/REPRODUCIBILITY.md | Kaggle inputs and local web instructions |

## Kaggle verification

1. Import either notebook.
2. Attach the owner's evidence dataset (AI_Image_Detection_Evidence_Light.zip or extracted contents), frozen Week 5 checkpoint dataset and Week 8/9 checkpoint dataset. See [reproducibility guide](docs/REPRODUCIBILITY.md).
3. Run All. The audit checks artifacts, recomputes historical prediction metrics and performs live demo inference if enabled.
4. Download week12_verified_outputs.zip.

The raw datasets, large model checkpoints, original photographs and bundled third-party source are held separately in authorized project inputs. The repository alone is not a self-contained training package. If these private inputs are unavailable, ask the project owner for access.

## Local web demo

Place the original verified final_model.pt in web/ (from the Week 9 web archive or matching frozen Week 4/5 CNN checkpoint). From the repository root run:

    cd web
    python -m pip install -r requirements.txt
    python run_web.py

Open http://127.0.0.1:8000. The model uses threshold 0.50, CPU inference, and checks the checkpoint hash before serving. Its score is not proof of image provenance.

## Recorded verification

Week 12 completed 13 recorded checks, including 7 HTTP cases and 2 fresh model predictions. See [verification summary](results/week12_verification.json) and [web smoke tests](results/week12_web_smoke.json). The audit is not a fresh full retraining or full test-image inference run.

## Data and related research

- [CommunityForensics-Small](https://huggingface.co/datasets/OwensLab/CommunityForensics-Small)
- [Tiny-GenImage](https://huggingface.co/datasets/TheKernel01/Tiny-GenImage)
- [WildFake evaluation subset](https://huggingface.co/datasets/techjam-aigc/wildfake-eval-subset)
- [CNNDetection (Wang et al., CVPR 2020)](https://github.com/PeterWang512/CNNDetection)
- [UniversalFakeDetect (Ojha et al., CVPR 2023)](https://github.com/WisconsinAIVision/UniversalFakeDetect)

Refer to the original sources for applicable terms and citation. No blanket license is asserted for third-party material.
