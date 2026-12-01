# CKD Prediction: Reproducibility, Explainability, Federated Learning and Privacy

> **Status: baseline reproduction phase.** Nothing here is a final result. Items marked
> *(planned)* are research goals, not findings.

Master's thesis project on Chronic Kidney Disease (CKD) prediction with machine learning.
The aim is not to maximise accuracy but to evaluate whether a CKD prediction framework is
**reliable**: methodologically sound, explainable in a stable way, trainable across data
sources without sharing raw data, and privacy-aware.

## Baseline study

- Singamsetty S., Ghanta S., Biswas S., Pradhan A. (2024). *Enhancing machine learning-based
  forecasting of chronic renal disease with explainable AI.* PeerJ Computer Science 10:e2291.
  DOI: 10.7717/peerj-cs.2291
- Authors' code: https://github.com/sanjana-singamsetty/kidney_disease_prediction
- Dataset: UCI Chronic Kidney Disease (Rubini, Soundarapandian, Eswaran, 2015),
  DOI: 10.24432/C5G020 (check the UCI page for the current terms of use).

The authors' repository is kept **unmodified** in `original_repo/` as evidence. It is **not
tracked in this git repository**: clone or download it from the link above into that folder.
Its README belongs to the authors and is not part of this project's documentation.

## Research objectives

1. Reproduce and audit the baseline (workflow, reported results, possible data leakage).
2. Federated learning with Flower, FedAvg / FedProx, IID and non-IID clients *(planned)*.
3. Class imbalance and augmentation: SMOTE vs. CTGAN, tested experimentally, without assuming
   synthetic data helps *(planned)*.
4. Reliability of SHAP explanations across runs, configurations, augmentation and federation *(planned)*.
5. Privacy preservation, e.g. differential privacy, and its trade-offs with utility and
   explanation stability *(planned)*.

## Project structure

```
ckd-thesis/
├── README.md
├── requirements.txt          # pinned versions of the baseline environment
├── requirements.lock.txt     # full freeze of the working environment
├── original_repo/            # authors' repository (NOT tracked in git; read-only)
├── data/raw/                 # original dataset, never modified
├── notebooks/
│   ├── 01_audit_original.ipynb       # reads the authors' notebooks/model/app; collects evidence
│   └── 02_final_equivalence.ipynb    # authors' cells (verbatim) vs. our script, fixed seed
├── src/baseline/
│   └── repro_final_cell69.py         # re-implementation of the pipeline behind Table 4
├── results/
│   ├── audit/                        # text dumps produced by notebook 01
│   └── baseline/                     # JSON outputs of the baseline runs
└── docs/
    ├── audit_log.md                  # every deviation from the original, and why
    └── open_questions.md             # unresolved questions
```

## Setup

Versions follow the authors' Colab output (Python 3.10, scikit-learn 1.2.2, imbalanced-learn
0.10.1, pandas 1.5.3). Their LightGBM version is not recorded; we use **4.5.0**, because 4.1.0
has no prebuilt wheel for macOS arm64 and fails to build with CMake 4.

```bash
pip install uv
uv python install 3.10
uv venv --python 3.10 .venv
source .venv/bin/activate            # Windows: .venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

On macOS, LightGBM also needs OpenMP: `brew install libomp`.
If downloads time out: `export UV_HTTP_TIMEOUT=300 UV_HTTP_RETRIES=10`.

## Running

Run everything from the project root unless stated otherwise.

```bash
# 1. Baseline reproduction: 30 seeds, results -> results/baseline/results_cell69.json
python src/baseline/repro_final_cell69.py data/raw/kidney_disease.csv 30
```

2. Open `notebooks/01_audit_original.ipynb` and run all cells (working directory: `notebooks/`).
3. Open `notebooks/02_final_equivalence.ipynb` and run all cells **once, top to bottom**
   (restart the kernel to change the seed). It runs the authors' own cells and then our script
   with the same seed, and compares the six confusion matrices.

Evaluation protocols reported by the script:

- **Protocol A** - what the paper's Table 4 reports: SMOTE on the training set, then the
  resampled data is split 70/30 again, giving a 108-row "test set".
- **Protocol B** (supplementary, not in the paper): the same trained models scored on the
  original 120-row hold-out that SMOTE never touched.

## Preliminary findings

**Verified in the authors' code, outputs or data**

- Table 4 comes from cell 69 of `final.ipynb`. The same code was also executed earlier in the
  notebook (cell 68) and produced different confusion matrices (4 of 6 models match Table 4;
  cell 69 matches all 6). The code has no seed, so results vary between runs.
- That cell applies SMOTE to the scaled training set and splits the resampled data 70/30 again.
  The "test set" therefore has 108 rows (Table 4 rows sum to 108), not the 120 stated in the text.
- Imputation draws random values from the whole dataset before any split, without a seed; for
  most categorical columns the code uses mode imputation rather than random sampling.
- The dataset has 400 rows, 250 CKD / 150 not CKD after fixing label typos, and 158 complete
  rows (as the paper states). SHA-256 of the file bundled in the authors' repository:
  `835c57ec100db2d3751165fae615fec425caf444cca23bab6a853d4c08bf5556` (compare with your copy).
- `logreg_model.pkl` has `C=1.0` (the paper's Table 2 reports `C=10`) and was pickled with
  scikit-learn 1.4.2.
- No SHAP or LIME code was executed in the three notebooks and LIME does not appear anywhere in
  the repository. `app.py` contains a per-prediction SHAP plot; the global summary and force plots
  of the paper (Figures 11-13) were not located.
- `app.py` imports `StandardScaler` but never scales the input, although the model is trained on
  scaled data. It also hand-encodes `rbc`, `pc` and `appetite` with the opposite 0/1 convention
  from scikit-learn's `LabelEncoder` used in training (e.g. `abnormal` is 0 in training, 1 in the app).
  *The effect on actual predictions has not been tested.*

**Observed in our runs** (Linux, Python 3.10, scikit-learn 1.2.2, imbalanced-learn 0.10.1,
LightGBM 4.1.0; to be repeated in the project environment)

- Over 30 seeds, Protocol A gives accuracies in the range reported by the paper (mean per model
  about 97-99.4 %). No single seed reproduced all six Table 4 matrices.
- Protocol B accuracies are about 1-2.5 points lower than Protocol A.
- Our script and the authors' notebook cells gave identical confusion matrices for seeds 0, 1 and 7.

**Not yet verified**: equivalence in the project environment (macOS, LightGBM 4.5.0), Table 2
(grid search), Table 3, the ANN result, and the contents of `ckd.ipynb` and `ckd renewed (4).ipynb`
beyond the audit notebook.

## Principles

- Original code and outputs are preserved as evidence.
- Every change to the original is documented and justified in `docs/audit_log.md`.
- Verified findings are kept separate from hypotheses.
- No claims about novelty, clinical applicability or privacy guarantees without experimental support.

## License and attribution

Thesis code in this repository: *(choose a license)*.
The copy of the authors' repository we received contained no license file, so it is not
redistributed here; please check the upstream repository before reusing their code.

## Author

*(Name, university, supervisor, year)*
