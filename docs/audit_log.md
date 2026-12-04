Audit log

Record of every deviation from the authors' code, every environment change, and every finding about the baseline study. Last updated: 2026-12-01.

Status labels

verified - seen directly in the authors' code, stored outputs, data, or the paper text.
observed - measured in our own runs; depends on the environment stated.
hypothesis - plausible explanation not yet tested. Do not cite as a finding.

Unresolved questions are tracked in open_questions.md.

1. Deviations from the original (and why)
ID	What changed	Why	Effect on faithfulness
D1	Environment pinned to Python 3.10, scikit-learn 1.2.2, imbalanced-learn 0.10.1, pandas 1.5.3, numpy 1.25.2, scipy 1.11.4	These match the versions visible in the authors' notebook outputs	None intended
D2	LightGBM 4.5.0 instead of 4.1.0	The authors' version is not recorded; 4.1.0 was our guess. On macOS arm64 it has no prebuilt wheel and fails to build with CMake 4	None visible: 30-seed summary statistics on macOS / 4.5.0 are identical (2 decimals) to the Linux / 4.1.0 runs, including LGBM (section 4). Per-seed identity not checked
D3	np.random.seed(seed) added at the start of the script	The original has no seed (imputation and most models draw from numpy's global random state). A seed selects one realisation of the same procedure	Procedure unchanged; the authors' exact run cannot be recovered because their random state is unknown
D4	verbose=-1 for LGBMClassifier in the script	Silences log output	None: predict_proba was identical with and without it (checked on synthetic data, not on the CKD data)
D5	Output path of the script changed from an absolute sandbox path to results/baseline/results_cell69.json	The sandbox path does not exist on the project machine. Applied with sed on the project machine (commit 96fb14a on the re-created repository)	None
D6	Protocol B added to the script (models scored on the original 120-row hold-out)	Supplementary measure to size the effect of the paper's evaluation protocol	Additive only; Protocol A is the paper's protocol and is unchanged
D7	notebooks/02_final_equivalence.ipynb: data path replaced, np.random.seed(SEED) cell inserted before original cell 26, # [original cell N] comment added to each cell, cells other than 0, 3, 6, 7, 15-18, 25-27, 30, 48, 69 not copied	Cells 49-68 draw from the global random state and would change what cell 69 produces; the rest are display only	Copied cells are verbatim apart from the comment line and the path
D8	original_repo/ is not tracked in the public git repository	The copy we received has no license file	None on results
D9	The script is a re-implementation, not an execution of the authors' notebook	Needed a seedable, runnable pipeline	Equivalence is tested in notebook 02 (see section 4)
D10	Git history rewritten: orphan commit, forced push, then the GitHub repository was deleted and re-created. The old commit URLs now return 404. GitHub e-mail privacy is on and the commit uses the noreply address	The first commits contained original_repo/ (no license) and a personal e-mail address	None on results
2. Findings about the baseline
Verified
ID	Finding	Evidence
F1	Table 4 of the paper matches the confusion matrices printed by cell 69 of final.ipynb (execution 43) for all six models. Cell 68 (execution 41) contains the same code and printed different matrices (4 of 6 models match Table 4). The same code gave different results in the authors' own notebook	final.ipynb stored outputs; notebook 01, section 5
F2	Cell 69 applies SMOTE to the already scaled training set (280 -> 360 rows) and then splits the resampled data 70/30 again (252 / 108). The "test set" therefore has 108 rows and contains synthetic samples. The paper's text says 120 test instances. Table 4 rows sum to 108	final.ipynb cell 69; Table 4
F3	The scaling pipeline is fitted a second time on the resampled training part, and the hyperparameters in cell 69 are hard-coded (no grid search runs there)	final.ipynb cell 69
F4	Missing values are imputed by random sampling on the whole dataset before any split, with no seed. For most categorical columns the code uses mode imputation, whereas the paper describes random imputation for them	final.ipynb cells 25-27; paper, "Missing value imputation"
F5	The dataset has 400 rows; after fixing label typos 250 CKD / 150 not CKD; 158 rows have no missing value (as the paper states). The code and app.py use 24 features, the paper text says 23	notebook 01, section 6; final.ipynb cell 48 output (X shape (400, 24)). Repeated on the project machine (2026-12-01): SHA-256 identical to the copy in original_repo/, 248 + 2 ckd (with tab) and 150 notckd, 158 complete rows
F6	Cell 51 (SMOTE + grid search on the 108-row split) finished; its RF grid has no max_features. Cell 54 (SMOTE on the full X, y before any split, grid with max_features) ended with KeyboardInterrupt; cell 53 ended with NameError	final.ipynb stored outputs and code
F7	logreg_model.pkl has C=1.0, penalty='l2', solver='lbfgs', 24 input features, and was pickled with scikit-learn 1.4.2. The paper's Table 2 reports C=10 for logistic regression	notebook 01, section 7
F8	No SHAP or LIME code was executed in the three notebooks (import shap appears only in unexecuted cells of final.ipynb); LIME appears nowhere in the repository. app.py contains a per-prediction SHAP plot. The paper's global summary and force plots (Figures 11-13) and LIME plots (Figures 14-15) were not located	notebook 01, section 4; app.py
F9	app.py imports StandardScaler but never scales the input. It hand-encodes rbc, pc and appetite with the opposite 0/1 convention from LabelEncoder on the dataset values (training: abnormal=0, normal=1, good=0, poor=1; app: abnormal=1, good=1)	app.py lines 11-23; LabelEncoder mapping on the dataset's values
F10	The paper is internally inconsistent: (a) Table 3 "after tuning" lists 98.00 for LGBM and 97.03 for the decision tree, which equal the F1 values in Table 4, while the accuracies in Table 4 are 98.15 and 97.22; (b) the prose gives 99.04 % for extra trees, 99.05 % for random forest and 99.0 % for ANN, while Table 4 has 99.07 % for all (107 of 108); (c) the text describes an ANN with two hidden layers and the Adam optimizer, Table 2 reports one hidden layer of 64 units and SGD	Paper text and tables
Observed (30 seeds)

First obtained on Linux (Python 3.10, scikit-learn 1.2.2, imbalanced-learn 0.10.1, LightGBM 4.1.0) and repeated on the project machine (macOS arm64, Python 3.10.22, LightGBM 4.5.0): mean, standard deviation, minimum and maximum are identical to two decimals in all 12 model x protocol cells (F11, F12), and the meta block is identical (280 -> 360 training rows, 252 / 108 split, 120-row hold-out with 70 positives). Summary statistics were compared for all 30 seeds; for seed 0, the Protocol A confusion matrices of all six models are also identical on both machines (from the outputs of notebook 02). Other seeds were not compared individually. F13 and F14 were computed on the Linux run and have not been recomputed on macOS.

ID	Finding
F11	Protocol A (paper's protocol), mean ± sd of accuracy in %: RF 99.44 ± 0.66, ET 98.92 ± 0.64, LGBM 98.43 ± 1.20, DT 97.19 ± 1.63, LR 98.55 ± 1.11, ANN 99.10 ± 0.65
F12	Protocol B (original 120-row hold-out), same runs: RF 98.33 ± 0.99, ET 97.56 ± 1.33, LGBM 96.78 ± 1.52, DT 94.64 ± 2.01, LR 96.86 ± 1.62, ANN 96.83 ± 1.21. About 1-2.5 points below Protocol A
F13	Seeds reproducing a model's exact Table 4 matrix: RF 10/30, ET 11/30, LGBM 4/30, DT 3/30, LR 9/30, ANN 16/30. No seed reproduced all six at once. One seed (2) gave 99.07 % for RF, ET, LR and ANN together
F14	The paper calls logistic regression the most consistent model. In these runs its standard deviation (1.11) is larger than that of RF (0.66) and ANN (0.65) under Protocol A
Hypotheses (not tested)
ID	Hypothesis	How to test
H1	Synthetic SMOTE samples in the 108-row "test set" are interpolations of training neighbours, which inflates Protocol A. The 1-2.5 point gap to Protocol B is consistent with this, but part of it may also come from the smaller, easier sample	Leakage-free evaluation (split first; impute, scale and SMOTE inside each training fold; repeated stratified CV)
H2	Imputing before the split causes a small leakage	Same leakage-free protocol, with imputation inside the folds
H3	The deployed app gives unreliable predictions because of missing scaling and the inverted encodings (F9). This also assumes the pickled model was trained with LabelEncoder codes, which is unconfirmed	Feed the app's preprocessing and the notebook's preprocessing the same raw rows and compare predictions
H4	Table 2's max_features values come from an interrupted run or another notebook (cell 51's grid has none; cell 54 was interrupted)	Locate the source (Q3)
3. Environment record
	Authors (from notebook outputs)	Assistant's test runs	Project machine
OS	Colab / Kaggle	Linux x86-64	macOS arm64 (Apple silicon)
Python	3.11.5 (final.ipynb), 3.10.9, 3.9.18 (other notebooks)	3.10	3.10.22
scikit-learn	1.2.2 (inferred)	1.2.2	1.2.2
imbalanced-learn	0.10.1 (inferred)	0.10.1	0.10.1
pandas / numpy	1.5.3 / n.a.	1.5.3 / 1.25.2	1.5.3 / 1.25.2
LightGBM	not recorded	4.1.0	4.5.0

Dataset file in the authors' repository, SHA-256 (compare with data/raw/kidney_disease.csv): 835c57ec100db2d3751165fae615fec425caf444cca23bab6a853d4c08bf5556

4. Run log
Date	What was run	Environment	Result
2026-12-01	repro_final_cell69.py, seeds 0-29	Linux, LightGBM 4.1.0	F11-F14
2026-12-01	02_final_equivalence.ipynb, seeds 0, 1, 7	Linux, LightGBM 4.1.0	Notebook and script identical for all six models, all three seeds
2026-12-01	01_audit_original.ipynb	Linux	F1, F5, F7, F8 and the dataset hash confirmed
2026-12-01	01_audit_original.ipynb	macOS arm64	Dataset SHA-256 identical to the copy in original_repo/; 158 complete rows; stored-output check: final.ipynb cell 68 matches Table 4 for 4/6 models, cell 69 for 6/6
2026-12-01	repro_final_cell69.py, seeds 0-29 (3-seed trial first)	macOS arm64, Python 3.10.22, LightGBM 4.5.0	Summary statistics identical to the Linux run for all 12 cells; meta identical (resolves Q7 for summary statistics)
2026-12-01	02_final_equivalence.ipynb, SEED = 0	macOS arm64, Python 3.10.22, LightGBM 4.5.0	EQUIVALENT: all six confusion matrices equal between the authors' cells and the script; test set 108 rows in both. Matrices identical to the Linux run for the same seed
2026-12-01	02_final_equivalence.ipynb, SEED = 1 and SEED = 7 (kernel restarted before each)	macOS arm64, Python 3.10.22, LightGBM 4.5.0	EQUIVALENT for both seeds; test set 108 rows in notebook and script. Only the RESULT line and the test-set size were recorded, not the per-model tables (resolves Q8)
5. Proposed acceptance criterion for "baseline reproduced"

Because the authors' code is unseeded, an exact match to their numbers is not a meaningful target. Proposed criterion (to confirm with the supervisor): for each model, the paper's accuracy lies within the min-max range over at least 30 seeds under Protocol A, and the script is shown equivalent to the authors' notebook for several seeds in the project environment. Report distributions, not single numbers.

Status (2026-12-01). Part 1 holds on both environments: under Protocol A, the Table 4 accuracy of every model lies inside the 30-seed min-max range (RF 99.07 in [98.15, 100.00]; ET 99.07 in [98.15, 100.00]; LGBM 98.15 in [95.37, 100.00]; DT 97.22 in [92.59, 99.07]; LR 99.07 in [96.30, 100.00]; ANN 99.07 in [97.22, 100.00]). Part 2 holds: notebook 02 gave EQUIVALENT for seeds 0, 1 and 7 on Linux and on macOS (project machine). Both parts are met; what remains is the supervisor's agreement on the criterion (Q15).

Scope. This criterion covers the path that produces Table 4 only. Table 2 (grid search), Table 3, the ANN details and the SHAP/LIME figures are not covered and are tracked in Q1-Q6.