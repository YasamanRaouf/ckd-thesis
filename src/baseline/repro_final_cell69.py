"""
Faithful re-implementation of the pipeline in final.ipynb (cells 3-33, 48, 69) of
https://github.com/sanjana-singamsetty/kidney_disease_prediction

NOTHING is "fixed" here. Every quirk of the original is kept on purpose:
  * random-sample imputation on the FULL dataset before splitting (no seed in original)
  * MinMax->Standard scaling fit on train, then SMOTE on the already-scaled train set
  * the SMOTE-resampled set (360 rows) is split AGAIN 70/30  -> 108-row "test set"
  * scaling pipeline is re-fit on the resampled train part
  * RF/ET/LGBM/DT/LR/ANN are created WITHOUT random_state (as in cell 69)
The only addition: a global numpy seed (`seed`) so that every run is reproducible,
because the original is non-deterministic. We run many seeds to see the spread.

Protocol A = what the paper's Table 4 reports (108-row split of SMOTE'd train data).
Protocol B = supplementary: same trained models scored on the ORIGINAL 120-row hold-out
             (never touched by SMOTE). Labelled as supplementary, not part of the paper.
"""
import sys, json, warnings
import numpy as np, pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from lightgbm import LGBMClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_auc_score)
warnings.filterwarnings("ignore")

CSV = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/kidney_disease_prediction-main/kidney_disease.csv"

def load_and_preprocess():
    df = pd.read_csv(CSV)
    df.drop('id', axis=1, inplace=True)
    df.columns = ['age','blood_pressure','specific_gravity','albumin','sugar','red_blood_cells','pus_cell',
                  'pus_cell_clumps','bacteria','blood_glucose_random','blood_urea','serum_creatinine','sodium',
                  'potassium','haemoglobin','packed_cell_volume','white_blood_cell_count','red_blood_cell_count',
                  'hypertension','diabetes_mellitus','coronary_artery_disease','appetite','peda_edema',
                  'aanemia','class']
    df['diabetes_mellitus'].replace(to_replace={'\tno':'no','\tyes':'yes',' yes':'yes'}, inplace=True)
    df['coronary_artery_disease'] = df['coronary_artery_disease'].replace(to_replace='\tno', value='no')
    df['class'] = df['class'].replace(to_replace={'ckd\t':'ckd','notckd':'not ckd'})
    for c in ['packed_cell_volume','white_blood_cell_count','red_blood_cell_count']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df['class'] = df['class'].map({'not ckd':0,'ckd':1})
    df['class'] = pd.to_numeric(df['class'], errors='coerce')
    cat_cols = [c for c in df.columns if df[c].dtype == 'object']
    num_cols = [c for c in df.columns if df[c].dtype != 'object']

    def random_value_imputation(feature):          # original: no random_state -> global numpy RNG
        s = df[feature].dropna().sample(df[feature].isna().sum())
        s.index = df[df[feature].isnull()].index
        df.loc[df[feature].isnull(), feature] = s
    def impute_mode(feature):
        df[feature] = df[feature].fillna(df[feature].mode()[0])

    for c in num_cols: random_value_imputation(c)
    random_value_imputation('red_blood_cells'); random_value_imputation('pus_cell')
    for c in cat_cols: impute_mode(c)
    le = LabelEncoder()
    for c in cat_cols: df[c] = le.fit_transform(df[c])
    return df

def make_pipe():
    return Pipeline([('min_max_scaler', MinMaxScaler()), ('std_scaler', StandardScaler())])

def classifiers():
    return {
      "Random Forest": RandomForestClassifier(n_estimators=50, max_depth=None, min_samples_leaf=1, min_samples_split=2, max_features='sqrt'),
      "Extra Trees":   ExtraTreesClassifier(n_estimators=50, max_depth=None, min_samples_leaf=1, min_samples_split=2, max_features='sqrt'),
      "LGBM":          LGBMClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, min_child_samples=5, verbose=-1),
      "Decision Tree": DecisionTreeClassifier(max_depth=None, max_features='sqrt', min_samples_leaf=1, min_samples_split=5),
      "Logistic Regression": LogisticRegression(C=10, penalty='l2'),
      "ANN":           MLPClassifier(hidden_layer_sizes=(64,), activation='relu', alpha=0.0001, learning_rate_init=0.01, solver='sgd'),
    }

def run(seed):
    np.random.seed(seed)
    df = load_and_preprocess()
    X = df.drop("class", axis=1); y = df["class"]
    pipeline = make_pipe()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, shuffle=True, random_state=1)
    X_train = pipeline.fit_transform(X_train); X_test = pipeline.transform(X_test)
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    Xrtr, Xrte, yrtr, yrte = train_test_split(X_res, y_res, test_size=0.3, random_state=42)
    sp = make_pipe()
    Xrtr_s = sp.fit_transform(Xrtr); Xrte_s = sp.transform(Xrte)
    X_orig_test_s = sp.transform(X_test)          # supplementary protocol B
    out = {"meta": {"n_train_pre_smote": len(y_train), "n_train_post_smote": len(y_res),
                    "n_protoA_train": len(yrtr), "n_protoA_test": len(yrte), "n_orig_holdout": len(y_test),
                    "orig_holdout_pos": int(y_test.sum())}}
    for name, clf in classifiers().items():
        clf.fit(Xrtr_s, yrtr)
        r = {}
        for tag, (Xe, ye) in {"A": (Xrte_s, yrte), "B": (X_orig_test_s, y_test)}.items():
            p = clf.predict(Xe)
            tn, fp, fn, tp = confusion_matrix(ye, p).ravel()
            r[tag] = dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                          acc=accuracy_score(ye, p), prec=precision_score(ye, p), rec=recall_score(ye, p),
                          f1=f1_score(ye, p), auc=roc_auc_score(ye, clf.predict_proba(Xe)[:,1]))
        out[name] = r
    return out

if __name__ == "__main__":
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    res = {s: run(s) for s in range(n)}
    json.dump(res, open("/home/claude/repro/results_cell69.json", "w"), indent=1)
    print("saved", n, "seeds")
