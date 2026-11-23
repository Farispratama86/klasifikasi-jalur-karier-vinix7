# ==============================================================================
# KLASIFIKASI ORIENTASI JALUR KARIR MAHASISWA (VINIX7) - METODE CRISP-DM
# Model: XGBoost Classifier
# ==============================================================================

import warnings
warnings.filterwarnings("ignore")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.utils import resample
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
from xgboost import XGBClassifier

# Konfigurasi tampilan tabel Pandas di terminal agar tidak terpotong
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)
pd.set_option("display.colheader_justify", "center")

LINE_DOUBLE = "=" * 86
LINE_SINGLE = "-" * 86


def print_section(no: int, title: str) -> None:
    print(f"\n{LINE_SINGLE}")
    print(f" [{no}] {title}")
    print(LINE_SINGLE)


# ------------------------------------------------------------------------------
# CUSTOM WRAPPER: LEAKAGE-FREE IMBALANCE HANDLING DI DALAM SETIAP FOLD CV
# ------------------------------------------------------------------------------
class ImbalanceAwareXGBClassifier(BaseEstimator, ClassifierMixin):
    """
    Wrapper XGBClassifier agar penanganan class imbalance (balanced class weight,
    random oversampling, atau random undersampling) selalu dijalankan HANYA di
    dalam method fit() pada training fold CV, tanpa menyentuh validation fold
    maupun test set (bebas data leakage dan tanpa perlu library eksternal tambahan).
    """

    def __init__(
        self,
        resampling_strategy: str = "none",
        n_estimators: int = 100,
        learning_rate: float = 0.05,
        max_depth: int = 4,
        min_child_weight: int = 1,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        gamma: float = 0.0,
        reg_alpha: float = 0.0,
        reg_lambda: float = 1.0,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.resampling_strategy = resampling_strategy
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.gamma = gamma
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        X_arr = np.asarray(X)
        y_arr = np.asarray(y)
        self.classes_ = np.unique(y_arr)

        self.model_ = XGBClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_child_weight=self.min_child_weight,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            gamma=self.gamma,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )

        if self.resampling_strategy == "class_weight":
            # Bobot dihitung khusus dari distribusi training fold yang sedang berjalan
            sw = compute_sample_weight(class_weight="balanced", y=y_arr)
            self.model_.fit(X_arr, y_arr, sample_weight=sw)

        elif self.resampling_strategy == "oversample":
            # Random Oversampling HANYA pada training fold (validation fold tetap original)
            counts = {cls: int((y_arr == cls).sum()) for cls in self.classes_}
            max_count = max(counts.values())
            sampled_indices = []
            for cls in self.classes_:
                cls_idx = np.where(y_arr == cls)[0]
                cls_up = resample(
                    cls_idx,
                    replace=True,
                    n_samples=max_count,
                    random_state=self.random_state,
                )
                sampled_indices.append(cls_up)
            all_idx = np.concatenate(sampled_indices)
            rng = np.random.RandomState(self.random_state)
            rng.shuffle(all_idx)
            self.model_.fit(X_arr[all_idx], y_arr[all_idx])

        elif self.resampling_strategy == "undersample":
            # Random Undersampling HANYA pada training fold (validation fold tetap original)
            counts = {cls: int((y_arr == cls).sum()) for cls in self.classes_}
            min_count = min(counts.values())
            sampled_indices = []
            for cls in self.classes_:
                cls_idx = np.where(y_arr == cls)[0]
                cls_down = resample(
                    cls_idx,
                    replace=False,
                    n_samples=min_count,
                    random_state=self.random_state,
                )
                sampled_indices.append(cls_down)
            all_idx = np.concatenate(sampled_indices)
            rng = np.random.RandomState(self.random_state)
            rng.shuffle(all_idx)
            self.model_.fit(X_arr[all_idx], y_arr[all_idx])

        else:
            self.model_.fit(X_arr, y_arr)

        return self

    def predict(self, X):
        return self.model_.predict(np.asarray(X))

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X))


# ------------------------------------------------------------------------------
# 1. PENGAMBILAN & SELEKSI FITUR SESUAI METODE CRISP-DM
# ------------------------------------------------------------------------------
print("\n" + LINE_DOUBLE)
print("SISTEM KLASIFIKASI JALUR KARIR MAHASISWA - PT VINIX SEVEN AURUM (VINIX7)".center(86))
print("Metode: CRISP-DM | Leakage-Free CV (Resampling di Dalam Fold) | Optimasi: F1-Macro".center(86))
print(LINE_DOUBLE)

# Membaca dataset
file_path = "Data Vinix7.xlsx"
df = pd.read_excel(file_path)

# Fitur Numerik: Asesmen Kompetensi (M1 - M9)
numeric_features = [
    "Skor M1 (Background)",
    "Skor M2 (Skills)",
    "Skor M3 (Industry)",
    "Skor M4 (Interest)",
    "Skor M5 (Compass)",
    "Skor M6 (Company)",
    "Skor M7 (Branding)",
    "Skor M8 (Ambisi)",
    "Skor M9 (Resiliensi)",
]

# Fitur Kategorikal: Karakteristik Gaya Kerja
categorical_features = [
    "Work Style",
    "Cognitive Style",
    "Motivasi",
    "Kultur Kerja",
]

target_col = "Jalur Karir"

# Filter kolom yang digunakan; hanya hapus baris jika label target (Jalur Karir) kosong.
# Missing value pada fitur input (X) ditangani konsisten oleh SimpleImputer di dalam Pipeline.
data = df[numeric_features + categorical_features + [target_col]].dropna(subset=[target_col]).copy()
total_feature_missing = int(data[numeric_features + categorical_features].isna().sum().sum())

# Memisahkan matriks fitur mentah (X) dan target (y)
X = data[numeric_features + categorical_features].copy()

# Encoding label target ('expand', 'stay', 'switch', 'unsure')
le = LabelEncoder()
y = le.fit_transform(data[target_col])
class_names = le.classes_

# ------------------------------------------------------------------------------
# 2. PEMBAGIAN DATA AWAL (STRATIFIED TRAIN-TEST SPLIT 80:20)
# ------------------------------------------------------------------------------
# Split dilakukan PERTAMA KALI. Test set (X_test, y_test) disimpan murni dan
# TIDAK digunakan saat resampling, CV, maupun pemilihan strategi terbaik.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Menghitung bobot referensi pada training set (hanya untuk pelaporan informasi)
class_weights_arr = compute_class_weight(
    class_weight="balanced", classes=np.unique(y_train), y=y_train
)
class_weight_dict = {
    class_names[i]: round(float(w), 4) for i, w in enumerate(class_weights_arr)
}

print_section(1, "INFORMASI DATASET & PEMBAGIAN DATA (STRATIFIED SPLIT 80:20)")
print(f"  • File Sumber Dataset             : {file_path}")
print(f"  • Total Data Diproses             : {len(data):,} baris")
print(f"  • Fitur Input Mentah              : {X.shape[1]} atribut ({len(numeric_features)} numerik, {len(categorical_features)} kategorikal)")
print(f"  • Missing Value pada Fitur (X)    : {total_feature_missing} sel (ditangani SimpleImputer di Pipeline)")
print(f"  • Data Latih (Training Set 80%)   : {len(X_train):,} baris (untuk 5-Fold CV & pemilihan strategi)")
print(f"  • Data Uji Murni (Test Set 20%)   : {len(X_test):,} baris (disimpan murni untuk evaluasi akhir)")
print("  *Catatan Metodologi: Resampling TIDAK dilakukan sebelum CV. Oversampling/Undersampling")
print("   diterapkan di dalam tiap fold CV khusus pada training fold (validation fold original).")

print("\n  Distribusi Kelas Original pada Dataset, Training Set, & Test Set:")
print("  " + "-" * 78)
print(
    f"  {'Kelas Target':<12} | {'Total':>6} | {'Proporsi':>8} | {'Train (80%)':>11} | {'Test (20%)':>10} | {'Ref. Weight':>12}"
)
print("  " + "-" * 78)
for idx, cls_name in enumerate(class_names):
    total_c = int((y == idx).sum())
    pct_c = (total_c / len(y)) * 100
    train_c = int((y_train == idx).sum())
    test_c = int((y_test == idx).sum())
    w_c = class_weights_arr[idx]
    print(
        f"  {cls_name:<12} | {total_c:>6} | {pct_c:>7.2f}% | {train_c:>11} | {test_c:>10} | {w_c:>11.4f}x"
    )
print("  " + "-" * 78)

# ------------------------------------------------------------------------------
# 3. KONSTRUKSI PREPROCESSOR & EVALUASI CV BASELINE (PADA TRAINING SET)
# ------------------------------------------------------------------------------
print_section(2, "KONSTRUKSI PIPELINE & EVALUASI CV BASELINE (TRAINING SET)")

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "onehot",
            OneHotEncoder(
                drop=None,
                handle_unknown="ignore",
                sparse_output=False,
                dtype=int,
            ),
        ),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ],
    remainder="drop",
)

cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scoring = {
    "accuracy": "accuracy",
    "f1_macro": "f1_macro",
    "f1_weighted": "f1_weighted",
}

# A. BASELINE 1: DummyClassifier (strategy='most_frequent') dievaluasi via 5-Fold CV
dummy_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", DummyClassifier(strategy="most_frequent", random_state=42)),
    ]
)
cv_dummy = cross_validate(
    dummy_pipeline, X_train, y_train, cv=cv_strategy, scoring=cv_scoring, n_jobs=-1
)
cv_acc_dummy = cv_dummy["test_accuracy"].mean() * 100
cv_f1_macro_dummy = cv_dummy["test_f1_macro"].mean() * 100
cv_f1_macro_dummy_std = cv_dummy["test_f1_macro"].std() * 100
cv_f1_weighted_dummy = cv_dummy["test_f1_weighted"].mean() * 100
dummy_pipeline.fit(X_train, y_train)

# B. BASELINE 2: XGBoost Tanpa Penanganan Imbalance dievaluasi via 5-Fold CV
unweighted_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", ImbalanceAwareXGBClassifier(resampling_strategy="none", random_state=42)),
    ]
)
cv_unweighted = cross_validate(
    unweighted_pipeline, X_train, y_train, cv=cv_strategy, scoring=cv_scoring, n_jobs=-1
)
cv_acc_unweighted = cv_unweighted["test_accuracy"].mean() * 100
cv_f1_macro_unweighted = cv_unweighted["test_f1_macro"].mean() * 100
cv_f1_macro_unweighted_std = cv_unweighted["test_f1_macro"].std() * 100
cv_f1_weighted_unweighted = cv_unweighted["test_f1_weighted"].mean() * 100
unweighted_pipeline.fit(X_train, y_train)

encoded_feature_names = unweighted_pipeline.named_steps["preprocessor"].get_feature_names_out()
clean_feature_names = [
    name.replace("num__", "").replace("cat__", "") for name in encoded_feature_names
]

print(f"  • Total Fitur Hasil Encoding di Pipeline : {len(clean_feature_names)} fitur prediktor")
print(
    f"  • Baseline 1 — Dummy (most_frequent)     : CV Akurasi = {cv_acc_dummy:.2f}% | "
    f"CV F1-Macro = {cv_f1_macro_dummy:.2f}% (±{cv_f1_macro_dummy_std:.2f}%)"
)
print(
    f"  • Baseline 2 — XGBoost Tanpa Penanganan  : CV Akurasi = {cv_acc_unweighted:.2f}% | "
    f"CV F1-Macro = {cv_f1_macro_unweighted:.2f}% (±{cv_f1_macro_unweighted_std:.2f}%)"
)

# ------------------------------------------------------------------------------
# 4. HYPERPARAMETER TUNING & PEMILIHAN STRATEGI OPTIMAL VIA 5-FOLD CV TRAINING
# ------------------------------------------------------------------------------
print_section(3, "TUNING & PEMILIHAN STRATEGI OPTIMAL VIA 5-FOLD CV (TANPA TEST SET)")
print("  Menjalankan RandomizedSearchCV (5-Fold Stratified CV, scoring='f1_macro')")
print("  dengan resampling yang diterapkan HANYA pada training fold setiap iterasi CV...")

param_distributions = {
    "classifier__n_estimators": [100, 150, 200, 250],
    "classifier__learning_rate": [0.01, 0.03, 0.05, 0.1],
    "classifier__max_depth": [3, 4, 5, 6],
    "classifier__min_child_weight": [1, 3, 5],
    "classifier__subsample": [0.7, 0.8, 0.9, 1.0],
    "classifier__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "classifier__gamma": [0.0, 0.1, 0.2, 0.3],
    "classifier__reg_alpha": [0.0, 0.01, 0.1, 0.5],
    "classifier__reg_lambda": [1.0, 1.5, 2.0, 3.0],
}


def build_strategy_pipeline(strategy: str) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                ImbalanceAwareXGBClassifier(
                    resampling_strategy=strategy,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


strategies = [
    ("XGBoost Tuned + Balanced Class Weight", "class_weight"),
    ("XGBoost Tuned + Random Oversampling (In-Fold CV)", "oversample"),
    ("XGBoost Tuned + Random Undersampling (In-Fold CV)", "undersample"),
]

cv_candidates = []
for strategy_label, strategy_key in strategies:
    search = RandomizedSearchCV(
        estimator=build_strategy_pipeline(strategy_key),
        param_distributions=param_distributions,
        n_iter=20,
        scoring=cv_scoring,
        refit="f1_macro",  # Parameter & model terbaik dipilih murni dari CV F1-Macro
        cv=cv_strategy,
        verbose=0,
        random_state=42,
        n_jobs=-1,
    )
    # FIT HANYA PADA X_train, y_train (X_test & y_test SAMA SEKALI TIDAK DISENTUH)
    search.fit(X_train, y_train)
    best_idx = search.best_index_
    cv_candidates.append(
        {
            "name": strategy_label,
            "key": strategy_key,
            "search": search,
            "cv_acc": float(search.cv_results_["mean_test_accuracy"][best_idx] * 100),
            "cv_f1_macro": float(search.cv_results_["mean_test_f1_macro"][best_idx] * 100),
            "cv_f1_macro_std": float(search.cv_results_["std_test_f1_macro"][best_idx] * 100),
            "cv_f1_weighted": float(search.cv_results_["mean_test_f1_weighted"][best_idx] * 100),
        }
    )

# Memilih SATU strategi terbaik MURNI berdasarkan skor 5-Fold CV F1-Macro pada Training Set
best_candidate = max(cv_candidates, key=lambda item: item["cv_f1_macro"])
best_strategy_name = best_candidate["name"]
best_search = best_candidate["search"]
best_pipeline = best_search.best_estimator_

print("\n  [A] Tabel Perbandingan 5-Fold Cross-Validation pada Training Set (2.380 Sampel):")
print("  " + "-" * 84)
print(
    f"  {'Model / Strategi (In-Fold CV)':<48} | {'CV Acc':>8} | {'CV F1-Macro':>13} | {'CV F1-W':>8}"
)
print("  " + "-" * 84)
print(
    f"  {'1. Dummy Classifier (most_frequent)':<48} | {cv_acc_dummy:>7.2f}% | "
    f"{cv_f1_macro_dummy:>6.2f}% ±{cv_f1_macro_dummy_std:>4.2f} | {cv_f1_weighted_dummy:>7.2f}%"
)
print(
    f"  {'2. XGBoost Baseline (Tanpa Penanganan)':<48} | {cv_acc_unweighted:>7.2f}% | "
    f"{cv_f1_macro_unweighted:>6.2f}% ±{cv_f1_macro_unweighted_std:>4.2f} | {cv_f1_weighted_unweighted:>7.2f}%"
)
for i, cand in enumerate(cv_candidates, start=3):
    marker = " *" if cand["name"] == best_strategy_name else ""
    label_str = f"{i}. {cand['name']}{marker}"
    print(
        f"  {label_str:<48} | {cand['cv_acc']:>7.2f}% | "
        f"{cand['cv_f1_macro']:>6.2f}% ±{cand['cv_f1_macro_std']:>4.2f} | {cand['cv_f1_weighted']:>7.2f}%"
    )
print("  " + "-" * 84)
print("  * Strategi terpilih murni berdasarkan CV F1-Macro tertinggi pada Training Set.")

print(f"\n  [B] Strategi Terpilih dari CV : {best_strategy_name}")
print(f"      Skor 5-Fold CV F1-Macro   : {best_candidate['cv_f1_macro']:.2f}% (±{best_candidate['cv_f1_macro_std']:.2f}%)")
print("      Hyperparameter Optimal    :")
print("      " + "-" * 48)
print(f"      {'Nama Parameter':<28} | {'Nilai Optimal':<15}")
print("      " + "-" * 48)
for param, val in best_search.best_params_.items():
    clean_param = param.replace("classifier__", "")
    print(f"      {clean_param:<28} | {str(val):<15}")
print("      " + "-" * 48)

# ------------------------------------------------------------------------------
# 5. EVALUASI AKHIR PADA TEST SET MURNI (DISENTUH 1 KALI DI AKHIR)
# ------------------------------------------------------------------------------
print_section(4, "EVALUASI AKHIR PADA TEST SET MURNI (HOLD-OUT 595 SAMPEL — 1 KALI)")

# Evaluasi final SATU model pemenang pada Test Set murni yang belum pernah disentuh
y_pred = best_pipeline.predict(X_test)
acc_final = accuracy_score(y_test, y_pred) * 100
f1_macro_final = f1_score(y_test, y_pred, average="macro", zero_division=0) * 100
f1_weighted_final = f1_score(y_test, y_pred, average="weighted", zero_division=0) * 100

# Referensi baseline statis (DummyClassifier) pada Test Set untuk konteks pembanding
y_pred_dummy_test = dummy_pipeline.predict(X_test)
acc_dummy_test = accuracy_score(y_test, y_pred_dummy_test) * 100
f1_macro_dummy_test = f1_score(y_test, y_pred_dummy_test, average="macro", zero_division=0) * 100

print(f"  • Model Final Terpilih (dari CV)    : {best_strategy_name}")
print(f"  • Hold-Out Test Accuracy            : {acc_final:.2f}%  (Ref. Dummy: {acc_dummy_test:.2f}%)")
print(f"  • Hold-Out Test F1-Macro            : {f1_macro_final:.2f}%  (Ref. Dummy: {f1_macro_dummy_test:.2f}%)")
print(f"  • Hold-Out Test F1-Weighted         : {f1_weighted_final:.2f}%")
print(f"  • Selisih Test F1-Macro vs Dummy    : {f1_macro_final - f1_macro_dummy_test:+.2f} poin persentase")
print(f"  • Selisih CV vs Test F1-Macro       : {f1_macro_final - best_candidate['cv_f1_macro']:+.2f} poin persentase")

# Laporan Klasifikasi Lengkap pada Test Set Murni
report = classification_report(
    y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0
)
report_df = pd.DataFrame(report).transpose().round(4)
eval_table = report_df.loc[
    list(class_names) + ["macro avg", "weighted avg"],
    ["precision", "recall", "f1-score", "support"],
].copy()
eval_table["support"] = eval_table["support"].astype(int)
eval_table.index.name = "Kelas / Rata-Rata"
eval_table.columns = ["Precision", "Recall", "F1-Score", "Support"]

print(f"\n  [A] Detail Metrik Evaluasi per Jalur Karir pada Test Set Murni:")
print("  " + "-" * 64)
for line in eval_table.to_string().split("\n"):
    print(f"  {line}")
print("  " + "-" * 64)

# Confusion Matrix pada Test Set Murni
cm = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(
    cm,
    index=[f"Aktual: {c}" for c in class_names],
    columns=[f"Pred: {c}" for c in class_names],
)

print("\n  [B] Tabel Confusion Matrix pada Test Set Murni (Aktual vs Prediksi):")
print("  " + "-" * 64)
for line in cm_df.to_string().split("\n"):
    print(f"  {line}")
print("  " + "-" * 64)

# Menyimpan Plot Confusion Matrix
cm_plot_df = pd.DataFrame(cm, index=class_names, columns=class_names)
plt.figure(figsize=(7, 5))
sns.heatmap(cm_plot_df, annot=True, fmt="d", cmap="Blues", cbar=False)
plt.title(
    f"Confusion Matrix Test Set Murni ({best_strategy_name})\n"
    f"Test F1-Macro: {f1_macro_final:.2f}% | Test Akurasi: {acc_final:.2f}%",
    fontsize=10,
    fontweight="bold",
)
plt.xlabel("Hasil Prediksi Model")
plt.ylabel("Data Aktual Mahasiswa")
plt.tight_layout()
plt.savefig("confusion_matrix_vinix7.png", dpi=300)
plt.close()

# ------------------------------------------------------------------------------
# 6. ANALISIS INTERPRETABILITAS FITUR (SHAP) & VALIDASI KELAYAKAN ASUMSI
# ------------------------------------------------------------------------------
print_section(5, "ANALISIS SHAP & VALIDASI KELAYAKAN INTERPRETASI FITUR")

preprocessor_fitted = best_pipeline.named_steps["preprocessor"]
xgb_best_model = best_pipeline.named_steps["classifier"].model_

X_test_transformed = preprocessor_fitted.transform(X_test)
X_test_transformed_df = pd.DataFrame(X_test_transformed, columns=clean_feature_names)

explainer = shap.TreeExplainer(xgb_best_model)
shap_values = explainer.shap_values(X_test_transformed_df)

# Menangani format output shap_values lintas versi library SHAP
if isinstance(shap_values, list):
    mean_abs_shap_per_class = np.array([np.abs(sv).mean(axis=0) for sv in shap_values])
    shap_class_0 = shap_values[0]
elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
    mean_abs_shap_per_class = np.abs(shap_values).mean(axis=0).T
    shap_class_0 = shap_values[:, :, 0]
else:
    mean_abs_shap_per_class = np.abs(shap_values).mean(axis=0, keepdims=True)
    shap_class_0 = shap_values

global_shap_importance = mean_abs_shap_per_class.mean(axis=0)

shap_table_data = {"Fitur": clean_feature_names, "Global |SHAP|": global_shap_importance}
for idx, cls_name in enumerate(class_names):
    if idx < mean_abs_shap_per_class.shape[0]:
        shap_table_data[f"|SHAP| {cls_name}"] = mean_abs_shap_per_class[idx]

shap_importance_df = (
    pd.DataFrame(shap_table_data)
    .sort_values(by="Global |SHAP|", ascending=False)
    .reset_index(drop=True)
)
shap_importance_df.index = shap_importance_df.index + 1

print("  Top 10 Fitur Berdasarkan Nilai Rata-Rata |SHAP| (Global & Per Kelas):")
print("  " + "-" * 80)
for line in shap_importance_df.head(10).round(4).to_string().split("\n"):
    print(f"  {line}")
print("  " + "-" * 80)

# Evaluasi Kritis Kelayakan Interpretasi SHAP
print("\n  [CATATAN VALIDITAS INTERPRETASI SHAP]:")
if f1_macro_final < 50.0:
    print(
        f"  ! PERINGATAN ANALITIS: Meskipun metodologi evaluasi kini bebas data leakage dan\n"
        f"    F1-Macro Test Set mencapai {f1_macro_final:.2f}% (di atas Dummy {f1_macro_dummy_test:.2f}%),\n"
        f"    daya pisah antar-kelas masih terbatas karena rata-rata skor M1–M9 untuk kelas\n"
        f"    'expand', 'stay', dan 'switch' sangat berhimpitan pada dataset.\n"
        f"  ! Oleh sebab itu, nilai SHAP di atas hanya menunjukkan pola keputusan internal\n"
        f"    model, dan BELUM DAPAT dijadikan kesimpulan kausal bahwa modul tertentu\n"
        f"    (seperti M3, M4, atau M7) adalah faktor penentu mutlak Jalur Karir."
    )
else:
    print(
        f"  ✓ F1-Macro Test Set mencapai {f1_macro_final:.2f}%, sehingga kontribusi fitur pada SHAP\n"
        f"    cukup representatif untuk menjelaskan pola pembeda antar-jalur karir."
    )

# Plot 1: SHAP Global Feature Importance Bar Plot
plt.figure(figsize=(9, 6))
shap.summary_plot(
    shap_values,
    X_test_transformed_df,
    plot_type="bar",
    class_names=list(class_names),
    show=False,
)
plt.title(
    f"SHAP Feature Importance per Jalur Karir (Test F1-Macro: {f1_macro_final:.2f}%)",
    fontsize=11,
    fontweight="bold",
)
plt.tight_layout()
plt.savefig("shap_summary_bar_vinix7.png", dpi=300, bbox_inches="tight")
plt.close()

# Plot 2: SHAP Beeswarm Plot untuk kelas 'expand'
plt.figure(figsize=(9, 6))
shap.summary_plot(
    shap_class_0,
    X_test_transformed_df,
    show=False,
)
plt.title(
    f"SHAP Beeswarm Plot - Dampak Fitur terhadap Kelas '{class_names[0].upper()}'",
    fontsize=11,
    fontweight="bold",
)
plt.tight_layout()
plt.savefig("shap_beeswarm_expand_vinix7.png", dpi=300, bbox_inches="tight")
plt.close()

# ------------------------------------------------------------------------------
# 7. EXPORT MODEL PIPELINE PORTABLE KE FILE '.PKL' & SIMULASI DEPLOYMENT
# ------------------------------------------------------------------------------
print_section(6, "EKSPOR MODEL KE '.PKL' & SIMULASI DEPLOYMENT PIPELINE")

# Membangun Pipeline standar (Preprocessor + XGBClassifier terlatih) agar file .pkl
# bersifat portable dan dapat langsung di-load di skrip lain tanpa class kustom
deployment_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor_fitted),
        ("classifier", xgb_best_model),
    ]
)

model_artifact = {
    "pipeline": deployment_pipeline,
    "dummy_baseline": dummy_pipeline,
    "best_strategy": best_strategy_name,
    "label_encoder": le,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "encoded_feature_names": clean_feature_names,
    "class_names": list(class_names),
    "class_weights": class_weight_dict,
    "best_params": best_search.best_params_,
    "cv_metrics": {
        "dummy_cv_f1_macro": float(cv_f1_macro_dummy),
        "unweighted_xgb_cv_f1_macro": float(cv_f1_macro_unweighted),
        "strategies_cv": {
            cand["key"]: {
                "cv_accuracy": cand["cv_acc"],
                "cv_f1_macro": cand["cv_f1_macro"],
                "cv_f1_macro_std": cand["cv_f1_macro_std"],
                "cv_f1_weighted": cand["cv_f1_weighted"],
            }
            for cand in cv_candidates
        },
        "selected_cv_f1_macro": float(best_candidate["cv_f1_macro"]),
    },
    "final_test_metrics": {
        "dummy_test_accuracy": float(acc_dummy_test),
        "dummy_test_f1_macro": float(f1_macro_dummy_test),
        "final_test_accuracy": float(acc_final),
        "final_test_f1_macro": float(f1_macro_final),
        "final_test_f1_weighted": float(f1_weighted_final),
    },
}

pipeline_filename = "model_pipeline_vinix7.pkl"
joblib.dump(model_artifact, pipeline_filename)

xgb_json_filename = "xgboost_model_vinix7.json"
xgb_best_model.save_model(xgb_json_filename)

print("  Daftar Artefak Model & Visualisasi yang Berhasil Disimpan:")
print(f"  • [Model Utama .PKL] Bundel Pipeline Portable   : {pipeline_filename}")
print(f"  • [Model Native]     XGBoost JSON               : {xgb_json_filename}")
print(f"  • [Visualisasi 1]    Confusion Matrix           : confusion_matrix_vinix7.png")
print(f"  • [Visualisasi 2]    SHAP Summary Bar           : shap_summary_bar_vinix7.png")
print(f"  • [Visualisasi 3]    SHAP Beeswarm Plot         : shap_beeswarm_expand_vinix7.png")

# Simulasi memuat ulang file .pkl untuk memprediksi data mahasiswa baru
loaded_artifact = joblib.load(pipeline_filename)
loaded_pipeline = loaded_artifact["pipeline"]
loaded_le = loaded_artifact["label_encoder"]

contoh_mhs_mentah = X_test.iloc[[0]].copy()
pred_idx = loaded_pipeline.predict(contoh_mhs_mentah)[0]
probabilitas = loaded_pipeline.predict_proba(contoh_mhs_mentah)[0]
pred_label = loaded_le.inverse_transform([pred_idx])[0]

print("\n  Uji Coba Load '.pkl' & Prediksi 1 Sampel Mahasiswa Baru:")
print(
    f"  • Profil Gaya Kerja : Work Style='{contoh_mhs_mentah['Work Style'].values[0]}', "
    f"Cognitive='{contoh_mhs_mentah['Cognitive Style'].values[0]}', "
    f"Motivasi='{contoh_mhs_mentah['Motivasi'].values[0]}', "
    f"Kultur='{contoh_mhs_mentah['Kultur Kerja'].values[0]}'"
)
print(f"  • Prediksi Karir    : >>> {pred_label.upper()} <<<")
print("  " + "-" * 52)
for kelas, prob in zip(loaded_le.classes_, probabilitas):
    bar_len = int(round(prob * 25))
    bar_visual = "█" * bar_len
    print(f"  - {kelas.upper():<8} : {prob * 100:>6.2f}%  |{bar_visual:<25}|")
print("  " + "-" * 52)
print("\n" + LINE_DOUBLE)
print("PROSES SELESAI — MODEL PIPELINE (.PKL) TELAH DIEKSPOR & SIAP DIGUNAKAN".center(86))
print(LINE_DOUBLE + "\n")