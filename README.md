# Healthcare-Diabetes — Preprocessing & K-means Clustering

A two-phase data-mining project on the **Healthcare-Diabetes** dataset:

1. **Phase 2 — Preprocessing.** Load the raw dataset, handle invalid zero values, impute missing data, cap outliers with the IQR method, drop the `Id` column, and standardise numerical features with `StandardScaler`.
2. **K-means clustering analysis.** Run K-means on the preprocessed data with multiple `K` values, evaluate with the Elbow method and silhouette analysis, and visualise the resulting clusters in 2-D using PCA.

The repo also bundles the lab PDFs and an Arabic-language explanation document.

---

## Features

- **End-to-end preprocessing notebook** (`preprocessingHealthycare_dataset.ipynb`) plus two compact phase-2 notebooks.
- **Data quality fixes** — replaces invalid zeros in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI` with NaN, then imputes by mean/median per column.
- **Outlier handling** — IQR capping on `Insulin` and `DiabetesPedigreeFunction`.
- **Feature scaling** — `StandardScaler` over all numerical columns (excluding the binary `Outcome`).
- **K-means workflow** — Elbow method for K=2..10, silhouette score per K, PCA-based 2-D scatter, and comparison against the true `Outcome` label.
- **Reproducible artefacts** — preprocessed CSV checked in, ready to feed straight into the clustering script.

---

## Tech Stack

| Layer            | Tools                              |
| ---------------- | ---------------------------------- |
| Data wrangling   | pandas, NumPy                      |
| Visualisation    | matplotlib, seaborn                |
| Preprocessing    | scikit-learn (`StandardScaler`)    |
| Clustering       | scikit-learn (`KMeans`, silhouette, PCA) |
| Notebook         | Jupyter                            |

---

## Project Structure

```
preprocssing part for Hala/
├── Healthcare-Diabetes.csv                     # Raw dataset (Pima Indians-style diabetes data)
├── archive.zip                                 # Original archive of the dataset
├── Phase2.ipynb                                # Phase 2 — basic preprocessing
├── Phase2_with_Normalization.ipynb             # Phase 2 — with feature scaling
├── preprocessingHealthycare_dataset.ipynb      # Full preprocessing walkthrough
├── Preprocessed_dataset.csv                    # Cleaned, scaled dataset
├── kmeans_clustering_analysis.py               # K-means Elbow + Silhouette + PCA
├── شرح بالعربية k means clustering.docx         # Arabic explanation of K-means
├── Data Preprocessing - Python.pdf             # Lab handout — preprocessing
├── Lab2_Data Exploration and Visualization using Python 2.pdf
├── requseted Tip.jpeg                          # Reference image
├── requirements.txt                            # Python dependencies
└── .gitignore
```

---

## The Dataset

`Healthcare-Diabetes.csv` is a Pima Indians-style diabetes dataset with the following columns:

| Column                       | Description                                         |
| ---------------------------- | --------------------------------------------------- |
| `Id`                         | Row identifier (dropped during preprocessing)       |
| `Pregnancies`                | Number of times pregnant                            |
| `Glucose`                    | Plasma glucose concentration                        |
| `BloodPressure`              | Diastolic blood pressure (mm Hg)                    |
| `SkinThickness`              | Triceps skinfold thickness (mm)                    |
| `Insulin`                    | 2-Hour serum insulin (mu U/ml)                      |
| `BMI`                        | Body mass index (kg/m²)                             |
| `DiabetesPedigreeFunction`   | Diabetes pedigree function score                    |
| `Age`                        | Age in years                                        |
| `Outcome`                    | Target — 0 = non-diabetic, 1 = diabetic            |

For the columns where a value of zero is medically implausible (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`), the preprocessing step replaces zeros with `NaN` before imputation.

---

## Prerequisites

- **Python 3.9 +**
- The repo already contains both the raw and preprocessed CSVs — no external download needed.

---

## Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/essamkhalifa0284/preprocessingHealthycare_dataset.git
   cd preprocessingHealthycare_dataset
   ```

2. **Create a virtual environment**

   ```bash
   # Windows (PowerShell)
   python -m venv venv
   venv\Scripts\Activate.ps1

   # macOS / Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**

   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## Usage

### 1. Run the preprocessing notebook

```bash
jupyter notebook preprocessingHealthycare_dataset.ipynb
# or the compact phase-2 notebooks:
jupyter notebook Phase2.ipynb
jupyter notebook Phase2_with_Normalization.ipynb
```

Run the cells top-to-bottom. The notebook reads `Healthcare-Diabetes.csv`, performs the cleaning steps, and writes `Preprocessed_dataset.csv` to the project root.

### 2. Run K-means clustering

⚠️ **Path adjustment required.** `kmeans_clustering_analysis.py` was originally developed in a Linux sandbox and contains hard-coded paths like `/home/claude/cleaned_preprocessed.csv` and `/mnt/user-data/outputs/...`. Before running locally, edit the script:

- Change the input read path to `Preprocessed_dataset.csv` (in the same folder), e.g.
  ```python
  df = pd.read_csv('Preprocessed_dataset.csv')
  ```
- Change every `/mnt/user-data/outputs/...` `plt.savefig(...)` path to a local folder, e.g. `outputs/01_elbow_method.png`, and create that folder.

Then:

```bash
python kmeans_clustering_analysis.py
```

The script:

1. Computes WCSS / inertia for `K = 2..10` and saves an Elbow plot.
2. Runs silhouette analysis at each K and saves per-K silhouette plots.
3. Fits the chosen K, projects the points to 2-D with PCA, and plots the clusters.
4. Compares cluster labels to the true `Outcome` (when available) for sanity checking.

---

## Preprocessing Pipeline (summary)

1. **Load** `Healthcare-Diabetes.csv` with pandas.
2. **EDA** — print shape, dtypes, null counts, and `describe()`; plot Glucose distribution, Insulin boxplot, and Outcome class balance.
3. **Replace invalid zeros** — `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI` → NaN.
4. **Impute** — `Glucose`, `BloodPressure`, `BMI` filled with the column mean; `SkinThickness` and `Insulin` filled with the median (more robust to skew).
5. **Cap outliers** — IQR-based winsorisation on `Insulin` and `DiabetesPedigreeFunction` (`±1.5 × IQR`).
6. **Drop `Id`** — not informative for modelling.
7. **Standardise** — `StandardScaler` on every numerical feature except `Outcome`.
8. **Save** to `Preprocessed_dataset.csv`.

---

## Notes & Caveats

- **`pandas.fillna(..., inplace=True)`** is used in the notebooks. With pandas 2.2+ this emits a `FutureWarning`; if you upgrade pandas, switch to assignment form (`df[col] = df[col].fillna(...)`).
- **Hard-coded paths in `kmeans_clustering_analysis.py`** — see the *Run K-means clustering* section above. Adjust before running locally.
- **Matplotlib style** — the script uses `seaborn-v0_8-darkgrid`. On older matplotlib versions you may need `seaborn-darkgrid` instead.

---

## License

Released for educational / lab-coursework purposes. Add a license of your choice (MIT, Apache-2.0, …) before publishing widely.

---

## Author

Built by Essam — preprocessing + clustering coursework (2025 / 2026).
