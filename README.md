# AI101 — Machine Learning Assignment (Three Data Modalities)

**Student:** Ali Khalid  
**Roll No.:** 70174395  
**Section:** A  
**Course:** Introduction to Artificial Intelligence (AI-101), Fall 2026  
**Instructor:** Dr. Muhammad Awais, AI Architect, Department of Intelligent Systems, The University of Lahore  
**Repository:** https://github.com/itxali596-cloud/AI101-ML-Assignment-70174395

One task from each pool, as required.

| Pool | Task | Title | Notebook | Report |
|------|------|-------|----------|--------|
| A (Numerical) | **A1** | Breast Cancer Diagnosis | [`A1_Breast_Cancer/A1_notebook.ipynb`](A1_Breast_Cancer/A1_notebook.ipynb) | [`report/70174395_A1_Report.pdf`](A1_Breast_Cancer/report/70174395_A1_Report.pdf) |
| B (Numerical + Text) | **B3** | Clothing Review Star Rating | [`B3_Clothing_Reviews/B3_notebook.ipynb`](B3_Clothing_Reviews/B3_notebook.ipynb) | [`report/70174395_B3_Report.pdf`](B3_Clothing_Reviews/report/70174395_B3_Report.pdf) |
| C (Sequence-to-Sequence) | **C1** | English → Urdu Translation | [`C1_EN_UR_Translation/C1_notebook.ipynb`](C1_EN_UR_Translation/C1_notebook.ipynb) | [`report/70174395_C1_Report.pdf`](C1_EN_UR_Translation/report/70174395_C1_Report.pdf) |

No bonus tasks were attempted.

## Repository layout

```text
AI101-ML-Assignment-70174395/
├── README.md
├── AI_DISCLOSURE.md
├── requirements.txt
├── .gitignore
├── A1_Breast_Cancer/
│   ├── A1_notebook.ipynb      <- executed notebook (outputs saved)
│   ├── figures/               <- all figures used in the report
│   ├── metrics.json           <- machine-readable results (for the report)
│   ├── data/README.md         <- how the data is obtained
│   └── report/
│       ├── 70174395_A1_Report.pdf
│       └── source/
├── B3_Clothing_Reviews/       <- same layout
└── C1_EN_UR_Translation/      <- same layout
```

## How to run

All notebooks fix `SEED = 42` and must be run top to bottom. Full step-by-step
instructions are in [`tools/README.md`](tools/README.md). Short version:

1. Run A1 (no download, CPU).
2. Put the B3 CSV in `B3_Clothing_Reviews/data/` and run B3.
3. Run C1 on Colab/Kaggle with a GPU and internet.
4. `python tools/build_reports.py` to build the three PDFs from `metrics.json` + `figures/`.
5. Commit, tag `submission`, and push.

### A1 — Breast Cancer (runs anywhere)
```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace A1_Breast_Cancer/A1_notebook.ipynb
```
The dataset ships with scikit-learn (`load_breast_cancer`), so no download is needed.

### B3 — Clothing Reviews (Kaggle)
1. Download the dataset: <https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews>
2. Either put `Womens Clothing E-Commerce Reviews.csv` in `B3_Clothing_Reviews/data/`, or attach the
   Kaggle dataset (the notebook auto-detects `/kaggle/input/...`).
3. Run the notebook top to bottom.

### C1 — English → Urdu (GPU)
Run on **Google Colab** (Runtime → Change runtime type → T4 GPU) or **Kaggle**
(Settings → Accelerator → GPU, Internet → On). It downloads OPUS-100 and the pretrained
MarianMT model, trains the GRU encoder–decoder, and evaluates on the 2,000 test pairs.

## Reproducibility and leakage

* Every random seed is fixed to `42` (NumPy, scikit-learn, PyTorch).
* All preprocessing (scalers, encoders, TF-IDF, vocabularies, imputers) is fitted on the
  training split only.
* A1: stratified 80/20 split, 5-fold stratified CV on the training set only; test set used once.
* B3: stratified 70/15/15 split; hyperparameters chosen on validation, test used once.
  `Recommended IND` is **not** used as an input (leakage rule).
* C1: train/validation/test splits are the official OPUS-100 splits; vocabularies built on
  training data only.

## Data

Datasets and model checkpoints are **not** committed (see `.gitignore`). Each task's
`data/README.md` explains exactly how to obtain the data.

## Reports

Each report is two pages, double column, and follows the mandatory section order:
Introduction, Problem Statement, Dataset Used, Dataset Statistics, Methodology
(learning setting / data split / parameter settings), Results and Analysis, Conclusion,
AI Use Disclosure, References. Every number in a report comes from the corresponding
`metrics.json` / notebook output.
