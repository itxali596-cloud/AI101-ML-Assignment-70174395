# Run guide

Everything is seeded (`SEED = 42`). Run the notebooks first, then build the reports.

## 1. A1 — Breast Cancer (no download, CPU)

```bash
jupyter nbconvert --to notebook --execute --inplace A1_Breast_Cancer/A1_notebook.ipynb
```

Produces `A1_Breast_Cancer/figures/*.png` and `A1_Breast_Cancer/metrics.json`.

## 2. B3 — Clothing Reviews (Kaggle data, CPU)

> B3 builds a large sparse TF-IDF matrix and fits 12 pipelines. It needs roughly
> 4–6 GB of RAM; if your laptop is low on memory, run it on **Kaggle** or **Colab**
> (the assignment recommends this for large TF-IDF matrices). `n_jobs=1` is set on
> purpose so the notebook also runs on Windows without joblib worker crashes.

Put the CSV here:

```text
B3_Clothing_Reviews/data/Womens Clothing E-Commerce Reviews.csv
```

```bash
# or download it with the Kaggle API
kaggle datasets download -d nicapotato/womens-ecommerce-clothing-reviews --unzip -p B3_Clothing_Reviews/data/
```

Then run it (locally, or upload to Colab/Kaggle):

```bash
jupyter nbconvert --to notebook --execute --inplace B3_Clothing_Reviews/B3_notebook.ipynb
```

Produces `B3_Clothing_Reviews/figures/*.png` and `B3_Clothing_Reviews/metrics.json`.

## 3. C1 — English → Urdu (GPU, internet)

Use **Google Colab** (Runtime → Change runtime type → T4 GPU) or **Kaggle**
(Settings → Accelerator → GPU, Internet → On).

1. Upload `C1_EN_UR_Translation/C1_notebook.ipynb`.
2. Runtime → Run all (≈40–60 min).
3. Download the executed notebook and these files from the working directory:
   * `C1_notebook.ipynb` (executed, with outputs)
   * `metrics.json`
   * `figures/` (at least `fig_loss.png`)
4. Put them back into `C1_EN_UR_Translation/`.

## 4. Build the three report PDFs

```bash
python tools/build_reports.py
```

This reads each task's `metrics.json` and `figures/` and writes:

```text
A1_Breast_Cancer/report/70174395_A1_Report.pdf
B3_Clothing_Reviews/report/70174395_B3_Report.pdf
C1_EN_UR_Translation/report/70174395_C1_Report.pdf
```

Each is A4, two columns, 9–10 pt, with the mandatory section order and the AI Use
Disclosure. If a `metrics.json` is missing, the PDF is still built with
"run the notebook first" placeholders so you can check the layout.

## 5. Commit and push

```bash
git add .
git commit -m "results: executed notebooks, figures, metrics and reports"
git push origin main
```

Then tag the final version:

```bash
git tag -a submission -m "Final submission - AI101 ML Assignment"
git push origin submission
```

Make the repository **Public** before the deadline (Settings → General → Danger Zone).
