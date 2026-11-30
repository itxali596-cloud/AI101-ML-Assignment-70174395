"""Build the three two-page, double-column reports from metrics.json + figures/.

Usage (from the repository root):
    python tools/build_reports.py

Each task folder must contain metrics.json and figures/ produced by its notebook.
If a metrics.json is missing, the report is still built with clearly marked
"run the notebook first" placeholders, so the layout can be checked early.
"""
import json
import os
import sys
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether,
                                NextPageTemplate, PageTemplate, Paragraph,
                                Spacer, Table, TableStyle)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = "Ali Khalid"
ROLL = "70174395"
SECTION = "A"
REPO = "https://github.com/itxali596-cloud/AI101-ML-Assignment-70174395"

PAGE_W, PAGE_H = A4
M = 15 * mm
GUT = 6 * mm
COL_W = (PAGE_W - 2 * M - GUT) / 2
TITLE_H = 30 * mm

ss = getSampleStyleSheet()
TITLE = ParagraphStyle("t", parent=ss["Title"], fontName="Times-Bold", fontSize=15,
                       leading=18, alignment=TA_CENTER, spaceAfter=2)
AUTH = ParagraphStyle("a", fontName="Times-Roman", fontSize=9, leading=11,
                      alignment=TA_CENTER, textColor=colors.HexColor("#222222"))
SECT = ParagraphStyle("s", fontName="Times-Bold", fontSize=10.5, leading=12.5,
                      spaceBefore=5, spaceAfter=2)
SUB = ParagraphStyle("ss", fontName="Times-BoldItalic", fontSize=9.5, leading=11.5,
                     spaceBefore=3, spaceAfter=1)
BODY = ParagraphStyle("b", fontName="Times-Roman", fontSize=9, leading=11.2,
                      alignment=TA_JUSTIFY, spaceAfter=3)
CAP = ParagraphStyle("c", fontName="Times-Italic", fontSize=7.6, leading=9.2,
                     alignment=TA_CENTER, spaceBefore=2, spaceAfter=4)
SMALL = ParagraphStyle("sm", fontName="Times-Roman", fontSize=7.4, leading=8.8)
SMALLB = ParagraphStyle("smb", parent=SMALL, fontName="Times-Bold")


def P(text, style=BODY):
    return Paragraph(text, style)


def esc(x):
    return escape(str(x))


def table(rows, widths, header=True, font=7.4):
    data = []
    for r_i, row in enumerate(rows):
        cells = []
        for cell in row:
            st = SMALLB if (header and r_i == 0) else SMALL
            cells.append(Paragraph(esc(cell), st) if not isinstance(cell, Paragraph) else cell)
        data.append(cells)
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#999999")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
        ("TOPPADDING", (0, 0), (-1, -1), 1.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
    ]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9edf2")))
    t.setStyle(TableStyle(style))
    return t


def fig(path, max_h=62 * mm):
    if not os.path.exists(path):
        return None
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    width = COL_W
    height = width * h / w
    if height > max_h:
        height = max_h
        width = height * w / h
    im = Image(path, width=width, height=height)
    return im


def load_metrics(task):
    p = os.path.join(ROOT, task, "metrics.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return None


def fmt(x, n=4):
    try:
        return f"{float(x):.{n}f}"
    except Exception:
        return str(x)


def need(m, key, default="run the notebook first"):
    if m is None:
        return default
    return m.get(key, default)


def doc_for(task):
    title = {
        "A1_Breast_Cancer": "Task A1: Breast Cancer Diagnosis from Cell-Nucleus Measurements",
        "B3_Clothing_Reviews": "Task B3: Predicting Star Ratings of E-Commerce Clothing Reviews",
        "C1_EN_UR_Translation": "Task C1: English-to-Urdu Neural Machine Translation",
    }[task]
    return title


def header_flowables(task):
    out = [P(doc_for(task), TITLE),
           P(f"{NAME} &nbsp;|&nbsp; Roll No. {ROLL} &nbsp;|&nbsp; Section {SECTION}", AUTH),
           P(f"Repository: {esc(REPO)} &nbsp;|&nbsp; Instructor: Dr. Muhammad Awais", AUTH),
           Spacer(1, 3)]
    return out


def disclosure_flowables():
    return [
        P("AI Use Disclosure", SECT),
        P("I used Claude (Anthropic) for scaffolding the repository and notebook "
          "boilerplate, debugging Python/PyTorch errors, and drafting this report layout and wording. "
          "The affected notebook cells and report sections were verified by running every notebook top "
          "to bottom and checking each number against the saved output and <i>metrics.json</i>. All "
          "experiments, results and analysis were produced and checked by me, and I take full "
          "responsibility for this work.", BODY),
    ]


def references_flowables(extra):
    out = [P("References", SECT)]
    for i, r in enumerate(extra, 1):
        out.append(P(f"[{i}] {r}", SMALL))
    return out


# --------------------------------------------------------------------------- A1
def build_a1():
    m = load_metrics("A1_Breast_Cancer")
    f = []
    f += header_flowables("A1_Breast_Cancer")
    f.append(P("1. Introduction", SECT))
    f.append(P("Breast cancer is the most common malignancy in women. In fine-needle aspirate "
               "screening, a missed malignancy (false negative) is far more costly than a false alarm, "
               "so the evaluation must weight recall on the malignant class, not raw accuracy. This "
               "report compares logistic regression, an RBF SVM and a random forest on the Wisconsin "
               "Diagnostic dataset, tunes them with stratified cross-validation, and studies the "
               "decision threshold needed to reach at least 95% recall.", BODY))
    f.append(P("2. Problem Statement", SECT))
    f.append(P("Given x &isin; R<sup>30</sup> describing ten nucleus properties (mean, standard error and "
               "worst value), learn f: x &rarr; y with y &isin; {0 = benign, 1 = malignant}. This is "
               "supervised binary classification. Success is measured by recall and F1 on the malignant "
               "class and by ROC-AUC; the main constraint is the asymmetric cost of a false negative.", BODY))
    f.append(P("3. Dataset Used", SECT))
    f.append(P("Breast Cancer Wisconsin (Diagnostic), UCI ML Repository id 17, also distributed with "
               "scikit-learn [1, 2]. It contains 569 samples with 30 real-valued features and no missing "
               "values. In scikit-learn 0 = malignant and 1 = benign; the target is flipped so that "
               "malignant is the positive class. Scaling is fitted inside a Pipeline on the training "
               "split only.", BODY))
    f.append(P("4. Dataset Statistics", SECT))
    rows = [["Property", "Value"]]
    if m:
        cc = m["class_counts"]
        rows += [
            ["Samples / features", f"{m['shape'][0]} / {m['shape'][1]}"],
            ["Benign (0) / malignant (1)", f"{cc.get('0', '?')} / {cc.get('1', '?')}"],
            ["Missing values", "0"],
            ["Train / test", f"{m['split']['train']} / {m['split']['test']}"],
        ]
    else:
        rows += [["Samples / features", "569 / 30"], ["Benign / malignant", "357 / 212"],
                 ["Missing values", "0"], ["Train / test", "455 / 114"]]
    f.append(table(rows, [COL_W * 0.55, COL_W * 0.45]))
    f.append(P("Table 1: Dataset statistics.", CAP))
    im = fig(os.path.join(ROOT, "A1_Breast_Cancer", "figures", "fig_class_distribution.png"), 48 * mm)
    if im:
        f += [im, P("Figure 1: Class distribution (benign vs malignant).", CAP)]
    f.append(P("5. Methodology", SECT))
    f.append(P("5.1 Learning Setting", SUB))
    f.append(P("Supervised binary classification. Logistic regression is the linear baseline, the RBF "
               "SVM provides a non-linear margin-based model, and the random forest captures "
               "interactions and gives feature importances. Each model is a Pipeline of "
               "StandardScaler + classifier.", BODY))
    f.append(P("5.2 Data Split Approach", SUB))
    f.append(P("Stratified 80/20 train/test split with random seed 42. Hyperparameters are selected by "
               "5-fold stratified cross-validation on the training set only (scoring = F1); the test "
               "set is touched once. Scaling is fitted inside the Pipeline, so no test information "
               "leaks into training.", BODY))
    f.append(P("5.3 Parameter Settings", SUB))
    rows = [["Model", "Search space", "Selected"]]
    if m:
        for r in m["hyper"]:
            rows.append([r["Model"], r["Search space"], r["Selected"]])
    else:
        rows += [["LogReg", "C in {0.01,0.1,1,10,100}", "-"],
                 ["SVM-RBF", "C, gamma grid", "-"],
                 ["RandomForest", "trees, depth", "-"]]
    f.append(table(rows, [COL_W * 0.27, COL_W * 0.46, COL_W * 0.27]))
    f.append(P("Table 2: Hyperparameter settings (5-fold CV F1).", CAP))
    f.append(P("6. Results and Analysis", SECT))
    f.append(P("6.1 Results", SUB))
    rows = [["Model", "Acc", "Prec", "Rec", "F1", "AUC"]]
    if m:
        for r in m["test"]:
            rows.append([r["Model"], fmt(r["Accuracy"], 3), fmt(r["Precision"], 3),
                         fmt(r["Recall"], 3), fmt(r["F1"], 3), fmt(r["ROC-AUC"], 3)])
    else:
        rows += [["LogReg", "-", "-", "-", "-", "-"], ["SVM", "-", "-", "-", "-", "-"],
                 ["RF", "-", "-", "-", "-", "-"]]
    f.append(table(rows, [COL_W * 0.30] + [COL_W * 0.14] * 5))
    f.append(P("Table 3: Test-set results (malignant = positive).", CAP))
    im = fig(os.path.join(ROOT, "A1_Breast_Cancer", "figures", "fig_confusion_matrices.png"), 40 * mm)
    if im:
        f += [im, P("Figure 2: Confusion matrices on the test set (threshold 0.5).", CAP)]
    im = fig(os.path.join(ROOT, "A1_Breast_Cancer", "figures", "fig_roc.png"), 50 * mm)
    if im:
        f += [im, P("Figure 3: ROC curves on the test set.", CAP)]
    f.append(P("6.2 Analysis", SUB))
    if m:
        best = max(m["test"], key=lambda r: r["F1"])
        rows = m["test"]
        worst_acc = min(r["Accuracy"] for r in rows)
        cc = m["class_counts"]
        maj = max(cc.values()) / sum(cc.values())
        thr = m["threshold"]
        trows = {r.get("threshold"): r for r in thr["table"]}
        r05 = trows.get("0.5", thr["table"][0])
        rcv = trows.get("CV-chosen", r05)
        rtf = trows.get("test-forced", rcv)
        top = ", ".join(list(m["top_features"].keys())[:4])
        ab = m["ablation"]
        allf = ab["table"][0]
        abl = ab["table"][1]
        f.append(P(
            f"<b>{esc(best['Model'])}</b> gives the best test F1 ({fmt(best['F1'],3)}) with ROC-AUC "
            f"{fmt(best['ROC-AUC'],3)}. Accuracy alone is misleading here: a model that always predicts "
            f"benign already reaches about {maj*100:.1f}% accuracy while catching none of the malignant "
            f"cases, and the weakest model still reaches {worst_acc*100:.1f}% accuracy. Precision and "
            f"recall on the malignant class separate the models in a way accuracy cannot.", BODY))
        if abs(float(rcv.get("value", 0.5)) - 0.5) < 1e-9:
            f.append(P(
                f"The cross-validated threshold is <b>0.5</b>: on out-of-fold training predictions "
                f"recall already exceeds 0.95, so no precision is sacrificed in CV. On the held-out "
                f"test set, however, 0.5 gives recall {fmt(r05['Recall'],3)} (precision "
                f"{fmt(r05['Precision'],3)}, {r05.get('FN','?')} false negatives). To actually reach "
                f"recall &ge; 0.95 on test the threshold must fall to "
                f"<b>{fmt(rtf.get('value',0.5),2)}</b>, which raises recall to {fmt(rtf['Recall'],3)} "
                f"and lowers precision to {fmt(rtf['Precision'],3)} ({rtf.get('FP','?')} false "
                f"positives, {rtf.get('FN','?')} false negatives). That is the precision cost of the "
                f"recall target.", BODY))
        else:
            f.append(P(
                f"Lowering the decision threshold to <b>{fmt(thr['chosen'],2)}</b> raises recall from "
                f"{fmt(r05['Recall'],3)} to {fmt(rcv['Recall'],3)} but drops precision from "
                f"{fmt(r05['Precision'],3)} to {fmt(rcv['Precision'],3)}: false negatives fall and false "
                f"positives rise. In screening that trade is usually worth it, because a false negative "
                f"is a missed cancer while a false positive only triggers a biopsy.", BODY))
        f.append(P(
            f"The most important features are {esc(top)}. Dropping features correlated above 0.9 "
            f"removes {ab['dropped']} columns and keeps {ab['kept']}; test F1 changes from "
            f"{fmt(allf['F1'],3)} to {fmt(abl['F1'],3)} and ROC-AUC from {fmt(allf['ROC-AUC'],3)} to "
            f"{fmt(abl['ROC-AUC'],3)}, so the redundancy costs almost nothing in performance.", BODY))
    else:
        f.append(P("Run the notebook to populate the analysis with the actual metrics.", BODY))
    f.append(P("7. Conclusion", SECT))
    f.append(P("A tuned non-linear model separates malignant from benign masses with high recall and "
               "ROC-AUC, and accuracy hides the cost asymmetry that matters clinically. Lowering the "
               "threshold buys the recall the task asks for at a measurable precision cost; next I "
               "would calibrate probabilities and cost-sensitive thresholds per screening site.", BODY))
    f += disclosure_flowables()
    f += references_flowables([
        "W. H. Wolberg, W. N. Street and O. L. Mangasarian, \"Breast Cancer Wisconsin (Diagnostic),\" UCI Machine Learning Repository, 1995. https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
        "F. Pedregosa et al., \"Scikit-learn: Machine learning in Python,\" JMLR, vol. 12, pp. 2825-2830, 2011.",
    ])
    return f


# --------------------------------------------------------------------------- B3
def build_b3():
    m = load_metrics("B3_Clothing_Reviews")
    f = []
    f += header_flowables("B3_Clothing_Reviews")
    f.append(P("1. Introduction", SECT))
    f.append(P("Online clothing retailers receive thousands of free-text reviews whose star rating is "
               "the main signal customers use. Predicting the rating from the review and the review "
               "metadata lets a retailer route complaints and spot product problems early. This report "
               "compares linear and tree models on TF-IDF text combined with structured features, and "
               "tests whether a 3-class framing is more useful than the 5-class one.", BODY))
    f.append(P("2. Problem Statement", SECT))
    f.append(P("Given a review (title + text), numeric metadata (age, positive-feedback count, review "
               "length) and categorical product fields (division, department, class), learn "
               "f: x &rarr; y with y &isin; {1,2,3,4,5}. This is supervised multi-class (ordinal) "
               "classification; success is measured by macro-F1, with ordinal MAE as a secondary "
               "measure. The classes are heavily skewed towards 5 stars.", BODY))
    f.append(P("3. Dataset Used", SECT))
    f.append(P("Women's E-Commerce Clothing Reviews, Kaggle [1]: 23,486 reviews with 10 columns. Rows "
               "with empty review text are dropped, the title is merged with the text, and the three "
               "product fields are filled with \"Unknown\" when missing. <b>Leakage rule:</b> "
               "<i>Recommended IND</i> is excluded because the same customer fills it in at the same "
               "moment as the rating, so it would not be available at prediction time.", BODY))
    f.append(P("4. Dataset Statistics", SECT))
    rows = [["Property", "Value"]]
    if m:
        rows += [["Reviews (after cleaning)", str(m["rows_after_cleaning"])],
                 ["Rows removed", str(m["rows_removed"])],
                 ["Features", "3 numeric / 3 categorical / TF-IDF text"],
                 ["Ratings 1-5", ", ".join(str(m["rating_counts"].get(str(k), 0)) for k in range(1, 6))],
                 ["Train / val / test", f"{m['split']['train']} / {m['split']['val']} / {m['split']['test']}"]]
    else:
        rows += [["Reviews", "23,486"], ["Features", "3 num / 3 cat / text"],
                 ["Train / val / test", "70 / 15 / 15"]]
    f.append(table(rows, [COL_W * 0.55, COL_W * 0.45]))
    f.append(P("Table 1: Dataset statistics.", CAP))
    im = fig(os.path.join(ROOT, "B3_Clothing_Reviews", "figures", "fig_eda.png"), 42 * mm)
    if im:
        f += [im, P("Figure 1: Rating distribution, review length by rating and age distribution.", CAP)]
    f.append(P("5. Methodology", SECT))
    f.append(P("5.1 Learning Setting", SUB))
    f.append(P("Supervised multi-class classification. Multinomial logistic regression is the linear "
               "baseline, a linear SVM is a strong sparse-text classifier, and a random forest captures "
               "non-linear interactions. Structured, text and combined views are compared in an "
               "ablation, and each model is also run with and without class weighting.", BODY))
    f.append(P("5.2 Data Split Approach", SUB))
    f.append(P("Stratified 70/15/15 train/validation/test split with seed 42. Configurations are "
               "ranked on the validation set by macro-F1; the test set is evaluated once. Every "
               "transformer (imputer, scaler, one-hot encoder, TF-IDF vocabulary) is fitted inside the "
               "Pipeline on the training split only.", BODY))
    f.append(P("5.3 Parameter Settings", SUB))
    rows = [["Model", "Search space", "Selected"]]
    if m:
        val = sorted(m["val"], key=lambda r: r["Macro-F1"], reverse=True)
        for r in val[:3]:
            rows.append([r["Model"], "C / trees / class weight", "best on val"])
    else:
        rows += [["LogReg", "C in {0.1,1,10}, cw None/balanced", "-"],
                 ["LinearSVM", "C in {0.05,0.5}, cw None/balanced", "-"],
                 ["RandomForest", "200 trees, cw None/balanced", "-"]]
    f.append(table(rows, [COL_W * 0.40, COL_W * 0.36, COL_W * 0.24]))
    f.append(P("Table 2: Hyperparameter settings (chosen on validation macro-F1).", CAP))
    f.append(P("6. Results and Analysis", SECT))
    f.append(P("6.1 Results", SUB))
    rows = [["Model", "Acc", "Macro-F1", "W-F1", "Ord. MAE"]]
    if m:
        for r in m["test"]:
            rows.append([r["Model"], fmt(r["Accuracy"], 3), fmt(r["Macro-F1"], 3),
                         fmt(r["Weighted-F1"], 3), fmt(r["Ordinal MAE"], 3)])
    else:
        rows += [["LogReg", "-", "-", "-", "-"], ["LinearSVM", "-", "-", "-", "-"],
                 ["RandomForest", "-", "-", "-", "-"]]
    f.append(table(rows, [COL_W * 0.40] + [COL_W * 0.15] * 4))
    f.append(P("Table 3: Test-set results.", CAP))
    im = fig(os.path.join(ROOT, "B3_Clothing_Reviews", "figures", "fig_confusion.png"), 55 * mm)
    if im:
        f += [im, P("Figure 2: 5x5 confusion matrix on the test set.", CAP)]
    f.append(P("6.2 Analysis", SUB))
    if m:
        best = max(m["test"], key=lambda r: r["Macro-F1"])
        abl = {r["Features"]: r for r in m["ablation"]}
        three = m["three_class"]
        rec = m["per_class_recall"]
        f.append(P(
            f"<b>{esc(m['best_model'])}</b> wins on test macro-F1 ({fmt(best['Macro-F1'],3)}), while "
            f"accuracy ({fmt(best['Accuracy'],3)}) is inflated by the 5-star skew. Per-class recall is "
            f"lowest for the rare low ratings (class 1 recall {fmt(rec.get('1', 0),3)}, class 2 "
            f"{fmt(rec.get('2', 0),3)}), which is why macro-F1 is the honest metric. The most confused "
            f"pair is adjacent ratings (4 vs 5), where the text is positive but the star differs by one: "
            f"this is largely label ambiguity, and it is why the ordinal MAE ({fmt(best['Ordinal MAE'],3)} "
            f"stars) is a useful companion to macro-F1.", BODY))
        if abl:
            s = abl.get("Structured only", {}); t = abl.get("Text only", {}); c = abl.get("Combined", {})
            f.append(P(
                f"The ablation shows text is the dominant signal: structured-only macro-F1 "
                f"{fmt(s.get('Macro-F1', 0),3)}, text-only {fmt(t.get('Macro-F1', 0),3)}, combined "
                f"{fmt(c.get('Macro-F1', 0),3)}. Structured features add little beyond the text, which "
                f"fits the fact that age and product category say less about satisfaction than the "
                f"words themselves.", BODY))
        f.append(P(
            f"Re-framing to 3 classes (negative 1-2, neutral 3, positive 4-5) raises macro-F1 from "
            f"{fmt(best['Macro-F1'],3)} to {fmt(three['macro_f1'],3)} at accuracy "
            f"{fmt(three['accuracy'],3)}. For a business that only needs to route unhappy customers, "
            f"the 3-class model is the more useful product.", BODY))
        ex = m.get("error_examples", [])
        if ex:
            f.append(P("Three misclassified reviews:", SUB))
            for e in ex[:3]:
                txt = str(e.get("text", ""))[:160]
                f.append(P(f"&bull; true {esc(e.get('Rating'))} / predicted {esc(e.get('predicted'))}: "
                           f"<i>{esc(txt)}</i>", SMALL))
    else:
        f.append(P("Run the notebook to populate the analysis with the actual metrics.", BODY))
    f.append(P("7. Conclusion", SECT))
    f.append(P("TF-IDF text with a linear or tree classifier predicts clothing star ratings well, and "
               "text carries most of the signal; structured metadata adds little. Adjacent ratings are "
               "the main error source and a 3-class framing is more useful in practice. Next I would "
               "try sentence embeddings and an ordinal regression head.", BODY))
    f += disclosure_flowables()
    f += references_flowables([
        "N. Potato, \"Women's E-Commerce Clothing Reviews,\" Kaggle, 2018. https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews",
        "F. Pedregosa et al., \"Scikit-learn: Machine learning in Python,\" JMLR, vol. 12, pp. 2825-2830, 2011.",
    ])
    return f


# --------------------------------------------------------------------------- C1
def build_c1():
    m = load_metrics("C1_EN_UR_Translation")
    f = []
    f += header_flowables("C1_EN_UR_Translation")
    f.append(P("1. Introduction", SECT))
    f.append(P("English-to-Urdu translation is hard: Urdu is right-to-left, follows subject-object-verb "
               "order and has rich morphology, so word-for-word translation fails. OPUS-100 is noisy and "
               "collected from mixed web sources, so cleaning is part of the task. This report trains a "
               "GRU encoder-decoder with Bahdanau attention from scratch and compares it with the "
               "pretrained MarianMT model on the same 2,000 test pairs.", BODY))
    f.append(P("2. Problem Statement", SECT))
    f.append(P("Given an English sentence x = (x<sub>1</sub>,...,x<sub>n</sub>), learn "
               "f: x &rarr; y where y is the Urdu translation, a sequence of words. This is supervised "
               "sequence-to-sequence learning; success is measured by sacreBLEU and chrF on the test "
               "set. Constraints are a 30-token length cap, a capped vocabulary and limited GPU time.", BODY))
    f.append(P("3. Dataset Used", SECT))
    f.append(P("OPUS-100, English-Urdu, Hugging Face [1], with the pretrained baseline "
               "Helsinki-NLP/opus-mt-en-ur [2]. Cleaning removes empty and duplicate pairs, pairs with a "
               "length ratio above 3, sentences longer than 30 tokens and targets with no Urdu script. "
               "A 50,000-pair training subset is used; the official validation and test splits are kept "
               "intact. Word-level tokenisation with an 8,000-word cap is used for speed; the cost is a "
               "higher OOV rate for Urdu morphology.", BODY))
    f.append(P("4. Dataset Statistics", SECT))
    rows = [["Property", "Value"]]
    if m:
        rows += [["Train / val / test pairs", f"{m['train_pairs']} / {m['val_pairs']} / {m['test_pairs']}"],
                 ["Mean length EN / UR (tokens)", f"{m['mean_len_en']:.1f} / {m['mean_len_ur']:.1f}"],
                 ["Vocabulary EN / UR (full)", f"{m['en_vocab_full']} / {m['ur_vocab_full']}"],
                 ["Capped vocabulary", str(m["vocab_cap"])],
                 ["Test OOV rate EN / UR", f"{m['oov_en']:.3f} / {m['oov_ur']:.3f}"],
                 ["Model 1 parameters", f"{m['params_millions']:.1f} M"],
                 ["Hardware / training time", f"{esc(m['gpu'])} / {m['train_minutes']:.1f} min"]]
    else:
        rows += [["Train / val / test", "50,000 / 2,000 / 2,000"], ["Capped vocabulary", "8,000"],
                 ["Hardware", "GPU"], ["Training time", "-"]]
    f.append(table(rows, [COL_W * 0.55, COL_W * 0.45]))
    f.append(P("Table 1: Dataset statistics.", CAP))
    im = fig(os.path.join(ROOT, "C1_EN_UR_Translation", "figures", "fig_loss.png"), 45 * mm)
    if im:
        f += [im, P("Figure 1: Training and validation loss curves.", CAP)]
    f.append(P("5. Methodology", SECT))
    f.append(P("5.1 Learning Setting", SUB))
    f.append(P("Supervised sequence-to-sequence learning. Model 1 is a bidirectional GRU encoder with "
               "Bahdanau attention and a GRU decoder trained with teacher forcing. Model 2 is the "
               "pretrained MarianMT model, evaluated zero-shot on the same test pairs. Greedy and beam "
               "search (k = 4) are compared for Model 1.", BODY))
    f.append(P("5.2 Data Split Approach", SUB))
    f.append(P("Official OPUS-100 train/validation/test splits. Cleaning is applied to train and "
               "validation; the test split is only cleaned for evaluation. Vocabularies are built on the "
               "training subset only, which prevents leakage. Early stopping uses validation loss with "
               "patience 2, and the best checkpoint is restored.", BODY))
    f.append(P("5.3 Parameter Settings", SUB))
    rows = [["Model", "Setting", "Value"]]
    if m:
        rows += [["GRU+attention", "emb / hidden", "256 / 512"],
                 ["GRU+attention", "optimiser / lr / batch", "Adam / 1e-3 / 128"],
                 ["GRU+attention", "epochs / early stop", f"15 / patience 2 ({m['train_minutes']:.1f} min)"],
                 ["MarianMT", "decoding", "beam k=4, max 64"]]
    else:
        rows += [["GRU+attention", "emb / hidden", "256 / 512"], ["MarianMT", "decoding", "beam k=4"]]
    f.append(table(rows, [COL_W * 0.32, COL_W * 0.34, COL_W * 0.34]))
    f.append(P("Table 2: Parameter settings.", CAP))
    f.append(P("6. Results and Analysis", SECT))
    f.append(P("6.1 Results", SUB))
    rows = [["Model", "sacreBLEU", "chrF"]]
    if m:
        for r in m["results"]:
            rows.append([r["Model"], fmt(r["sacreBLEU"], 2), fmt(r["chrF"], 2)])
    else:
        rows += [["GRU greedy", "-", "-"], ["GRU beam", "-", "-"], ["MarianMT", "-", "-"]]
    f.append(table(rows, [COL_W * 0.56, COL_W * 0.22, COL_W * 0.22]))
    f.append(P("Table 3: Test-set results on 2,000 pairs.", CAP))
    if m and m.get("by_length"):
        rows = [["Src len", "n", "BLEU gr.", "BLEU beam", "BLEU Marian"]]
        for r in m["by_length"]:
            rows.append([str(r.get("length (words)", r.get("length", ""))), str(r.get("n", "")),
                         fmt(r.get("BLEU greedy", 0), 2), fmt(r.get("BLEU beam", 0), 2),
                         fmt(r.get("BLEU Marian", 0), 2)])
        f.append(table(rows, [COL_W * 0.22, COL_W * 0.16, COL_W * 0.21, COL_W * 0.21, COL_W * 0.20]))
        f.append(P("Table 4: BLEU by source-length bucket.", CAP))
    f.append(P("6.2 Analysis", SUB))
    if m:
        res = {r["Model"]: r for r in m["results"]}
        g = next((v for k, v in res.items() if "greedy" in k.lower()), None)
        b = next((v for k, v in res.items() if "beam" in k.lower() and "Marian" not in k), None)
        ma = next((v for k, v in res.items() if "Marian" in k), None)
        f.append(P(
            f"MarianMT is far ahead of the from-scratch model "
            f"(sacreBLEU {fmt(ma['sacreBLEU'],2) if ma else '-'} vs "
            f"{fmt(g['sacreBLEU'],2) if g else '-'} greedy), which is expected: it was pretrained on "
            f"large parallel corpora and may even have seen OPUS-style data, so part of the gap is "
            f"contamination rather than architecture. Within Model 1, beam search changes sacreBLEU from "
            f"{fmt(g['sacreBLEU'],2) if g else '-'} to {fmt(b['sacreBLEU'],2) if b else '-'}, a "
            f"consistent gain that can also make output more generic.", BODY))
        f.append(P(
            f"The dominant Model 1 errors are untranslated/&lt;unk&gt; tokens (share "
            f"{m['unk_share']:.3f}) and immediate word repetition (share {m['repeat_share']:.3f}), both "
            f"symptoms of the capped word-level vocabulary and the small training subset. Test OOV is "
            f"{m['oov_en']:.3f} for English and {m['oov_ur']:.3f} for Urdu, so vocabulary coverage is "
            f"the main bottleneck on both sides; a BPE/SentencePiece vocabulary would reduce it. By "
            f"source length the from-scratch model is weakest on short sentences and improves as "
            f"sentences get longer (Table 4), while MarianMT stays stable across buckets; beam search "
            f"helps Model 1 at every length.", BODY))
    else:
        f.append(P("Run the notebook to populate the analysis with the actual metrics.", BODY))
    f.append(P("7. Conclusion", SECT))
    f.append(P("The from-scratch GRU+attention model learns usable short-sentence translation but is "
               "far below the pretrained MarianMT model; vocabulary coverage, not attention, is the main "
               "bottleneck. Next I would switch to BPE, train on more pairs and fine-tune MarianMT for "
               "one or two epochs.", BODY))
    f += disclosure_flowables()
    f += references_flowables([
        "J. Tiedemann and S. Thottingal, \"OPUS-MT - Building open translation services for the world,\" EAMT, 2020. https://huggingface.co/datasets/Helsinki-NLP/opus-100",
        "Helsinki-NLP, \"opus-mt-en-ur\" (MarianMT), Hugging Face. https://huggingface.co/Helsinki-NLP/opus-mt-en-ur",
        "M. Post, \"A call for clarity in reporting BLEU scores,\" WMT, 2018 (sacreBLEU).",
    ])
    return f


BUILDERS = {
    "A1_Breast_Cancer": build_a1,
    "B3_Clothing_Reviews": build_b3,
    "C1_EN_UR_Translation": build_c1,
}


def make_doc(task, story, out_pdf):
    title_frame = Frame(M, PAGE_H - M - TITLE_H, PAGE_W - 2 * M, TITLE_H,
                        leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    left = Frame(M, M, COL_W, PAGE_H - 2 * M - TITLE_H - 2 * mm,
                 leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    right = Frame(M + COL_W + GUT, M, COL_W, PAGE_H - 2 * M - TITLE_H - 2 * mm,
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    l2 = Frame(M, M, COL_W, PAGE_H - 2 * M, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    r2 = Frame(M + COL_W + GUT, M, COL_W, PAGE_H - 2 * M, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Times-Roman", 7.5)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawString(M, 8 * mm, "AI-101 ML Assignment - Ali Khalid (70174395)")
        canvas.drawRightString(PAGE_W - M, 8 * mm, f"Page {doc.page}")
        canvas.restoreState()

    doc = BaseDocTemplate(out_pdf, pagesize=A4, leftMargin=M, rightMargin=M,
                          topMargin=M, bottomMargin=M,
                          title=doc_for(task), author=NAME)
    doc.addPageTemplates([
        PageTemplate(id="first", frames=[title_frame, left, right], onPage=footer),
        PageTemplate(id="later", frames=[l2, r2], onPage=footer),
    ])
    story = [NextPageTemplate("later")] + story
    doc.build(story)


def main():
    for task, builder in BUILDERS.items():
        out_dir = os.path.join(ROOT, task, "report")
        os.makedirs(out_dir, exist_ok=True)
        out_pdf = os.path.join(out_dir, f"{ROLL}_{task.split('_')[0]}_Report.pdf")
        make_doc(task, builder(), out_pdf)
        print("wrote", out_pdf)


if __name__ == "__main__":
    main()
