# A1 — Data

**Dataset:** Breast Cancer Wisconsin (Diagnostic), UCI ML Repository (id 17).

No download is needed. The notebook loads it directly from scikit-learn:

```python
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer(as_frame=True)
```

* 569 samples × 30 real-valued features; target malignant (212) / benign (357).
* In scikit-learn `0 = malignant, 1 = benign`. The notebook flips the target so that
  **malignant = 1 (positive class)**, which matches the clinical cost of a false negative.

References:
* W. H. Wolberg, W. N. Street and O. L. Mangasarian, "Breast Cancer Wisconsin (Diagnostic)," UCI Machine Learning Repository, 1995. <https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic>
* F. Pedregosa et al., "Scikit-learn: Machine learning in Python," JMLR, vol. 12, pp. 2825–2830, 2011.
