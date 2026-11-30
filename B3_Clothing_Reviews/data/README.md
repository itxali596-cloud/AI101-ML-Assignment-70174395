# B3 — Data

**Dataset:** Women's E-Commerce Clothing Reviews (23,486 reviews × 10 columns).
**Source:** Kaggle — <https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews>

Download the file and place it here as:

```text
B3_Clothing_Reviews/data/Womens Clothing E-Commerce Reviews.csv
```

Or attach the dataset to a Kaggle notebook (it will appear under
`/kaggle/input/womens-ecommerce-clothing-reviews/` and the notebook auto-detects it).

```bash
# with the Kaggle API configured (~/.kaggle/kaggle.json)
kaggle datasets download -d nicapotato/womens-ecommerce-clothing-reviews --unzip -p data/
```

**Leakage rule:** the column `Recommended IND` is **not** used as an input. The same
customer fills it in at the same moment as the rating, so it would not be available at
prediction time.

Reference:
* N. Potato, "Women's E-Commerce Clothing Reviews," Kaggle, 2018. <https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews>
