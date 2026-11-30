# Report source - C1

The report PDF `70174395_C1_Report.pdf` is generated from the executed
notebook output by the shared builder:

```
python tools/build_reports.py
```

The builder reads `../metrics.json` (written by the notebook) and the PNG files in
`../figures/`, then lays out the two-page, double-column report with reportlab.

If you prefer LaTeX, the same content maps directly onto the supplied
`Report_Template_Two_Column.tex`: copy the numbers from `metrics.json` into the
results and parameter tables, and include one figure from `../figures/`.
