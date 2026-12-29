# Cough audio and COPD: a feasibility check

Assess whether the public [Cough-COPD (CC) dataset](https://doi.org/10.5281/zenodo.14881818) can support a defensible first-pass machine-learning study. Use the archive's train/test split, simple acoustic summaries, and two controls to examine both predictive signal and possible shortcuts. Treat the results as exploratory; they do not establish clinical performance.

## Repository contents

| File | Purpose |
| --- | --- |
| [`COPD_Cough_Feasibility.ipynb`](COPD_Cough_Feasibility.ipynb) | Run the full analysis in Google Colab or a compatible Jupyter environment. |
| [`src/cc_study.py`](src/cc_study.py) | Index recordings, extract features, audit exact duplicates, and evaluate models. |
| [`results/results.json`](results/results.json) | Inspect aggregate counts and recorded model metrics. |
| [`reports/scientific_summary.pdf`](reports/scientific_summary.pdf) ([Markdown](reports/scientific_summary.md)) | Read the one-page research summary. |
| [`reports/research_significance.md`](reports/research_significance.md) | Read the 150–200-word significance statement. |
| [`requirements.txt`](requirements.txt) | Install the Python dependencies. |

## Main finding

Observe a held-out balanced accuracy of **0.719** for the acoustic baseline, compared with **0.660** for recording duration alone and **0.500** for the majority-class control. Read these as preliminary file-level results: duration itself carries some predictive information, and participant independence cannot be verified from the archive.

## Reproduce the analysis

1. Open the [notebook in Colab](https://colab.research.google.com/github/kathyzhu320/copd-cough-feasibility-study/blob/main/COPD_Cough_Feasibility.ipynb).
2. Select **Runtime → Run all**. Allow the notebook to download the Zenodo v2 archive, verify its MD5 checksum, and extract the recordings into the temporary Colab filesystem.
3. Review the dataset audit, training cross-validation, and held-out test metrics. Save the generated `results/results.json` if retaining a separate copy.

Run locally by installing `requirements.txt`, installing `unrar` or 7-Zip, and running the notebook in Jupyter. Keep downloaded recordings under `data/`; the repository excludes that directory.

## Analysis choices

- Preserve the supplied train/test split and infer labels from the `COPD` and `Healthy` directories.
- Convert each clip to 16 kHz mono audio; summarize MFCCs, spectral centroid and rolloff, RMS energy, and zero-crossing rate.
- Remove byte-identical train recordings that also appear in test, then deduplicate within each partition. Report the number removed.
- Fit a scaled, class-weighted logistic regression on acoustic summaries. Compare it with a duration-only logistic regression and a majority-class predictor.
- Use stratified five-fold cross-validation on training recordings and evaluate the held-out test set once. Report balanced accuracy, sensitivity, specificity, precision, F1, ROC AUC, and confusion counts.

## Interpretation boundary

Check whether recording duration predicts the label and whether exact files overlap across partitions. Recognize that file-level splits cannot prove participant independence when reliable participant identifiers are unavailable. Avoid treating apparent classification performance as evidence for screening or diagnosis without participant-separated, externally collected, clinically verified data.

## Data source

Download the recordings from [Zenodo record 14881818](https://zenodo.org/records/14881818), version 2, DOI `10.5281/zenodo.14881818`. Cite and follow the source record's CC BY 4.0 license when reusing the data. Keep raw audio out of this repository.
