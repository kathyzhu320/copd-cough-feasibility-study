# Cough-COPD (CC): first-pass feasibility study

**Research objective.** Assess whether the public Cough-COPD (CC) recordings support a defensible preliminary study of COPD classification from cough audio, while testing whether simple recording properties could explain apparent predictive signal.

**Dataset and preprocessing.** Use the [Zenodo v2 archive](https://doi.org/10.5281/zenodo.14881818) and preserve its supplied train/test split. Index 853 WAV files: 681 for training (176 COPD, 505 healthy) and 172 for testing (45 COPD, 127 healthy). Confirm that all files are readable 48 kHz stereo recordings, with no other files in the archive. Convert audio to 16 kHz mono and summarize 13 MFCCs, spectral centroid and rolloff, RMS energy, and zero-crossing rate by clip-level mean and standard deviation. Find no byte-identical files across or within splits and exclude no recordings.

**Experimental methodology.** Fit a standardized, class-weighted logistic regression to acoustic summaries. Compare it with the same model using recording duration alone and with a majority-class predictor. Use stratified five-fold cross-validation within training data, then score the supplied test set once at a fixed 0.5 decision threshold. Treat each recording as one observation.

**Preliminary findings.** Obtain training cross-validation balanced accuracy of **0.694 ± 0.022** for acoustic features and **0.543 ± 0.037** for duration alone. Observe the following held-out results:

| Model | Balanced accuracy | Sensitivity | Specificity | ROC AUC |
| --- | ---: | ---: | ---: | ---: |
| Acoustic features | **0.719** | 0.667 | 0.772 | 0.764 |
| Duration only | 0.660 | 0.556 | 0.764 | 0.655 |
| Majority class | 0.500 | 0.000 | 1.000 | 0.500 |

Count 30 true COPD detections, 15 missed COPD recordings, 29 healthy recordings flagged as COPD, and 98 true healthy detections for the acoustic model. Interpret the acoustic result as a useful baseline, not evidence of a disease-specific signature: duration alone performs above chance on this test set.

**Limitations and next steps.** Recognize that the archive supplies no verified participant identifiers, so the file-level split cannot establish participant independence; exact hashes also miss near-duplicate recordings. Expect unstable estimates from only 45 COPD test recordings. Obtain participant identifiers, acquisition details, and clinically verified labels; repeat evaluation with participant-separated and external cohorts; assess age, smoking, device, site, and comorbidity effects; and report uncertainty before considering any clinical use.
