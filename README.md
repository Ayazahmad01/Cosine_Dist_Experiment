# Performance Evaluation of Cosine Distance and Traditional Distance Metrics for TF-IDF-Based Text Classification

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21531416.svg)](https://doi.org/10.5281/zenodo.21531416)

This repository contains the source code and archived experimental results for the research paper:

**Performance Evaluation of Cosine Distance and Traditional Distance Metrics for TF-IDF-Based Text Classification**

📄 **Preprint (Zenodo):** https://doi.org/10.5281/zenodo.21531416

---

## Overview

This study evaluates the performance of four distance metrics for text classification using **TF-IDF** features and the **k-Nearest Neighbors (k-NN)** algorithm.

The following distance measures are compared:

* Cosine Distance
* Euclidean Distance
* Manhattan Distance
* Jaccard Distance

The experiments are conducted on the public **20 Newsgroups** dataset using **Scikit-learn**.

---

## Dataset

The script downloads the selected categories from the public 20 Newsgroups dataset through scikit-learn on first execution:

* `comp.graphics`
* `rec.sport.baseball`
* `sci.med`
* `talk.politics.guns`

The checked-in `cosineDis.py` currently uses the scikit-learn **training subset**, removes headers, footers and quoted replies, drops empty texts, and then applies a stratified 70/30 split (random seed 42). The vocabulary is fitted only on the training portion; k = 5.

The archived research description reports 2,256 documents (1,579 train and 677 test). That description does **not** match the current script's split procedure exactly. Treat the committed results below as archived results, not as a verified reproduction by this version of the script. This documentation change does not alter the experiment or the archived scores.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/Ayazahmad01/Cosine_Dist_Experiment.git

cd Cosine_Dist_Experiment
```

Use Python 3.12 and an isolated environment.

```bash
python -m venv .venv
```

Activate on Windows (PowerShell): `.venv\Scripts\Activate.ps1`. On macOS/Linux: `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
python smoke_test.py
```

The smoke test runs on a small synthetic dataset without a network request and checks all four metrics plus CSV/chart output. It is not a reproduction of the paper.

Run the full experiment (first run requires a dataset download):

```bash
python cosineDis.py
```

The script writes the two output files to the working directory. If you want to preserve the archived outputs, run it from a separate output directory (for example `mkdir run; cd run; python ../cosineDis.py` on macOS/Linux).

---

## Output

The experiment generates:

* `results_table.csv`
* `f1_comparison.png`

---

## Archived Experimental Results

| Distance Metric | Accuracy | Precision | Recall | F1-Score |
| --------------- | -------: | --------: | -----: | -------: |
| Cosine          |    0.900 |     0.905 |  0.900 |    0.899 |
| Jaccard         |    0.808 |     0.822 |  0.808 |    0.808 |
| Euclidean       |    0.479 |     0.548 |  0.479 |    0.362 |
| Manhattan       |    0.266 |     0.137 |  0.266 |    0.156 |

**Conclusion:** Cosine Distance achieved the highest classification performance, making it the most effective distance metric for TF-IDF-based text classification in this study.

---

## Reproducibility

* Python 3.x
* Scikit-learn
* NumPy
* Pandas
* Matplotlib

Jaccard Distance is computed on binarized TF-IDF features because it is defined for set-based representations.

The dependency versions in `requirements.txt` were verified with the offline smoke test on Python 3.12.16. The full dataset experiment was not rerun during this documentation update, so the archived numerical findings are not changed or independently reproduced.

---

## Citation

If you use this repository in your research, please cite:

> Ayaz Ahmad. *Performance Evaluation of Cosine Distance and Traditional Distance Metrics for TF-IDF-Based Text Classification*. Zenodo. https://doi.org/10.5281/zenodo.21531416

---

## Author

**Ayaz Ahmad**

BS Computer Science

University of Engineering and Technology (UET) Peshawar, Pakistan

📧 Email: [24pwbcs1197@uetpeshawar.edu.pk](mailto:24pwbcs1197@uetpeshawar.edu.pk)

**ORCID:** https://orcid.org/0009-0000-8651-2485

---

## License

This project is licensed under the **MIT License**. See the `LICENSE` file for details.
