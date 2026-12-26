<div align="center">
  <img src="docs/project-cover.svg" alt="TF-IDF Distance Experiment project cover" width="100%">
</div>

[![Offline smoke test](https://github.com/Ayazahmad01/Cosine_Dist_Experiment/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Ayazahmad01/Cosine_Dist_Experiment/actions/workflows/ci.yml)

# Performance Evaluation of Cosine Distance and Traditional Distance Metrics for TF-IDF-Based Text Classification

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21531416.svg)](https://doi.org/10.5281/zenodo.21531416)

**Research code and archived results for a comparative study of distance metrics in sparse text classification.**

[Zenodo preprint](https://doi.org/10.5281/zenodo.21531416) · [Archived results](results_table.csv) · [Experiment source](cosineDis.py) · [Citation](CITATION.cff)

## Study overview

This study evaluates four distance measures — Cosine, Euclidean, Manhattan and Jaccard — using TF-IDF features and a k-nearest neighbors (k-NN) classifier. Experiments use selected categories from the public **20 Newsgroups** dataset via scikit-learn.

The archived findings show cosine distance performing best in this study. The results are specific to the studied dataset and experimental conditions, not a universal benchmark.

## Archived experimental results

![Archived F1-score comparison for the four distance measures](f1_comparison.png)

| Distance metric | Accuracy | Precision | Recall | F1-score |
| :--- | ---: | ---: | ---: | ---: |
| **Cosine** | **0.900** | **0.905** | **0.900** | **0.899** |
| Jaccard | 0.808 | 0.822 | 0.808 | 0.808 |
| Euclidean | 0.479 | 0.548 | 0.479 | 0.362 |
| Manhattan | 0.266 | 0.137 | 0.266 | 0.156 |

The values above are rounded from the [archived CSV](results_table.csv); the chart is the existing [committed figure](f1_comparison.png). These outputs are preserved from the research archive and were **not** regenerated during the repository documentation update.

## Methodology

### Current script

The checked-in `cosineDis.py` downloads a subset of 20 Newsgroups on first execution and selects four categories:

- `comp.graphics`
- `rec.sport.baseball`
- `sci.med`
- `talk.politics.guns`

```mermaid
flowchart TD
    D["20 Newsgroups training subset"] --> P["Remove headers, footers,<br/>quotes and empty texts"]
    P --> S["Stratified 70/30 split<br/>Seed 42"]
    S --> A["Training texts"]
    S --> B["Test texts"]
    A --> F["Fit TF-IDF vocabulary and transform"]
    B --> T["Transform using fitted vocabulary"]
    F --> K["k-NN (k = 5)<br/>Cosine / Euclidean / Manhattan / Jaccard"]
    T --> K
    K --> R["Accuracy, weighted precision,<br/>recall and F1"]
    R --> O["CSV table & F1 chart"]
```

TF-IDF uses lowercase text and English stop-word removal. The vocabulary is fitted only on the training portion, avoiding fitting on the held-out data. Jaccard distance is computed using binarized TF-IDF word presence; the other distance measures use the TF-IDF vectors.

### Archive versus current code

The archived research description reports **2,256 documents: 1,579 train and 677 test**. That description does not match the current script's split procedure exactly: the checked-in script takes the scikit-learn training subset, removes empty texts, and applies a stratified 70/30 split with random seed 42. The archived numerical findings are not presented as a verified reproduction by this version of the script.

## Reproduce the current implementation

**Requirements:** Python 3.12 recommended. Direct dependencies are pinned in [requirements.txt](requirements.txt).

```bash
git clone https://github.com/Ayazahmad01/Cosine_Dist_Experiment.git
cd Cosine_Dist_Experiment
python -m venv .venv
```

Activate the environment:

- Windows (PowerShell): `.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

```bash
python -m pip install -r requirements.txt
python smoke_test.py
```

Run the full current experiment from a separate output directory so the committed research archive is not overwritten. The first run requires network access for the dataset download.

```bash
mkdir run
cd run
python ../cosineDis.py
```

The current run creates `run/results_table.csv` and `run/f1_comparison.png`. The default script uses 20 Newsgroups, not the included sample CSV.

### Validation scope

The `smoke_test.py` check passed with the pinned dependency versions on Python 3.12.16. It exercises a small synthetic dataset (32 documents, 4 categories) without a dataset download, checks all four distance metrics and confirms CSV/chart generation in a temporary directory.

This offline smoke test verifies code execution, **not** the paper's dataset results. The full 20 Newsgroups experiment was not rerun during the documentation update.

## Repository guide

| File | Purpose |
| --- | --- |
| [cosineDis.py](cosineDis.py) | Data loading, TF-IDF feature extraction, k-NN evaluation and output |
| [requirements.txt](requirements.txt) | Tested direct dependency versions |
| [smoke_test.py](smoke_test.py) | Offline synthetic execution check |
| [Dataset.csv](Dataset.csv) | Included sample dataset; not used in the default script configuration |
| [results_table.csv](results_table.csv) | Archived experimental scores |
| [f1_comparison.png](f1_comparison.png) | Archived F1 comparison figure |
| [CITATION.cff](CITATION.cff) | Citation metadata |

## Citation

If you use this repository in your research, please cite:

> Ayaz Ahmad. *Performance Evaluation of Cosine Distance and Traditional Distance Metrics for TF-IDF-Based Text Classification*. Zenodo. https://doi.org/10.5281/zenodo.21531416

## Author

**Ayaz Ahmad**  
BS Computer Science · University of Engineering and Technology (UET) Peshawar, Pakistan  
[Email](mailto:24pwbcs1197@uetpeshawar.edu.pk) · [ORCID](https://orcid.org/0009-0000-8651-2485)

## License

[MIT](LICENSE)
