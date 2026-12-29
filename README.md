# Iris classification with Git & DVC

Logistic regression on the Iris dataset (3 classes), evaluated with ROC AUC (one vs rest, mean over classes).

## Dataset

| Tag | Shape | Content |
|---|---|---|
| `data-v1` | 150 x 5 | original Iris: 4 features + target |
| `data-v2` | 150 x 3 | petal features removed: 2 sepal features + target |

Source: UCI Iris, loaded from scikit-learn.

## Installation (Python 3.10-3.13)

```bash
git clone https://github.com/wgrodzka/assignment6.git
cd assignment6
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data and pipeline

```bash
dvc pull      # download data and model (public remote, no login)
dvc repro     # run preprocess -> train
```

| `dvc repro` run | Executed stages | Why |
|---|---|---|
| 1. first run | preprocess, train | no `dvc.lock` yet |
| 2. no changes | none | hashes match `dvc.lock` |
| 3. data v1 -> v2 | preprocess, train | hash of `data.csv` changed |

## Restore an experiment

```bash
git checkout -f experiment-v1      # or experiment-v2
dvc pull
dvc repro --force
dvc metrics show
```

Back to the latest version: `git checkout -f main && dvc checkout`

## Results

| Experiment | Data | ROC AUC |
|---|---|---|
| `experiment-v1` | v1 | 0.9956 |
| `experiment-v2` | v2 | 0.8822 |

The split is the same in both experiments, so the drop comes from removing the petal features. ROC curves for v2:

![ROC](roc.png)

## Evidence of reproduction

Output of `dvc repro --force` for both tags in a new clone (seed = 42):

```
== experiment-v1 ==
Verifying data sources in stage: 'data/raw/data.csv.dvc'

Running stage 'preprocess':
> python src/preprocess.py
train (105, 5), test (45, 5)

Running stage 'train':
> python src/train.py
ROC AUC = 0.9956

To track the changes with git, run:

	git add data/raw/data.csv.dvc

To enable auto staging, run:

	dvc config core.autostage true
Use `dvc push` to send your updates to remote storage.
Path          roc_auc
metrics.json  0.9956
== experiment-v2 ==
Verifying data sources in stage: 'data/raw/data.csv.dvc'

Running stage 'preprocess':
> python src/preprocess.py
train (105, 3), test (45, 3)

Running stage 'train':
> python src/train.py
ROC AUC = 0.8822

To track the changes with git, run:

	git add data/raw/data.csv.dvc

To enable auto staging, run:

	dvc config core.autostage true
Use `dvc push` to send your updates to remote storage.
Path          roc_auc
metrics.json  0.8822
```

## How Git and DVC were used

- **Git**: code, `dvc.yaml`, `dvc.lock`, `.dvc` pointers, metrics, ROC plot, branches and tags.
- **DVC**: datasets, model, pipeline. Files are stored in the DVC remote and identified by hash.
- **DVC remote**: separate public repository `assignment6_dvc`, read over HTTPS, so `dvc pull` needs no credentials. Suitable only because the data is very small.
