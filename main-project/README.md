# Waste classifier

This folder holds our final project. You find the whole work in `project.ipynb` and a small web demo in `app.py`.

## Files

| File or folder | What it holds |
| --- | --- |
| `project.ipynb` | Data, models, training and evaluation in CRISP DM order |
| `app.py` | Gradio demo. Upload a photo and pick a model |
| `models/` | Saved models (`.keras`) and their epoch logs (`.csv`) |
| `real_photos/` | 11 of our own phone photos, one folder per class |
| `requirements.txt` | Python packages |

The `.keras` files are about 470 MB together, so git ignores them. Download them from our shared Drive folder and put them in `models/`.

## Setup

You need Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The notebook downloads the dataset from Kaggle with `kagglehub` on the first run.
Dataset https://www.kaggle.com/datasets/glhdamar/new-trash-classfication-dataset

## Run the notebook without training

Keep `TRAIN = False` in the first code cell and run all cells. The notebook skips training, loads the models from `models/` and runs the whole evaluation. On a MacBook CPU this takes about 3 minutes, plus the dataset download on the first run.

## Train the models again

1. Open `project.ipynb` in Google Colab and pick a GPU runtime. We used an L4.
2. Set `TRAIN = True` in the first code cell.
3. Run all cells. Every model saves its best version and an epoch log in the working directory.
4. Download the `.keras` and `.csv` files and put them in `models/`.

Training times on the L4 GPU

| Model | Epochs | Time |
| --- | --- | --- |
| Own CNN | 41 | about 24 min |
| ResNet50 frozen, then fine tuned | 29 + 80 | about 34 min |
| EfficientNetB3 frozen, then fine tuned | 24 + 11 | about 11 min |

EarlyStopping decides the number of epochs, so a new run can stop at a different epoch.

## Run the demo

```bash
python app.py
```

Open http://127.0.0.1:7860 in your browser.
