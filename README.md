# InkLens: handwritten letter and digit recognition

Repository: https://github.com/subhankhan4427/Character-Detector-Ai-Project

**Team:** Muhammad Subhan Khan (01-134242-118) and Talha Fawwad (01-134242-128)

InkLens recognizes **one handwritten character at a time** from a drawing or uploaded image. It uses a convolutional neural network (CNN) trained on the 47-class EMNIST Balanced dataset. A linear logistic-regression classifier provides a measurable baseline. It does not read complete words or lines.

## Requirements

- Windows, macOS, or Linux; Python **3.13 (64-bit)** recommended
- Around 2 GB of free disk space if training from scratch. The official EMNIST ZIP download is about 562 MB.
- Internet access for the initial dependency and dataset downloads

## Run the already trained demo

From the project folder, run these commands in order:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

On macOS/Linux, use `python3 -m venv .venv` and `source .venv/bin/activate` instead. If PowerShell blocks activation, call `.venv\Scripts\python.exe` in place of `python` in the commands.

Open **http://127.0.0.1:5000**. Choose **Letters and digits**, **Digits only**, or **Letters only**. Draw one character in the black square or upload an image, then click **Recognize**. If you change the type after drawing, the page updates the result automatically. The page shows the best match and its score. If that score is below 70%, it also shows the second-best match. **Show other guesses** reveals additional candidates even when the first score is high. The page always shows the 28 × 28 image the model used. Scores in a type-specific mode are relative to the selected classes. The demo needs `models/character_cnn.pt`, which is included in the submitted project folder.

## Reproduce training and evaluation

These commands download EMNIST from [NIST](https://www.nist.gov/itl/products-and-services/emnist-dataset) on first use. The data is cached under `data/`, so rerunning does not download it again.

```powershell
python train.py --epochs 4
python evaluate.py
python ablation.py --epochs 4 --fraction 0.25
```

Training keeps 10% of the official EMNIST training split for validation. It selects the best CNN epoch using validation accuracy. `evaluate.py` then compares that frozen CNN with the linear baseline on the **untouched official test split** and writes:

- `results/test_metrics.json`: accuracy, macro F1, and per-class results
- `results/confusion_matrix.png`: predicted versus actual labels
- `results/error_examples.png`: example mistakes
- `results/learning_curve.png`: validation accuracy over training epochs
- `results/training_history.json`: training loss and validation metrics by epoch
- `results/ablation.json`: effect of using 25% versus 100% of training data at the same epoch budget

The dataset archive and processed arrays are excluded from the ZIP and Git repository because the NIST source is linked above. The trained models and final result files are included in the submission ZIP. Training on CPU may take several minutes.

## Project files

| File or folder | Purpose |
| --- | --- |
| `app.py` | Local Flask server and prediction endpoint |
| `templates/index.html`, `static/` | Browser interface |
| `data_utils.py` | NIST download, IDX parsing, label mapping, image preprocessing |
| `character_model.py` | CNN architecture |
| `train.py` | Trains the linear baseline and CNN |
| `evaluate.py` | Produces held-out test metrics and figures |
| `ablation.py` | Compares training data sizes on validation data |
| `models/` | Trained model files for the demo |
| `results/` | Measured results and figures for the report |
| `report/` | IEEE conference paper source and PDF; run `report/build_report.ps1` on Windows to rebuild |
| `presentation/` | Nine-slide browser presentation and speaker notes |
| `samples/` | Example images for an offline demo |
| `data/README.md` | Official dataset link and download instructions |
| `tests/` | Checks for the API's 70% result rule |
| `requirements.txt` | Python dependencies |

## Dataset and limitations

EMNIST Balanced contains 47 balanced classes and has an official train/test split. Some visually similar upper and lower case letters are merged, so the output is **not a full 62-class case-sensitive alphabet**. Images drawn with a mouse or phone may look different from the scanned handwriting used for training. A high model score is not proof that a prediction is correct. Words and connected handwriting are outside this version's scope.

Dataset citation: Cohen, G., Afshar, S., Tapson, J., and van Schaik, A., “EMNIST: An extension of MNIST to handwritten letters,” *International Joint Conference on Neural Networks*, 2017.

## Submission checklist

- [ ] Confirm both member names and roll numbers on the final report.
- [ ] Use the official IEEE conference template and exactly the four main sections required by the instructor.
- [ ] Put the final GitHub URL beneath the report authors.
- [ ] Submit `AI5C_01-134242-118_Report.pdf` to Assignment 4.
- [ ] Submit `AI5C_01-134242-118_Project.zip` with this README, code, trained models, and results.
- [ ] Demonstrate the interface and explain the baseline, test results, and failure cases.
