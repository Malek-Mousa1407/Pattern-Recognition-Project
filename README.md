## Dataset Setup

The dataset is not included in this repository because of its size.
You may find the used dataset [here](https://www.kaggle.com/datasets/mkstar1/animal-dataset-with-15-classes-of-animals).

### Folder Structure

The project should be organized as follows:

```text
Project/
├── data/
│   ├── train/
│   │   ├── animal_class_1/
│   │   ├── animal_class_2/
│   │   └── ... (15 classes)
│   ├── validation/
│   │   ├── animal_class_1/
│   │   ├── animal_class_2/
│   │   └── ... (15 classes)
│   └── test/
│       ├── animal_class_1/
│       ├── animal_class_2/
│       └── ... (15 classes)
├── metrics/
├── train.py
├── test.py
├── best_resnet18.pt
└── README.md
```
### Dataset Requirements

- The `train`, `val`, and `test` folders must contain the same 15 animal class folders.
- Each class folder should contain images of the corresponding animal.
- Images must be correctly labelled and organized.
- Class folder names must match across all three datasets.
- The dataset must be placed inside the project root directory.

## 1. Setup the Virtual Environment

Run the following commands from the project root directory:

```bash
python -m venv .venv
```

Activate the virtual environment based on your operating system:

* **Windows (PowerShell):**

  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
* **Windows (Command Prompt):**

  ```cmd
  .\.venv\Scripts\activate.bat
  ```
* **macOS / Linux:**

  ```bash
  source .venv/bin/activate
  ```

### Install Dependencies

With `(.venv)` active, install the required packages:

```bash
pip install -r requirements.txt
```


## 2. Training the Model

Run the training script:

```bash
python train.py
```

**What this does:**

1. Prepares the images by resizing and randomly flipping training images, while keeping validation images in a standard format.

2. Loads a pretrained ResNet18 model, freezes its existing layers, and trains it to recognize the 15 animal classes.

3. Checks the model's accuracy after each epoch and saves the best-performing model in `best_resnet18.pt`, along with the animal class names.

---

## 3. Evaluating Model & Generating Metrics

Run the evaluation script on your unseen test set:

```bash
python test.py
```
**What this does:**

1. Loads `best_resnet18.pt` safely using `weights_only=True` and verifies that `data/test` classes match the trained classes.
2. Runs batched inference using `torch.inference_mode()`.
3. Prints overall Test Accuracy and the per-class Classification Report (Precision, Recall, F1-score) to the terminal.
4. Saves outputs to the `metrics/` directory:
   * `metrics/metrics.json`
   * `metrics/confusion_matrix.png`