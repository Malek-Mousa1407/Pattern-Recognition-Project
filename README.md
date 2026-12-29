# 🐾 Animal Classifier: ResNet-18 + Gradio Web App

Pattern Recognition final project. A **ResNet-18** convolutional neural network, pretrained on ImageNet,
is trained with transfer learning to recognise **15 animal classes** from a photo. A **Gradio** web app
shows the top-5 predictions with confidence scores in real time.

**Classes:** Armadillo, Bear, Birds, Cow, Crocodile, Deer, Elephant, Goat, Horse, Jaguar, Monkey, Rabbit, Skunk, Tiger, Wild Boar

**Test results** (899 unseen images): accuracy **96.3%**, macro F1-score **0.966**.
See `metrics/metrics.json` and `metrics/confusion_matrix.png`.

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
├── examples/
|   └── Screenshots of UI tests
├── docs/
│   └── Technical Report PDF
├── train.py
├── test.py
├── app.py
├── best_resnet18.pt
├── requirements.txt
└── README.md
```
### Dataset Requirements

- The `train`, `validation`, and `test` folders must contain the same 15 animal class folders.
- Each class folder should contain images of the corresponding animal.
- Images must be correctly labelled and organized.
- Class folder names must match across all three datasets.
- The dataset must be placed inside the project root directory.

> The dataset is only needed for `train.py` and `test.py`. The web app (`app.py`) only needs `best_resnet18.pt`.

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

---

## 4. Running the Web App

With `(.venv)` active, run:

```bash
python app.py
```

Then open **http://127.0.0.1:7860** in your browser.

**What this does:**

1. Loads `best_resnet18.pt` with the same ResNet-18 architecture used in training.
2. Accepts an image by **upload**, **webcam** or **clipboard paste**, and predicts automatically.
3. Applies the same preprocessing as `test.py` (resize 256, centre crop 224, ImageNet normalisation).
4. Shows the **top-5 classes with confidence scores**, the inference time, and a ⚠️ warning when the top confidence is below 50%.

Options:

* `python app.py --port 8080` uses a different port if 7860 is busy.

### Limitations

* The model always answers with one of its 15 classes. An animal outside them (for example a cat or a dog) still gets one of the 15 labels; when its confidence is below 50% the app shows a warning.
* The most frequent mistakes are Bear → Wild Boar and confusions between Horse, Deer, Goat and Skunk (see the confusion matrix).
