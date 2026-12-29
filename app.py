"""Animal Classifier - Gradio web app for the trained ResNet-18 (15 animal classes).

Run from the project root:
    python app.py            # opens http://127.0.0.1:7860
    python app.py --share    # also prints a public gradio.live link (e.g. to open on a phone)

Needs best_resnet18.pt, produced by train.py.
"""
import argparse
import time
from pathlib import Path

import gradio as gr
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "best_resnet18.pt"
EXAMPLES_DIR = ROOT / "examples"
LOW_CONFIDENCE = 0.50   
TOP_K = 5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model():
    """Rebuild exactly the model saved by train.py and load its weights."""
    if not CHECKPOINT.exists():
        raise FileNotFoundError(
            f"{CHECKPOINT.name} not found in {ROOT}. Run train.py first, "
            "or download best_resnet18.pt from the repository."
        )
    checkpoint = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True)
    class_names = checkpoint["class_names"]

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))   
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE).eval()
    return model, class_names


MODEL, CLASS_NAMES = load_model()
PREPROCESS = ResNet18_Weights.DEFAULT.transforms()


def predict(image):
    """Takes a PIL image, returns ({class: probability} for the top 5, summary text)."""
    if image is None:
        return {}, "Upload a photo of an animal, paste one, or take one with the webcam."

    image = image.convert("RGB")   
    x = PREPROCESS(image).unsqueeze(0).to(DEVICE)

    start = time.perf_counter()
    with torch.inference_mode():
        probs = torch.softmax(MODEL(x), dim=1)[0].cpu()
    elapsed_ms = (time.perf_counter() - start) * 1000

    top_probs, top_idx = probs.topk(min(TOP_K, len(CLASS_NAMES)))
    scores = {CLASS_NAMES[i]: float(p) for p, i in zip(top_probs, top_idx)}
    best_class, best_prob = CLASS_NAMES[int(top_idx[0])], float(top_probs[0])

    if best_prob < LOW_CONFIDENCE:
        summary = (
            f"### ⚠️ Not sure. Best guess: {best_class} ({best_prob:.0%})\n"
            f"The confidence is below {LOW_CONFIDENCE:.0%}. The photo may be unclear, show several animals, "
            "or show an animal that is not one of the 15 classes. "
            "The model always picks one of its 15 classes; it cannot answer \"none of these\"."
        )
    else:
        summary = f"### {best_class}: {best_prob:.0%} confident"
    summary += f"\n\nInference time: {elapsed_ms:.0f} ms on {DEVICE.type.upper()}"
    return scores, summary


example_files = sorted(
    str(p) for p in EXAMPLES_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
) if EXAMPLES_DIR.exists() else []

with gr.Blocks(title="Animal Classifier") as demo:
    gr.Markdown(
        "#  Animal Classifier\n"
        f"A **ResNet-18** CNN (transfer learning) that recognises **{len(CLASS_NAMES)} animals**: "
        + ", ".join(CLASS_NAMES)
        + ".\n\nUpload a photo, paste one from the clipboard, or use the webcam."
    )
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(
                type="pil", label="Input image",
                sources=["upload", "webcam", "clipboard"], height=360,
            )
            with gr.Row():
                clear_button = gr.ClearButton(value="Clear")
                predict_button = gr.Button("Predict", variant="primary")
        with gr.Column():
            summary_output = gr.Markdown()
            label_output = gr.Label(num_top_classes=TOP_K, label="Top-5 predictions with confidence")

    if example_files:
        gr.Examples(examples=example_files, inputs=image_input, label="Example images")

    clear_button.add([image_input, label_output, summary_output])
    predict_button.click(predict, inputs=image_input, outputs=[label_output, summary_output])
    image_input.change(predict, inputs=image_input, outputs=[label_output, summary_output])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Animal Classifier web app")
    parser.add_argument("--share", action="store_true", help="create a public gradio.live link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    demo.launch(share=args.share, server_port=args.port)
