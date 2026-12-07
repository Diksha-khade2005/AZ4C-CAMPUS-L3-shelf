# """Part A: find the packs and the gaps in one shelf photo.

# Use any method you like: a model you fine-tuned (YOLO, torchvision...) or classical computer vision with numpy and
# Pillow. If you trained a model, keep its weights in this repository (for example shelf/weights/best.pt, under 50 MB)
# and load them from this file, so detect() works offline on our machine. List any extra packages in requirements.txt.
# """
# from __future__ import annotations

# from pathlib import Path

# CLASSES = ["Biscuits", "Cereal", "Juice", "Soap", "Noodles", "Tea", "gap"]


# def detect(image_path: str | Path) -> list[dict]:
#     """Every pack and every gap in one shelf photo (a 640x480 JPEG like those in data/shelves/images).

#     Return one dict per object:
#         {"label": str, "box": [x1, y1, x2, y2], "score": float}
#     - label: one of CLASSES. "gap" means one empty facing: the space where one pack should stand.
#       Two empty facings side by side are two gaps, each with its own box.
#     - box: in pixels, x1 < x2 and y1 < y2, with (0, 0) the top-left corner of the photo.
#     - score: your confidence from 0 to 1. Boxes with score >= 0.5 are the ones you "found": only they count for
#       the gap counts and the restock list. Lower scores still count for mAP, so you may return them too.
#     """
#     raise NotImplementedError
  


from __future__ import annotations

from pathlib import Path

from ultralytics import YOLO


# All classes used in the shelf dataset
CLASSES = [
    "Biscuits",
    "Cereal",
    "Juice",
    "Soap",
    "Noodles",
    "Tea",
    "gap",
]

# Load the model only once
_MODEL = None


def load_model():
    """Load the trained YOLO model."""
    global _MODEL

    if _MODEL is None:
        weights_path = (
            Path(__file__).resolve().parent
            / "weights"
            / "best.pt"
        )

        if not weights_path.exists():
            raise FileNotFoundError(
                f"Trained model not found: {weights_path}\n"
                "Please train the YOLO model and place best.pt "
                "inside the shelf/weights/ folder."
            )

        _MODEL = YOLO(str(weights_path))

    return _MODEL


def detect(image_path: str | Path) -> list[dict]:
    """
    Detect products and empty gaps in a shelf image.

    Returns:
        A list of detections in this format:
        {
            "label": "Biscuits",
            "box": [x1, y1, x2, y2],
            "score": 0.95
        }
    """

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    model = load_model()

    results = model.predict(
        source=str(image_path),
        imgsz=640,
        conf=0.01,
        iou=0.7,
        verbose=False,
        device="cpu"
    )

    detections = []

    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            class_id = int(box.cls[0].item())

            # Get the class name from the trained model
            label = model.names[class_id]

            # Keep only the required dataset classes
            if label not in CLASSES:
                continue

            # Convert bounding box coordinates to integers
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            detection = {
                "label": label,
                "box": [
                    int(round(x1)),
                    int(round(y1)),
                    int(round(x2)),
                    int(round(y2))
                ],
                "score": float(box.conf[0].item())
            }

            detections.append(detection)

    return detections
