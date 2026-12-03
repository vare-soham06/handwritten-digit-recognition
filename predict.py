"""
Predict a digit from your own image.

Draw a single digit (dark ink on a light background), save it as a PNG or JPG, then run:
    python predict.py my_digit.png

The image is converted to grayscale, cropped to the digit, resized to 8x8 and
rescaled to the 0-16 pixel range the model was trained on.
"""

import sys

import joblib
import numpy as np
from PIL import Image, ImageOps


def preprocess(path):
    img = ImageOps.invert(Image.open(path).convert("L"))  # digit becomes bright on dark
    bbox = img.point(lambda p: 255 if p > 50 else 0).getbbox()
    if bbox:
        img = img.crop(bbox)
    # pad to a square so the digit isn't stretched
    side = max(img.size) + 8
    canvas = Image.new("L", (side, side), 0)
    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    small = np.asarray(canvas.resize((8, 8), Image.LANCZOS), dtype=float)
    return (small / small.max() * 16).reshape(1, -1) if small.max() > 0 else small.reshape(1, -1)


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python predict.py <image file>")
    model = joblib.load("model.joblib")
    x = preprocess(sys.argv[1])
    print(f"Predicted digit: {model.predict(x)[0]}")


if __name__ == "__main__":
    main()
