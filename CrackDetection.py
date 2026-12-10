from pathlib import Path

import numpy as np
import cv2
from matplotlib import pyplot as plt

project_dir = Path(__file__).resolve().parent
input_path = project_dir / "Input-Set" / "RoadCrack_07.jpg"
output_path = project_dir / "Output-Set" / "CrackDetected-7.jpg"

img = cv2.imread(str(input_path))
if img is None:
    raise FileNotFoundError(f"Could not read input image: {input_path}")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

blur = cv2.blur(gray, (3, 3))

blur_float = blur.astype(np.float32)
max_value = float(blur_float.max())
if max_value > 0:
    img_log = np.log1p(blur_float) * (255.0 / np.log1p(max_value))
else:
    img_log = np.zeros_like(blur_float)
img_log = np.clip(img_log, 0, 255).astype(np.uint8)

bilateral = cv2.bilateralFilter(img_log, 5, 75, 75)

edges = cv2.Canny(bilateral, 100, 200)

kernel = np.ones((5, 5), np.uint8)
closing = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

orb = cv2.ORB_create(nfeatures=1500)

keypoints, descriptors = orb.detectAndCompute(closing, None)
featured_img = cv2.drawKeypoints(closing, keypoints, None)

output_path.parent.mkdir(parents=True, exist_ok=True)
if not cv2.imwrite(str(output_path), featured_img):
    raise OSError(f"Could not write output image: {output_path}")

plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("Original")
plt.xticks([])
plt.yticks([])
plt.subplot(1, 2, 2)
plt.imshow(featured_img, cmap="gray")
plt.title("Output Image")
plt.xticks([])
plt.yticks([])
plt.show()
