import cv2
import numpy as np
from pathlib import Path
from skimage.io import imread
from skimage.measure import label, regionprops


def to_binary(image, threshold=6):
    if image.ndim == 2:
        gray = image.astype("u1")
    else:
        gray = np.mean(image, axis=2).astype("u1")
    return gray > threshold


def extract_features(binary_symbol):
    lb = label(binary_symbol)
    props = regionprops(lb)

    if not props:
        return np.zeros(5, dtype="f4")

    r = max(props, key=lambda x: x.area)

    h, w = r.image.shape
    cy, cx = r.centroid_local

    cy = cy / h if h > 0 else 0.0
    cx = cx / w if w > 0 else 0.0

    return np.array(
        [r.eccentricity, r.euler_number, r.extent, cy, cx],
        dtype="f4"
    )


def load_train(train_dir):
    X = []
    y = []
    id_to_char = {}
    class_id = 0

    for class_folder in sorted(train_dir.glob("*")):
        if not class_folder.is_dir():
            continue

        class_id += 1
        char = class_folder.name

        if char.startswith("s") and len(char) > 1:
            char = char[1:]

        id_to_char[class_id] = char

        for img_path in class_folder.glob("*.png"):
            img = imread(img_path)
            binary = to_binary(img)
            feats = extract_features(binary)

            X.append(feats)
            y.append(class_id)

    X = np.array(X, dtype="f4").reshape(-1, 5)
    y = np.array(y, dtype=np.int32).reshape(-1, 1)

    return X, y, id_to_char


def train_knn(X, y, k=3):
    knn = cv2.ml.KNearest.create()
    knn.train(X, cv2.ml.ROW_SAMPLE, y)
    knn.setDefaultK(k)
    return knn


def find_symbol_regions(binary_line):
    lb = label(binary_line)
    regions = regionprops(lb)
    regions.sort(key=lambda r: r.bbox[1])
    return regions


def merge_two_part_symbols(regions, x_merge_thresh=8):
    merged = []

    for r in regions:
        y0, x0, y1, x1 = r.bbox
        cx = r.centroid[1]

        if merged and abs(cx - merged[-1][4]) < x_merge_thresh:
            py0, px0, py1, px1, pcx = merged[-1]
            merged[-1] = (
                min(y0, py0), min(x0, px0),
                max(y1, py1), max(x1, px1),
                (cx + pcx) / 2
            )
        else:
            merged.append((y0, x0, y1, x1, cx))

    return merged


def insert_spaces_and_recognize(binary_line, merged_boxes, knn, id_to_char, gap_thresh=25):
    text = ""
    prev_x1 = None

    for (y0, x0, y1, x1, _) in merged_boxes:
        if prev_x1 is not None and (x0 - prev_x1) > gap_thresh:
            text += " "

        symbol_patch = binary_line[y0:y1, x0:x1]
        feats = extract_features(symbol_patch).reshape(1, 5)

        _, pred, _, _ = knn.findNearest(feats, knn.getDefaultK())
        class_id = int(pred[0, 0])
        text += id_to_char[class_id]

        prev_x1 = x1

    return text


def main():
    data_dir = Path("./task")
    train_dir = data_dir / "train"

    X, y, id_to_char = load_train(train_dir)
    knn = train_knn(X, y, k=3)

    for i in range(7):
        img = imread(data_dir / f"{i}.png")
        binary = to_binary(img)

        regions = find_symbol_regions(binary)
        merged_boxes = merge_two_part_symbols(regions, x_merge_thresh=8)

        text = insert_spaces_and_recognize(
            binary, merged_boxes, knn, id_to_char, gap_thresh=25
        )

        print(i, text)


if __name__ == "__main__":
    main()