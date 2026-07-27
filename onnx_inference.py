# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

import argparse
import os
import time

import cv2
from models import FaceAttribute

from uniface.detection import SCRFD


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='FaceAttribNet ONNX inference - Predict face attributes for images or a webcam stream',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        'sources',
        type=str,
        nargs='+',
        help='Image paths and/or webcam indices (e.g. 0 opens the default camera)',
    )
    parser.add_argument(
        '-m',
        '--model',
        type=str,
        default='weights/face_attrib_net.onnx',
        help='Path to the FaceAttribNet ONNX model',
    )
    parser.add_argument(
        '--margin',
        type=float,
        default=0.0,
        help='Fraction of box size to expand each detected face crop by on each side',
    )
    parser.add_argument(
        '--threshold',
        type=float,
        default=0.5,
        help='Probability threshold for an attribute to count as present',
    )
    parser.add_argument(
        '--save-dir',
        type=str,
        default=None,
        help='If set, save annotated images (bounding box + active attributes) to this directory',
    )
    return parser.parse_args()


INK, GREEN, RED = (55, 41, 31), (45, 128, 21), (28, 28, 185)  # BGR


def annotate(image, bbox, result, threshold: float = 0.5) -> None:
    """Draw a face bounding box and a True/False panel for every attribute onto `image`."""
    x1, y1, x2, y2 = (int(v) for v in bbox[:4])
    cv2.rectangle(image, (x1, y1), (x2, y2), (255, 255, 255), 2)

    probs = result.as_dict()

    def tf(prob: float) -> tuple[str, tuple[int, int, int]]:
        return ('True', GREEN) if prob > threshold else ('False', RED)

    rows = [
        [('Eyes ', INK), tf(probs['left_eye_open']), (', ', INK), tf(probs['right_eye_open'])],
        [('Mask ', INK), tf(probs['mask'])],
        [('Glasses ', INK), tf(probs['eyeglasses'])],
        [('Sunglasses ', INK), tf(probs['sunglasses'])],
    ]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.5, min(1.6, (x2 - x1) / 350))
    thickness = 1 if scale < 0.7 else 2
    line_h, pad = int(38 * scale), int(8 * scale)

    panel_w = max(sum(cv2.getTextSize(t, font, scale, thickness)[0][0] for t, _ in row) for row in rows)
    panel_h = len(rows) * line_h + pad
    y_top = y1 - panel_h - pad if y1 - panel_h - pad >= 0 else y1 + pad  # above the box, else inside it
    cv2.rectangle(image, (x1, y_top), (x1 + panel_w + 2 * pad, y_top + panel_h), (255, 255, 255), -1)
    for i, row in enumerate(rows):
        x, y = x1 + pad, y_top + (i + 1) * line_h - int(6 * scale)
        for text, color in row:
            cv2.putText(image, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)
            x += cv2.getTextSize(text, font, scale, thickness)[0][0]


def run_image(image_path: str, attrib: FaceAttribute, detector: SCRFD, args: argparse.Namespace) -> None:
    image = cv2.imread(image_path)
    if image is None:
        print(f'{image_path}: READ_ERR')
        return

    faces = detector.detect(image)
    if len(faces) == 0:
        print(f'{image_path}: NO_FACE')
        return

    for idx, face in enumerate(faces, start=1):
        result = attrib.predict(image, face.bbox, margin=args.margin)
        labels = result.labels(args.threshold)
        print(f'{image_path} [face {idx}]: {result}')
        print(f'{image_path} [face {idx}]: active -> {", ".join(labels) or "none"}')
        if args.save_dir:
            annotate(image, face.bbox, result, args.threshold)

    if args.save_dir:
        output_path = os.path.join(args.save_dir, os.path.basename(image_path))
        cv2.imwrite(output_path, image)
        print(f'Saved {output_path}')


def run_webcam(camera_index: int, attrib: FaceAttribute, detector: SCRFD, args: argparse.Namespace) -> None:
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        print(f'webcam {camera_index}: OPEN_ERR')
        return

    window = f'FaceAttribNet - webcam {camera_index}'
    controls = 'q/ESC to quit' + (', s to save a snapshot' if args.save_dir else '')
    print(f'webcam {camera_index}: {controls}')

    while True:
        ok, frame = capture.read()
        if not ok:
            print(f'webcam {camera_index}: READ_ERR')
            break

        for face in detector.detect(frame):
            result = attrib.predict(frame, face.bbox, margin=args.margin)
            annotate(frame, face.bbox, result, args.threshold)

        cv2.imshow(window, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):
            break
        if key == ord('s') and args.save_dir:
            output_path = os.path.join(args.save_dir, f'webcam{camera_index}_{time.strftime("%Y%m%d-%H%M%S")}.jpg')
            cv2.imwrite(output_path, frame)
            print(f'Saved {output_path}')

    capture.release()
    cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()

    attrib = FaceAttribute(args.model)
    detector = SCRFD()
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)

    for source in args.sources:
        if source.isdigit():
            run_webcam(int(source), attrib, detector, args)
        else:
            run_image(source, attrib, detector, args)


if __name__ == '__main__':
    main()
