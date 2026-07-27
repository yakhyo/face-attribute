# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

import argparse

import cv2
import torch
from models import ATTRIBUTE_NAMES, crop_face, get_model, to_blob

from uniface.detection import SCRFD


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='FaceAttribNet PyTorch inference - Predict face attributes for one or more images',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('images', type=str, nargs='+', help='One or more image paths')
    parser.add_argument(
        '-w',
        '--weights',
        type=str,
        default='weights/detection_only_05302025.pt',
        help='Path to the PyTorch checkpoint (.pt) containing a "model_state" dict',
    )
    parser.add_argument(
        '--margin',
        type=float,
        default=0.0,
        help='Fraction of box size to expand each detected face crop by on each side',
    )
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()

    model = get_model(args.weights)
    print(f'Loaded FaceAttribNet from {args.weights}')
    detector = SCRFD()

    header = f'{"image":<36} {"face":>4}' + ''.join(f' {name:>14}' for name in ATTRIBUTE_NAMES)
    print(header)
    print('-' * len(header))

    for image_path in args.images:
        image = cv2.imread(image_path)
        if image is None:
            print(f'{image_path:<36} {"-":>4} READ_ERR')
            continue

        faces = detector.detect(image)
        if len(faces) == 0:
            print(f'{image_path:<36} {0:>4} NO_FACE')
            continue
        crops = [crop_face(image, face.bbox, args.margin) for face in faces]

        for idx, crop in enumerate(crops, start=1):
            blob = torch.from_numpy(to_blob(crop))
            probs = model(blob).squeeze(0).tolist()
            row = ''.join(f' {p:>14.4f}' for p in probs)
            print(f'{image_path:<36} {idx:>4}{row}')


if __name__ == '__main__':
    main()
