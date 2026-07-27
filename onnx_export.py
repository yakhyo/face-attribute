# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

import argparse
import os

import numpy as np
import torch
from models import INPUT_SIZE, get_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Export the FaceAttribNet PyTorch checkpoint to ONNX')
    parser.add_argument(
        '-w',
        '--weights',
        type=str,
        default='weights/detection_only_05302025.pt',
        help='Path to the PyTorch checkpoint (.pt) containing a "model_state" dict',
    )
    parser.add_argument(
        '-o',
        '--output',
        type=str,
        default=None,
        help='Output ONNX path. Defaults to weights/face_attrib_net.onnx',
    )
    parser.add_argument(
        '--opset',
        type=int,
        default=17,
        help=(
            'ONNX opset version. Default 17 keeps the model loadable on '
            'onnxruntime >= 1.16; Qualcomm ships opset 21, which needs >= 1.19.'
        ),
    )
    parser.add_argument(
        '--dynamic',
        action='store_true',
        help='Enable dynamic batch size for ONNX export',
    )
    return parser.parse_args()


@torch.no_grad()
def export(args: argparse.Namespace) -> None:
    model = get_model(args.weights)
    print(f'Loaded FaceAttribNet from {args.weights}')

    output_path = args.output or os.path.join('weights', 'face_attrib_net.onnx')
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    print(f"==> Exporting to '{output_path}' (opset={args.opset})")

    height, width = INPUT_SIZE
    dummy_input = torch.rand(1, 3, height, width)

    dynamic_axes = None
    if args.dynamic:
        dynamic_axes = {'image': {0: 'batch_size'}, 'probability': {0: 'batch_size'}}
        print('Exporting with dynamic batch size.')
    else:
        print(f'Exporting with fixed input size: (1, 3, {height}, {width})')

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=['image'],
        output_names=['probability'],
        dynamic_axes=dynamic_axes,
        dynamo=False,
    )

    # Sanity-check the export against the PyTorch reference before trusting it.
    import onnxruntime as ort

    session = ort.InferenceSession(output_path, providers=['CPUExecutionProvider'])
    onnx_output = session.run(None, {'image': dummy_input.numpy()})[0]
    max_diff = np.abs(model(dummy_input).numpy() - onnx_output).max()
    print(f'Verified against PyTorch: max absolute difference {max_diff:.2e}')

    size_mb = os.path.getsize(output_path) / 1e6
    print(f'Done. Saved to {output_path} ({size_mb:.1f} MB)')


if __name__ == '__main__':
    export(parse_args())
