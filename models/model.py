# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# Adapted from qualcomm/ai-hub-models:
#   src/qai_hub_models/models/face_attrib_net/model.py
#
# Modifications:
#   - Removed the qai_hub_models framework dependencies (BaseModel, InputSpec,
#     evaluator, dataset). FaceAttribNet now subclasses torch.nn.Module.
#   - Replaced the cached-asset from_pretrained() with get_model(), which loads
#     a local checkpoint instead of reaching out to Qualcomm's asset store.
#   - Condensed docstrings and deduplicated the per-attribute head code.
#   - Fixed an upstream bug where eye_openness_enable="right"/"both" failed to
#     enable the right-eye head (`==` against a set instead of `in`).
#
# The network architecture below is unmodified.
# ---------------------------------------------------------------------

from __future__ import annotations

import torch
from torch import nn

from .layers import Conv2dBlock, DownsampleBlock, HeadBlock, NormalBlock

ATTRIBUTE_NAMES = (
    "left_eye_open",
    "right_eye_open",
    "eyeglasses",
    "mask",
    "sunglasses",
)


class FaceAttribNet(nn.Module):
    """Qualcomm's face attribute network.

    Predicts five attributes (`ATTRIBUTE_NAMES` order) from a 128x128 RGB face
    crop in [0, 1]. Each attribute has its own independent binary classifier
    head, so probabilities do not sum to 1 across attributes.
    """

    def __init__(
        self,
        chan: int,
        blks_per_layer: list[int],
        eye_openness_enable: bool | str = True,
        eyeglasses_enable: bool = True,
        face_mask_enable: bool = True,
        sunglasses_enable: bool = True,
        group_size: int = 32,
        activ_type: str = "prelu",
    ) -> None:
        """
        Args:
            chan: Base number of channels.
            blks_per_layer: Number of blocks in each backbone stage.
            eye_openness_enable: True or 'both' enables both eye-openness heads;
                'left'/'right' enables one side only; False disables both.
            eyeglasses_enable: Enable the eyeglasses head.
            face_mask_enable: Enable the face mask head.
            sunglasses_enable: Enable the sunglasses head.
            group_size: Group size for grouped convolutions.
            activ_type: Activation type, 'prelu' or 'relu'.
        """
        super().__init__()

        self.chan = chan
        self.head = HeadBlock(chan)
        self.blks_per_layer = blks_per_layer

        self.main_module = nn.ModuleList()
        for n in self.blks_per_layer:
            self.main_module.append(self._make_net(self.chan, n))
            self.chan *= 2

        self.base_chan = chan

        self.left_openness = (eye_openness_enable in {"left", "both"}) or (eye_openness_enable is True)
        if self.left_openness:
            (
                self.left_openness_bran1_gconv,
                self.left_openness_bran1_conv,
                self.left_openness_bran2_gconv,
                self.left_openness_bran2_conv,
                self.left_openness_ave,
                self.left_openness_cls,
            ) = self._make_attr_head(chan, group_size, activ_type)

        self.right_openness = (eye_openness_enable in {"right", "both"}) or (eye_openness_enable is True)
        if self.right_openness:
            (
                self.right_openness_bran1_gconv,
                self.right_openness_bran1_conv,
                self.right_openness_bran2_gconv,
                self.right_openness_bran2_conv,
                self.right_openness_ave,
                self.right_openness_cls,
            ) = self._make_attr_head(chan, group_size, activ_type)

        self.glasses = eyeglasses_enable
        if self.glasses:
            (
                self.eyeglasses_bran1_gconv,
                self.eyeglasses_bran1_conv,
                self.eyeglasses_bran2_gconv,
                self.eyeglasses_bran2_conv,
                self.eyeglasses_ave,
                self.eyeglasses_cls,
            ) = self._make_attr_head(chan, group_size, activ_type)

        self.sunglasses = sunglasses_enable
        if self.sunglasses:
            (
                self.sunglasses_bran1_gconv,
                self.sunglasses_bran1_conv,
                self.sunglasses_bran2_gconv,
                self.sunglasses_bran2_conv,
                self.sunglasses_ave,
                self.sunglasses_cls,
            ) = self._make_attr_head(chan, group_size, activ_type)

        self.mask = face_mask_enable
        if self.mask:
            (
                self.mask_bran1_gconv,
                self.mask_bran1_conv,
                self.mask_bran2_gconv,
                self.mask_bran2_conv,
                self.mask_ave,
                self.mask_cls,
            ) = self._make_attr_head(chan, group_size, activ_type)

    @staticmethod
    def _make_attr_head(
        chan: int, group_size: int, activ_type: str
    ) -> tuple[Conv2dBlock, Conv2dBlock, Conv2dBlock, Conv2dBlock, nn.AvgPool2d, nn.Linear]:
        """Build the shared per-attribute head: two grouped-conv branches, average pool, and a binary classifier."""
        bran1_gconv = Conv2dBlock(
            chan * 4, chan * 2, 3, padding=1, stride=2, group=chan * 4 // group_size, norm="none", activ="none"
        )
        bran1_conv = Conv2dBlock(chan * 2, chan * 2, 1, padding=0, stride=1, group=1, norm="bn", activ=activ_type)
        bran2_gconv = Conv2dBlock(
            chan * 10, chan * 5, 3, padding=1, stride=2, group=chan * 10 // group_size, norm="none", activ="none"
        )
        bran2_conv = Conv2dBlock(chan * 5, chan * 2, 1, padding=0, stride=1, group=1, norm="bn", activ=activ_type)
        ave = nn.AvgPool2d(kernel_size=4, stride=1)
        cls = nn.Linear(chan * 2, 2)
        return bran1_gconv, bran1_conv, bran2_gconv, bran2_conv, ave, cls

    @staticmethod
    def _make_net(chan: int, n: int) -> nn.Sequential:
        """Build one backbone stage: a DownsampleBlock followed by n-1 NormalBlocks."""
        blocks: list[nn.Module] = [DownsampleBlock(chan)]
        blocks += [NormalBlock(2 * chan) for _ in range(n - 1)]
        return nn.Sequential(*blocks)

    def forward_intermediate(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning logits, probabilities, and backbone features.

        Args:
            image: Input tensor of shape (N, 3, 128, 128), values in [0, 1].
                Normalization is applied inside this method.

        Returns:
            A tuple of:
                logit: (N, 5, 2) per-attribute binary logits in `ATTRIBUTE_NAMES`
                    order; index 0 = absent/closed, index 1 = present/open.
                    Rows of disabled heads are NaN.
                prob: (N, 5) presence probabilities, softmax over the last logit dim.
                fea4: (N, 512, 8, 8) backbone feature maps.
        """
        x = (image - 0.5) / 0.50196078
        fea1 = self.head(x)

        fea2 = self.main_module[0](fea1)
        fea3 = self.main_module[1](fea2)
        fea4 = self.main_module[2](fea3)

        disabled = torch.full((image.shape[0], 2), float("nan"))

        def run_head(bran1_gconv, bran1_conv, bran2_gconv, bran2_conv, ave, cls) -> torch.Tensor:
            a = bran1_conv(bran1_gconv(fea3))
            a = torch.cat((a, fea4), dim=1)
            a = ave(bran2_conv(bran2_gconv(a)))
            return cls(a.flatten(start_dim=1))

        left_eye_out = (
            run_head(
                self.left_openness_bran1_gconv,
                self.left_openness_bran1_conv,
                self.left_openness_bran2_gconv,
                self.left_openness_bran2_conv,
                self.left_openness_ave,
                self.left_openness_cls,
            )
            if self.left_openness
            else disabled
        )
        right_eye_out = (
            run_head(
                self.right_openness_bran1_gconv,
                self.right_openness_bran1_conv,
                self.right_openness_bran2_gconv,
                self.right_openness_bran2_conv,
                self.right_openness_ave,
                self.right_openness_cls,
            )
            if self.right_openness
            else disabled
        )
        eye_glasses_out = (
            run_head(
                self.eyeglasses_bran1_gconv,
                self.eyeglasses_bran1_conv,
                self.eyeglasses_bran2_gconv,
                self.eyeglasses_bran2_conv,
                self.eyeglasses_ave,
                self.eyeglasses_cls,
            )
            if self.glasses
            else disabled
        )
        face_mask_out = (
            run_head(
                self.mask_bran1_gconv,
                self.mask_bran1_conv,
                self.mask_bran2_gconv,
                self.mask_bran2_conv,
                self.mask_ave,
                self.mask_cls,
            )
            if self.mask
            else disabled
        )
        sunglasses_out = (
            run_head(
                self.sunglasses_bran1_gconv,
                self.sunglasses_bran1_conv,
                self.sunglasses_bran2_gconv,
                self.sunglasses_bran2_conv,
                self.sunglasses_ave,
                self.sunglasses_cls,
            )
            if self.sunglasses
            else disabled
        )

        logit = torch.stack([left_eye_out, right_eye_out, eye_glasses_out, face_mask_out, sunglasses_out], dim=1)
        prob = torch.nn.functional.softmax(logit, dim=2)[:, :, 1]
        return logit, prob, fea4

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Predict attribute probabilities.

        Args:
            image: Input tensor of shape (N, 3, 128, 128), values in [0, 1].

        Returns:
            (N, 5) probabilities in `ATTRIBUTE_NAMES` order. Entries of disabled
            heads are NaN.
        """
        _, prob, _ = self.forward_intermediate(image)
        return prob


def get_model(weights: str | None = None) -> FaceAttribNet:
    """Build FaceAttribNet in its released configuration and optionally load weights.

    Args:
        weights: Path to a ``.pt`` checkpoint containing a ``model_state`` dict.
            If None, the model is returned with random initialization.

    Returns:
        The model on CPU in eval mode.
    """
    model = FaceAttribNet(
        64,
        [2, 6, 3],
        eye_openness_enable=True,
        eyeglasses_enable=True,
        face_mask_enable=True,
        sunglasses_enable=True,
    )
    if weights is not None:
        checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
    return model.to(torch.device("cpu")).eval()
