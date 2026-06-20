import torch
import torch.nn as nn

from lib.models.adaface import build_model
from lib.models.utils import freeze_modules, unfreeze_modules


def load_adaface_state_dict(checkpoint_path: str, map_location="cpu"):
    ckpt = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        statedict = ckpt["state_dict"]
        return {key[6:]: val for key, val in statedict.items() if key.startswith("model.")}
    if isinstance(ckpt, dict):
        # Plain state_dict saved without Lightning wrapper.
        if any(k.startswith("model.") for k in ckpt):
            return {key[6:]: val for key, val in ckpt.items() if key.startswith("model.")}
        return ckpt
    raise ValueError(f"Unsupported AdaFace checkpoint format: {checkpoint_path}")


class MyAdaFace(nn.Module):
    """
    AdaFace IR backbone + syndrome classifier for GestaltMatcher fine-tuning.

    GMDB dataloader yields RGB tensors with ArcFace-style normalization.
    Official AdaFace .ckpt weights expect BGR; set bgr_input=True (default for .ckpt).
    """

    def __init__(
        self,
        num_classes: int,
        architecture: str,
        checkpoint_path: str,
        embedding_size: int = 512,
        freeze: bool = True,
        bgr_input: bool = True,
        map_location="cpu",
    ):
        super().__init__()
        self.architecture = architecture
        self.embedding_size = embedding_size
        self.bgr_input = bgr_input

        self.backbone = build_model(architecture)
        self.backbone.load_state_dict(load_adaface_state_dict(checkpoint_path, map_location=map_location))

        self.features = self.backbone.output_layer
        self.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(embedding_size, num_classes),
        )

        if freeze:
            freeze_modules(self.backbone.input_layer)
            freeze_modules(self.backbone.body)
        else:
            unfreeze_modules(self.backbone)

        for param in self.features.parameters():
            param.requires_grad = True

    def encode(self, x):
        if self.bgr_input:
            x = x[:, [2, 1, 0], :, :]
        x = self.backbone.input_layer(x)
        x = self.backbone.body(x)
        return self.features(x)

    def forward(self, x):
        representations = self.encode(x)
        logits = self.classifier(representations)
        return logits, representations
