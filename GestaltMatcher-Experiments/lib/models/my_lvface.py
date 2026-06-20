import torch
import torch.nn as nn

from lib.models.lvface import get_model
from lib.models.utils import freeze_modules, unfreeze_modules


class MyLVFace(nn.Module):
    """
    LVFace ViT encoder + syndrome classifier for GestaltMatcher fine-tuning.

    Pretrained checkpoint outputs 512-d embeddings via backbone.feature (InsightFace-style head).
    """

    def __init__(
        self,
        num_classes: int,
        network: str,
        checkpoint_path: str,
        embedding_size: int = 512,
        freeze: bool = True,
        map_location="cpu",
    ):
        super().__init__()
        self.network = network
        self.embedding_size = embedding_size

        self.backbone = get_model(network, fp16=False, num_features=embedding_size)
        state = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        self.backbone.load_state_dict(state, strict=True)

        # No random patch masking during GMDB fine-tuning.
        self.backbone.mask_ratio = 0.0

        self.features = self.backbone.feature
        self.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(embedding_size, num_classes),
        )

        if freeze:
            self._freeze_backbone()
        else:
            unfreeze_modules(self.backbone)

        for param in self.features.parameters():
            param.requires_grad = True

    def _freeze_backbone(self):
        for module in (self.backbone.patch_embed, self.backbone.blocks, self.backbone.norm):
            freeze_modules(module)

    def forward(self, x):
        x = self.backbone.forward_features(x)
        representations = self.features(x)
        logits = self.classifier(representations)
        return logits, representations
