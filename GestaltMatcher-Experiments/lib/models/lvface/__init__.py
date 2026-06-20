# LVFace ViT backbones (from https://github.com/bytedance/LVFace, MIT License)
from .vit import VisionTransformer


def get_model(name, **kwargs):
    num_features = kwargs.get("num_features", 512)
    fp16 = kwargs.get("fp16", False)
    if fp16:
        raise NotImplementedError("fp16 LVFace backbone is not supported in this wrapper")

    if name == "vit_t":
        return VisionTransformer(
            img_size=112, patch_size=9, num_classes=num_features, embed_dim=256, depth=12,
            num_heads=8, drop_path_rate=0.1, norm_layer="ln", mask_ratio=0.1,
        )
    if name == "vit_s":
        return VisionTransformer(
            img_size=112, patch_size=9, num_classes=num_features, embed_dim=512, depth=12,
            num_heads=8, drop_path_rate=0.1, norm_layer="ln", mask_ratio=0.1,
        )
    if name == "vit_b":
        return VisionTransformer(
            img_size=112, patch_size=9, num_classes=num_features, embed_dim=512, depth=24,
            num_heads=8, drop_path_rate=0.1, norm_layer="ln", mask_ratio=0.1, using_checkpoint=True,
        )
    if name == "vit_l_dp005_mask_005":
        return VisionTransformer(
            img_size=112, patch_size=9, num_classes=num_features, embed_dim=768, depth=24,
            num_heads=8, drop_path_rate=0.05, norm_layer="ln", mask_ratio=0.05, using_checkpoint=True,
        )
    if name == "vit_b_dp005_mask_005":
        return VisionTransformer(
            img_size=112, patch_size=9, num_classes=num_features, embed_dim=512, depth=24,
            num_heads=8, drop_path_rate=0.05, norm_layer="ln", mask_ratio=0.05, using_checkpoint=True,
        )
    raise ValueError(f"Unknown LVFace network: {name}")
