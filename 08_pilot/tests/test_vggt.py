"""The real VGGT code with random weights and two blocks. Skipped when vggt is not installed."""
import types

import pytest
import torch

pytest.importorskip("vggt")


def test_backbone_returns_the_patch_grid_of_the_current_view(small, monkeypatch):
    from vggt.models.aggregator import Aggregator
    from vggt.models.vggt import VGGT

    from geonav.backbones import VGGTBackbone
    from geonav.teachers import TEACHERS

    torch.manual_seed(0)
    model = types.SimpleNamespace(aggregator=Aggregator(depth=2, cached_layer_indices=(1,)))
    monkeypatch.setattr(VGGT, "from_pretrained", lambda name: model)
    cfg = small("D", vggt_image_size=112, vggt_weights="patched")
    backbone = VGGTBackbone(cfg)
    rgb, goal = (torch.randint(0, 256, (2, 112, 112, 3), dtype=torch.uint8) for _ in range(2))
    with torch.no_grad():
        out = backbone(rgb, goal)
        assert out.shape == (2, 2048, 8, 8)
        other_goal = backbone(rgb, 255 - goal)
        other_view = backbone(255 - rgb, goal)
    # The goal reaches the features of the current view through VGGT's global attention.
    assert (out - other_goal).abs().max() > 0
    assert (out - other_view).abs().mean() > (out - other_goal).abs().mean()

    teacher = TEACHERS["vggt"](cfg, 8, 4, backbone=backbone)
    targets = teacher.targets(rgb, goal, {})
    loss = teacher.loss(torch.randn(2, 8, 4, 4), torch.randn(2, cfg.hidden_dim), targets)["vggt"]
    assert loss.isfinite() and not any("trunk.frame" in k for k in teacher.state_dict())

    cfg.vggt_layer = 0
    with pytest.raises(ValueError, match="only returns layers"):
        backbone(rgb, goal)
