"""DUNE's own code with random weights, saved in its checkpoint format. Skipped without its code."""
import argparse

import pytest
import torch

pytest.importorskip("model.encoder.vision_transformer")

from geonav.backbones import IMAGENET_MEAN, IMAGENET_STD, DuneBackbone  # noqa: E402
from geonav.model import Policy  # noqa: E402


@pytest.fixture
def saved(tmp_path):
    from model.encoder.vision_transformer import get_model

    torch.manual_seed(0)
    # Shaped like dune_vitsmall14_336.pth, which has 24 x 24 position embeddings.
    net = get_model("vit_small", image_size=336, patch_size=14, num_register_tokens=4,
                    layerscale_init=0.0001)  # fmt: skip
    for p in net.parameters():  # layer scale would otherwise hide mistakes in the blocks
        if p.shape == (384,) and p.abs().max() < 1e-3:
            torch.nn.init.ones_(p)
    weights = {f"module.encoder.{k}": v for k, v in net.state_dict().items()}
    weights["module.projectors.x.weight"] = torch.zeros(1)
    args = argparse.Namespace(image_size=336, enc_args={"arch": "vit_small"}, lr=0.1)
    path = tmp_path / "dune.pth"
    torch.save({"model": weights, "args": args, "iter": 5}, path)
    return net.eval(), str(path)


def test_loaded_features_match_dune(small, saved):
    net, path = saved
    cfg = small("A", network="dune", dune_weights=path, image_size=224)
    backbone = DuneBackbone(cfg)
    images = torch.randint(0, 256, (2, 224, 224, 3), dtype=torch.uint8)
    x = images.permute(0, 3, 1, 2) / 255
    x = (x - torch.tensor(IMAGENET_MEAN)[:, None, None]) / torch.tensor(IMAGENET_STD)[:, None, None]
    with torch.no_grad():
        torch.testing.assert_close(backbone(images), net(x)["x_norm_patchtokens"])
    assert (backbone.dim, backbone.side) == (384, 16)


def test_dune_is_frozen_and_not_saved_with_the_policy(small, saved):
    cfg = small("A", network="dune", dune_weights=saved[1], image_size=112)
    policy = Policy(cfg)
    images = torch.randint(0, 256, (2, 112, 112, 3), dtype=torch.uint8)
    seen = policy.look(images)
    assert not seen.requires_grad
    policy.encoder(seen, seen).sum().backward()
    assert all(p.grad is None for p in policy.encoder._backbone[0].net.parameters())
    trainable = sum(p.numel() for p in policy.parameters())
    assert trainable < 5e6 and not any("backbone" in k for k in policy.state_dict())


def test_missing_weights_say_so(small):
    with pytest.raises(FileNotFoundError, match="README"):
        DuneBackbone(small("A", network="dune", dune_weights="nowhere.pth", image_size=112))


def test_dune_network_needs_whole_patches(small, saved):
    with pytest.raises(ValueError, match="multiple of 14"):
        DuneBackbone(small("A", network="dune", dune_weights=saved[1], image_size=100))
