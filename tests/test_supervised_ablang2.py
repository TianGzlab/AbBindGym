"""Offline guards plus optional CPU comparison with official AbLang2 weights."""
import os
from pathlib import Path

import pytest
import torch

from supervised.common import base_runner as runner


def test_no_random_fallback(monkeypatch, tmp_path):
    monkeypatch.delenv("ABLANG2_WEIGHTS_DIR", raising=False)
    with pytest.raises(FileNotFoundError, match="ABLANG2_WEIGHTS_DIR"):
        runner.build_encoder("ablang2", 512)
    monkeypatch.setenv("ABLANG2_WEIGHTS_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="hparams.json"):
        runner.build_encoder("ablang2", 512)
    (tmp_path / "hparams.json").write_text("{}")
    with pytest.raises(ValueError, match="SHA-256"):
        runner.build_encoder("ablang2", 512)


@pytest.mark.skipif(not os.getenv("ABLANG2_WEIGHTS_DIR"), reason="Requires official AbLang2 assets")
def test_official_features_and_checkpoint(monkeypatch, tmp_path):
    from ablang2.load_model import fetch_ablang2

    monkeypatch.setattr(runner, "DEVICE", torch.device("cpu"))
    root = Path(os.environ["ABLANG2_WEIGHTS_DIR"]).expanduser().resolve()
    enc = runner.build_encoder("ablang2", 512)
    reference, tokenizer, config = fetch_ablang2(str(root), random_init=False, device="cpu")
    reference.eval()
    net = runner.AffinityRegressor(enc).train()
    assert not enc.backbone.training and net.regressor.training
    assert all(not p.requires_grad for p in enc.parameters())
    assert config.hidden_embed_size == enc.hidden_size
    print("official parameters", sum(p.numel() for p in reference.parameters()), "width", enc.hidden_size)
    for role, strings in (("hc", ["<AC>|", "<X>|"]), ("lc", ["|<AC>", "|<X>"]),
                          ("ag", ["ACDEF", "X"])):
        ids = tokenizer(strings, w_extra_tkns=False, pad=True)
        with torch.no_grad():
            states = reference.AbRep(ids).last_hidden_states
        expected = torch.stack([s[:len(seq)].mean(0) for s, seq in zip(states, strings)])
        observed = enc.encode_branch(["ACDEFG", "X", ""], 5, branch=role)
        torch.testing.assert_close(observed[:2], expected)
        assert not observed[2].any()
        print(role, "max absolute feature error", (observed[:2] - expected).abs().max().item())
    args = (["AC", ""], ["", "D"], ["AC", ""], torch.tensor([1, 0]), torch.tensor([0, 1]))
    net.eval()
    first = net(*args)
    assert torch.isfinite(first).all()
    torch.testing.assert_close(net(*args), first)
    # Default token budgets include all framing characters.
    seen = []
    hook = enc.backbone.register_forward_pre_hook(lambda _, args: seen.append(args[0].shape[1]))
    with torch.no_grad():
        net(["A" * 300], ["C" * 300], ["D" * 530], torch.tensor([1]), torch.tensor([1]))
    hook.remove()
    assert seen == [256, 256, 512]

    # Round trip a synthetic, untrained head with the real frozen backbone.
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=tmp_path) as directory:
        path = Path(directory) / "best.pt"
        optimizer = torch.optim.Adam(p for p in net.parameters() if p.requires_grad)
        context = {"encoder": enc.feature_spec}
        runner.save_checkpoint(net, optimizer, 0, 1.0, path, context)
        with torch.no_grad():
            net.regressor[-1].bias.add_(10)
        assert runner.load_checkpoint(net, path, context, optimizer) == (0, 1.0)
        torch.testing.assert_close(net(*args), first)

    # Even a shape-compatible fold must never overwrite the pinned backbone.
    checkpoint = dict(state_dict=net.state_dict(), context={"encoder": enc.feature_spec})
    runner.restore_model(net, checkpoint, checkpoint["context"])
    key = "encoder.backbone.aa_embed_layer.weight"
    checkpoint["state_dict"][key] = checkpoint["state_dict"][key] + 1
    with pytest.raises(ValueError, match="backbone"):
        runner.restore_model(net, checkpoint, checkpoint["context"])
    with pytest.raises(ValueError, match="context"):
        runner.restore_model(net, {"state_dict": {}}, checkpoint["context"])
    with pytest.raises(ValueError, match="context"):
        runner.restore_model(net, checkpoint, {"encoder": {"inputs": ["paired"]}})
    monkeypatch.setenv("ABLANG2_WEIGHTS_DIR", str(tmp_path))
    (tmp_path / "hparams.json").write_bytes((root / "hparams.json").read_bytes())
    with pytest.raises(FileNotFoundError, match="model.pt"):
        runner.build_encoder("ablang2", 512)
    (tmp_path / "model.pt").write_bytes(b"incorrect")
    with pytest.raises(ValueError, match="SHA-256"):
        runner.build_encoder("ablang2", 512)
