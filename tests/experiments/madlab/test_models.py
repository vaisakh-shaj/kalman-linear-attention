"""MAD models: the KLA layer is the one declared in protocol.yml, and is used."""

import pytest
import torch

from experiments.madlab._madlab import MADLAB_TASK_CONFIGS

pytest.importorskip("yaml", reason="install the `mad` group")
if not MADLAB_TASK_CONFIGS.is_dir():
    pytest.skip("mad-lab submodule not checked out", allow_module_level=True)

from experiments.madlab.models import CompressionModel, build_model  # noqa: E402
from experiments.madlab.tasks import TASKS, task_settings  # noqa: E402
from kla.layers.kla_layer import KLALayer  # noqa: E402


def tokens(settings, length=24):
    return torch.randint(0, settings["vocab_size"], (2, length))


def test_the_mixer_is_klalayer_with_the_protocol_settings():
    model = build_model("in-context-recall", task_settings("in-context-recall"))
    (block,) = model.blocks
    assert isinstance(block.mixer, KLALayer)
    cfg = block.mixer.config
    assert (cfg.d_state, cfg.expand, cfg.process_noise_init) == (8, 1.0, 0.01)
    assert (cfg.value_rank, cfg.var_rank) == ("full", "full")
    assert model.config.d_model == 128


@pytest.mark.parametrize("task", TASKS)
def test_every_task_gives_logits_over_its_vocabulary(task):
    s = task_settings(task)
    model = build_model(task, s)
    assert isinstance(model, CompressionModel) == (task == "compression")
    logits = model(tokens(s))
    assert logits.shape == (2, 24, s["vocab_size"])
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("channel_mixer", ["none", "swiglu"])
def test_output_is_the_klalayer_applied_by_hand(channel_mixer):
    """The wrapper adds only embedding, residual, norms and head around KLALayer."""
    s = task_settings("in-context-recall")
    model = build_model("in-context-recall", s, channel_mixer=channel_mixer).eval()
    (block,) = model.blocks
    assert (block.mlp is None) == (channel_mixer == "none")
    ids = tokens(s)
    with torch.no_grad():
        x = model.embedding(ids)
        x = x + block.mixer(block.mixer_norm(x))
        if block.mlp is not None:
            x = x + block.mlp(block.mlp_norm(x))
        by_hand = model.lm_head(model.norm_f(x))
        torch.testing.assert_close(model(ids), by_hand, rtol=0, atol=0)


def test_unknown_channel_mixer_is_an_error():
    with pytest.raises(ValueError, match="channel_mixer"):
        build_model("compression", task_settings("compression"), channel_mixer="gelu")
