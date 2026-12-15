import pytest

from src.pipeline import IN_FEATURES, load_params, train


@pytest.mark.unit
def test_train_is_reproducible():
    _, a = train(epochs=2, num_samples=64, seed=1)
    _, b = train(epochs=2, num_samples=64, seed=1)
    assert a == b


@pytest.mark.unit
def test_train_calls_callback_every_epoch():
    calls: list[int] = []
    train(epochs=3, num_samples=32, callback=lambda e, _: calls.append(e))
    assert calls == [0, 1, 2]


@pytest.mark.unit
def test_load_params_has_all_keys(tmp_path):
    f = tmp_path / "p.yaml"
    f.write_text("lr: 0.1\nepochs: 1\n", encoding="utf-8")
    assert load_params(f) == {"lr": 0.1, "epochs": 1}
    assert IN_FEATURES == 8
