import json
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import sft
import spend
from sft import mv
from test_sft import demo_cache


@pytest.fixture
def sft_entrypoint(monkeypatch):
    app = Mock()
    app.local_entrypoint.return_value = lambda function: function
    monkeypatch.setitem(sys.modules, "modal", SimpleNamespace(App=lambda _: app))
    reservation = Mock(side_effect=spend.SpendRefused("test reservation"))
    monkeypatch.setattr(spend, "reserve", reservation)
    main = runpy.run_module("modal_sft")["main"]
    monkeypatch.setitem(main.__globals__, "image_for", Mock())
    return main, app, reservation


@pytest.mark.parametrize(("options", "timeout"), [
    ({"phase": "fm"}, 3600),
    ({"phase": "both", "fm_timeout_s": 4200}, 7800),
    ({"phase": "distill", "fm_timeout_s": 4200}, 3600),
])
def test_modal_timeout_and_reservation(sft_entrypoint, demo_cache, tmp_path, options, timeout):
    main, app, reservation = sft_entrypoint
    cache, _ = demo_cache
    with pytest.raises(spend.SpendRefused, match="test reservation"):
        main("1", str(tmp_path / "out"), cache=str(cache), **options)
    assert app.function.call_args.kwargs["timeout"] == timeout
    rate = 0.80 / 3600 + 4 * 0.0000131 + 8 * 0.00000222
    reservation.assert_called_once_with(spend.DEFAULT_CAP, pytest.approx(timeout * rate * spend.MARGIN))


@pytest.mark.parametrize("timeout", [0, -1])
def test_modal_rejects_nonpositive_fm_timeout(sft_entrypoint, tmp_path, timeout):
    main, _, reservation = sft_entrypoint
    with pytest.raises(ValueError, match="--fm-timeout-s must be > 0"):
        main("1", str(tmp_path / "out"), fm_timeout_s=timeout)
    reservation.assert_not_called()


def test_pack_round_trip_and_size(demo_cache, tmp_path, capsys):
    cache, manifest = demo_cache
    args = SimpleNamespace(cache=cache, pack=tmp_path / "subset.npz", demos_per_task=2, seed=5, demo_seed=5)
    selected = sft.select_episodes(manifest, args.demos_per_task, args.seed)
    arrays = mv.open_arrays(cache, manifest)
    rows = np.flatnonzero(np.isin(arrays["episode"], selected))

    assert sft.pack_subset(cache, args.demos_per_task, args.seed, args.pack) == args.pack
    report = json.loads(capsys.readouterr().out)
    assert report["pack_bytes"] == args.pack.stat().st_size
    assert report["uncompressed_bytes"] == sum(array[rows].nbytes for array in arrays.values())
    assert report["training_frames"] == len(rows)
    assert report["selected_episodes"] == len(selected)
    assert report["pack_bytes"] < report["uncompressed_bytes"]

    with np.load(args.pack, allow_pickle=False) as pack:
        assert set(pack.files) == {*arrays, "manifest"}
        for name, array in arrays.items():
            assert pack[name].dtype == array.dtype
            np.testing.assert_array_equal(pack[name], array[rows])
    with sft.training_batches(args, horizon=4) as (packed, episode_ids):
        assert episode_ids == selected
        assert packed.meta["norm"] == sft.fit_robot_norm(arrays, rows)
        assert packed.meta["tokenizer"] == manifest["tokenizer"]
        assert packed.meta["fingerprint"] == manifest["fingerprint"]
        assert not packed.indices["val"].size
        np.testing.assert_array_equal(packed.ends, np.repeat([2, 5, 8, 11], 3))
    args.demo_seed += 1
    with pytest.raises(ValueError, match="must match the pack"), sft.training_batches(args, horizon=4):
        pytest.fail("Accepted a mismatched seed")
