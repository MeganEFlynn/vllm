# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resolution of the draft serving temperature calibration."""

from types import SimpleNamespace

import pytest

from vllm.config.speculative import _resolve_draft_temperature_multiplier


def _draft_config(**hf_attrs):
    return SimpleNamespace(hf_config=SimpleNamespace(**hf_attrs))


def test_defaults_to_one_without_recommendation():
    assert _resolve_draft_temperature_multiplier(None, _draft_config()) == 1.0


def test_reads_checkpoint_recommendation():
    cfg = _draft_config(draft_temperature_multiplier=0.6)
    assert _resolve_draft_temperature_multiplier(None, cfg) == 0.6


def test_reads_speculators_config_mapping():
    cfg = _draft_config(speculators_config={"draft_temperature_multiplier": 0.4})
    assert _resolve_draft_temperature_multiplier(None, cfg) == 0.4


def test_explicit_value_wins():
    cfg = _draft_config(draft_temperature_multiplier=0.6)
    assert _resolve_draft_temperature_multiplier(0.8, cfg) == 0.8


def test_rejects_non_positive():
    with pytest.raises(ValueError):
        _resolve_draft_temperature_multiplier(0.0, _draft_config())
