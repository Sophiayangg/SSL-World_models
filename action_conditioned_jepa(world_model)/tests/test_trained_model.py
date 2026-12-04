"""Quality gates for a trained model: representation collapse, action sensitivity, and the copy-z0 baseline.

Skipped unless JEPA_MODEL points at a model (training checkpoint, legacy state dict, or exported .onnx):

    JEPA_MODEL=runs/<job>/model.onnx pytest tests/test_trained_model.py
    JEPA_MODEL=backups/2026-11-18_v1_vit_ema_collapsed/checkpoints/best_world_model.pth \
    JEPA_CODE_DIR=backups/2026-11-18_v1_vit_ema_collapsed/code pytest tests/test_trained_model.py

Optional: JEPA_SPLIT (default test, held out from training and checkpoint selection), JEPA_EVAL_N (default 1024).
Thresholds live in diagnostics.GATES, shared with the training log.
"""

import os
from pathlib import Path

import pytest

from diagnostics import GATES, evaluate, format_report, load_any, sample_clips

MODEL = os.environ.get("JEPA_MODEL")
pytestmark = pytest.mark.skipif(not MODEL, reason="set JEPA_MODEL=<checkpoint.pth | model.onnx> to run")


@pytest.fixture(scope="module")
def metrics():
    if not Path(MODEL).exists():
        pytest.skip(f"{MODEL} does not exist")
    model_fn = load_any(MODEL, os.environ.get("JEPA_CODE_DIR"))
    clips, actions = sample_clips(os.environ.get("JEPA_SPLIT", "test"), int(os.environ.get("JEPA_EVAL_N", 1024)))
    m = evaluate(model_fn, clips, actions)
    print(f"\n{MODEL}\n{format_report(m)}")
    return m


def assert_gate(metrics, name):
    op, threshold, what = GATES[name]
    value = metrics[name]
    ok = value >= threshold if op == ">=" else value <= threshold
    assert ok, f"{name} = {value:.4g}, needs {op} {threshold}: {what}"


# --- representation collapse

def test_embedding_is_not_rank_collapsed(metrics):
    assert_gate(metrics, "effective_rank")
    assert_gate(metrics, "top_eig_share")


def test_embedding_changes_when_the_agent_moves(metrics):
    assert_gate(metrics, "within_clip_share")


# --- prediction performance against the copy-z0 baseline

def test_rollout_beats_copy_z0_baseline(metrics):
    assert_gate(metrics, "pred_to_copy")


def test_predictions_land_on_the_right_future_step(metrics):
    assert_gate(metrics, "temporal_retrieval")


# --- action sensitivity

def test_predictions_use_the_actions(metrics):
    assert_gate(metrics, "pred_to_shuffled")
