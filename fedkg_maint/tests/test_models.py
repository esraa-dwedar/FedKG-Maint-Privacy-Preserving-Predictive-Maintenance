import numpy as np
import pytest
import torch

from fedkg.models import SeqNet, RegTask, ClfTask, RUL_CAP


def test_seqnet_regression_output_shape():
    model = SeqNet(in_dim=8, out_dim=1)
    X = torch.randn(5, 12, 8)

    output = model(X)

    assert output.shape == (5, 1)


def test_seqnet_classification_output_shape():
    model = SeqNet(in_dim=8, out_dim=4)
    X = torch.randn(5, 12, 8)

    output = model(X)

    assert output.shape == (5, 4)


def test_regression_loss_is_finite():
    task = RegTask()
    output = torch.randn(8, 1)
    target = torch.rand(8)

    loss = task.loss(output, target)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_regression_per_sample_loss_shape():
    task = RegTask()
    output = torch.randn(8, 1)
    target = torch.rand(8)

    losses = task.per_sample_loss(output, target)

    assert losses.shape == (8,)
    assert torch.all(losses >= 0)


def test_regression_prediction_is_clamped_to_rul_range():
    task = RegTask()
    output = torch.tensor([[-1.0], [0.5], [2.0]])

    predictions = task.predict(output)

    assert predictions[0].item() == 0.0
    assert predictions[1].item() == pytest.approx(RUL_CAP / 2)
    assert predictions[2].item() == RUL_CAP


def test_classifier_loss_is_finite():
    task = ClfTask()
    output = torch.randn(8, 4)
    target = torch.randint(0, 2, (8, 4)).float()

    loss = task.loss(output, target)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_classifier_per_sample_loss_shape():
    task = ClfTask()
    output = torch.randn(8, 4)
    target = torch.randint(0, 2, (8, 4)).float()

    losses = task.per_sample_loss(output, target)

    assert losses.shape == (8,)
    assert torch.isfinite(losses).all()


def test_any_failure_score():
    probabilities = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0, 0.0],
    ])

    scores = ClfTask.any_score(probabilities)

    np.testing.assert_allclose(scores, [0.0, 1.0, 0.75])


def test_any_failure_score_rejects_wrong_dimensions():
    with pytest.raises(ValueError):
        ClfTask.any_score(np.array([0.1, 0.2, 0.3]))


def test_invalid_classifier_positive_weight_is_rejected():
    with pytest.raises(ValueError):
        ClfTask(pos_weight=0)

    with pytest.raises(ValueError):
        ClfTask(pos_weight=float("nan"))