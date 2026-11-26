import numpy as np

from apply_response_manifold_joint_ood import prediction_protection_mask


def test_prediction_mask_protects_exactly_top_k() -> None:
    prediction = np.asarray([[1.0, -4.0, 3.0, 2.0], [-7.0, 1.0, 6.0, 2.0]])
    mask = prediction_protection_mask(prediction, 2)
    assert mask.sum(axis=1).tolist() == [2, 2]
    assert mask[0].tolist() == [False, True, True, False]
    assert mask[1].tolist() == [True, False, True, False]
