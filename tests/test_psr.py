import pickle

import numpy as np

from psr import ParametricSR, config


def test_psr():

    n_feat = 5
    X = np.random.random((100, n_feat))
    y = (
        3 * X[:, 0]
        + 0.5 * X[:, 1] ** 2
        - 2 * X[:, 2]
        + np.random.normal(0, 0.1, size=100)
    )

    psr_model = ParametricSR(
        random_state=42,
        n_gen=2,
        n_per_gen=10,
        n_elite=3,
        n_survivor=3,
        n_jobs=2,
        filter_func=4,
        penalty_func=0.003,
        verbose=0,
    )
    psr_model.builder.variables.cap(n_feat)

    psr_model.fit(X, y)
    y_pred = psr_model.predict(X, refit=False)

    assert hasattr(psr_model, "best_estimator_"), "Model has not been fitted"

    psr_model_serialized = pickle.dumps(psr_model)

    with config.inplace_update():
        psr_model_deserialized = pickle.loads(psr_model_serialized)
    assert hasattr(psr_model_deserialized, "best_estimator_"), "Serialization failed"
