"""Exploratory regression on the spatially uniform Fisher-KPP solution."""

import argparse
import contextlib
import importlib.metadata
import json
import sys
import tempfile

import numpy as np


def make_dataset(seed=42):
    generator = np.random.default_rng(seed)
    initial = generator.uniform(0.05, 0.95, 384)
    time = generator.uniform(0.0, 3.0, 384)
    features = np.column_stack((initial, time))
    target = initial / (initial + (1.0 - initial) * np.exp(-time))
    return features[:256], target[:256], features[256:], target[256:]


def metrics(predict, features, target):
    prediction = np.asarray(predict(features)).reshape(-1)
    if prediction.shape != target.shape or not np.isfinite(prediction).all():
        raise ValueError("predictions must be finite and match the held-out target shape")
    error = prediction - target
    step = 1e-3
    later = features.copy()
    earlier = features.copy()
    later[:, 1] += step
    earlier[:, 1] -= step
    derivative = (np.asarray(predict(later)).reshape(-1) - np.asarray(predict(earlier)).reshape(-1)) / (2 * step)
    residual = derivative - prediction * (1.0 - prediction)
    initial_features = features.copy()
    initial_features[:, 1] = 0.0
    initial_prediction = np.asarray(predict(initial_features)).reshape(-1)
    values = np.concatenate((derivative, residual, initial_prediction))
    if not np.isfinite(values).all():
        raise ValueError("non-finite diagnostic values")
    return {
        "heldout_rms_error": float(np.sqrt(np.mean(error**2))),
        "heldout_max_abs_error": float(np.max(np.abs(error))),
        "heldout_outside_unit_interval": int(np.count_nonzero((prediction < 0) | (prediction > 1))),
        "max_bound_violation": float(max(0.0, -float(np.min(prediction)), float(np.max(prediction)) - 1.0)),
        "initial_condition_max_abs_error": float(np.max(np.abs(initial_prediction - features[:, 0]))),
        "logistic_residual_rms": float(np.sqrt(np.mean(residual**2))),
        "raw_predictions": prediction.tolist(),
    }


def baselines(train_y, test_x, test_y):
    return {
        "training_mean": metrics(lambda features: np.full(len(features), np.mean(train_y)), test_x, test_y),
        "initial_value": metrics(lambda features: features[:, 0], test_x, test_y),
    }


def input_scaling(features):
    mean = np.mean(features, axis=0)
    scale = np.std(features, axis=0)
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale == 0):
        raise ValueError("input scaling requires finite, nonconstant training features")
    return mean, scale


def run(backend, seed=42):
    train_x, train_y, test_x, test_y = make_dataset()
    fit_x, fit_y = train_x[:200], train_y[:200]
    validation_x, validation_y = train_x[200:], train_y[200:]
    mean, scale = input_scaling(fit_x)

    def transform(features):
        return (features - mean) / scale

    fit_scaled = transform(fit_x)
    validation_scaled = transform(validation_x)
    restoration = None
    if backend == "sklearn":
        from sklearn.neural_network import MLPRegressor

        model = MLPRegressor(hidden_layer_sizes=(32, 32), max_iter=500, random_state=seed, early_stopping=True)
        model.fit(fit_scaled, fit_y)
        prediction = lambda features: model.predict(transform(features))
        versions = {"scikit-learn": importlib.metadata.version("scikit-learn")}
        settings = {"hidden_layers": [32, 32], "max_iter": 500, "early_stopping": True}
    elif backend in ("tensorflow", "autokeras"):
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
        tf.config.threading.set_inter_op_parallelism_threads(1)
        tf.config.threading.set_intra_op_parallelism_threads(1)
        versions = {"tensorflow": tf.__version__}
        if backend == "tensorflow":
            model = tf.keras.Sequential([tf.keras.layers.Input(shape=(2,)),
                                         tf.keras.layers.Dense(32, activation="tanh"),
                                         tf.keras.layers.Dense(32, activation="tanh"),
                                         tf.keras.layers.Dense(1)])
            model.compile(optimizer="adam", loss="mse")
            for epoch in range(300):
                model.train_on_batch(fit_scaled.astype("float32"), fit_y.astype("float32"))
            prediction = lambda features: model(transform(features).astype("float32"), training=False).numpy()
            settings = {"hidden_layers": [32, 32], "epochs_full_batch": 300}
        else:
            import autokeras as ak

            versions["autokeras"] = importlib.metadata.version("autokeras")

            class CaptureState:
                def __init__(self):
                    self.best_loss = float("inf")
                    self.predictions = None
                    self.epoch = None
                    self.training_phases = 0

                def __deepcopy__(self, memo):
                    return self

            class BestEpochPredictions(tf.keras.callbacks.Callback):
                def __init__(self):
                    super().__init__()
                    self.state = CaptureState()

                def on_train_begin(self, logs=None):
                    self.state.training_phases += 1

                def on_epoch_end(self, epoch, logs=None):
                    loss = (logs or {}).get("val_loss")
                    if self.state.training_phases == 1 and loss is not None and np.isfinite(loss) and loss < self.state.best_loss:
                        self.state.best_loss = float(loss)
                        self.state.epoch = epoch
                        self.state.predictions = np.asarray(self.model([transform(test_x).astype("float32")],
                                                                       training=False)).reshape(-1).copy()

            with tempfile.TemporaryDirectory(prefix="autokeras-logistic-") as directory:
                model_input = ak.StructuredDataInput()
                block = ak.StructuredDataBlock(normalize=False)(model_input)
                model = ak.AutoModel(inputs=model_input, outputs=ak.RegressionHead()(block), max_trials=1,
                                     seed=seed, directory=directory, overwrite=True)
                captured = BestEpochPredictions()
                model.fit(fit_scaled.astype("float32"), fit_y.astype("float32"), epochs=10,
                          validation_data=(validation_scaled.astype("float32"), validation_y.astype("float32")),
                          callbacks=[captured], verbose=0)
                exported = model.export_model()
                prediction = lambda features: exported([transform(features).astype("float32")], training=False).numpy()
                result = metrics(prediction, test_x, test_y)
                if captured.state.predictions is None:
                    raise RuntimeError("AutoKeras did not provide an in-memory validation checkpoint")
                difference = float(np.max(np.abs(np.asarray(result["raw_predictions"]) - captured.state.predictions)))
                restoration = {"best_epoch_zero_based": captured.state.epoch, "best_validation_loss": captured.state.best_loss,
                               "max_abs_prediction_difference": difference, "matches_atol_1e-6": difference <= 1e-6,
                               "in_memory_predictions": captured.state.predictions.tolist()}
            settings = {"max_trials": 1, "epochs": 10, "internal_normalization": False}
    else:
        raise ValueError(f"unknown backend: {backend}")
    if backend != "autokeras":
        result = metrics(prediction, test_x, test_y)
    return {"backend": backend, "versions": versions, "settings": settings, "model_seed": seed,
            "dataset_seed": 42, "train_size": len(fit_x), "validation_size": len(validation_x),
            "heldout_size": len(test_x), "scaling_mean": mean.tolist(), "scaling_std": scale.tolist(),
            "heldout_features": test_x.tolist(), "heldout_targets": test_y.tolist(),
            "baselines": baselines(fit_y, test_x, test_y), "metrics": result,
            "autokeras_restoration": restoration}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("sklearn", "tensorflow", "autokeras"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", help="write JSON exclusively to a new file instead of stdout")
    args = parser.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        result = run(args.backend, args.seed)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        with open(args.output, "x", encoding="utf-8") as output:
            output.write(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()