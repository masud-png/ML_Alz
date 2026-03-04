"""Keras MLP wrapper for joblib serialization."""
import numpy as np

class KerasMLPWrapper:
    """Wraps a saved Keras model to provide sklearn-compatible predict/predict_proba."""
    def __init__(self, model_path):
        self._path = model_path
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from tensorflow import keras
            except ImportError:
                import keras
            self._model = keras.models.load_model(self._path)

    def predict(self, X):
        self._load()
        return (self._model.predict(X, verbose=0).flatten() >= 0.5).astype(int)

    def predict_proba(self, X):
        self._load()
        p1 = self._model.predict(X, verbose=0).flatten()
        return np.column_stack([1 - p1, p1])
