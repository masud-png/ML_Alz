import os, json, warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import numpy as np, joblib, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
np.random.seed(42)

M = '/Users/masud/masud_explorations/ML_Alz/models'
P = '/Users/masud/masud_explorations/ML_Alz/plots'

X_train = np.load(os.path.join(M, 'X_train_processed.npy'))
X_test = np.load(os.path.join(M, 'X_test_processed.npy'))
y_train = np.load(os.path.join(M, 'y_train.npy'))
y_test = np.load(os.path.join(M, 'y_test.npy'))
print('Data:', X_train.shape, X_test.shape)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
tf.random.set_seed(42)

d = X_train.shape[1]
neg = int((y_train == 0).sum())
pos = int((y_train == 1).sum())
cw = {0: len(y_train) / (2 * neg), 1: len(y_train) / (2 * pos)}

X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)
print('Split done:', X_tr.shape, X_val.shape)

model = keras.Sequential([
    layers.Input(shape=(d,)),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(1, activation='sigmoid')
])
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.01),
    loss='binary_crossentropy',
    metrics=['accuracy']
)
print('Model compiled. Training 50 epochs...')

history = model.fit(
    X_tr, y_tr, epochs=50, batch_size=32,
    validation_data=(X_val, y_val),
    class_weight=cw, verbose=0
)
print('Training complete.')

ypp = model.predict(X_test, verbose=0).flatten()
yp = (ypp >= 0.5).astype(int)
metrics = {
    'Model': 'MLP Neural Network',
    'Accuracy': round(accuracy_score(y_test, yp), 4),
    'Precision': round(precision_score(y_test, yp, average='macro'), 4),
    'Recall': round(recall_score(y_test, yp, average='macro'), 4),
    'F1-macro': round(f1_score(y_test, yp, average='macro'), 4),
    'AUC-ROC': round(roc_auc_score(y_test, ypp), 4),
}
print('Metrics:', json.dumps(metrics))

# Save model
model.save(os.path.join(M, 'mlp_model.keras'))
print('Saved .keras')

# Wrapper for app
class KerasWrapper:
    def __init__(self, path):
        self._path = path
        self._model = None
    def _load(self):
        if self._model is None:
            self._model = keras.models.load_model(self._path)
    def predict(self, X):
        self._load()
        return (self._model.predict(X, verbose=0).flatten() >= 0.5).astype(int)
    def predict_proba(self, X):
        self._load()
        p1 = self._model.predict(X, verbose=0).flatten()
        return np.column_stack([1 - p1, p1])

joblib.dump(KerasWrapper(os.path.join(M, 'mlp_model.keras')),
            os.path.join(M, 'mlp_model.joblib'))
print('Saved .joblib wrapper')

# History
h = history.history
hist_out = {
    'train_loss': [float(v) for v in h['loss']],
    'val_loss': [float(v) for v in h['val_loss']],
    'train_accuracy': [float(v) for v in h['accuracy']],
    'val_accuracy': [float(v) for v in h['val_accuracy']],
}
with open(os.path.join(M, 'mlp_history.json'), 'w') as f:
    json.dump(hist_out, f)

# Update all_metrics.json
with open(os.path.join(M, 'all_metrics.json')) as f:
    am = json.load(f)
am = [x for x in am if x['Model'] != 'MLP Neural Network']
am.append(metrics)
with open(os.path.join(M, 'all_metrics.json'), 'w') as f:
    json.dump(am, f, indent=2)

# Update best_params.json
with open(os.path.join(M, 'best_params.json')) as f:
    bp = json.load(f)
bp['MLP Neural Network'] = {
    'hidden_units': 256,
    'learning_rate': 0.01,
    'dropout_rate': 0.3,
    'epochs': 50,
    'batch_size': 32,
    'architecture': 'Input(%d) -> Dense(256,ReLU) -> Dropout(0.3) -> Dense(256,ReLU) -> Dropout(0.3) -> Dense(1,Sigmoid)' % d,
    'optimizer': 'Adam',
    'loss': 'binary_crossentropy',
    'framework': 'Keras/TensorFlow'
}
with open(os.path.join(M, 'best_params.json'), 'w') as f:
    json.dump(bp, f, indent=2)

# Update CSV
pd.DataFrame(am).to_csv(os.path.join(P, 'model_comparison.csv'), index=False)

# Signal done
with open(os.path.join(M, 'keras_done.flag'), 'w') as f:
    f.write(json.dumps(metrics))
print('ALL DONE')
