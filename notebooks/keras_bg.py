import os, json, warnings, sys
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np, joblib, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

M = '/Users/masud/masud_explorations/ML_Alz/models'
P = '/Users/masud/masud_explorations/ML_Alz/plots'

X_train = np.load(f'{M}/X_train_processed.npy')
X_test = np.load(f'{M}/X_test_processed.npy')
y_train = np.load(f'{M}/y_train.npy')
y_test = np.load(f'{M}/y_test.npy')

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
tf.random.set_seed(42); np.random.seed(42)

d = X_train.shape[1]
neg = int((y_train==0).sum()); pos = int((y_train==1).sum())
cw = {0: len(y_train)/(2*neg), 1: len(y_train)/(2*pos)}
X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)

model = keras.Sequential([layers.Input(shape=(d,)), layers.Dense(256,activation='relu'), layers.Dropout(0.3), layers.Dense(256,activation='relu'), layers.Dropout(0.3), layers.Dense(1,activation='sigmoid')])
model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.01), loss='binary_crossentropy', metrics=['accuracy'])

history = model.fit(X_tr, y_tr, epochs=50, batch_size=32, validation_data=(X_val, y_val), class_weight=cw, verbose=0)

ypp = model.predict(X_test, verbose=0).flatten()
yp = (ypp>=0.5).astype(int)
m_dict = {'Model':'MLP Neural Network','Accuracy':round(accuracy_score(y_test,yp),4),'Precision':round(precision_score(y_test,yp,average='macro'),4),'Recall':round(recall_score(y_test,yp,average='macro'),4),'F1-macro':round(f1_score(y_test,yp,average='macro'),4),'AUC-ROC':round(roc_auc_score(y_test,ypp),4)}

model.save(f'{M}/mlp_model.keras')

class W:
    def __init__(s,p): s._p=p; s._m=None
    def _l(s):
        if s._m is None: s._m=keras.models.load_model(s._p)
    def predict(s,X): s._l(); return (s._m.predict(X,verbose=0).flatten()>=0.5).astype(int)
    def predict_proba(s,X): s._l(); p=s._m.predict(X,verbose=0).flatten(); return np.column_stack([1-p,p])

joblib.dump(W(f'{M}/mlp_model.keras'), f'{M}/mlp_model.joblib')

h = {k:[float(v) for v in vs] for k,vs in history.history.items()}
with open(f'{M}/mlp_history.json','w') as f: json.dump({'train_loss':h['loss'],'val_loss':h['val_loss'],'train_accuracy':h['accuracy'],'val_accuracy':h['val_accuracy']},f)

with open(f'{M}/all_metrics.json') as f: am=json.load(f)
am=[x for x in am if x['Model']!='MLP Neural Network']; am.append(m_dict)
with open(f'{M}/all_metrics.json','w') as f: json.dump(am,f,indent=2)

with open(f'{M}/best_params.json') as f: bp=json.load(f)
bp['MLP Neural Network']={'hidden_units':256,'learning_rate':0.01,'dropout_rate':0.3,'epochs':50,'batch_size':32,'architecture':f'Input({d})->Dense(256,ReLU)->Dropout(0.3)->Dense(256,ReLU)->Dropout(0.3)->Dense(1,Sigmoid)','optimizer':'Adam','loss':'binary_crossentropy','framework':'Keras/TensorFlow'}
with open(f'{M}/best_params.json','w') as f: json.dump(bp,f,indent=2)

pd.DataFrame(am).to_csv(f'{P}/model_comparison.csv',index=False)

# Signal completion
with open(f'{M}/keras_done.flag','w') as f: f.write(json.dumps(m_dict))
