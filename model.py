import os
import sys
import json
import random
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, LSTM, Dense, Dropout, Flatten, Concatenate
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42

NORM_MODE = 'channel'
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
rng = np.random.default_rng(SEED)

# 1. CSV 파일 읽기 + target 설정
files = [('normal.csv', 0), ('fault_sound.csv', 1), ('fault_vib.csv', 2), ('fault_imu.csv', 3)]
dfs = []
for path, t in files:
    df = pd.read_csv(path)
    df['target'] = t
    dfs.append(df)

# 2. 전처리 설정
columns = ['VibratorValue', 'SoundValue', 'accX', 'accY', 'accZ']
window_sizes = {'VibratorValue': 512, 'SoundValue': 256, 'accX': 256, 'accY': 128, 'accZ': 256}
STEP = 256
EPS = 1e-8

def make_windows(data, window_size, step=STEP):
    return np.array([data[i:i + window_size] for i in range(0, len(data) - window_size + 1, step)],
                    dtype=np.float32)

def zscore(win):
    # 윈도우마다 평균 0, 분산 1
    return (win - win.mean(axis=1, keepdims=True)) / (win.std(axis=1, keepdims=True) + EPS)

def compute_fft(win):
    # FFT 후 스펙트럼 절반만 사용
    return np.abs(np.fft.fft(win, axis=1))[:, :win.shape[1] // 2].astype(np.float32)

def random_roll(win, rng):
    # 윈도우 내부 시계열을 무작위로 순환 시프트
    shifts = rng.integers(0, win.shape[1], size=win.shape[0])
    return np.stack([np.roll(w, s) for w, s in zip(win, shifts)])

def windows_per_file(df):
    """채널별 시간 도메인 윈도우. 윈도우 개수는 모든 채널에서 같게 맞춤."""
    wins = {c: make_windows(df[c].values.astype(np.float32), window_sizes[c]) for c in columns}
    n = min(len(w) for w in wins.values())
    return [(zscore(wins[c][:n]) if NORM_MODE == 'window' else wins[c][:n]) for c in columns], n

def to_model_inputs(time_wins):
    """시간 도메인 5채널 → [시간, FFT] x 5 = 10개 입력"""
    out = []
    for w in time_wins:
        out.append(w[..., np.newaxis])
        out.append(compute_fft(w)[..., np.newaxis])
    return out

# 3. 파일별 윈도우 생성
per_class = []
for df in dfs:
    wins, n = windows_per_file(df)
    per_class.append((wins, np.full(n, df['target'].iloc[0])))

# 4. 클래스별 샘플링
n_min = min(len(lbl) for _, lbl in per_class)
time_all = [[] for _ in columns]
labels_all = []
for wins, lbl in per_class:
    pick = np.sort(rng.choice(len(lbl), n_min, replace=False))
    for k in range(len(columns)):
        time_all[k].append(wins[k][pick])
    labels_all.append(lbl[pick])
time_all = [np.concatenate(p) for p in time_all]
labels_all = np.concatenate(labels_all)

# 5. train/test 70:30
idx = np.arange(len(labels_all))
train_idx, test_idx = train_test_split(idx, test_size=0.3, random_state=SEED, shuffle=True,
                                       stratify=labels_all)
time_train = [w[train_idx] for w in time_all]
time_test = [w[test_idx] for w in time_all]
y_train_int, y_test_int = labels_all[train_idx], labels_all[test_idx]

# 5-1. 채널별 z-score
norm_stats = None
if NORM_MODE == 'channel':
    norm_stats = {c: {'mean': float(w.mean()), 'std': float(w.std()) + EPS} for c, w in zip(columns, time_train)}
    time_train = [(w - norm_stats[c]['mean']) / norm_stats[c]['std'] for c, w in zip(columns, time_train)]
    time_test = [(w - norm_stats[c]['mean']) / norm_stats[c]['std'] for c, w in zip(columns, time_test)]

# 6. 랜덤 시프팅 증강
time_train_aug = [np.concatenate([w, random_roll(w, rng)]) for w in time_train]
y_train_int = np.concatenate([y_train_int, y_train_int])
perm = rng.permutation(len(y_train_int))
time_train_aug = [w[perm] for w in time_train_aug]
y_train_int = y_train_int[perm]

X_train = to_model_inputs(time_train_aug)
X_test = to_model_inputs(time_test)
y_train = to_categorical(y_train_int, num_classes=4)
y_test = to_categorical(y_test_int, num_classes=4)

print(f"클래스당 샘플 수: {n_min} | train(증강 후): {len(y_train_int)} | test: {len(y_test_int)}")
print("입력 shape:", [x.shape[1:] for x in X_train])

# 7. 모델 정의
inputs, processed = [], []
for i in range(len(X_train)):
    inp = Input(shape=X_train[i].shape[1:], name=f'input_{i + 1}')
    inputs.append(inp)
    x = Conv1D(64, 5, activation='relu')(inp)
    x = MaxPooling1D(2)(x)
    x = LSTM(64)(x) if i % 2 == 0 else Flatten()(x)
    x = Dense(64, activation='relu')(x)
    processed.append(x)

merged = Concatenate()(processed)
x = Dropout(0.3)(merged)
x = Dense(64, activation='relu')(x)
output = Dense(4, activation='softmax')(x)

model = Model(inputs=inputs, outputs=output)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 8. 학습
model.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.2, verbose=2)

# 9. 평가
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"테스트 정확도: {acc:.4f}")

label_map = {0: 'normal', 1: 'sound_fault', 2: 'vib_fault', 3: 'imu_fault'}
y_pred_labels = np.argmax(model.predict(X_test, verbose=0), axis=1)
print("예측 결과 샘플:", [label_map[l] for l in y_pred_labels[:10]])
print(classification_report(y_test_int, y_pred_labels, target_names=list(label_map.values()), digits=4))
print("Confusion matrix (행=실제, 열=예측):")
print(confusion_matrix(y_test_int, y_pred_labels))

# 10. 모델 저장
model.save('fault_classification_model.h5')
with open('preprocess_config.json', 'w', encoding='utf-8') as f:
    json.dump({'columns': columns, 'window_sizes': window_sizes, 'step': STEP,
               'norm_mode': NORM_MODE, 'norm_stats': norm_stats, 'eps': EPS,
               'fft': 'abs(fft(normalized_window))[:window//2]',
               'input_order': [f'{c}_{d}' for c in columns for d in ('time', 'fft')],
               'label_map': label_map}, f, ensure_ascii=False, indent=2)
print("저장 완료: fault_classification_model.h5, preprocess_config.json")
