import pandas as pd
import numpy as np
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, LSTM, Dense, Dropout, Flatten, Concatenate
from sklearn.model_selection import train_test_split

# 1. CSV 파일 읽기
df_normal = pd.read_csv('normal.csv')
df_fault_sound = pd.read_csv('fault_sound.csv')
df_fault_vib = pd.read_csv('fault_vib.csv')
df_fault_imu = pd.read_csv('fault_imu.csv')

# 2. target 열 설정
df_normal['target'] = 0
df_fault_sound['target'] = 1
df_fault_vib['target'] = 2
df_fault_imu['target'] = 3

# 3. 데이터셋 통합
df_all = pd.concat([df_normal, df_fault_sound, df_fault_vib, df_fault_imu], axis=0).reset_index(drop=True)

# 4. 윈도우/FFT 처리 함수
def make_windows(data, window_size=256, step=256):
    return np.array([data[i:i+window_size] for i in range(0, len(data)-window_size+1, step)])

def compute_fft(data):
    return np.abs(np.fft.fft(data, axis=1))[:, :data.shape[1]//2]

columns = ['VibratorValue', 'SoundValue', 'accX', 'accY', 'accZ']
window_sizes = {'VibratorValue': 512, 'SoundValue': 256, 'accX': 256, 'accY': 256, 'accZ': 256}

def preprocess(df):
    data_windows = []
    for col in columns:
        win = make_windows(df[col].values, window_size=window_sizes[col])
        fft_win = compute_fft(win)
        data_windows.append(win[..., np.newaxis])
        data_windows.append(fft_win[..., np.newaxis])
    labels = np.full((data_windows[0].shape[0],), df['target'].iloc[0])
    return data_windows, labels

# 5. 각 데이터셋 처리
data_n, labels_n = preprocess(df_normal)
data_s, labels_s = preprocess(df_fault_sound)
data_v, labels_v = preprocess(df_fault_vib)
data_i, labels_i = preprocess(df_fault_imu)

# 6. 데이터 병합
data_all = [np.concatenate([n, s, v, i], axis=0) for n, s, v, i in zip(data_n, data_s, data_v, data_i)]
labels_all = np.concatenate([labels_n, labels_s, labels_v, labels_i], axis=0)
labels_all_cat = to_categorical(labels_all, num_classes=4)

# 7. 인덱스 기준으로 train/test split
num_samples = labels_all.shape[0]
indices = np.arange(num_samples)
train_idx, test_idx = train_test_split(indices, test_size=0.3, random_state=42, shuffle=True)

X_train = [x[train_idx] for x in data_all]
X_test = [x[test_idx] for x in data_all]
y_train = labels_all_cat[train_idx]
y_test = labels_all_cat[test_idx]

# 8. 모델 정의
inputs, processed = [], []
for i in range(len(X_train)):
    inp = Input(shape=X_train[i].shape[1:])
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

# 9. 모델 학습
model.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.2)

# 10. 평가
loss, acc = model.evaluate(X_test, y_test)
print(f"테스트 정확도: {acc:.4f}")

# 11. 예측 및 라벨 출력
label_map = {0: 'normal', 1: 'sound_fault', 2: 'vib_fault', 3: 'imu_fault'}
y_pred = model.predict(X_test)
y_pred_labels = np.argmax(y_pred, axis=1)
readable_preds = [label_map[label] for label in y_pred_labels]

print("예측 결과 샘플:", readable_preds[:10])