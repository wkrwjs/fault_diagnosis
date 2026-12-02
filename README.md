# BLDC Motor Fault Diagnosis

CNN-LSTM 기반 BLDC 모터 초기 베어링 이상 진단 및 ROS2 실시간 모니터링 시스템 개발

## Project Overview

BLDC 모터의 초기 베어링 결함은 육안 검사나 단순 임계값 기반 진단으로 발견하기 어렵다. 본 프로젝트에서는 소리, 진동, IMU 센서로부터 수집한 시계열 데이터를 시간 및 주파수 영역에서 분석하고, 다중 입력 CNN-LSTM 모델을 활용하여 모터의 상태를 분류하였다. 학습된 모델을 ROS2 기반 실시간 진단 시스템에 적용하여 초기 이상 탐지 및 품질 검사 자동화의 가능성을 확인하였다.
<div align="center">

| 항목 | 내용 |
| --- | --- |
| 프로젝트 | CNN-LSTM 기반 BLDC 모터 초기 베어링 이상 진단 시스템 |
| 개발 기간 | 2025.01 ~ 2025.06 |
| 개발 형태 | 6인 팀 프로젝트 |

</div>

## Tech Stack
<div align="center">

| 구분 | 기술 및 개발 환경 |
| --- | --- |
| Hardware | BLDC Motor, Arduino, IMU |
| Programming | Python |
| Deep Learning | TensorFlow, Keras, CNN, LSTM |
| Data Processing | NumPy, Pandas, Scikit-learn, Z-score Normalization |
| Communication | Serial Communication, ROS2 Topic |

</div>

## System Overview

소리, 진동 및 IMU의 3축 가속도 데이터를 수집하여 총 5개 센서 신호를 구성하였다. 센서별 윈도우 분할과 정규화, FFT 변환을 통해 시간 영역 5개와 주파수 영역 5개의 독립 입력을 생성하였다. 각 입력의 특징을 개별적으로 추출한 후 결합하여 normal, sound_fault, vib_fault, imu_fault의 4개 클래스를 분류하도록 구성하였다. 실시간 진단은 ROS2 Publisher/Subscriber 구조를 활용하였다.
<p align="center">
  <img src="assets/framework.jpg" width="50%">
</p>

## Detailed Implementation

- 센서 데이터 수집: BLDC 모터의 소리, 진동, 3축 가속도 데이터를 수집하고 시리얼 통신 기반 CSV 데이터셋 구축
- 데이터 전처리: 센서별 슬라이딩 윈도우, 채널별 Z-score 정규화, 랜덤 순환 시프트 및 클래스 균형화 적용
- 입력 특징 구성: 시간 영역과 FFT 기반 주파수 영역의 특징을 활용한 10개 입력 구성
- 딥러닝 모델 설계: 시간 영역 CNN-LSTM과 주파수 영역 CNN-Flatten의 특징을 결합한 4개 상태 분류 모델 구현
- 모델 학습 및 평가: 클래스 비율을 유지한 데이터 분할, Adam 기반 모델 학습 및 Accuracy·Confusion Matrix 기반 성능 평가
- 실시간 진단 시스템: 학습 모델 및 전처리 설정 저장, ROS2 Topic 기반 센서 데이터 송수신 및 실시간 고장진단 구현
<p align="center">
  <img src="assets/confusion_matrix.png" width="30%">
</p>

## Achievements

- 논문 기준 4개 상태 분류 테스트 정확도 97.42% 달성
- 시간·주파수 영역의 다중 센서 특징을 결합한 CNN-LSTM 기반 고장진단 모델 구현
- ROS2 Topic 기반 센서 데이터 수집 및 실시간 고장진단 파이프라인 구현
- 2025 한국정보기술학회 하계 종합학술대회 논문 발표
    - [CNN-LSTM 모델을 활용한 BLDC 모터 초기 베어링 이상 진단 시스템](assets/paper.pdf)
