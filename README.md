# Dance-diet-AI_Server

Dance Diet의 음식 사진과 댄스 동작을 분석하는 FastAPI 서버입니다. 음식 분석 API(`POST /api/food/analyze`)는 Ultralytics YOLO 모델로 식단 사진 속 음식의 종류와 신뢰도를 예측합니다.

## 음식 인식용 YOLO 모델 학습

이 모델은 AI 허브(aihub.or.kr)의 **「건강관리를 위한 음식 이미지」** 데이터셋을 사용해 학습했습니다. 이 데이터셋은 과학기술정보통신부의 재원으로 한국지능정보사회진흥원(NIA)이 추진한 사업의 결과물입니다. [데이터셋 상세 페이지](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=242) · [AI 허브 데이터 이용정책](https://aihub.or.kr/intrcn/guid/usagepolicy.do)

### 데이터 선정과 전처리

1. **음식 100종 선정** — 데이터셋에 포함된 음식 중 한국에서 흔히 먹는 음식을 후보로 삼고, 그중 100종을 임의로 골라 탐지 클래스로 사용했습니다.
2. **이미지와 라벨 구성** — AI 허브는 음식 이미지와 JSON 라벨을 제공합니다. 100종 모델은 음식의 종류와 이미지 안에서의 위치를 나타내는 YOLO 객체 탐지 형식의 데이터로 학습했습니다. 모델 입력 크기는 640 × 640픽셀입니다. 보관된 학습 스크립트는 `data.yaml`에서 미리 나눈 학습용(`train`)·검증용(`val`) 이미지 경로를 읽습니다.
3. **학습 이미지 증강** — 학습 중 이미지의 채도(`hsv_s=0.3113`)와 밝기(`hsv_v=0.2552`)를 바꾸고, 무작위 확대·축소(`scale=0.6938`)와 좌우 반전(`fliplr=0.0691`, 확률 6.91%)을 적용했습니다.

### 학습과 검증

캡스톤 보고서에 따르면, 최종 100종 모델을 학습할 때 Optuna로 검증 세트의 mAP50–95가 가장 높은 설정을 골랐습니다. 배치 크기 32, SGD, 초기 학습률 0.006954로 10에포크를 학습한 뒤, 1차 학습에서 검증 성능이 가장 높았던 가중치로 90에포크를 추가 학습했습니다. 2차 학습의 89번째 에포크에서 검증 mAP50은 0.9527, mAP50–95는 0.8595였습니다. 서버는 음식 분석에 `ai_server/models/100c_best.pt`를 사용합니다.

### 음식 인식 실험

- **음식 영역 자르기** — YOLOv8x와 YOLOv8n으로 사진 한 장에서 음식 후보를 탐지하고, 신뢰도 0.25 이상인 상자 중 겹침이 큰 상자(IoU > 0.5)를 신뢰도순으로 걸러 각 영역을 JPG로 저장했습니다.
- **음식 20종 탐지** — 별도 가중치 `20c_best.pt`에는 바게트빵, 갈비탕, 달걀말이, 닭갈비 등 20종을 대상으로 한 객체 탐지 학습 기록이 100에포크까지 남아 있습니다.

## 서버 실행

Run the server from the project root so Python can resolve the `ai_server` package:

- 실행 명령어
uv run python main.py

- .env 파일 구성
GEMINI_API_KEY=
GEMINI_FOOD_VISION_MODEL=gemini-2.5-flash-lite

For development with FastAPI reload:

```powershell
uv run uvicorn ai_server.server:app --host 0.0.0.0 --port 8001 --reload
```
