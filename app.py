!pip install streamlit
import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import json
from PIL import Image
import numpy as np

# 1. 페이지 레이아웃 설정
st.set_page_config(page_title="은하 형태 분류기", page_icon="🌌")
st.title("🌌 딥러닝 기반 은하 형태 분류 서비스")
st.write("은하 이미지(PNG)를 업로드하면 CNN 모델이 형태를 자동으로 분류합니다.")

# 2. 설정 및 모델 로드
@st.cache_resource
def load_model():
    with open("galaxy_model_config.json", "r", encoding="utf-8") as f:
        config = json.load(f)
    
    # 모델 구조 정의
    class GalaxyCNN(nn.Module):
        def __init__(self, num_classes):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Flatten(),
                nn.Linear(64 * 16 * 16, 128), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(128, num_classes)
            )
        def forward(self, x): return self.net(x)

    model = GalaxyCNN(num_classes=len(config["classes"]))
    model.load_state_dict(torch.load("galaxy_model.pth", map_location="cpu"))
    model.eval()
    return model, config

try:
    model, config = load_model()
    classes = config["classes"]
    temperature = config["temperature"]
    threshold = config["threshold"]
    irregular_class = config["irregular_class"]
except Exception as e:
    st.error(f"모델을 불러오는 중 오류가 발생했습니다. 파일들을 확인해주세요. ({e})")

# 3. 이미지 전처리 정의
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# 4. 화면 구현 (이미지 업로드)
uploaded_file = st.file_uploader("은하 PNG 이미지를 선택하세요...", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    # 화면에 이미지 표시
    image = Image.open(uploaded_file).convert("L")
    st.image(uploaded_file, caption="업로드된 은하 이미지", use_container_width=True)
    
    # 추론 시작
    with st.spinner("딥러닝 모델 분석 중..."):
        input_tensor = transform(image).unsqueeze(0)
        with torch.no_grad():
            logits = model(input_tensor)
            # Temperature Scaling 적용 및 확률 계산
            probs = torch.softmax(logits / temperature, dim=1)[0]
            confidence, pred_idx = probs.max(0)
            confidence, pred_idx = confidence.item(), pred_idx.item()
        
        raw_label = classes[pred_idx]
        
        # 기각 규칙(Reject Rule) 적용
        if confidence < threshold:
            final_label = irregular_class
            st.warning(f"⚠️ 모델의 확신도({confidence:.2%})가 설정된 임계값({threshold:.2%})보다 낮습니다.")
            st.info(f"기각 규칙에 따라 예측값이 가장 모호한 **'{irregular_class}'** 클래스로 우회 배정되었습니다. (1순위 예측은 '{raw_label}')")
        else:
            final_label = raw_label
            st.success(f"🎉 분석 완료!")
        
        # 결과 출력
        st.metric(label="최종 형태 분류 결과", value=final_label.upper())
        st.write(f"**모델 확신도 (Confidence):** {confidence:.2%}")
        
        # 전체 클래스 확률 그래프로 시각화
        st.write("📊 **클래스별 확률 분포**")
        chart_data = {cls: float(p) for cls, p in zip(classes, probs)}
        st.bar_chart(chart_data)