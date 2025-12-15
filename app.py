import streamlit as st
import torch
from transformers import pipeline, BertTokenizer, GPT2LMHeadModel
import plotly.graph_objects as go
import math
import time

# --- 頁面設定 ---
st.set_page_config(page_title="雙模態 AI 文本檢測器", page_icon="🕵️", layout="wide")

# --- CSS 優化 ---
st.markdown("""
    <style>
    .stTextArea textarea {font-size: 16px;}
    div[data-testid="metric-container"] {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 5px;
    }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 核心功能區域
# ==========================================

# --- 1. 載入英文模型 (分類器) ---
@st.cache_resource
def load_english_model():
    # 使用 RoBERTa 直接分類
    model_name = "Hello-SimpleAI/chatgpt-detector-roberta"
    classifier = pipeline("text-classification", model=model_name, top_k=None)
    return classifier

# --- 2. 載入中文模型 (生成模型) ---
@st.cache_resource
def load_chinese_model():
    # 使用 UER GPT2 計算困惑度
    model_name = "uer/gpt2-chinese-cluecorpussmall"
    tokenizer = BertTokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)
    model.eval()
    return tokenizer, model

# --- 3. 困惑度計算 (中文專用) ---
def calculate_perplexity(text, tokenizer, model):
    encodings = tokenizer(text, return_tensors="pt")
    max_length = model.config.n_positions
    stride = 512
    nlls = []
    
    for i in range(0, encodings.input_ids.size(1), stride):
        begin_loc = max(i + stride - max_length, 0)
        end_loc = min(i + stride, encodings.input_ids.size(1))
        trg_len = end_loc - i
        
        input_ids = encodings.input_ids[:, begin_loc:end_loc]
        target_ids = input_ids.clone()
        target_ids[:, :-trg_len] = -100 

        with torch.no_grad():
            outputs = model(input_ids, labels=target_ids)
            neg_log_likelihood = outputs.loss * trg_len

        nlls.append(neg_log_likelihood)

    ppl = torch.exp(torch.stack(nlls).sum() / end_loc)
    return ppl.item()

# --- 4. 視覺化儀表板 (通用) ---
def plot_gauge(prob, label_text):
    color = "red" if prob > 0.5 else "green"
    
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = prob * 100,
        title = {'text': f"{label_text}", 'font': {'size': 20}},
        gauge = {
            'axis': {'range': [0, 100]},
            'bar': {'color': color},
            'steps': [
                {'range': [0, 50], 'color': "lightgreen"},
                {'range': [50, 100], 'color': "salmon"}],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': 50}
        }
    ))
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=30, b=20))
    return fig

# ==========================================
# 主介面邏輯
# ==========================================

def main():
    # --- 側邊欄：模式選擇 ---
    with st.sidebar:
        st.title("⚙️ 設定")
        mode = st.radio(
            "請選擇檢測語言模式：",
            ("中文模式 (Chinese)", "英文模式 (English)")
        )
        
        st.write("---")
        if mode == "中文模式 (Chinese)":
            st.info("💡 **原理**：使用 GPT-2 計算文本困惑度 (Perplexity)。AI 生成的中文通常過於流暢，困惑度極低。")
        else:
            st.info("💡 **原理**：使用 RoBERTa 分類器。針對 ChatGPT 英文文本進行微調的專用模型。")

    # --- 主畫面 ---
    st.title("🕵️ AI vs Human 文本檢測器")
    
    # 根據模式改變標題提示
    if mode == "中文模式 (Chinese)":
        st.markdown("當前模式：**🇨🇳 中文檢測** (基於文本流暢度統計)")
        placeholder_text = "請輸入一段中文新聞、文章或對話..."
    else:
        st.markdown("當前模式：**🇺🇸 English Detection** (Classifier Based)")
        placeholder_text = "Paste English text here (e.g., essays, emails)..."

    user_input = st.text_area("輸入文本", height=200, placeholder=placeholder_text, label_visibility="collapsed")

    # --- 分析按鈕 ---
    if st.button("🚀 開始分析 / Analyze", use_container_width=True):
        if not user_input.strip():
            st.warning("⚠️ 請輸入內容！")
            return

        # 這裡根據模式分流處理
        if mode == "中文模式 (Chinese)":
            if len(user_input) < 10:
                st.warning("⚠️ 中文文本過短，建議輸入完整句子以獲得準確結果。")
            else:
                with st.spinner("🧠 正在計算中文困惑度特徵..."):
                    tokenizer, model = load_chinese_model()
                    ppl = calculate_perplexity(user_input, tokenizer, model)
                    
                    # 中文 PPL 轉機率算法
                    # PPL < 30 極似 AI, > 60 極似人類
                    score = 1 - (min(ppl, 100) / 100)
                    if ppl < 20: score = min(score + 0.2, 0.99)
                    if ppl > 60: score = max(score - 0.2, 0.01)
                    
                    ai_prob = score
                    human_prob = 1 - score
                    
                    # 顯示結果
                    st.write("---")
                    col1, col2 = st.columns([1, 1])
                    with col1:
                        st.subheader("檢測結果")
                        if ai_prob > 0.5:
                            st.error(f"判定：疑似 AI 生成")
                            st.caption(f"困惑度 (PPL): {ppl:.2f} (數值越低越像機器)")
                        else:
                            st.success(f"判定：疑似人類撰寫")
                            st.caption(f"困惑度 (PPL): {ppl:.2f} (數值越高越像人類)")
                        
                        st.metric("AI 可能性", f"{ai_prob:.1%}")
                        st.metric("人類可能性", f"{human_prob:.1%}")
                        
                    with col2:
                        st.plotly_chart(plot_gauge(ai_prob, "AI 嫌疑指數"), use_container_width=True)

        else: # 英文模式
            with st.spinner("🤖 Running Classifier Model..."):
                classifier = load_english_model()
                # 英文模型截斷處理
                results = classifier(user_input, truncation=True, max_length=512)
                
                scores = {item['label']: item['score'] for item in results[0]}
                ai_score = scores.get('ChatGPT', 0.0)
                human_score = scores.get('Human', 0.0)
                
                # 顯示結果
                st.write("---")
                col1, col2 = st.columns([1, 1])
                with col1:
                    st.subheader("Detection Result")
                    winner = "AI Generated" if ai_score > human_score else "Human Written"
                    color_box = st.error if ai_score > human_score else st.success
                    
                    color_box(f"Verdict: {winner}")
                    st.metric("AI Probability", f"{ai_score:.1%}")
                    st.metric("Human Probability", f"{human_score:.1%}")
                    
                with col2:
                    st.plotly_chart(plot_gauge(ai_score, "AI Probability"), use_container_width=True)

if __name__ == "__main__":
    main()