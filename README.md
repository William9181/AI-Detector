# 🕵️ AI vs Human Text Detector (AI 文本檢測器)

這是一個基於 **Streamlit** 與 **Transformers** 的 Web 應用程式，用於檢測文本是由人類撰寫還是由 AI (如 ChatGPT) 生成。

本專案採用 **雙模態 (Dual-Mode)** 架構，針對中文與英文分別使用不同的檢測演算法，以達到最佳準確度。

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-ff4b4b)
![HuggingFace](https://img.shields.io/badge/Transformers-HuggingFace-yellow)

## ✨ 特色功能

* **多語言支援**：
    * **🇨🇳 中文模式**：針對中文語境優化。
    * **🇺🇸 英文模式**：針對英文論文、文章優化。
* **視覺化儀表板**：使用 Plotly 繪製動態儀表板，直觀顯示 AI 嫌疑指數。
* **自動截斷處理**：支援長文本輸入，自動處理 Transformer 模型的 Token 限制。
* **快取機制**：使用 `@st.cache_resource` 加速模型載入，提升使用者體驗。

## 🧠 技術原理 (Methodology)

本工具不使用單一模型，而是根據語言特性採用不同策略：

### 1. 英文模式 (English Mode)
* **方法**：二元分類 (Binary Classification)
* **模型**：`Hello-SimpleAI/chatgpt-detector-roberta`
* **原理**：這是一個基於 RoBERTa 的模型，已經過大量 "Human vs ChatGPT" 文本對的微調訓練。它直接輸出該文本屬於 AI 或 Human 的機率。

### 2. 中文模式 (Chinese Mode)
* **方法**：困惑度分析 (Perplexity / PPL)
* **模型**：`uer/gpt2-chinese-cluecorpussmall`
* **原理**：利用 GPT-2 模型計算文本的「困惑度」。
    * **低困惑度 (Low PPL)**：文本非常流暢、符合統計規律 → **判定為 AI**。
    * **高困惑度 (High PPL)**：文本包含獨特用詞、口語或跳躍邏輯 → **判定為 Human**。

## 🛠️ 安裝與執行

### 1. 複製專案
```bash
git clone https://github.com/your-username/ai-text-detector.git
cd ai-text-detector
```

### 2. 安裝依賴套件
建議使用虛擬環境 (Virtualenv/Conda)。

```bash
pip install -r requirements.txt
```

> **requirements.txt 內容建議：**
> ```text
> streamlit
> transformers
> torch
> plotly
> ```

### 3. 執行程式
```bash
streamlit run app.py
```

瀏覽器將自動開啟，預設網址為 `http://localhost:8501`。

## 📂 專案結構

```text
.
├── app.py               # 主程式邏輯 (Streamlit UI + 模型推論)
├── requirements.txt     # Python 套件清單
└── README.md            # 說明文件
```

## ⚠️ 注意事項

1.  **首次執行**：程式會自動從 Hugging Face 下載模型權重 (約 500MB - 1GB)，請確保網路連線正常。
2.  **硬體需求**：
    * 建議記憶體 (RAM) 至少 4GB。
    * 若有 GPU (CUDA)，PyTorch 會自動加速運算（本程式碼預設使用 CPU 即可順暢執行）。
3.  **準確度限制**：
    * **過短文本**（少於 10 字）可能導致誤判。
    * **混合語言**（中英夾雜）建議依主要語言選擇模式。

## 📝 待辦事項 (To-Do)

- [ ] 支援更多語言 (日文、韓文)
- [ ] 加入 PDF / TXT 檔案上傳功能
- [ ] 實作整篇文章的滑動視窗 (Sliding Window) 完整分析

## 🤝 貢獻
歡迎提交 Pull Request 或開立 Issue 討論新功能！

---
Made with ❤️ using Streamlit & Hugging Face
