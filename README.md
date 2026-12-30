# 🤖 Smart Sentiment & Feedback Analyzer

An end-to-end NLP web application built with **Python**, **Streamlit**, and **Hugging Face Transformers** that analyzes customer feedback in real time or in bulk via CSV uploads.

🔗 **Live Demo:** [Add your Hugging Face Spaces / Streamlit Cloud URL here]

---

## 🚀 Features
* **Single Text Inference:** Instant sentiment classification (`Positive`, `Neutral`, `Negative`) with confidence scores.
* **Batch CSV Processing:** Upload `.csv` datasets containing hundreds of customer reviews, dynamically select the text column, and run bulk AI inference.
* **Interactive Analytics:** Automatically generates sentiment distribution metrics, bar charts, and downloadable annotated CSV reports.
* **Optimized Performance:** Uses `@st.cache_resource` to cache model weights in memory and truncates input strings to prevent token-limit errors.

---

## 🧠 Engineering Decisions & Model Selection
During development, I evaluated two pre-trained transformer architectures on real-world edge cases:

1. **Initial Baseline (`distilbert-base-uncased-finetuned-sst-2-english`):** 
   * *Limitation:* Trained primarily on movie reviews with binary labels (`POSITIVE` / `NEGATIVE`). It over-indexed on positive keywords and misclassified sarcastic complaints (e.g., *"Oh great, another update that breaks the one feature I actually use"* was predicted as 92.6% Positive) while lacking a neutral class.
2. **Production Model (`cardiffnlp/twitter-roberta-base-sentiment-latest`):** 
   * *Improvement:* Migrated to a RoBERTa architecture trained on ~124M social media posts. It accurately captures sarcasm, understands informal phrasing, and supports 3-class classification (`Positive`, `Neutral`, `Negative`).

---

## 🛠️ Tech Stack
* **Frontend & UI:** Streamlit
* **Deep Learning & NLP:** PyTorch, Hugging Face `transformers`
* **Data Processing:** Pandas

---

## 💻 Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com[your-username]/ai-feedback-analyzer.git
   cd ai-feedback-analyzer
