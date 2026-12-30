# Smart Sentiment & Feedback Analyzer

A web app built with Python, Streamlit, and Hugging Face Transformers to analyze customer feedback—either one review at a time or in bulk using a CSV file.

**Live App:** https://ai-feedback-analyzer-vijaya.streamlit.app/

## What It Does
* **Single Review Check:** Paste any feedback text to classify it as Positive, Neutral, or Negative along with a confidence score.
* **Bulk CSV Analysis:** Upload a CSV file of customer reviews, pick the text column, and run sentiment analysis across all rows at once.
* **Charts & Export:** Shows a quick breakdown of positive, neutral, and negative counts, displays a bar chart, and lets you download the updated CSV.

## Why I Changed the Model
When I first built this app, I used `distilbert-base-uncased-finetuned-sst-2-english`. While testing it, I noticed two issues: it only supported Positive/Negative labels (no Neutral), and it got tricked by sarcasm—for example, *"Oh great, another update that breaks the one feature I actually use"* came back as 92% Positive because of the word "great."

I switched to `cardiffnlp/twitter-roberta-base-sentiment-latest`, which is trained on social media posts and handles sarcasm and neutral statements much better.

## Built With
* Python
* Streamlit
* PyTorch & Hugging Face `transformers`
* Pandas

## How to Run Locally

1. Clone the repo:
   ```bash
   git clone https://github.com/VijayaShiyani/ai-feedback-analyzer.git
   cd ai-feedback-analyzer
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

3. Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```

4. Start the app:
   ```bash
   streamlit run app.py
   ```

## Author
Vijaya Shiyani  
BCA (AI & ML Specialization)  
GitHub: https://github.com/VijayaShiyani
