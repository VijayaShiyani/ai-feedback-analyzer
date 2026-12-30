import streamlit as st
import pandas as pd
from transformers import pipeline

st.set_page_config(page_title="AI Feedback Analyzer", page_icon="🤖", layout="centered")

@st.cache_resource
def load_model():
    return pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest")

try:
    analyzer = load_model()
except Exception as e:
    st.error(f"Failed to load AI model: {e}")
    st.stop()

st.title("🤖 Smart Sentiment & Feedback Analyzer")
st.write("Analyze individual customer reviews or upload a CSV file for bulk sentiment analytics.")

# Create two tabs for single vs. batch processing
tab1, tab2 = st.tabs(["📝 Single Text Analysis", "📂 Batch CSV Upload"])

# --- TAB 1: SINGLE TEXT ---
with tab1:
    user_input = st.text_area(
        "Enter text here...", 
        height=150, 
        placeholder="Example: Oh great, another update that breaks the one feature I actually use."
    )

    if st.button("Analyze Sentiment", type="primary"):
        if user_input.strip() == "":
            st.warning("Please enter some text before analyzing.")
        else:
            with st.spinner("AI is processing your text..."):
                result = analyzer(user_input)[0]
                label = result['label'].lower()
                score = result['score']
                
                st.write("---")
                st.subheader("Analysis Results:")
                
                if label == "positive":
                    st.success(f"😊 **Positive Sentiment** (Confidence: {score:.2%})")
                elif label == "neutral":
                    st.info(f"😐 **Neutral Sentiment** (Confidence: {score:.2%})")
                else:
                    st.error(f"😟 **Negative Sentiment** (Confidence: {score:.2%})")

# --- TAB 2: BATCH CSV UPLOAD ---
with tab2:
    st.write("Upload a `.csv` file containing customer reviews to analyze them all at once.")
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("**Data Preview:**")
        st.dataframe(df.head(5), use_container_width=True)

        # Let the user pick which column holds the review text
        text_columns = df.select_dtypes(include=['object', 'string']).columns.tolist()
        
        if not text_columns:
            st.error("No text columns found in this CSV. Please upload a file with text reviews.")
        else:
            target_col = st.selectbox("Select the column containing feedback text:", text_columns)

            if st.button("Run Batch Analysis", type="primary"):
                with st.spinner("Running AI across all rows... This may take a moment."):
                    # Clean missing values and convert to list of strings (truncated to 512 chars for model safety)
                    texts = df[target_col].fillna("").astype(str).str.slice(0, 512).tolist()
                    
                    # Run model on the entire list
                    results = analyzer(texts)
                    
                    # Append predictions to the dataframe
                    df['Sentiment'] = [res['label'].capitalize() for res in results]
                    df['Confidence'] = [round(res['score'] * 100, 2) for res in results]

                st.success("✅ Batch analysis complete!")
                st.write("---")

                # 1. Summary Metrics
                st.subheader("📊 Sentiment Overview")
                counts = df['Sentiment'].value_counts()
                col1, col2, col3 = st.columns(3)
                col1.metric("😊 Positive", counts.get("Positive", 0))
                col2.metric("😐 Neutral", counts.get("Neutral", 0))
                col3.metric("😟 Negative", counts.get("Negative", 0))

                # 2. Analytics Bar Chart
                st.subheader("📈 Sentiment Distribution")
                st.bar_chart(counts)

                # 3. Full Results Table & Download Button
                st.subheader("📋 Detailed Results")
                st.dataframe(df, use_container_width=True)

                csv_output = df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="⬇️ Download Analyzed CSV",
                    data=csv_output,
                    file_name="analyzed_feedback.csv",
                    mime="text/csv"
                )
