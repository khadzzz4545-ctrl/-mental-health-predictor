import os
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pickle
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

st.set_page_config(
    page_title="Mental Health Crisis Predictor",
    page_icon="🧠",
    layout="wide"
)

st.markdown("""
<style>
    .title-text {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
    }
    .subtitle-text {
        text-align: center;
        color: #888;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea22, #764ba222);
        border: 1px solid #667eea44;
        border-radius: 15px;
        padding: 1.5rem;
        text-align: center;
        margin: 0.5rem;
    }
    .warning-card {
        background: linear-gradient(135deg, #f09319022, #f6d36522);
        border: 1px solid #f0931944;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .section-header {
        font-size: 1.8rem;
        font-weight: 700;
        color: #667eea;
        margin: 2rem 0 1rem 0;
        border-left: 4px solid #667eea;
        padding-left: 1rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    import huggingface_hub
    model_path = 'khadijamalik22/mental-health-bert'
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()
    
    # Download label encoder from HuggingFace
    label_encoder_path = huggingface_hub.hf_hub_download(
        repo_id=model_path, 
        filename='label_encoder.pkl'
    )
    with open(label_encoder_path, 'rb') as f:
        le = pickle.load(f)
    return tokenizer, model, le

def clean_text(text):
    lemmatizer = WordNetLemmatizer()
    custom_stopwords = set(stopwords.words('english')).union({
        'im', 'ive', 'dont', 'cant', 'wont', 'didnt', 'removed',
        'https', 'http', 'www', 'com', 'just', 'like', 'got', 'get',
        'go', 'going', 'really', 'also', 'one', 'much', 'something',
        'anything', 'everything', 'nothing', 'someone', 'anyone',
        'way', 'now', 'day', 'time', 'life', 'people', 'thing', 'things'
    })
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [w for w in words if w not in custom_stopwords and len(w) > 3]
    words = [lemmatizer.lemmatize(w) for w in words]
    return ' '.join(words)

def predict(text, tokenizer, model, le):
    cleaned = clean_text(text)
    inputs = tokenizer(cleaned, max_length=128, padding='max_length',
                       truncation=True, return_tensors='pt')
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)[0]
        pred_idx = probs.argmax().item()
    label = le.classes_[pred_idx]
    confidence = probs[pred_idx].item()
    all_probs = {le.classes_[i]: probs[i].item() for i in range(len(le.classes_))}
    return label, confidence, all_probs

category_info = {
    'anxiety':       {'emoji': '😰', 'color': '#FF6B6B', 'helpline': 'Umang: 0317-4288665'},
    'depression':    {'emoji': '😔', 'color': '#4ECDC4', 'helpline': 'Rozan: 051-2890505'},
    'bipolar':       {'emoji': '🔄', 'color': '#45B7D1', 'helpline': 'Umang: 0317-4288665'},
    'bpd':           {'emoji': '💭', 'color': '#96CEB4', 'helpline': 'Rozan: 051-2890505'},
    'schizophrenia': {'emoji': '🧩', 'color': '#FFEAA7', 'helpline': 'Fountain House: 042-35761999'}
}

category_descriptions = {
    'anxiety':       'Anxiety disorders involve excessive fear and worry affecting daily life.',
    'depression':    'Depression causes persistent sadness and loss of interest.',
    'bipolar':       'Bipolar disorder causes extreme mood swings between highs and lows.',
    'bpd':           'BPD affects how you think and feel about yourself and others.',
    'schizophrenia': 'Schizophrenia affects how a person thinks, feels, and behaves.'
}

# HEADER
st.markdown('<p class="title-text">🧠 Mental Health Crisis Predictor</p>',
            unsafe_allow_html=True)
st.markdown('<p class="subtitle-text">AI-powered mental health text analysis using Bio_ClinicalBERT transformer model</p>',
            unsafe_allow_html=True)

st.markdown("""
<div class="warning-card">
⚠️ <strong>Disclaimer:</strong> This tool is for educational purposes only.
NOT a substitute for professional medical advice.
Always consult a qualified mental health professional.
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# STATS
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown("""<div class="metric-card">
        <h2 style="color:#667eea">100K+</h2>
        <p style="color:#888">Training Samples</p>
    </div>""", unsafe_allow_html=True)
with c2:
    st.markdown("""<div class="metric-card">
        <h2 style="color:#764ba2">5</h2>
        <p style="color:#888">Mental Health Categories</p>
    </div>""", unsafe_allow_html=True)
with c3:
    st.markdown("""<div class="metric-card">
        <h2 style="color:#f093fb">73%</h2>
        <p style="color:#888">Model Accuracy</p>
    </div>""", unsafe_allow_html=True)
with c4:
    st.markdown("""<div class="metric-card">
        <h2 style="color:#667eea">BERT</h2>
        <p style="color:#888">Transformer Model</p>
    </div>""", unsafe_allow_html=True)

st.markdown("---")

# LOAD MODEL
st.markdown('<p class="section-header">🔍 Analyze Text</p>', unsafe_allow_html=True)
with st.spinner("Loading AI model..."):
    tokenizer, model, le = load_model()

# INPUT
left, right = st.columns([3, 2])

with left:
    user_input = st.text_area(
        "Enter any text to analyze:",
        placeholder="Type a social media post, journal entry, or any text...",
        height=200,
        key="main_input"
    )
    analyze_btn = st.button("🔍 Analyze Text", use_container_width=True, type="primary")

with right:
    st.markdown("**💡 Try these examples:**")
    examples = [
        "I can't sleep, my mind won't stop racing with terrible thoughts",
        "I feel on top of the world today, I don't need sleep at all!",
        "I hear voices telling me things that others can't hear",
        "I feel completely empty and worthless, nothing matters anymore",
        "My emotions are all over the place, I can't control them"
    ]
    for i, ex in enumerate(examples):
        if st.button(ex[:55] + "...", use_container_width=True, key=f"ex_{i}"):
            user_input = ex
            analyze_btn = True

# RESULTS
if analyze_btn and user_input and user_input.strip():
    with st.spinner("Analyzing with AI..."):
        label, confidence, all_probs = predict(user_input, tokenizer, model, le)

    info = category_info[label]

    st.markdown("---")
    st.markdown('<p class="section-header">📊 Analysis Results</p>',
                unsafe_allow_html=True)

    r1, r2, r3 = st.columns(3)
    with r1:
        st.markdown(f"""<div class="metric-card">
            <h1>{info['emoji']}</h1>
            <h3 style="color:{info['color']}">{label.upper()}</h3>
            <p style="color:#888">Detected Category</p>
        </div>""", unsafe_allow_html=True)
    with r2:
        st.markdown(f"""<div class="metric-card">
            <h2 style="color:#11998e">{confidence:.1%}</h2>
            <p style="color:#888">Confidence Score</p>
        </div>""", unsafe_allow_html=True)
    with r3:
        st.markdown(f"""<div class="metric-card">
            <h2 style="color:#f093fb">{len(user_input.split())}</h2>
            <p style="color:#888">Words Analyzed</p>
        </div>""", unsafe_allow_html=True)

    st.info(f"**About {label.title()}:** {category_descriptions[label]}")

    # Probability bar chart
    st.markdown("#### 📈 Probability Distribution")
    probs_df = pd.DataFrame({
        'Category': list(all_probs.keys()),
        'Probability': [v * 100 for v in all_probs.values()]
    }).sort_values('Probability', ascending=True)

    colors = [category_info[cat]['color'] for cat in probs_df['Category']]

    fig = go.Figure(go.Bar(
        x=probs_df['Probability'],
        y=probs_df['Category'],
        orientation='h',
        marker=dict(color=colors,
                    line=dict(color='rgba(255,255,255,0.2)', width=1)),
        text=[f'{v:.1f}%' for v in probs_df['Probability']],
        textposition='outside',
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white', size=14),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False),
        margin=dict(l=20, r=80, t=20, b=20),
        height=300
    )
    st.plotly_chart(fig, use_container_width=True)

    # Gauge chart
    st.markdown("#### 🎯 Confidence Gauge")
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=confidence * 100,
        title={'text': f"Confidence: {label.upper()}", 'font': {'color': 'white'}},
        gauge={
            'axis': {'range': [0, 100], 'tickcolor': 'white'},
            'bar': {'color': info['color']},
            'bgcolor': "rgba(0,0,0,0)",
            'steps': [
                {'range': [0, 40],  'color': 'rgba(255,100,100,0.2)'},
                {'range': [40, 70], 'color': 'rgba(255,200,100,0.2)'},
                {'range': [70, 100], 'color': 'rgba(100,255,100,0.2)'}
            ],
        },
        number={'font': {'color': 'white'}, 'suffix': '%'}
    ))
    fig_gauge.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        height=300
    )
    st.plotly_chart(fig_gauge, use_container_width=True)

    st.markdown("---")
    st.markdown("### 🆘 Support Resources")
    h1, h2 = st.columns(2)
    with h1:
        st.success(f"📞 Pakistan: {info['helpline']}")
    with h2:
        st.info("🌍 International: Crisis Text Line — Text HOME to 741741")

st.markdown("---")

# EDA SECTION
st.markdown('<p class="section-header">📊 Dataset & Model Insights</p>',
            unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Data Distribution",
    "📏 Post Length",
    "☁️ Word Clouds",
    "🔤 Top Keywords",
    "🤖 Model Comparison"
])

categories  = ['Anxiety', 'Bipolar', 'BPD', 'Depression', 'Schizophrenia']
colors_list = ['#FF6B6B', '#45B7D1', '#96CEB4', '#4ECDC4', '#FFEAA7']

with tab1:
    st.markdown("### Distribution of Mental Health Categories")
    st.image('C:/mental_health_predictor/plot1_label_distribution.png',
             use_container_width=True)
    fig2 = px.bar(x=categories, y=[20000]*5, color=categories,
                  color_discrete_sequence=colors_list,
                  title="Interactive: Posts per Category")
    fig2.update_layout(paper_bgcolor='rgba(0,0,0,0)',
                       plot_bgcolor='rgba(0,0,0,0)',
                       font=dict(color='white'), showlegend=False)
    st.plotly_chart(fig2, use_container_width=True)
    st.caption("Each category balanced at 20,000 posts for fair model training.")

with tab2:
    st.markdown("### Average Post Length by Category")
    st.image('C:/mental_health_predictor/plot2_post_length.png',
             use_container_width=True)
    avg_lengths = [805, 535, 960, 725, 365]
    fig3 = px.bar(x=avg_lengths, y=categories, orientation='h',
                  color=categories, color_discrete_sequence=colors_list,
                  title="Interactive: Average Characters per Post")
    fig3.update_layout(paper_bgcolor='rgba(0,0,0,0)',
                       plot_bgcolor='rgba(0,0,0,0)',
                       font=dict(color='white'), showlegend=False)
    st.plotly_chart(fig3, use_container_width=True)
    st.info("💡 BPD posts are longest (~960 chars). Schizophrenia posts are shortest (~360 chars).")

with tab3:
    st.markdown("### Most Common Words per Category")
    st.image('C:/mental_health_predictor/plot3_wordclouds.png',
             use_container_width=True)
    st.caption("Each cloud shows the most frequent meaningful words per category.")

with tab4:
    st.markdown("### Top 10 Keywords per Category")
    st.image('C:/mental_health_predictor/plot4_top_words.png',
             use_container_width=True)
    st.info("💡 Clinical terms like 'manic', 'hallucination', 'psychosis' clearly distinguish categories.")

with tab5:
    st.markdown("### Model Performance Comparison")
    models     = ['Random Forest', 'LinearSVC', 'Logistic Regression', 'Bio_ClinicalBERT']
    accuracies = [69.19, 70.14, 72.25, 73.36]
    colors_m   = ['#FF6B6B', '#FFEAA7', '#45B7D1', '#667eea']
    fig4 = go.Figure(go.Bar(
        x=models, y=accuracies,
        marker=dict(color=colors_m,
                    line=dict(color='rgba(255,255,255,0.3)', width=1)),
        text=[f'{a}%' for a in accuracies],
        textposition='outside',
    ))
    fig4.add_hline(y=72.25, line_dash="dash", line_color="white",
                   annotation_text="Baseline LR",
                   annotation_font_color="white")
    fig4.update_layout(
        title="Accuracy Comparison Across Models",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white', size=13),
        yaxis=dict(range=[65, 80], showgrid=True,
                   gridcolor='rgba(255,255,255,0.1)'),
        xaxis=dict(showgrid=False),
        height=400
    )
    st.plotly_chart(fig4, use_container_width=True)
    st.info("💡 Semantic overlap between Depression, BPD and Bipolar creates a natural accuracy ceiling — consistent with published NLP research.")

# FOOTER
st.markdown("---")
st.markdown("""
<p style='text-align:center; color:#555; font-size:0.9rem;'>
Built with Bio_ClinicalBERT Transformer | Trained on 100,000 Reddit posts |
3 Kaggle Datasets | IDS Project 2026 |
<span style='color:#667eea'>Not a substitute for professional help</span>
</p>
""", unsafe_allow_html=True)
