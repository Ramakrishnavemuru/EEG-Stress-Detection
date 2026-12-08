import streamlit as st
import tensorflow as tf
import numpy as np
import scipy.io
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import os
import time
import google.generativeai as genai

# Page setup
st.set_page_config(
    page_title="🧠 EEG Stress Detection", 
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for modern UI
st.markdown("""
<style>
    /* Main container styling */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
    }
    
    /* Title styling */
    .title {
        font-size: 3.5rem;
        font-weight: 800;
        text-align: center;
        color: white;
        margin-bottom: 0.5rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        animation: fadeIn 1s ease-in;
    }
    
    .subtitle {
        font-size: 1.3rem;
        text-align: center;
        color: #f0f0f0;
        margin-bottom: 2rem;
        font-weight: 300;
    }
    
    /* Card styling */
    .card {
        background: white;
        border-radius: 20px;
        padding: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        margin: 1rem 0;
    }
    
    /* Result card */
    .result-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        color: white;
        box-shadow: 0 10px 30px rgba(0,0,0,0.3);
        margin: 2rem 0;
    }
    
    .result-title {
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 1rem;
    }
    
    .result-value {
        font-size: 4rem;
        font-weight: 800;
        margin: 1rem 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }
    
    .result-label {
        font-size: 1.5rem;
        font-weight: 500;
        margin-top: 1rem;
    }
    
    /* Button styling */
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-size: 1.2rem;
        font-weight: 600;
        padding: 1rem 2rem;
        border: none;
        border-radius: 50px;
        box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(102, 126, 234, 0.6);
    }
    
    /* Upload box styling */
    .uploadedFile {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
    }
    
    /* Progress bar */
    .stProgress > div > div > div > div {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Info boxes */
    .info-box {
        background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%);
        border-left: 8px solid #2196f3;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(33, 150, 243, 0.2);
        transition: transform 0.3s ease;
    }
    
    .info-box:hover {
        transform: translateY(-5px);
        box-shadow: 0 6px 20px rgba(33, 150, 243, 0.3);
    }
    
    .info-box h4 {
        color: #1976d2;
        font-size: 1.3rem;
        margin-bottom: 0.8rem;
        font-weight: 700;
    }
    
    .info-box p {
        color: #0d47a1;
        font-size: 1.05rem;
        line-height: 1.6;
        margin: 0;
    }
    
    .success-box {
        background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
        border-left: 8px solid #4caf50;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(76, 175, 80, 0.2);
        transition: transform 0.3s ease;
    }
    
    .success-box:hover {
        transform: translateY(-5px);
        box-shadow: 0 6px 20px rgba(76, 175, 80, 0.3);
    }
    
    .success-box h4 {
        color: #2e7d32;
        font-size: 1.3rem;
        margin-bottom: 0.8rem;
        font-weight: 700;
    }
    
    .success-box p, .success-box div {
        color: #1b5e20 !important;
        font-size: 1.05rem;
        line-height: 1.6;
        margin: 0;
    }
    
    .warning-box {
        background: linear-gradient(135deg, #fff3e0 0%, #ffe0b2 100%);
        border-left: 8px solid #ff9800;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(255, 152, 0, 0.2);
        transition: transform 0.3s ease;
    }
    
    .warning-box:hover {
        transform: translateY(-5px);
        box-shadow: 0 6px 20px rgba(255, 152, 0, 0.3);
    }
    
    .warning-box h4 {
        color: #e65100;
        font-size: 1.3rem;
        margin-bottom: 0.8rem;
        font-weight: 700;
    }
    
    .warning-box p, .warning-box div {
        color: #e65100 !important;
        font-size: 1.05rem;
        line-height: 1.6;
        margin: 0;
    }
    
    .insight-title {
        font-size: 2rem;
        font-weight: 700;
        color: white;
        text-align: center;
        margin: 2rem 0 1.5rem 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }
    
    /* Animation */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(-20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    @keyframes pulse {
        0%, 100% { transform: scale(1); }
        50% { transform: scale(1.05); }
    }
    
    .pulse {
        animation: pulse 2s infinite;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="title">🧠 EEG Stress Detection</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Advanced AI-Powered Brain Signal Analysis</div>', unsafe_allow_html=True)

# Configure Gemini API
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
genai.configure(api_key=GEMINI_API_KEY)

# Initialize Gemini model
@st.cache_resource
def get_gemini_model():
    return genai.GenerativeModel('gemini-3.5-flash-lite')

gemini_model = get_gemini_model()

# Function to get AI insights
def get_ai_insights(stress_score, num_segments, num_channels, predictions_std):
    """Generate AI-powered insights using Gemini"""
    try:
        prompt = f"""
        You are an expert neuroscientist and mental health advisor. Analyze the following EEG stress detection results:
        
        - Stress Score: {stress_score:.2%}
        - Number of EEG Segments Analyzed: {num_segments}
        - Number of Brain Channels: {num_channels}
        - Prediction Variability (Std Dev): {predictions_std:.3f}
        
        Based on this data, provide:
        1. A brief interpretation of what this stress level means (2-3 sentences)
        2. Specific, actionable recommendations for the user (3-5 bullet points)
        3. Insights about their brain activity patterns
        
        Keep the tone friendly, supportive, and professional. Format your response in a clear, structured way.
        """
        
        response = gemini_model.generate_content(
            prompt,
            generation_config={"max_output_tokens": 512},
            request_options={"timeout": 60},
        )
        return response.text
    except Exception as e:
        return f"Unable to generate AI insights at this time. Error: {str(e)}"

# Initialize session state
if 'analyzed' not in st.session_state:
    st.session_state.analyzed = False
if 'file_uploaded' not in st.session_state:
    st.session_state.file_uploaded = False

# Load model
@st.cache_resource
def load_model():
    model = None
    use_serving = False
    try:
        model = tf.keras.models.load_model("my_model.h5", compile=False)
        return model, use_serving, "✅ Model loaded successfully"
    except Exception:
        try:
            model = tf.keras.models.load_model("saved_model")
            use_serving = True
            return model, use_serving, "✅ Model loaded successfully"
        except Exception as e:
            return None, False, f"❌ Failed to load model: {e}"

model, use_serving, load_msg = load_model()

# Check model
if model is None:
    st.error(load_msg)
    st.stop()

# Create columns for layout
col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    # File uploader
    st.markdown("### 📁 Upload EEG Data")
    uploaded_file = st.file_uploader(
        "Choose a .mat file containing EEG signals",
        type=["mat"],
        help="Upload a .mat file with EEG data in 'Data' key"
    )
    
    # Use sample file option
    use_sample = st.checkbox("📊 Use sample file for demo", value=False)
    
    if use_sample and uploaded_file is None:
        uploaded_file = open("sample_mat_files/Relax_sub_1_trial1.mat", "rb")
        st.info("ℹ️ Using sample relaxation EEG data")

# Analyze button
if uploaded_file is not None:
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        analyze_button = st.button("🔬 ANALYZE EEG SIGNALS", use_container_width=True)
        
        if analyze_button:
            st.session_state.analyzed = True
        
        if st.session_state.analyzed:
            # Progress bar
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            try:
                # Step 1: Load data
                status_text.text("📂 Loading EEG data...")
                progress_bar.progress(20)
                time.sleep(0.3)
                
                mat_data = scipy.io.loadmat(uploaded_file)
                eeg = mat_data['Data']
                eeg = eeg.T  # shape: (3200, 32)
                
                # Step 2: Preprocessing
                status_text.text("⚙️ Preprocessing signals...")
                progress_bar.progress(40)
                time.sleep(0.3)
                
                scaler = StandardScaler()
                eeg_scaled = scaler.fit_transform(eeg)
                
                # Step 3: Segmentation
                status_text.text("✂️ Segmenting data...")
                progress_bar.progress(60)
                time.sleep(0.3)
                
                segment_length = 32
                segments = []
                for i in range(0, eeg_scaled.shape[0] - segment_length + 1, segment_length):
                    segment = eeg_scaled[i:i+segment_length]
                    segments.append(segment)
                segments = np.array(segments)
                
                segments = segments.reshape(segments.shape[0], segment_length, eeg.shape[1], 1)
                segments = np.mean(segments, axis=2)
                
                # Step 4: Prediction
                status_text.text("🧠 Analyzing brain signals...")
                progress_bar.progress(80)
                time.sleep(0.5)
                
                if use_serving:
                    infer = model.signatures["serving_default"]
                    input_name = list(infer.structured_input_signature[1].keys())[0]
                    output = infer(tf.convert_to_tensor(segments, dtype=tf.float32))
                    predictions = output[list(output.keys())[0]].numpy()
                else:
                    predictions = model(
                        tf.convert_to_tensor(segments, dtype=tf.float32),
                        training=False,
                    ).numpy()
                
                avg_pred = np.mean(predictions)
                predictions_std = np.std(predictions)
                
                # Calculate emotional state breakdown
                # Based on stress levels and signal variability
                stress_level = avg_pred
                relaxation = 1 - stress_level
                
                # Derive emotional states from stress and signal characteristics
                confidence = max(0, min(100, (relaxation * 70 + (1 - predictions_std) * 30)))
                happiness = max(0, min(100, (relaxation * 80 + 20)))
                calmness = max(0, min(100, (relaxation * 90 + 10)))
                anxiety = max(0, min(100, (stress_level * 75 + predictions_std * 25)))
                anger = max(0, min(100, (stress_level * 60 + predictions_std * 40)))
                focus = max(0, min(100, (50 + (0.5 - abs(stress_level - 0.5)) * 100)))
                
                # Step 5: Complete
                status_text.text("✅ Analysis complete!")
                progress_bar.progress(100)
                time.sleep(0.3)
                
                progress_bar.empty()
                status_text.empty()
                
                # Display results
                st.markdown("---")
                
                # Result card
                label = "Stressed 😰" if avg_pred > 0.5 else "Relaxed 😌"
                color = "#ff6b6b" if avg_pred > 0.5 else "#51cf66"
                
                st.markdown(f"""
                <div class="result-card">
                    <div class="result-title">🎯 Analysis Results</div>
                    <div class="result-value" style="color: {color};">{label}</div>
                    <div class="result-label">Stress Score: {avg_pred:.2%}</div>
                </div>
                """, unsafe_allow_html=True)
                
                # Emotional State Breakdown
                st.markdown("---")
                st.markdown('<div class="insight-title">🎭 Emotional State Analysis</div>', unsafe_allow_html=True)
                
                # Create emotion cards
                emotion_col1, emotion_col2, emotion_col3 = st.columns(3)
                
                with emotion_col1:
                    st.markdown(f"""
                    <div class="card" style="text-align: center; padding: 1.5rem;">
                        <div style="font-size: 3rem; margin-bottom: 0.5rem;">😊</div>
                        <h4 style="color: #667eea; margin-bottom: 0.5rem;">Happiness</h4>
                        <div style="font-size: 2rem; font-weight: 700; color: #51cf66;">{happiness:.1f}%</div>
                    </div>
                    """, unsafe_allow_html=True)
                    st.progress(happiness / 100)
                
                with emotion_col2:
                    st.markdown(f"""
                    <div class="card" style="text-align: center; padding: 1.5rem;">
                        <div style="font-size: 3rem; margin-bottom: 0.5rem;">💪</div>
                        <h4 style="color: #667eea; margin-bottom: 0.5rem;">Confidence</h4>
                        <div style="font-size: 2rem; font-weight: 700; color: #4facfe;">{confidence:.1f}%</div>
                    </div>
                    """, unsafe_allow_html=True)
                    st.progress(confidence / 100)
                
                with emotion_col3:
                    st.markdown(f"""
                    <div class="card" style="text-align: center; padding: 1.5rem;">
                        <div style="font-size: 3rem; margin-bottom: 0.5rem;">🧘</div>
                        <h4 style="color: #667eea; margin-bottom: 0.5rem;">Calmness</h4>
                        <div style="font-size: 2rem; font-weight: 700; color: #43e97b;">{calmness:.1f}%</div>
                    </div>
                    """, unsafe_allow_html=True)
                    st.progress(calmness / 100)
                
                st.markdown('<br>', unsafe_allow_html=True)
                
                emotion_col4, emotion_col5, emotion_col6 = st.columns(3)
                
                with emotion_col4:
                    st.markdown(f"""
                    <div class="card" style="text-align: center; padding: 1.5rem;">
                        <div style="font-size: 3rem; margin-bottom: 0.5rem;">😰</div>
                        <h4 style="color: #667eea; margin-bottom: 0.5rem;">Anxiety</h4>
                        <div style="font-size: 2rem; font-weight: 700; color: #ffa502;">{anxiety:.1f}%</div>
                    </div>
                    """, unsafe_allow_html=True)
                    st.progress(anxiety / 100)
                
                with emotion_col5:
                    st.markdown(f"""
                    <div class="card" style="text-align: center; padding: 1.5rem;">
                        <div style="font-size: 3rem; margin-bottom: 0.5rem;">😠</div>
                        <h4 style="color: #667eea; margin-bottom: 0.5rem;">Anger</h4>
                        <div style="font-size: 2rem; font-weight: 700; color: #ff6b6b;">{anger:.1f}%</div>
                    </div>
                    """, unsafe_allow_html=True)
                    st.progress(anger / 100)
                
                with emotion_col6:
                    st.markdown(f"""
                    <div class="card" style="text-align: center; padding: 1.5rem;">
                        <div style="font-size: 3rem; margin-bottom: 0.5rem;">🎯</div>
                        <h4 style="color: #667eea; margin-bottom: 0.5rem;">Focus</h4>
                        <div style="font-size: 2rem; font-weight: 700; color: #764ba2;">{focus:.1f}%</div>
                    </div>
                    """, unsafe_allow_html=True)
                    st.progress(focus / 100)
                
                # Detailed metrics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("📊 Segments Analyzed", f"{segments.shape[0]}")
                with col2:
                    st.metric("🧠 Channels", f"{eeg.shape[1]}")
                with col3:
                    prediction_confidence = abs(avg_pred - 0.5) * 200
                    st.metric("✨ Prediction Confidence", f"{prediction_confidence:.1f}%")
                
                # EEG Waveform Visualization
                st.markdown("---")
                st.markdown("### 📈 EEG Signal Visualization")
                
                # Create two columns for graphs
                graph_col1, graph_col2 = st.columns(2)
                
                with graph_col1:
                    # Waveform plot
                    fig1, axs = plt.subplots(5, 1, figsize=(10, 10))
                    fig1.patch.set_facecolor('#f8f9fa')
                    
                    colors = ['#667eea', '#764ba2', '#f093fb', '#4facfe', '#43e97b']
                    for i in range(5):
                        axs[i].plot(eeg_scaled[:500, i], color=colors[i], linewidth=1.5, alpha=0.8)
                        axs[i].set_ylabel(f'Channel {i+1}', fontweight='bold', fontsize=10)
                        axs[i].grid(True, alpha=0.3, linestyle='--')
                        axs[i].set_facecolor('white')
                        axs[i].spines['top'].set_visible(False)
                        axs[i].spines['right'].set_visible(False)
                    
                    axs[-1].set_xlabel('Time Steps (First 500)', fontweight='bold', fontsize=10)
                    fig1.suptitle('EEG Waveforms (First 5 Channels)', fontsize=14, fontweight='bold', y=0.995)
                    fig1.tight_layout()
                    st.pyplot(fig1)
                
                with graph_col2:
                    # Stress distribution
                    fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))
                    fig2.patch.set_facecolor('#f8f9fa')
                    
                    # Histogram of predictions
                    ax1.hist(predictions, bins=30, color='#667eea', alpha=0.7, edgecolor='black')
                    ax1.axvline(avg_pred, color='#ff6b6b', linestyle='--', linewidth=2, label=f'Average: {avg_pred:.3f}')
                    ax1.axvline(0.5, color='#51cf66', linestyle='--', linewidth=2, label='Threshold: 0.5')
                    ax1.set_xlabel('Stress Score', fontweight='bold', fontsize=10)
                    ax1.set_ylabel('Frequency', fontweight='bold', fontsize=10)
                    ax1.set_title('Stress Score Distribution', fontweight='bold', fontsize=12)
                    ax1.legend()
                    ax1.grid(True, alpha=0.3, linestyle='--')
                    ax1.set_facecolor('white')
                    
                    # Prediction over segments
                    ax2.plot(predictions, color='#764ba2', linewidth=2, alpha=0.8)
                    ax2.fill_between(range(len(predictions)), predictions.flatten(), alpha=0.3, color='#764ba2')
                    ax2.axhline(0.5, color='#51cf66', linestyle='--', linewidth=2, label='Threshold')
                    ax2.axhline(avg_pred, color='#ff6b6b', linestyle='--', linewidth=2, label=f'Average')
                    ax2.set_xlabel('Segment Number', fontweight='bold', fontsize=10)
                    ax2.set_ylabel('Stress Score', fontweight='bold', fontsize=10)
                    ax2.set_title('Stress Levels Across Time Segments', fontweight='bold', fontsize=12)
                    ax2.legend()
                    ax2.grid(True, alpha=0.3, linestyle='--')
                    ax2.set_facecolor('white')
                    ax2.set_ylim([0, 1])
                    
                    fig2.tight_layout()
                    st.pyplot(fig2)
                
                # AI-Powered Insights
                st.markdown("---")
                st.markdown('<div class="insight-title">🤖 AI-Powered Insights & Recommendations</div>', unsafe_allow_html=True)
                
                # Generate AI insights
                with st.spinner("🤖 Generating personalized insights with AI..."):
                    predictions_std = np.std(predictions)
                    ai_insights = get_ai_insights(avg_pred, segments.shape[0], eeg.shape[1], predictions_std)
                
                # Display AI insights
                box_class = "warning-box" if avg_pred > 0.5 else "success-box"
                st.markdown(f"""
                <div class="{box_class}">
                    <h4>🤖 AI Analysis by Gemini</h4>
                    <div style="white-space: pre-wrap; line-height: 1.8;">{ai_insights}</div>
                </div>
                """, unsafe_allow_html=True)
                
                # Additional information section
                st.markdown("---")
                
                info_col1, info_col2, info_col3 = st.columns(3)
                
                with info_col1:
                    st.markdown("""
                    <div class="card" style="text-align: center; padding: 1.5rem;">
                        <h3 style="color: #667eea; margin-bottom: 1rem;">🧠 About EEG</h3>
                        <p style="color: #666; font-size: 0.95rem;">
                        EEG measures electrical activity in the brain. Different mental states 
                        produce distinct brainwave patterns that can be analyzed by AI.
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                
                with info_col2:
                    st.markdown("""
                    <div class="card" style="text-align: center; padding: 1.5rem;">
                        <h3 style="color: #667eea; margin-bottom: 1rem;">🤖 AI Model</h3>
                        <p style="color: #666; font-size: 0.95rem;">
                        Uses LSTM neural networks trained on 40 subjects performing stress-inducing 
                        tasks to accurately classify stress levels.
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                
                with info_col3:
                    accuracy_display = "High" if prediction_confidence > 60 else "Moderate" if prediction_confidence > 40 else "Low"
                    st.markdown(f"""
                    <div class="card" style="text-align: center; padding: 1.5rem;">
                        <h3 style="color: #667eea; margin-bottom: 1rem;">✨ Accuracy</h3>
                        <p style="color: #666; font-size: 0.95rem;">
                        This prediction has <strong>{accuracy_display}</strong> confidence ({prediction_confidence:.1f}%).
                        Results are based on {segments.shape[0]} analyzed segments.
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                
            except Exception as e:
                st.error(f"❌ Error during analysis: {e}")
                st.session_state.analyzed = False
else:
    # Show info when no file is uploaded - Enhanced Home Page
    st.markdown('<br><br>', unsafe_allow_html=True)
    
    # Hero section
    col1, col2, col3 = st.columns([1, 3, 1])
    with col2:
        st.markdown("""
        <div style="text-align: center; background: rgba(255, 255, 255, 0.15); backdrop-filter: blur(10px); border-radius: 30px; padding: 3rem 2rem; box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1); border: 1px solid rgba(255, 255, 255, 0.2);">
            <div style="font-size: 5rem; margin-bottom: 1rem;">🧠</div>
            <h1 style="color: white; font-size: 2.5rem; font-weight: 800; margin-bottom: 1rem; text-shadow: 2px 2px 4px rgba(0,0,0,0.3);">Welcome to EEG Stress Detection</h1>
            <p style="color: rgba(255, 255, 255, 0.95); font-size: 1.2rem; line-height: 1.8; margin-bottom: 2rem;">Harness the power of AI to analyze your brain signals and detect stress levels in real-time. Our advanced LSTM neural network provides accurate insights into your mental state.</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown('<br>', unsafe_allow_html=True)
        
        # Feature cards
        feat_col1, feat_col2, feat_col3 = st.columns(3)
        
        with feat_col1:
            st.markdown("""
            <div style="background: rgba(255, 255, 255, 0.2); padding: 1.5rem; border-radius: 15px; text-align: center; backdrop-filter: blur(5px);">
                <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">⚡</div>
                <div style="color: white; font-weight: 600; font-size: 1.1rem;">Fast Analysis</div>
                <div style="color: rgba(255, 255, 255, 0.8); font-size: 0.9rem; margin-top: 0.5rem;">Results in seconds</div>
            </div>
            """, unsafe_allow_html=True)
        
        with feat_col2:
            st.markdown("""
            <div style="background: rgba(255, 255, 255, 0.2); padding: 1.5rem; border-radius: 15px; text-align: center; backdrop-filter: blur(5px);">
                <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">🎯</div>
                <div style="color: white; font-weight: 600; font-size: 1.1rem;">High Accuracy</div>
                <div style="color: rgba(255, 255, 255, 0.8); font-size: 0.9rem; margin-top: 0.5rem;">AI-powered precision</div>
            </div>
            """, unsafe_allow_html=True)
        
        with feat_col3:
            st.markdown("""
            <div style="background: rgba(255, 255, 255, 0.2); padding: 1.5rem; border-radius: 15px; text-align: center; backdrop-filter: blur(5px);">
                <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">📊</div>
                <div style="color: white; font-weight: 600; font-size: 1.1rem;">Visual Insights</div>
                <div style="color: rgba(255, 255, 255, 0.8); font-size: 0.9rem; margin-top: 0.5rem;">Beautiful graphs</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown('<br>', unsafe_allow_html=True)
        
        # Get started section
        st.markdown("""
        <div style="background: rgba(255, 255, 255, 0.1); border-radius: 20px; padding: 2rem; backdrop-filter: blur(5px);">
            <h3 style="color: white; font-size: 1.5rem; margin-bottom: 1rem; font-weight: 700; text-align: center;">🚀 Get Started</h3>
            <p style="color: rgba(255, 255, 255, 0.9); font-size: 1.05rem; line-height: 1.8; text-align: center;">
                <strong>Step 1:</strong> Upload your EEG .mat file above<br>
                <strong>Step 2:</strong> Click the "Analyze" button<br>
                <strong>Step 3:</strong> View your personalized stress analysis
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown('<br>', unsafe_allow_html=True)
        
        st.info("💡 **Tip:** Don't have a file? Check the 'Use sample file for demo' option above to try it out!")
        
        st.markdown("""
        <p style="color: rgba(255, 255, 255, 0.7); font-size: 0.9rem; text-align: center; margin-top: 2rem;">
            Trained on data from 40 subjects | 32 EEG channels | LSTM Neural Network
        </p>
        """, unsafe_allow_html=True)
