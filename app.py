"""
app.py - Student Exam Score Predictor (Premium Edition)
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import os

# ===== ตั้งค่าหน้าเว็บ =====
st.set_page_config(
    page_title="🎓 Student Exam Predictor",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===== Custom CSS =====
st.markdown("""
<style>
    /* Gradient Header */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);
    }
    .main-header h1 {
        margin: 0;
        font-size: 2.5rem;
        font-weight: 700;
    }
    .main-header p {
        margin: 0.5rem 0 0 0;
        opacity: 0.9;
    }
    
    /* Metric Card */
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    
    /* Grade Badge */
    .grade-badge {
        display: inline-block;
        padding: 0.5rem 1.5rem;
        border-radius: 25px;
        font-weight: bold;
        font-size: 1.2rem;
        color: white;
        margin: 0.5rem 0;
    }
    .grade-A { background: linear-gradient(135deg, #11998e, #38ef7d); }
    .grade-B { background: linear-gradient(135deg, #2193b0, #6dd5ed); }
    .grade-C { background: linear-gradient(135deg, #f7971e, #ffd200); }
    .grade-D { background: linear-gradient(135deg, #ff9966, #ff5e62); }
    .grade-F { background: linear-gradient(135deg, #cb2d3e, #ef473a); }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e3c72 0%, #2a5298 100%);
    }
    [data-testid="stSidebar"] * {
        color: white !important;
    }
    
    /* Info box */
    .info-box {
        background: rgba(255,255,255,0.1);
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #ffd200;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ===== ตรวจสอบไฟล์โมเดล =====
if not os.path.exists('svm_model.pkl') or not os.path.exists('scaler.pkl'):
    st.error("❌ ไม่พบไฟล์โมเดล")
    st.info("กรุณารัน `python train_model.py` ก่อน")
    st.stop()

# ===== โหลดโมเดล =====
@st.cache_resource
def load_model():
    model = joblib.load('svm_model.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

model, scaler = load_model()

# ===== โหลดข้อมูล =====
@st.cache_data
def load_data():
    return pd.read_csv('student_exam_scores.csv')

df = load_data()
score_min = df['exam_score'].min()
score_max = df['exam_score'].max()
score_mean = df['exam_score'].mean()

# ===== Header =====
st.markdown("""
<div class="main-header">
    <h1>🎓 Student Exam Score Predictor</h1>
    <p>ระบบทำนายคะแนนสอบด้วย SVM Machine Learning</p>
</div>
""", unsafe_allow_html=True)

# ===== Sidebar - Input Form =====
with st.sidebar:
    st.markdown("## 📝 กรอกข้อมูลนักเรียน")
    st.markdown("---")
    
    hours_studied = st.slider(
        "⏰ ชั่วโมงอ่านหนังสือ/วัน",
        min_value=0.0, max_value=12.0, value=6.0, step=0.1,
        help="จำนวนชั่วโมงที่ใช้อ่านหนังสือต่อวัน"
    )
    
    sleep_hours = st.slider(
        "😴 ชั่วโมงนอน/วัน",
        min_value=4.0, max_value=10.0, value=7.0, step=0.1,
        help="จำนวนชั่วโมงการนอนต่อวัน"
    )
    
    attendance = st.slider(
        "📊 % การเข้าเรียน",
        min_value=50.0, max_value=100.0, value=75.0, step=0.1,
        help="เปอร์เซ็นต์การเข้าเรียน"
    )
    
    previous = st.slider(
        "📈 คะแนนสอบครั้งก่อน",
        min_value=40, max_value=95, value=60, step=1,
        help="คะแนนสอบในครั้งก่อนหน้า"
    )
    
    st.markdown("---")
    
    # Quick Presets
    st.markdown("### ⚡ เลือกโปรไฟล์")
    preset = st.radio(
        "เลือกตัวอย่างนักเรียน:",
        ["🔥 นักเรียนขยัน", "😴 นักเรียนนอนเยอะ", "📚 นักเรียนทั่วไป", "⚠️ นักเรียนต้องปรับปรุง"],
        label_visibility="collapsed"
    )
    
    if preset == "🔥 นักเรียนขยัน":
        hours_studied, sleep_hours, attendance, previous = 10.0, 6.0, 95.0, 80
    elif preset == "😴 นักเรียนนอนเยอะ":
        hours_studied, sleep_hours, attendance, previous = 3.0, 9.0, 60.0, 50
    elif preset == "📚 นักเรียนทั่วไป":
        hours_studied, sleep_hours, attendance, previous = 6.0, 7.0, 75.0, 60
    elif preset == "⚠️ นักเรียนต้องปรับปรุง":
        hours_studied, sleep_hours, attendance, previous = 2.0, 5.0, 55.0, 45
    
    st.markdown("---")
    predict_btn = st.button("🔮 ทำนายคะแนน", type="primary", use_container_width=True)

# ===== Main Content =====
if predict_btn:
    # ทำนาย
    input_data = pd.DataFrame([{
        'hours_studied': hours_studied,
        'sleep_hours': sleep_hours,
        'attendance_percent': attendance,
        'previous_scores': previous
    }])
    
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    prediction = max(score_min, min(score_max, prediction))
    
    # กำหนดเกรด
    if prediction >= 45:
        grade, grade_class = "A (ดีมาก)", "grade-A"
        emoji = "🏆"
        advice = "ยอดเยี่ยม! รักษาฟอร์มนี้ไว้ครับ"
    elif prediction >= 38:
        grade, grade_class = "B (ดี)", "grade-B"
        emoji = "🌟"
        advice = "ดีมาก! เพิ่มการอ่านหนังสืออีกนิดจะดีมาก"
    elif prediction >= 30:
        grade, grade_class = "C (ปานกลาง)", "grade-C"
        emoji = "👍"
        advice = "ดี! ลองทบทวนเนื้อหาที่อ่อนเพิ่มเติม"
    elif prediction >= 25:
        grade, grade_class = "D (ผ่าน)", "grade-D"
        emoji = "💪"
        advice = "ต้องพยายามมากขึ้น แนะนำให้อ่านหนังสือวันละ 1-2 ชม."
    else:
        grade, grade_class = "F (ต้องปรับปรุง)", "grade-F"
        emoji = "📖"
        advice = "ควรปรับปรุง! แนะนำให้เข้าเรียนสม่ำเสมอและทบทวนทุกวัน"
    
    # ===== แสดงผลการทำนาย =====
    st.markdown("## 🎯 ผลการทำนาย")
    
    col1, col2, col3 = st.columns([1, 1.5, 1])
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="margin:0; color:#555;">📊 คะแนนที่ทำนาย</h3>
            <h1 style="margin:0.5rem 0; color:#2a5298;">{prediction:.1f}</h1>
            <p style="margin:0; color:#777;">จากเต็ม {score_max:.0f}</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        # Progress Bar แบบ Gradient
        progress_value = (prediction - score_min) / (score_max - score_min)
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=prediction,
            number={'suffix': " pts", 'font': {'size': 40}},
            delta={'reference': previous, 'increasing': {'color': "green"}, 
                   'decreasing': {'color': "red"}},
            title={'text': "📈 คะแนนสอบที่ทำนายได้", 'font': {'size': 20}},
            gauge={
                'axis': {'range': [score_min, score_max], 'tickwidth': 1},
                'bar': {'color': "#2a5298"},
                'steps': [
                    {'range': [score_min, 25], 'color': '#ffcccc'},
                    {'range': [25, 30], 'color': '#ffe4b3'},
                    {'range': [30, 38], 'color': '#ffffb3'},
                    {'range': [38, 45], 'color': '#b3e6b3'},
                    {'range': [45, score_max], 'color': '#66cc66'}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': score_mean
                }
            }
        ))
        fig_gauge.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_gauge, use_container_width=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="margin:0; color:#555;">{emoji} เกรด</h3>
            <div class="grade-badge {grade_class}">{grade}</div>
            <p style="margin:0.5rem 0 0 0; color:#777; font-size:0.9rem;">{advice}</p>
        </div>
        """, unsafe_allow_html=True)
    
    # ===== รายละเอียดเพิ่มเติม =====
    st.markdown("---")
    
    col_a, col_b = st.columns(2)
    
    with col_a:
        st.markdown("### 📋 ข้อมูลที่ใช้ทำนาย")
        st.dataframe(input_data, use_container_width=True, hide_index=True)
        
        # แสดงการเปลี่ยนแปลงจากครั้งก่อน
        diff = prediction - previous
        if diff > 0:
            st.success(f"📈 คาดว่าจะดีขึ้นจากครั้งก่อน **+{diff:.1f}** คะแนน")
        elif diff < 0:
            st.warning(f"📉 คาดว่าจะลดลงจากครั้งก่อน **{diff:.1f}** คะแนน")
        else:
            st.info("➡️ คะแนนคาดว่าจะเท่ากับครั้งก่อน")
    
    with col_b:
        st.markdown("### 💡 คำแนะนำเพื่อพัฒนา")
        recommendations = []
        
        if hours_studied < 5:
            recommendations.append("📚 **เพิ่มชั่วโมงอ่านหนังสือ** เป็น 6-8 ชม./วัน")
        if sleep_hours < 6:
            recommendations.append("😴 **นอนให้ครบ** 7-8 ชม. เพื่อสมาธิที่ดี")
        if attendance < 70:
            recommendations.append("🏫 **เข้าเรียนให้สม่ำเสมอ** อย่างน้อย 80%")
        if previous < 40:
            recommendations.append("📝 **ทบทวนพื้นฐาน** จากคะแนนครั้งก่อน")
        
        if not recommendations:
            recommendations.append("✨ **รักษามาตรฐาน** คุณทำได้ดีแล้ว!")
            recommendations.append("🎯 **ตั้งเป้าหมาย** สูงขึ้นอีกนิด")
        
        for rec in recommendations:
            st.markdown(f"- {rec}")

# ===== ส่วนแสดงข้อมูลและกราฟ =====
st.markdown("---")
st.markdown("## 📊 วิเคราะห์ข้อมูลการฝึกโมเดล")

tab1, tab2, tab3 = st.tabs(["📈 ความสัมพันธ์", "📉 การกระจายตัว", "📋 ข้อมูลดิบ"])

with tab1:
    col1, col2 = st.columns(2)
    
    with col1:
        fig1 = px.scatter(
            df, x='hours_studied', y='exam_score',
            color='previous_scores',
            color_continuous_scale='Viridis',
            title='⏰ ชั่วโมงอ่านหนังสือ vs คะแนนสอบ',
            labels={'hours_studied': 'ชั่วโมงอ่านหนังสือ/วัน', 'exam_score': 'คะแนนสอบ'}
        )
        fig1.update_layout(height=400)
        st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        fig2 = px.scatter(
            df, x='attendance_percent', y='exam_score',
            color='hours_studied',
            color_continuous_scale='Plasma',
            title='🏫 % เข้าเรียน vs คะแนนสอบ',
            labels={'attendance_percent': '% การเข้าเรียน', 'exam_score': 'คะแนนสอบ'}
        )
        fig2.update_layout(height=400)
        st.plotly_chart(fig2, use_container_width=True)

with tab2:
    col1, col2 = st.columns(2)
    
    with col1:
        fig3 = px.histogram(
            df, x='exam_score', nbins=20,
            title='📊 การกระจายตัวของคะแนนสอบ',
            labels={'exam_score': 'คะแนนสอบ', 'count': 'จำนวน'}
        )
        fig3.update_layout(height=400)
        st.plotly_chart(fig3, use_container_width=True)
    
    with col2:
        fig4 = px.box(
            df, y='exam_score',
            title='📦 Boxplot ของคะแนนสอบ',
            labels={'exam_score': 'คะแนนสอบ'}
        )
        fig4.update_layout(height=400)
        st.plotly_chart(fig4, use_container_width=True)

with tab3:
    st.dataframe(df, use_container_width=True, hide_index=True)
    
    # สถิติสรุป
    st.markdown("### 📈 สถิติสรุป")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("📊 จำนวนตัวอย่าง", f"{len(df)} คน")
    with col2:
        st.metric("📈 คะแนนเฉลี่ย", f"{score_mean:.1f}")
    with col3:
        st.metric("🔺 คะแนนสูงสุด", f"{score_max:.1f}")
    with col4:
        st.metric("🔻 คะแนนต่ำสุด", f"{score_min:.1f}")

# ===== Footer =====
st.markdown("---")
st.markdown("""
<div style='text-align: center; padding: 1rem; color: #888;'>
    <p>🎓 สร้างด้วย <b>Python + Scikit-learn + Streamlit</b> | SVM Model</p>
    <p style='font-size: 0.85rem;'>© 2026 Student Exam Predictor | Machine Learning Project</p>
</div>
""", unsafe_allow_html=True)