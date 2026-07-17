import streamlit as st
import pandas as pd
import pickle

# ==========================
# Page Config
# ==========================
st.set_page_config(
    page_title="Loan Prediction Dashboard",
    page_icon="💰",
    layout="wide"
)

# ==========================
# Load Model
# ==========================
@st.cache_resource
def load_loan_model():
    with open("loan_svm_model.pkl", "rb") as file:
        return pickle.load(file)

try:
    model = load_loan_model()
except FileNotFoundError:
    st.error("❌ ไม่พบไฟล์ 'loan_svm_model.pkl' กรุณาตรวจสอบพาร์ทของไฟล์โมเดล")
    st.stop()

# ==========================
# Custom CSS (Modern Aesthetic)
# ==========================
st.markdown("""
<style>
    /* ตั้งค่าพื้นหลังของแอป */
    .stApp {
        background-color: #F8FAFC;
    }
    
    /* สไตล์สำหรับหัวข้อหลัก */
    .main-title {
        text-align: center;
        color: #1E3A8A;
        font-size: 40px;
        font-weight: 800;
        margin-bottom: 5px;
        font-family: 'Helvetica Neue', sans-serif;
    }
    
    /* สไตล์สำหรับหัวข้อย่อย */
    .sub-title {
        text-align: center;
        color: #64748B;
        font-size: 16px;
        margin-bottom: 30px;
    }
    
    /* การ์ดสไตล์โมเดิร์นสำหรับแสดงผลลัพธ์ */
    .result-card {
        padding: 30px;
        border-radius: 16px;
        background-color: #FFFFFF;
        box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1);
        border: 1px solid #E2E8F0;
        margin-top: 10px;
    }
    
    /* สไตล์ข้อความในส่วนแสดงผล */
    .metric-label {
        font-size: 14px;
        color: #64748B;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
</style>
""", unsafe_allow_html=True)

# ==========================
# Header Section
# ==========================
st.markdown("<div class='main-title'>💰 Loan Approval Prediction</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Support Vector Machine (SVM) Predictive Analytics Dashboard</div>", unsafe_allow_html=True)

# ==========================
# Sidebar Input Elements
# ==========================
st.sidebar.markdown("### 📋 **Input Information**")
st.sidebar.markdown("---")

st.sidebar.markdown("#### 👤 **Personal Profile**")
person_age = st.sidebar.number_input("Age", 18, 100, 25)
person_gender = st.sidebar.selectbox("Gender", ["male", "female"])
person_education = st.sidebar.selectbox("Education", ["High School", "Associate", "Bachelor", "Master", "Doctorate"])
person_income = st.sidebar.number_input("Annual Income ($)", min_value=0, value=50000, step=1000)
person_emp_exp = st.sidebar.number_input("Employment Experience (Years)", min_value=0, value=2)
person_home_ownership = st.sidebar.selectbox("Home Ownership", ["RENT", "OWN", "MORTGAGE", "OTHER"])

st.sidebar.markdown("---")
st.sidebar.markdown("#### 💵 **Loan Details**")
loan_amnt = st.sidebar.number_input("Requested Loan Amount ($)", min_value=0, value=10000, step=500)
loan_intent = st.sidebar.selectbox("Loan Intent", ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"])
loan_int_rate = st.sidebar.number_input("Interest Rate (%)", min_value=0.0, max_value=100.0, value=12.5, step=0.1)
loan_percent_income = st.sidebar.number_input("Loan Percent Income (Ratio)", min_value=0.0, max_value=1.0, value=0.25, step=0.01)
cb_person_cred_hist_length = st.sidebar.number_input("Credit History Length (Years)", min_value=0, value=3)
credit_score = st.sidebar.number_input("Credit Score (FICO)", min_value=300, max_value=900, value=700)
previous_loan_defaults_on_file = st.sidebar.selectbox("Previous Loan Default", ["No", "Yes"])

st.sidebar.markdown("")
predict_button = st.sidebar.button("🚀 Analyze & Predict", use_container_width=True, type="primary")

# ==========================
# Main Layout
# ==========================
col1, col2 = st.columns([1.1, 0.9], gap="large")

# --- Left Column: Summary ---
with col1:
    st.markdown("### 📄 **Application Summary**")
    st.markdown("รีวิวข้อมูลผู้สมัครที่กรอกจากแถบด้านซ้ายก่อนทำการประมวลผล")
    
    summary_df = pd.DataFrame({
        "Feature": [
            "Age", "Gender", "Education", "Annual Income", "Employment Exp", 
            "Home Ownership", "Loan Amount", "Loan Intent", "Interest Rate", 
            "Loan % Income", "Credit History Length", "Credit Score", "Previous Default"
        ],
        "Value": [
            f"{person_age} years", person_gender.capitalize(), person_education, 
            f"${person_income:,.2f}", f"{person_emp_exp} years", 
            person_home_ownership, f"${loan_amnt:,.2f}", loan_intent, 
            f"{loan_int_rate}%", f"{loan_percent_income * 100:.1f}%", 
            f"{cb_person_cred_hist_length} years", credit_score, previous_loan_defaults_on_file
        ]
    })
    
    st.dataframe(
        summary_df.set_index("Feature"), 
        use_container_width=True,
        height=490
    )

# --- Right Column: Result ---
with col2:
    st.markdown("### 📊 **Prediction Result**")
    
    if predict_button:
        # สร้าง DataFrame สำหรับป้อนเข้าโมเดล
        input_df = pd.DataFrame({
            "person_age": [person_age],
            "person_gender": [person_gender],
            "person_education": [person_education],
            "person_income": [person_income],
            "person_emp_exp": [person_emp_exp],
            "person_home_ownership": [person_home_ownership],
            "loan_amnt": [loan_amnt],
            "loan_intent": [loan_intent],
            "loan_int_rate": [loan_int_rate],
            "loan_percent_income": [loan_percent_income],
            "cb_person_cred_hist_length": [cb_person_cred_hist_length],
            "credit_score": [credit_score],
            "previous_loan_defaults_on_file": [previous_loan_defaults_on_file]
        })

        try:
            # คำนวณผลลัพธ์จากโมเดล
            prediction = model.predict(input_df)
            probability = model.predict_proba(input_df)
            confidence = max(probability[0])
            
            # บรรจุผลลัพธ์ลงใน UI Component (Result Card)
            st.markdown("<div class='result-card'>", unsafe_allow_html=True)
            
            if prediction[0] == 1:
                st.success("🎉 **Loan Approved**")
                st.markdown("ผู้สมัครมีคุณสมบัติผ่านเกณฑ์การพิจารณาสินเชื่อ")
            else:
                st.error("🛑 **Loan Rejected**")
                st.markdown("ผู้สมัครไม่ผ่านเกณฑ์การพิจารณาสินเชื่อเนื่องจากความเสี่ยงสูง")
            
            st.markdown("---")
            
            # แสดงค่าความมั่นใจ (Confidence Score)
            st.markdown(f"<span class='metric-label'>Model Confidence</span>", unsafe_allow_html=True)
            st.progress(float(confidence))
            st.markdown(f"**ความเชื่อมั่นของโมเดล:** {confidence*100:.2f}%")
            
            st.markdown("---")
            st.markdown("<span class='metric-label'>Probability Distribution</span>", unsafe_allow_html=True)
            
            # ปรับแต่งตารางแสดงความน่าจะเป็น
            prob_df = pd.DataFrame(probability, columns=[f"Class {c}" for c in model.classes_])
            st.dataframe(prob_df, use_container_width=True, hide_index=True)
            
            st.markdown("</div>", unsafe_allow_html=True)
            
        except Exception as e:
            st.error(f"เกิดข้อผิดพลาดในการทำนายผล: {e}")
            st.info("💡 ข้อแนะนำ: ตรวจสอบว่าโมเดลในไฟล์ pkl ของคุณต้องการการแปลงข้อมูลหมวดหมู่ (Categorical Data) เป็นตัวเลขก่อนส่งเข้า `predict()` หรือไม่")
            
    else:
        # สถานะเริ่มต้นเมื่อยังไม่ได้กดปุ่ม
        st.info("💡 กรุณากรอกข้อมูลทางด้านซ้ายให้ครบถ้วน แล้วกดปุ่ม **🚀 Analyze & Predict** เพื่อดูผลวิเคราะห์")

# ==========================
# Footer
# ==========================
st.markdown("---")
st.markdown(
    "<center style='color: #94A3B8; font-size: 14px;'>💻 Developed with Streamlit | 🤖 Support Vector Machine Robust Classifier</center>", 
    unsafe_allow_html=True
)