
import streamlit as st
import PyPDF2
import docx
import re
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Resume Analyzer", layout="centered")

st.title("🚀 AI Resume Analyzer (GenAI Based)")

def extract_text_from_pdf(file):
    reader = PyPDF2.PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

def extract_text_from_docx(file):
    doc = docx.Document(file)
    return " ".join([para.text for para in doc.paragraphs])

def calculate_similarity(resume_text, job_desc):
    vectorizer = CountVectorizer().fit_transform([resume_text, job_desc])
    vectors = vectorizer.toarray()
    similarity = cosine_similarity(vectors)
    return round(similarity[0][1] * 100, 2)

uploaded_file = st.file_uploader("Upload Resume (PDF/DOCX)", type=["pdf", "docx"])
job_description = st.text_area("Paste Job Description Here")

if uploaded_file and job_description:
    if uploaded_file.type == "application/pdf":
        resume_text = extract_text_from_pdf(uploaded_file)
    else:
        resume_text = extract_text_from_docx(uploaded_file)

    score = calculate_similarity(resume_text, job_description)

    st.subheader("📊 ATS Score")
    st.progress(int(score))
    st.write(f"**Match Score:** {score}%")

    if score < 40:
        st.error("Low match. Try adding more relevant keywords from the job description.")
    elif score < 70:
        st.warning("Moderate match. Improve keyword alignment.")
    else:
        st.success("Strong match! Your resume aligns well with the job description.")

    st.subheader("🔍 Improvement Suggestions")
    missing_keywords = set(re.findall(r'\w+', job_description.lower())) - set(re.findall(r'\w+', resume_text.lower()))
    st.write("Consider adding these keywords:")
    st.write(list(missing_keywords)[:10])
