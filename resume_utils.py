
import os
import json
import re
import pandas as pd

from pypdf import PdfReader

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from dotenv import load_dotenv

load_dotenv()

# Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
    temperature=0.3,
    api_key=os.getenv("GOOGLE_API_KEY")
)


# Extract PDF text
def extract_resume_text(pdf_file):

    reader = PdfReader(pdf_file)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    if not text.strip():
        raise ValueError(
            "No selectable text found. This may be a scanned PDF."
        )

    return text


# Extract candidate information
def analyze_resume(resume_text):

    prompt = ChatPromptTemplate.from_template("""
    You are an expert resume analyzer.

    Analyze this resume:

    {resume}

    Return valid JSON with these fields:

    {{
        "name": "",
        "email": "",
        "phone": "",
        "education": [],
        "technical_skills": [],
        "soft_skills": [],
        "experience": [],
        "projects": [],
        "certifications": []
    }}

    Extract only available information.
    Never invent candidate details.
    """)

    chain = prompt | llm | StrOutputParser()

    result = chain.invoke({"resume": resume_text})

    result = re.sub(r"^```(?:json)?\s*|\s*```$", "", result.strip())

    return json.loads(result)


# Generate resume feedback
def generate_resume_feedback(candidate_data):

    prompt = ChatPromptTemplate.from_template("""
    You are an experienced technical recruiter.

    Analyze this candidate profile:

    {candidate}

    Provide:

    1. Resume strengths
    2. Missing information
    3. Technical skill assessment
    4. Areas for improvement
    5. Project improvement suggestions
    6. Suitable job roles
    7. Overall feedback

    Do not invent qualifications or experience.
    This is an indicative assessment, not a hiring decision.
    """)

    chain = prompt | llm | StrOutputParser()

    return chain.invoke({
        "candidate": json.dumps(candidate_data, indent=2)
    })


# Job matching
def recommend_jobs(candidate_data, jobs_df):

    skills = candidate_data.get("technical_skills", [])

    candidate_text = " ".join(skills)

    job_texts = (
        jobs_df["job_title"] + " " +
        jobs_df["required_skills"] + " " +
        jobs_df["description"]
    ).tolist()

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english"
    )

    matrix = vectorizer.fit_transform(
        [candidate_text] + job_texts
    )

    scores = cosine_similarity(
        matrix[0:1],
        matrix[1:]
    )[0]

    results = jobs_df.copy()

    results["match_percentage"] = (
        scores * 100
    ).round(2)

    return results.sort_values(
        "match_percentage",
        ascending=False
    )


# Skill gap analysis
def skill_gap_analysis(candidate_data, job):

    candidate_skills = {
        skill.lower().strip()
        for skill in candidate_data.get("technical_skills", [])
    }

    required_skills = {
        skill.lower().strip()
        for skill in job["required_skills"].split(",")
    }

    matching = sorted(candidate_skills & required_skills)
    missing = sorted(required_skills - candidate_skills)

    return matching, missing


# Generate AI job recommendations
def generate_job_recommendations(candidate_data, jobs):

    prompt = ChatPromptTemplate.from_template("""
    You are an AI career advisor.

    Candidate profile:
    {candidate}

    Recommended job opportunities:
    {jobs}

    Explain the top three suitable roles.

    For each role provide:
    1. Why it matches the candidate
    2. Matching skills
    3. Missing skills
    4. Skills to learn
    5. Career suggestions

    Do not guarantee employment or invent vacancies.
    """)

    chain = prompt | llm | StrOutputParser()

    return chain.invoke({
        "candidate": json.dumps(candidate_data),
        "jobs": jobs.to_string(index=False)
    })


# Create resume vector database
def create_resume_vectorstore(resume_text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = splitter.split_text(resume_text)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return FAISS.from_texts(
        chunks,
        embeddings
    )


# Ask questions about resume
def ask_resume_question(vectorstore, question):

    docs = vectorstore.similarity_search(
        question,
        k=3
    )

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    prompt = ChatPromptTemplate.from_template("""
    You are a helpful resume assistant.

    Use only this resume context:

    {context}

    Question:
    {question}

    If the information is not available,
    clearly say it is not mentioned in the resume.
    """)

    chain = prompt | llm | StrOutputParser()

    return chain.invoke({
        "context": context,
        "question": question
    })
