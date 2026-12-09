
# AI Resume Analyzer and Job Recommendation System

## Project Overview

The **AI Resume Analyzer and Job Recommendation System** is an AI-powered web application developed using Python, Generative AI, LangChain, and Streamlit.

The application analyzes uploaded resumes, extracts candidate information, evaluates technical skills, provides resume improvement suggestions, recommends suitable job roles, and identifies missing skills.

It also includes an AI-powered Resume Chatbot that allows users to ask questions about their uploaded resumes.

## Features

- **Resume Upload:** Upload resumes in PDF format.
- **Resume Information Extraction:** Extract candidate details such as name, email, phone number, education, skills, experience, projects, and certifications.
- **AI Resume Analysis:** Analyze resumes and generate personalized feedback.
- **Job Recommendations:** Recommend suitable job roles based on candidate skills and qualifications.
- **Job Matching:** Compare resumes with job descriptions using TF-IDF similarity.
- **Skill Gap Analysis:** Identify missing skills required for selected job roles.
- **AI Resume Chatbot:** Ask questions about uploaded resumes using a LangChain-powered chatbot.
- **Interview Preparation:** Generate interview questions based on resume information.

## Technologies Used

- Python
- Streamlit
- Generative AI (Google Gemini)
- LangChain
- FAISS
- Hugging Face Embeddings
- Scikit-learn
- TF-IDF
- Pandas
- NumPy
- PyPDF

## Project Structure

```text
AI-Resume-Analyzer-and-Job-Recommendation-System/
│
├── app.py
├── resume_utils.py
├── jobs.csv
├── requirements.txt
├── README.md
├── .gitignore
│
└── uploads/
```

## Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/your-username/AI-Resume-Analyzer-and-Job-Recommendation-System.git
```

### Step 2: Navigate to the Project Folder

```bash
cd AI-Resume-Analyzer-and-Job-Recommendation-System
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**Windows:**

```bash
venv\Scripts\activate
```

### Step 4: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 5: Configure the Gemini API Key

Create a `.env` file in the project directory.

```text
GOOGLE_API_KEY=your_gemini_api_key
GEMINI_MODEL=your_supported_gemini_model
```

Replace the placeholder values with your actual API credentials.

### Step 6: Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your default web browser.

## How to Use the Application

1. Open the AI Resume Analyzer web application.
2. Upload your resume in PDF format.
3. Allow the application to extract candidate information.
4. View your candidate profile and technical skills.
5. Generate AI-based resume feedback.
6. Explore suitable job recommendations.
7. Identify missing skills using the Skill Gap Analysis feature.
8. Interact with the AI Resume Chatbot to ask questions about your resume.

## AI Resume Chatbot – Sample Questions

Users can ask questions such as:

- Can you summarize my resume?
- What are my strongest technical skills?
- Which job roles are suitable for my profile?
- What skills am I missing for an AI/ML Engineer role?
- How can I improve my resume?
- Generate interview questions based on my resume.
- Is my resume suitable for a Data Analyst position?

## Job Matching Methodology

The project uses **TF-IDF Vectorization and Cosine Similarity** to compare resume content with job descriptions.

The similarity score indicates textual relevance between the resume and job description. It should not be interpreted as a hiring probability or guaranteed job match.

## Future Enhancements

- Integration with real-time job portals and job APIs.
- Advanced ATS score evaluation.
- Multi-format resume support (PDF and DOCX).
- Personalized learning roadmaps.
- Interview simulation using Generative AI.
- Improved semantic job matching using embeddings.

## Deployment

The application can be deployed using **Streamlit Community Cloud** by connecting the GitHub repository.

Deployment Link: Add your deployed Streamlit application URL here.

## Security

- Keep API keys private.
- Do not upload `.env` files to GitHub.
- Do not upload personal resumes or confidential information.
- Configure API credentials using Streamlit Secrets during deployment.

## Author

**Harsha**

MSc Computer Science

## License

This project is intended for educational and portfolio purposes.
