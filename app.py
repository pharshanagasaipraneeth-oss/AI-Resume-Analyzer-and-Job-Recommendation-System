
import streamlit as st
import pandas as pd

from resume_utils import (
    extract_resume_text,
    analyze_resume,
    generate_resume_feedback,
    recommend_jobs,
    skill_gap_analysis,
    generate_job_recommendations,
    create_resume_vectorstore,
    ask_resume_question
)

# Page configuration
st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)

# Title
st.title("🤖 AI Resume Analyzer & Job Recommendation System")

st.write(
    "Analyze your resume, discover suitable job roles, "
    "identify skill gaps and get AI-powered career guidance."
)

st.divider()

# Load jobs dataset
jobs_df = pd.read_csv("jobs.csv")

# Resume upload
uploaded_file = st.file_uploader(
    "Upload your resume (PDF)",
    type=["pdf"]
)

if uploaded_file is not None:

    if st.button("Analyze My Resume", type="primary"):

        try:
            with st.spinner("Analyzing your resume..."):

                resume_text = extract_resume_text(
                    uploaded_file
                )

                candidate_data = analyze_resume(
                    resume_text
                )

                feedback = generate_resume_feedback(
                    candidate_data
                )

                recommended_jobs = recommend_jobs(
                    candidate_data,
                    jobs_df
                )

                ai_recommendations = generate_job_recommendations(
                    candidate_data,
                    recommended_jobs.head(5)
                )

                vectorstore = create_resume_vectorstore(
                    resume_text
                )

                # Store results in session state
                st.session_state["candidate"] = candidate_data
                st.session_state["feedback"] = feedback
                st.session_state["jobs"] = recommended_jobs
                st.session_state["recommendations"] = ai_recommendations
                st.session_state["vectorstore"] = vectorstore

                st.success("Resume analysis completed!")

        except Exception as e:
            st.error(f"Error: {str(e)}")


# Display results
if "candidate" in st.session_state:

    candidate = st.session_state["candidate"]

    tabs = st.tabs([
        "Candidate Profile",
        "Resume Feedback",
        "Job Recommendations",
        "Skill Gap Analysis",
        "AI Resume Chatbot"
    ])

    # Candidate Profile
    with tabs[0]:

        st.subheader("Candidate Information")

        st.write("**Name:**", candidate.get("name", "Not available"))
        st.write("**Email:**", candidate.get("email", "Not available"))
        st.write("**Phone:**", candidate.get("phone", "Not available"))

        st.subheader("Education")
        st.write(candidate.get("education", []))

        st.subheader("Technical Skills")
        st.write(candidate.get("technical_skills", []))

        st.subheader("Soft Skills")
        st.write(candidate.get("soft_skills", []))

        st.subheader("Projects")
        st.write(candidate.get("projects", []))

        st.subheader("Experience")
        st.write(candidate.get("experience", []))

        st.subheader("Certifications")
        st.write(candidate.get("certifications", []))


    # Resume Feedback
    with tabs[1]:

        st.subheader("AI Resume Analysis")

        st.markdown(
            st.session_state["feedback"]
        )


    # Job Recommendations
    with tabs[2]:

        st.subheader("Recommended Job Roles")

        job_results = st.session_state["jobs"]

        st.dataframe(
            job_results,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("AI Career Recommendations")

        st.markdown(
            st.session_state["recommendations"]
        )


    # Skill Gap Analysis
    with tabs[3]:

        st.subheader("Skill Gap Analysis")

        job_results = st.session_state["jobs"]

        selected_job = st.selectbox(
            "Select a job role",
            job_results["job_title"].tolist()
        )

        job = job_results[
            job_results["job_title"] == selected_job
        ].iloc[0]

        matching, missing = skill_gap_analysis(
            candidate,
            job
        )

        col1, col2 = st.columns(2)

        with col1:
            st.success("Matching Skills")

            for skill in matching:
                st.write("✅", skill)

        with col2:
            st.warning("Skills to Improve")

            for skill in missing:
                st.write("📌", skill)


    # AI Resume Chatbot
    with tabs[4]:

        st.subheader("Chat With Your Resume")

        question = st.text_input(
            "Ask a question about your resume"
        )

        if st.button("Ask AI"):

            if question.strip():

                with st.spinner("Generating answer..."):

                    answer = ask_resume_question(
                        st.session_state["vectorstore"],
                        question
                    )

                    st.markdown("### AI Answer")
                    st.write(answer)

            else:
                st.warning("Please enter a question.")

else:

    st.info(
        "Upload your PDF resume and click "
        "'Analyze My Resume' to get started."
    )

st.divider()

st.caption(
    "AI Resume Analyzer | Built using Python, LangChain, "
    "Gemini API, FAISS and Streamlit"
)
