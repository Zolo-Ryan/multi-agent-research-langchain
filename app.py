import streamlit as st
from pipeline import run_research_pipeline

st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🔎",
    layout="wide",
)

st.title("🔎 AI Research Assistant")
st.markdown("Enter a research topic and let the AI agents perform research, scraping, writing, and critique.")

topic = st.text_input(
    "Research Topic",
    placeholder="e.g. Future of Quantum Computing"
)

if st.button("🚀 Start Research", use_container_width=True):
    if not topic.strip():
        st.warning("Please enter a research topic.")
        st.stop()

    progress = st.progress(0)
    status = st.empty()

    with st.spinner("Running research pipeline..."):
        status.info("🔍 Search Agent is working...")
        progress.progress(20)

        result = run_research_pipeline(topic)

        progress.progress(100)
        status.success("✅ Research Complete!")

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs(
        ["🔍 Search Results", "📚 Reader Output", "📝 Report", "🧐 Critique"]
    )

    with tab1:
        st.subheader("Search Results")
        st.write(result["search_results"])

    with tab2:
        st.subheader("Scraped Content")
        st.write(result["reader_results"])

    with tab3:
        st.subheader("Generated Report")
        st.markdown(result["writer_results"])

    with tab4:
        st.subheader("Critic Feedback")
        st.markdown(result["critic_result"])