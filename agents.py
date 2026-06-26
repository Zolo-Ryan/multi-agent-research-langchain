from langchain.agents import create_agent
# from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from tools import web_search, scrape_url
from dotenv import load_dotenv
import os

load_dotenv()

# llm = ChatGoogleGenerativeAI(model="gemini-3.1-pro-preview",api_key=os.getenv("GOOGLE_API_KEY"),temperature=0.1)
llm = ChatOllama(model="llama3.2")

def build_search_agent():
    return create_agent(
        model=llm,
        tools=[web_search]
    )

def build_reader_agent():
    return create_agent(
        model=llm,
        tools=[scrape_url]
    )


# writer chain
writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert research writer. Write clear, structured and insightful reports."),
    ("human", """Write a detailed report on the following topic:
     Topic: {topic}
     
     Research Gathered:
     {research}
     
     Structure the report as:
     - Introduction
     - Key Findings (minimum 3 well explained points)
     - Conclusion
     - Sources (list all the URLs found in the research)
     
     Be detailed, factual and professional
     """)
])

writer_chain = writer_prompt | llm | StrOutputParser()


# Critic chain
critic_prompt = ChatPromptTemplate.from_messages([
    (
        "system","""You are an expert editor and research critic.
                    Your job is to critically evaluate a research report and provide constructive feedback.

                    Evaluate the report on:
                    1. Accuracy and factual consistency
                    2. Completeness (missing topics or gaps)
                    3. Clarity and organization
                    4. Depth of explanation
                    5. Quality of evidence and sources
                    6. Grammar and writing style

                    If you identify missing information, specify exactly what additional research is needed.

                    Return your response in the following format:

                    Overall Score: <1-10>

                    Strengths:
                    - ...

                    Weaknesses:
                    - ...

                    Missing Information:
                    - ...

                    Suggestions for Improvement:
                    - ...

                    Additional Research Queries:
                    - ...
                    - ...
                """),

    ("human", """Topic:
                {topic}

                Research:
                {research}

                Generated Report:
                {report}

                Critically evaluate the report and provide detailed feedback.
            """)
])

critic_chain = critic_prompt | llm | StrOutputParser()