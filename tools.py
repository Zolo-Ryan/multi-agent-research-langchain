from langchain.tools import tool
import requests
from bs4 import BeautifulSoup
from tavily import TavilyClient
import os
from dotenv import load_dotenv
load_dotenv()

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def web_search(query: str) -> str:
    """Search the web for recent and reliable information on a topic. Returns title, urls and snippets"""
    response = tavily.search(query=query,max_results=5)
    
    out = []
    for r in response['results']:
        out.append(
            f"Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['content'][:300]}\n"
        )
    
    return "\n----\n".join(out)

'''
{
    query: str,
    follow_up_questions: None?,
    answer: None,
    images: [],
    results: {
            url: str,
            title: str,
            content: str,
            score: float,
            raw_content: None
        }[],
    response_time: float,
    request_id: uuid
}
'''


@tool
def scrape_url(url: str) -> str:
    """Scrape and return clean text content from a given URL for a deeper reading"""
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(resp.text,"html.parser")
        for tag in soup(["script","style","nav","footer"]):
            tag.decompose()
        return soup.get_text(separator=" ",strip=True)[:3000]
    except Exception as e:
        return f"Could not scrape URL: {url}"
