from agents import build_reader_agent, build_search_agent, critic_chain, writer_chain

def run_research_pipeline(topic: str) -> dict:
    
    state = {}
    
    #search agent
    print("\n"+"="*50)
    print("Search Agent working...\n")
    print("="*50)
    
    search_agent = build_search_agent()
    search_result = search_agent.invoke({
        "messages": [("user", f"Find recent and detailed information about the topic: {topic}")]
    })
    
    state["search_results"] = search_result['messages'][-1].content
    
    print("\nSearch result:\n",state['search_results'])
    
    #reader agent
    print("\n"+"="*50)
    print("Reader Agent is scraping...\n")
    print("="*50)
    
    reader_agent = build_reader_agent()
    reader_result = reader_agent.invoke({
        "messages": [("user",
                      f"Based on the following search results about the topic: {topic}"
                      f"pick the most relevant URLs and scrape it for deeper content\n\n"
                      f"Search Results:\n{state['search_results'][:800]}")]
    })
    
    state["reader_results"] = reader_result['messages'][-1].content
    
    print("\nScraped Content:\n",state['reader_results'])
    
    #writer agent
    print("\n"+"="*50)
    print("Writer Agent drafting the report...\n")
    print("="*50)
    
    research_combined = (
        f"Search results:\n {state['search_results']}\n\n"
        f"Detailed Scraped content:\n {state['reader_results']}"
    )
    
    writer_result = writer_chain.invoke({
        "topic": topic,
        "research": research_combined
    })
    
    state['writer_results'] = writer_result
    
    print("\nWriter Content:\n",state['writer_results'])
    
    print("\n"+"="*50)
    print("Critic Agent finding mistakes...\n")
    print("="*50)
    
    critic_result = critic_chain.invoke({
        "topic": topic,
        "research": research_combined,
        "report": state['writer_results']
    })
    
    state['critic_result'] = critic_result
    
    print("\nCritic report\n",state['critic_result'])
    
    return state

if __name__ == "__main__":
    topic = input("\nEnter a research topic: ")
    run_research_pipeline(topic=topic)
    
    