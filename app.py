import asyncio
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from mcp_use import MCPAgent,MCPClient
import os

async def run_memory_chat():
    """Run a chat using MCPAgent's built-in conversation memory."""

    #Load environment variables for API keys
    load_dotenv()
    os.environ["GROQ_API_KEY"]=os.getenv("GROQ_API_KEY")
    
    #config file path- change this to your config file
    config_file="browser_mcp.json"

    print("Initializing chat...")

    #createMCP client and agent with memory enabled
    client=MCPClient.from_config_file(config_file)
    llm = ChatGroq(model="llama-3.1-8b-instant")  # Fast and free
    #create agent with memory_enabled=True
    agent=MCPAgent(
        llm=llm,
        client=client,
        memory_enabled=True,
        max_steps=15,
    
    )

    print("\n=== Interactive MCP Chat =====")
    print("Type 'exit' or 'quit' to end the conversation")
    print("Type 'clear' to clear conversation history")
    print("===========================\n")

    try:
        #Main chat loop
        while True:
            user_input=input("\n You:")
            #check for exit command
            if user_input.lower() in ["exit","quit"]:
                print("Ending conversation...")
                break

             #check for clear history command
            if user_input.lower() == "clear":
                agent.clear_conversation_history()
                print("Conversation history cleared.")
                continue

            #Get response from agent
            print("\n Assistant:",end="",flush=True)

            try:
                #Run the agent with the user input (memory handling is automatic)
                response=await agent.run(user_input)
                print(response)
            except Exception as e:
                print(f"\nError :{e}")  

    finally:
        #clean up
        if client and client.sessions:
            await client.close_all_sessions()

if __name__=="__main__":
    asyncio.run(run_memory_chat())
                           