import gradio as gr
from agent_graph import app_graph

def chat_function(message, history):
    """
    Wrapper for LangGraph agent
    """
    inputs = {"question": message, "rewrite_count": 0}
    try:
        result = app_graph.invoke(inputs)
        
        # Format response with source counts
        answer = result['generation']
        doc_count = len(result.get('documents', []))
        if doc_count > 0:
            print(result["documents"])
        
        response = f"{answer}\n\n*Refined based on {doc_count} retrieved chunks.*"
        return response
    except Exception as e:
        return f"Error: {str(e)}"

# Define Gradio Interface
ui = gr.ChatInterface(
    fn=chat_function,
    title="Honest RAG Agent",
    description="An agentic RAG system evaluating Wikipedia knowledge. Uses Retrieve-Grade-Generate loop.",
    examples=["What is the capital of France?", "Explain deep learning."]
)

if __name__ == "__main__":
    ui.launch(share=True)
