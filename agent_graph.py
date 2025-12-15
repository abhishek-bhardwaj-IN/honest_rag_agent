import logging
from typing import TypedDict, List
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langgraph.graph import StateGraph, END

# Pydantic V1 Imports for compatibility
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

from config import Config

logger = logging.getLogger("Agent")


# --- LLM Setup ---
def get_llm():
    try:
        # Lower temperature helps with strict JSON adherence
        llm = ChatOllama(
            model=Config.LLM_MODEL_ID,
            temperature=0,
            format="json"  # Enforce JSON mode on the model side if supported
        )
        return llm
    except Exception as e:
        logger.error(f"Failed to connect to Ollama: {e}")
        raise e


llm = get_llm()
embedding_function = OllamaEmbeddings(model=Config.EMBEDDING_MODEL_ID)
vectorstore = Chroma(persist_directory=Config.VECTOR_DB_PATH, embedding_function=embedding_function)
retriever = vectorstore.as_retriever(search_kwargs={"k": Config.TOP_K})


# --- Pydantic V1 Models ---
class GradeCheck(BaseModel):
    """Binary score for relevance check."""
    score: str = Field(description="Relevance score 'yes' or 'no'")


parser = PydanticOutputParser(pydantic_object=GradeCheck)


# --- State ---
class AgentState(TypedDict):
    question: str
    generation: str
    documents: List[str]
    rewrite_count: int


# --- Prompts ---

# FIX: Added explicit JSON example to prevent Schema regurgitation
grade_prompt = PromptTemplate(
    template="""You are a grader assessing relevance of a retrieved document to a user question.

    Document: {document}
    Question: {question}

    If the document contains keyword(s) or semantic meaning related to the question, grade it as relevant.

    Provide your response as a valid JSON object with a single key 'score' set to "yes" or "no".
    Do not output the JSON schema, definitions, or 'properties' wrapper.

    Example Output:
    {{"score": "yes"}}

    Actual Output:""",
    input_variables=["document", "question"]
)

gen_prompt = PromptTemplate(
    template="""You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. 
    If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise.

    Question: {question} 
    Context: {context} 

    Answer:""",
    input_variables=["question", "context"]
)

rewrite_prompt = PromptTemplate(
    template="""Look at the input and try to reason about the underlying semantic intent / meaning. 
    Here is the initial question:
    {question}
    Formulate an improved question that is more likely to retrieve relevant information. Output only the improved question.""",
    input_variables=["question"]
)


# --- Nodes ---

def retrieve(state):
    logger.info("Node: RETRIEVE")
    question = state["question"]
    documents = retriever.invoke(question)
    doc_texts = [d.page_content for d in documents]
    return {"documents": doc_texts, "question": question}


def grade_documents(state):
    logger.info("Node: GRADE")
    question = state["question"]
    documents = state["documents"]

    filtered_docs = []
    # Chain now includes the robust prompt + parser
    grader_chain = grade_prompt | llm | parser

    for d in documents:
        try:
            grade_obj = grader_chain.invoke({"question": question, "document": d})
            grade = grade_obj.score.lower()
        except Exception as e:
            logger.warning(f"Grading failed: {e}. Defaulting to 'yes'")
            grade = "yes"  # Conservative fallback

        if grade == "yes":
            filtered_docs.append(d)

    return {"documents": filtered_docs, "question": question}


def generate(state):
    logger.info("Node: GENERATE")
    question = state["question"]
    documents = state["documents"]
    context = "\n\n".join(documents)

    rag_chain = gen_prompt | llm
    response = rag_chain.invoke({"context": context, "question": question})
    content = response.content if hasattr(response, 'content') else str(response)

    return {"generation": content}


def rewrite_query(state):
    logger.info("Node: REWRITE")
    question = state["question"]
    count = state.get("rewrite_count", 0)

    chain = rewrite_prompt | llm
    response = chain.invoke({"question": question})
    better_question = response.content if hasattr(response, 'content') else str(response)

    return {"question": better_question, "rewrite_count": count + 1}


# --- Edges ---

def decide_to_generate(state):
    filtered_documents = state["documents"]
    rewrite_count = state.get("rewrite_count", 0)

    if not filtered_documents and rewrite_count < 2:
        return "rewrite"
    else:
        return "generate"


# --- Graph Construction ---
workflow = StateGraph(AgentState)
workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("generate", generate)
workflow.add_node("rewrite", rewrite_query)

workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "grade_documents")
workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {
        "rewrite": "rewrite",
        "generate": "generate",
    },
)
workflow.add_edge("rewrite", "retrieve")
workflow.add_edge("generate", END)

app_graph = workflow.compile()