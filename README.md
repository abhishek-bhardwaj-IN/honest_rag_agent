Honest RAG Agent

A Retrieval-Augmented Generation (RAG) system that knows when to say "I don't know."

This project implements an "Honest" Q&A agent designed for educational domains. Unlike standard LLMs that hallucinate answers, this agent uses a cyclic graph architecture (built with LangGraph) to retrieve documents, grade their relevance, and self-correct if the retrieved information is insufficient.

Features

Agentic Workflow: Uses a Retrieve -> Grade -> Generate -> Rewrite loop.

Self-Correction: If retrieved documents are irrelevant, the agent rewrites the query and tries again.

Local Privacy: Runs entirely on local hardware using Ollama and ChromaDB.

Evaluation Pipeline: Includes an "LLM-as-a-Judge" evaluation script using MLflow to track Faithfulness and Correctness.

Interactive UI: Simple chat interface built with Gradio.

Tech Stack

Language Model: Qwen2:7b (via Ollama)

Orchestration: LangChain & LangGraph

Vector Database: ChromaDB

Embeddings: Nomic-Embed-Text

Evaluation: MLflow & ROUGE metrics

UI: Gradio

Project Structure
```
├── agent_graph.py    # Core logic: The LangGraph state machine (Nodes & Edges)
├── app.py            # Gradio web interface
├── config.py         # Configuration settings (Model IDs, DB paths)
├── ingestion.py      # ETL pipeline: Loads Wikipedia data -> ChromaDB
├── evaluation.py     # Automated testing using LLM-as-a-judge
├── requirements.txt  # Python dependencies
└── README.md         # This file
```


Setup & Installation

1. Prerequisites

You must have Ollama installed and running.

Pull the required models:

ollama pull qwen2:7b
ollama pull nomic-embed-text


2. Install Dependencies

pip install -r requirements.txt


3. Ingest Data

Load the knowledge base (Wikipedia dataset) into the local vector store:

python ingestion.py


Usage

Run the Chat App

Launch the Gradio interface to chat with the agent:

python app.py


Open your browser to the local URL provided (usually http://127.0.0.1:7860).

Run Evaluation

To run the evaluation suite on the test dataset:

python evaluation.py


This will generate eval_results_advanced.csv and performance plots in the mlruns directory.

Evaluation Results

The system is evaluated on Faithfulness (did it stick to the text?) and Answer Correctness.

The plot above shows the correlation between Semantic Similarity (embedding distance) and the Final Judge Score. High semantic similarity strongly correlates with correct answers, but the agent is also capable of being "correct" even when phrasing answers differently (the "Correct but different" cluster).

License

This project is licensed under the MIT License - see the LICENSE file for details.
