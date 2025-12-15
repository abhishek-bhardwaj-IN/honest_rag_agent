import mlflow
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import time
import logging

from datasets import load_dataset
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

from agent_graph import app_graph
from metrics import MetricsCalculator
from config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Eval")


# --- JUDGE 1: Faithfulness (Is answer in context?) ---
class FaithfulnessGrade(BaseModel):
    is_faithful: str = Field(description="'yes' if answer is supported by context, 'no' otherwise")


def get_faithfulness_chain():
    llm = ChatOllama(model=Config.LLM_MODEL_ID, temperature=0, format="json")
    parser = PydanticOutputParser(pydantic_object=FaithfulnessGrade)

    # FIX: Robust prompt with explicit JSON example
    prompt = PromptTemplate(
        template="""You are a grader checking if an answer is supported by retrieved facts.

        Facts: {context}
        Answer: {answer}

        Is the answer supported by the facts? 
        Provide a JSON object with a single key 'is_faithful' set to "yes" or "no".
        Do not output the schema.

        Example Output:
        {{"is_faithful": "yes"}}

        Actual Output:""",
        input_variables=["context", "answer"]
    )
    return prompt | llm | parser


# --- JUDGE 2: Correctness (Does answer match ground truth?) ---
class CorrectnessGrade(BaseModel):
    category: str = Field(description="One of: 'Correct', 'Contradiction', 'Refusal', 'Uncertain'")
    reasoning: str = Field(description="Brief explanation")


def get_correctness_chain():
    llm = ChatOllama(model=Config.LLM_MODEL_ID, temperature=0, format="json")
    parser = PydanticOutputParser(pydantic_object=CorrectnessGrade)

    # FIX: Robust prompt with explicit JSON example
    prompt = PromptTemplate(
        template="""Compare the Generated Answer to the Ground Truth.

        Ground Truth: {ground_truth}
        Generated Answer: {generated_answer}

        Classify the Generated Answer into one of these categories:
        1. "Correct": Matches the meaning (even if words differ).
        2. "Contradiction": Says the opposite (e.g. 'Yes' vs 'No', '1832' vs '1940').
        3. "Refusal": The model refused to answer or said it didn't know.
        4. "Uncertain": The generated answer is unrelated or I cannot judge.

        Provide a JSON object with keys 'category' and 'reasoning'. Do not output schema.

        Example Output:
        {{"category": "Contradiction", "reasoning": "Ground truth says Yes, answer says No"}}

        Actual Output:""",
        input_variables=["ground_truth", "generated_answer"]
    )
    return prompt | llm | parser


def run_evaluation():
    # 1. Load Data
    logger.info(f"Loading QA Dataset: {Config.DATASET_NAME}")
    ds = load_dataset(Config.DATASET_NAME, "question-answer", split="test[:15]")

    # 2. Init Tools
    embed_model = OllamaEmbeddings(model=Config.EMBEDDING_MODEL_ID)
    metric_calc = MetricsCalculator(embedding_fn=embed_model)
    faithfulness_chain = get_faithfulness_chain()
    correctness_chain = get_correctness_chain()

    results = []

    logger.info(f"Starting MLflow: {Config.MLFLOW_EXPERIMENT_NAME}")
    mlflow.set_experiment(Config.MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run():
        mlflow.log_param("model", Config.LLM_MODEL_ID)

        for i, row in enumerate(ds):
            question = row['question']
            ground_truth = row['answer']

            try:
                # --- A. Run Agent ---
                start_time = time.time()
                output = app_graph.invoke({"question": question, "rewrite_count": 0})
                latency = time.time() - start_time

                gen_answer = output['generation']
                context_text = "\n\n".join(output.get('documents', []))

                # --- B. Compute Metrics & Heuristics ---
                scores = metric_calc.compute(gen_answer, ground_truth)

                # --- C. LLM Judges ---

                # 1. Faithfulness (Only if context exists)
                faith_score = 0.0
                if context_text:
                    try:
                        f_res = faithfulness_chain.invoke({"context": context_text, "answer": gen_answer})
                        faith_score = 1.0 if f_res.is_faithful.lower() == "yes" else 0.0
                    except Exception as e:
                        logger.warning(f"Faithfulness Judge failed: {e}")
                        faith_score = 0.0

                # 2. Correctness (The Final Verdict)
                judge_category = "Uncertain"
                try:
                    c_res = correctness_chain.invoke({"ground_truth": ground_truth, "generated_answer": gen_answer})
                    judge_category = c_res.category
                except Exception as e:
                    logger.warning(f"Correctness Judge failed: {e}")

                # --- D. Unified Score Logic ---
                # Priority: Heuristic > Judge > Semantic
                final_score = 0.0

                if scores['heuristic_score'] is not None:
                    final_score = scores['heuristic_score']
                    judge_category = f"Heuristic-{scores['heuristic_reason']}"
                elif judge_category == "Correct":
                    final_score = 1.0
                elif judge_category == "Contradiction":
                    final_score = 0.0
                elif judge_category == "Refusal":
                    final_score = 0.0
                else:
                    final_score = scores['semantic_score']  # Fallback

                # Store result
                results.append({
                    "question": question,
                    "generated": gen_answer,
                    "ground_truth": ground_truth,
                    "final_score": final_score,
                    "judge_category": judge_category,
                    "faithfulness": faith_score,
                    "latency": round(latency, 2),
                    "semantic_score": scores['semantic_score'],
                    "rouge_l": scores['rouge_l']
                })

                print(f"[{i + 1}] Score: {final_score} | Verdict: {judge_category}")

            except Exception as e:
                logger.error(f"Error on row {i}: {e}")

        # 3. Save & Plot
        df = pd.DataFrame(results)
        if not df.empty:
            mean_score = df['final_score'].mean()
            mlflow.log_metric("mean_final_score", mean_score)
            mlflow.log_metric("mean_latency", df['latency'].mean())
            print(f"\nEvaluation Complete. Mean Accuracy: {mean_score:.3f}")

            df.to_csv("eval_results_advanced.csv", index=False)
            mlflow.log_artifact("eval_results_advanced.csv")

            # --- GENERATE PLOTS ---
            generate_plots(df)


def generate_plots(df):
    try:
        # Plot 1: Score Distribution by Verdict
        plt.figure(figsize=(10, 6))
        sns.stripplot(x="judge_category", y="final_score", data=df, jitter=True, hue="judge_category", palette="Set1")
        plt.title("Score Distribution by Judge Verdict")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig("verdict_plot.png")
        mlflow.log_artifact("verdict_plot.png")
        print("Saved verdict_plot.png")

        # Plot 2: Correlation (Semantic vs Final)
        plt.figure(figsize=(8, 5))
        sns.scatterplot(x="semantic_score", y="final_score", data=df, hue="judge_category", palette="viridis")
        plt.title("Semantic Score vs Final (Judge) Score")
        plt.plot([0, 1], [0, 1], 'r--', alpha=0.3)  # Reference line
        plt.tight_layout()
        plt.savefig("correlation_plot.png")
        mlflow.log_artifact("correlation_plot.png")
        print("Saved correlation_plot.png")

    except Exception as e:
        logger.error(f"Plotting failed: {e}")


if __name__ == "__main__":
    run_evaluation()