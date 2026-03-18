"""Assemble and run the two-agent RAG crew."""

import yaml
from crewai import Crew, Process

from agents import make_retriever_agent, make_synthesizer_agent
from tasks import make_retrieval_task, make_synthesis_task


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run_query(question: str, config: dict | None = None) -> dict:
    """Run the RAG pipeline and return {answer, sources}."""
    if config is None:
        config = load_config()

    retriever = make_retriever_agent(config)
    synthesizer = make_synthesizer_agent(config)

    retrieval_task = make_retrieval_task(question, retriever)
    synthesis_task = make_synthesis_task(question, synthesizer, context=[retrieval_task])

    crew = Crew(
        agents=[retriever, synthesizer],
        tasks=[retrieval_task, synthesis_task],
        process=Process.sequential,
        verbose=True,
    )

    result = crew.kickoff()

    # Extract source citations from retrieval task output
    sources = []
    retrieval_output = retrieval_task.output.raw if retrieval_task.output else ""
    for line in retrieval_output.split("\n"):
        if line.strip().startswith("[Source:"):
            # Parse "[Source: filename.pdf, Page N]"
            inner = line.strip().strip("[]")
            parts = inner.replace("Source: ", "").split(", Page ")
            if len(parts) == 2:
                try:
                    sources.append({"file": parts[0], "page": int(parts[1])})
                except ValueError:
                    pass

    return {
        "answer": result.raw,
        "sources": sources,
    }


if __name__ == "__main__":
    import sys

    question = sys.argv[1] if len(sys.argv) > 1 else "What is RAG?"
    result = run_query(question)
    print(f"\nAnswer:\n{result['answer']}")
    print(f"\nSources: {result['sources']}")
