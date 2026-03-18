"""Task definitions for the retrieval and synthesis pipeline."""

from crewai import Agent, Task


def make_retrieval_task(question: str, agent: Agent) -> Task:
    return Task(
        description=(
            f"Search the research paper database for content relevant to "
            f"the following question:\n\n{question}\n\n"
            f"Return all retrieved chunks with their source citations."
        ),
        expected_output="A list of relevant text chunks with source file and page numbers",
        agent=agent,
    )


def make_synthesis_task(question: str, agent: Agent, context: list[Task]) -> Task:
    return Task(
        description=(
            f"Using the retrieved context, answer the following question:\n\n"
            f"{question}\n\n"
            f"Ground all claims in the provided context. Cite sources by "
            f"filename and page number. Do not hallucinate beyond what the "
            f"context supports."
        ),
        expected_output=(
            "A clear, well-structured answer with source citations "
            "in the format [filename, page N]"
        ),
        agent=agent,
        context=context,
    )