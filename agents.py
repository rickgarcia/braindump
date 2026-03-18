"""Retriever and Synthesizer agent definitions."""

import yaml
from crewai import Agent, LLM

from tools.retrieval_tool import RetrievalTool


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def get_llm(config: dict) -> LLM:
    """Create an LLM instance from config."""
    return LLM(
        model=f"{config['llm']['provider']}/{config['llm']['model']}",
        base_url=config["llm"]["base_url"],
    )


def make_retriever_agent(config: dict) -> Agent:
    return Agent(
        role="Research Retriever",
        goal="Given a user question, retrieve the most relevant chunks from the vector store",
        backstory="A specialist in semantic search over academic literature",
        tools=[RetrievalTool(config=config)],
        llm=get_llm(config),
        verbose=True,
    )


def make_synthesizer_agent(config: dict) -> Agent:
    return Agent(
        role="Research Analyst",
        goal="Given a question and retrieved context, produce a clear, grounded answer",
        backstory="An expert at synthesizing findings from academic papers",
        tools=[],
        llm=get_llm(config),
        verbose=True,
    )