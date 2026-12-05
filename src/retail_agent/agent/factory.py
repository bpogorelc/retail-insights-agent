"""Wiring of the live agent (Gemini + BigQuery), shared by the CLI and the evaluator."""

from __future__ import annotations

from retail_agent.config import Settings


def build_live_graph(settings: Settings, bq, *, reports=None, memory=None, trios=None, checkpointer=None):
    """Build the agent graph with real model and warehouse clients.

    `trios` overrides the golden bucket (e.g. leave-one-out evaluation); by
    default all trios in `settings.golden_trios_dir` are used.
    """
    from langgraph.checkpoint.memory import MemorySaver

    from retail_agent.agent.graph import AgentDeps, build_graph
    from retail_agent.config import load_users
    from retail_agent.golden import GoldenStore, load_trios
    from retail_agent.llm import GeminiClient
    from retail_agent.safety.sql_firewall import SQLFirewall
    from retail_agent.schema_context import load_schema, schema_prompt

    schema = load_schema(bq, settings)
    llm = GeminiClient(settings)
    golden = GoldenStore(
        load_trios(settings.golden_trios_dir) if trios is None else trios,
        embedder=llm.embed,
        embedding_model=settings.llm.embedding_model,
        cache_file=settings.state_dir / "golden_embeddings.json",
        min_embedding_score=settings.golden_min_embedding_score,
        min_lexical_score=settings.golden_min_lexical_score,
    )
    deps = AgentDeps(
        llm=llm,
        warehouse=bq,
        settings=settings,
        schema_text=schema_prompt(schema, settings),
        users=load_users(settings),
        firewall=SQLFirewall(schema, settings),
        reports=reports,
        golden=golden,
        memory=memory,
    )
    return build_graph(deps, checkpointer=checkpointer or MemorySaver()), llm
