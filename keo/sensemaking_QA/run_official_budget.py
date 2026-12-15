#!/usr/bin/env python3
"""Re-query the finished official indexes with an 1,800-character context.

Retrieval is the installed LightRAG 1.5.8 and GraphRAG 3.3.0. The context
string those retrievers build is cut at 1,800 characters, then GPT-5.6 Luna
answers from that string. The uncapped answers in revision_runs/official are
not overwritten. Global search does not run its map-reduce; the selected
report text is cut to the same character budget and answered once.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import os
from pathlib import Path

from official_baselines import (
    load_benchmark_rows,
    load_successes,
    score_successes,
    write_json,
    write_rows,
)
from run_official_baselines import SHORT_ANSWER, _load_env_key, _ordered

CHAR_BUDGET = 1800
ROOT = Path(__file__).resolve().parent
OFFICIAL = ROOT / "revision_runs" / "official"


def _clip(text: str) -> tuple[str, int]:
    raw = text or ""
    return raw[:CHAR_BUDGET], len(raw)


def _as_text(value) -> str:
    chunks = getattr(value, "context_chunks", value)
    if isinstance(chunks, list):
        return "\n".join(str(part) for part in chunks)
    return str(chunks or "")


async def _complete(client, model: str, context: str, question: str) -> str:
    response = await client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": SHORT_ANSWER + "\n\nRetrieved information:\n" + context,
            },
            {"role": "user", "content": question},
        ],
        max_completion_tokens=700,
        reasoning_effort="none",
    )
    return (response.choices[0].message.content or "").strip()


async def _run_modes(name, questions, out_dir, modes, ask) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    gold = {row["id"]: row["gold_answer"] for row in questions}
    summary = {}
    for mode in modes:
        path = os.path.join(out_dir, f"{mode}.json")
        done = load_successes(path)
        print(f"{name} {mode}: {len(done)}/{len(questions)} already answered", flush=True)
        for index, row in enumerate(questions, start=1):
            if row["id"] in done:
                continue
            try:
                answer, full_chars, used_chars = await ask(mode, row["question"])
                if not answer:
                    raise RuntimeError("empty answer")
                done[row["id"]] = {
                    "id": row["id"],
                    "question": row["question"],
                    "question_type": row["question_type"],
                    "generated_answer": answer,
                    "gold_answer": row["gold_answer"],
                    "mode": mode,
                    "system": name,
                    "context_chars_full": full_chars,
                    "context_chars": used_chars,
                    "context_budget_chars": CHAR_BUDGET,
                }
            except Exception as exc:
                done[row["id"]] = {
                    "id": row["id"],
                    "question": row["question"],
                    "generated_answer": "",
                    "gold_answer": row["gold_answer"],
                    "mode": mode,
                    "system": name,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                print(f"{name} {mode} {row['id']}: {exc}", flush=True)
            write_rows(path, _ordered(done, questions))
            if index % 5 == 0 or index == len(questions):
                print(f"{name} {mode}: {index}/{len(questions)}", flush=True)
        summary[mode] = score_successes(_ordered(done, questions), gold)
    return summary


async def run_lightrag(questions, out_dir, model, api_key) -> dict:
    from lightrag import LightRAG, QueryParam
    from lightrag.llm.openai import openai_complete_if_cache, openai_embed
    from lightrag.utils import EmbeddingFunc
    from openai import AsyncOpenAI

    storage = str(OFFICIAL / "lightrag" / "storage")
    client = AsyncOpenAI(api_key=api_key)

    async def llm_model_func(prompt, system_prompt=None, history_messages=None, **kwargs):
        kwargs.pop("temperature", None)
        kwargs.pop("top_p", None)
        if "max_tokens" in kwargs and "max_completion_tokens" not in kwargs:
            kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
        else:
            kwargs.pop("max_tokens", None)
        return await openai_complete_if_cache(
            model,
            prompt,
            system_prompt=system_prompt,
            history_messages=history_messages or [],
            api_key=api_key,
            **kwargs,
        )

    async def embed(texts, **_kwargs):
        return await openai_embed(texts, model="text-embedding-3-small", api_key=api_key)

    rag = LightRAG(
        working_dir=storage,
        llm_model_func=llm_model_func,
        llm_model_name=model,
        llm_model_max_async=2,
        default_llm_timeout=900,
        embedding_func=EmbeddingFunc(
            embedding_dim=1536, func=embed, model_name="text-embedding-3-small"
        ),
        embedding_func_max_async=4,
        entity_extract_max_gleaning=1,
    )
    await rag.initialize_storages()
    try:
        async def ask(mode, question):
            context = await rag.aquery(
                question,
                param=QueryParam(
                    mode=mode,
                    only_need_context=True,
                    enable_rerank=False,
                    response_type="One short paragraph",
                    user_prompt=SHORT_ANSWER,
                ),
            )
            clipped, full = _clip(context if isinstance(context, str) else str(context or ""))
            answer = await _complete(client, model, clipped, question)
            return answer, full, len(clipped)

        return await _run_modes(
            "lightrag", questions, os.path.join(out_dir, "lightrag"),
            ["naive", "local", "global", "hybrid"], ask,
        )
    finally:
        await rag.finalize_storages()


async def _built_text(builder, **kwargs) -> str:
    built = builder.build_context(**kwargs)
    if inspect.isawaitable(built):
        built = await built
    return _as_text(built)


async def run_graphrag(questions, out_dir, model, api_key) -> dict:
    import pandas as pd
    from graphrag.config.embeddings import (
        entity_description_embedding,
        text_unit_text_embedding,
    )
    from graphrag.query.indexer_adapters import (
        read_indexer_communities,
        read_indexer_entities,
        read_indexer_relationships,
        read_indexer_reports,
        read_indexer_text_units,
    )
    from graphrag.utils.api import get_embedding_store, load_search_prompt
    from graphrag.config.load_config import load_config
    from graphrag.query.factory import (
        get_basic_search_engine,
        get_global_search_engine,
        get_local_search_engine,
    )
    from openai import AsyncOpenAI

    os.environ["GRAPHRAG_API_KEY"] = api_key
    root = str(OFFICIAL / "graphrag_medical")
    config = load_config(root)
    for section in (config.basic_search, config.local_search, config.global_search):
        section.max_context_tokens = 2000
    config.global_search.data_max_tokens = 2000
    output = os.path.join(root, "output")

    def table(name: str) -> pd.DataFrame:
        return pd.read_parquet(os.path.join(output, f"{name}.parquet"))

    entities = table("entities")
    communities = table("communities")
    reports = table("community_reports")
    text_units = table("text_units")
    relationships = table("relationships")
    client = AsyncOpenAI(api_key=api_key)

    basic = get_basic_search_engine(
        config=config,
        text_units=read_indexer_text_units(text_units),
        text_unit_embeddings=get_embedding_store(
            config=config.vector_store, embedding_name=text_unit_text_embedding
        ),
        response_type="One short paragraph",
        system_prompt=load_search_prompt(config.basic_search.prompt),
    )
    local = get_local_search_engine(
        config=config,
        reports=read_indexer_reports(reports, communities, 2),
        text_units=read_indexer_text_units(text_units),
        entities=read_indexer_entities(entities, communities, 2),
        relationships=read_indexer_relationships(relationships),
        covariates={"claims": []},
        description_embedding_store=get_embedding_store(
            config=config.vector_store, embedding_name=entity_description_embedding
        ),
        response_type="One short paragraph",
        system_prompt=load_search_prompt(config.local_search.prompt),
    )
    glob = get_global_search_engine(
        config=config,
        reports=read_indexer_reports(reports, communities, community_level=2),
        entities=read_indexer_entities(entities, communities, community_level=2),
        communities=read_indexer_communities(communities, reports),
        response_type="One short paragraph",
        dynamic_community_selection=False,
        map_system_prompt=load_search_prompt(config.global_search.map_prompt),
        reduce_system_prompt=load_search_prompt(config.global_search.reduce_prompt),
        general_knowledge_inclusion_prompt=load_search_prompt(
            config.global_search.knowledge_prompt
        ),
    )

    async def ask(mode, question):
        if mode == "basic":
            text = await _built_text(
                basic.context_builder, query=question, **basic.context_builder_params
            )
        elif mode == "local":
            text = await _built_text(
                local.context_builder, query=question, **local.context_builder_params
            )
        elif mode == "global":
            params = dict(glob.context_builder_params)
            params["shuffle_data"] = False
            text = await _built_text(glob.context_builder, query=question, **params)
        else:
            raise ValueError(mode)
        clipped, full = _clip(text)
        answer = await _complete(client, model, clipped, question)
        return answer, full, len(clipped)

    return await _run_modes(
        "graphrag", questions, os.path.join(out_dir, "graphrag"),
        ["basic", "local", "global"], ask,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Official retrieval at 1,800 characters.")
    parser.add_argument("--system", choices=("lightrag", "graphrag", "both"), default="both")
    parser.add_argument("--questions", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model", default="gpt-5.6-luna")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    args.out_dir = str(Path(args.out_dir).resolve())
    api_key = _load_env_key("OPENAI_API_KEY")
    questions = load_benchmark_rows(args.questions)
    if args.limit:
        questions = questions[: args.limit]
    print(f"questions={len(questions)} context_chars={CHAR_BUDGET}", flush=True)

    async def go():
        if args.system in ("lightrag", "both"):
            rouge = await run_lightrag(questions, args.out_dir, args.model, api_key)
            write_json(
                os.path.join(args.out_dir, "lightrag_summary.json"),
                {"context_budget_chars": CHAR_BUDGET, "rouge_l": rouge},
            )
            print("lightrag", rouge, flush=True)
        if args.system in ("graphrag", "both"):
            rouge = await run_graphrag(questions, args.out_dir, args.model, api_key)
            write_json(
                os.path.join(args.out_dir, "graphrag_summary.json"),
                {"context_budget_chars": CHAR_BUDGET, "rouge_l": rouge},
            )
            print("graphrag", rouge, flush=True)

    asyncio.run(go())


if __name__ == "__main__":
    main()
