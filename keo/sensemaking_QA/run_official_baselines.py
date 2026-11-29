#!/usr/bin/env python3
"""Index the GraphRAG-Bench medical corpus with the official programs and query it.

This is not the homemade chunk graph. LightRAG and GraphRAG are imported from
the installed packages. Retrieval uses each program's own context, not the
1,800-character budget. The 60 questions are the ones the homemade run already
answered, so the ROUGE-L numbers can sit beside that run.

Run with the Python that has the packages installed (.venv-official). A killed
query resumes from the answers already written. An errored answer is asked again.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from official_baselines import (
    load_benchmark_rows,
    load_successes,
    read_json,
    sampling_kwargs_for_luna,
    score_successes,
    write_json,
    write_rows,
)

SHORT_ANSWER = (
    "Answer in one short paragraph from the retrieved information only. "
    "If that information does not contain the answer, say so."
)


def _load_env_key(name: str) -> str:
    if os.getenv(name):
        return os.environ[name]
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if env_path.is_file():
        prefix = name + "="
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith(prefix):
                os.environ[name] = line.split("=", 1)[1].strip().strip('"').strip("'")
                return os.environ[name]
    raise SystemExit(f"{name} is not set")


def _corpus_text(path: str) -> str:
    corpus = read_json(path)
    if isinstance(corpus, list):
        if not corpus or "context" not in corpus[0]:
            raise SystemExit(f"{path} has no corpus context")
        raw = corpus[0]["context"]
    elif isinstance(corpus, dict) and "context" in corpus:
        raw = corpus["context"]
    else:
        raise SystemExit(f"{path} has no corpus context")
    text = " ".join(str(raw).split())
    if len(text) < 1000:
        raise SystemExit(f"corpus at {path} is too short to index ({len(text)} characters)")
    return text


def _ordered(rows_by_id: dict, questions: list) -> list:
    return [rows_by_id[row["id"]] for row in questions if row["id"] in rows_by_id]


async def _query_modes(name: str, questions: list, out_dir: str, modes: list, ask) -> dict:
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
                answer = await ask(mode, row["question"])
                answer = (answer or "").strip()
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
        # Drop failures from the kept set so the next process asks them again,
        # while the file on disk still shows the last error.
        kept = load_successes(path)
        failed = [row["id"] for row in questions if row["id"] not in kept]
        if failed:
            print(f"{name} {mode}: {len(failed)} answers still failing", flush=True)
        summary[mode] = score_successes(_ordered(done, questions), gold)
    return summary


def _lightrag_documents(storage: str) -> list:
    """Document-status rows, excluding filename-duplicate stubs with no chunks."""
    path = os.path.join(storage, "kv_store_doc_status.json")
    if not os.path.isfile(path):
        return []
    found = []

    def walk(node) -> None:
        if isinstance(node, dict):
            if "status" in node and "chunks_count" in node:
                error = str(node.get("error_msg") or "")
                chunks = int(node.get("chunks_count") or 0)
                if chunks == 0 and error.startswith("File name already exists"):
                    return
                found.append(node)
                return
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(read_json(path))
    return found


def _lightrag_failure(storage: str) -> str | None:
    """Why the insert did not finish, or None when every real document processed."""
    path = os.path.join(storage, "kv_store_doc_status.json")
    if not os.path.isfile(path):
        return "document status was not written"
    documents = _lightrag_documents(storage)
    if not documents:
        return "document status had no documents"
    for document in documents:
        status = str(document.get("status") or "")
        if status != "processed":
            return document.get("error_msg") or status or "not processed"
    return None


def _lightrag_ready(storage: str) -> bool:
    documents = _lightrag_documents(storage)
    return bool(documents) and all(
        str(document.get("status") or "") == "processed" for document in documents
    )


async def _retry_failed_lightrag(rag) -> None:
    """Ask LightRAG to move FAILED documents back to pending and process them.

    A second ``ainsert`` of the same file is treated as a duplicate. Failed
    documents are retried only through the manual-retry request.
    """
    import uuid
    from lightrag.kg.shared_storage import (
        commit_manual_retry_request,
        get_namespace_data,
        get_namespace_lock,
        get_pipeline_ingress,
    )

    workspace = rag.workspace
    request_id = str(uuid.uuid4())
    pipeline_status = await get_namespace_data("pipeline_status", workspace=workspace)
    pipeline_status_lock = get_namespace_lock("pipeline_status", workspace=workspace)
    ingress = await get_pipeline_ingress(workspace)
    refusal = await commit_manual_retry_request(
        pipeline_status,
        pipeline_status_lock,
        ingress,
        request_id,
        {},
    )
    if refusal:
        raise SystemExit(f"LightRAG retry refused: {refusal}")
    print("LightRAG retrying the failed document", flush=True)
    await rag.apipeline_process_enqueue_documents()


async def run_lightrag(questions: list, text: str, out_dir: str, model: str, api_key: str) -> dict:
    from lightrag import LightRAG, QueryParam
    from lightrag.llm.openai import openai_complete_if_cache, openai_embed
    from lightrag.utils import EmbeddingFunc

    storage = os.path.join(out_dir, "storage")
    os.makedirs(storage, exist_ok=True)

    async def llm_model_func(prompt, system_prompt=None, history_messages=None, **kwargs):
        return await openai_complete_if_cache(
            model,
            prompt,
            system_prompt=system_prompt,
            history_messages=history_messages or [],
            api_key=api_key,
            **sampling_kwargs_for_luna(kwargs),
        )

    async def embed(texts, **_kwargs):
        return await openai_embed(
            texts,
            model="text-embedding-3-small",
            api_key=api_key,
        )

    rag = LightRAG(
        working_dir=storage,
        llm_model_func=llm_model_func,
        llm_model_name=model,
        llm_model_max_async=2,
        default_llm_timeout=900,
        embedding_func=EmbeddingFunc(
            embedding_dim=1536,
            func=embed,
            model_name="text-embedding-3-small",
        ),
        embedding_func_max_async=4,
        entity_extract_max_gleaning=1,
    )
    await rag.initialize_storages()
    marker = os.path.join(out_dir, "index_complete.json")
    try:
        if not os.path.exists(marker):
            print(f"LightRAG indexing {len(text)} characters", flush=True)
            if _lightrag_ready(storage):
                track = "processed"
                print("LightRAG index already processed", flush=True)
            else:
                existing_failure = _lightrag_failure(storage)
                if existing_failure and existing_failure not in {
                    "document status was not written",
                    "document status had no documents",
                }:
                    await _retry_failed_lightrag(rag)
                    track = "retry"
                else:
                    track = await rag.ainsert(text, ids="graphrag-bench-medical")
            failure = _lightrag_failure(storage)
            if failure:
                raise SystemExit(f"LightRAG index failed: {failure}")
            write_json(marker, {"track_id": track, "characters": len(text)})
            print(f"LightRAG index stored ({track})", flush=True)
        else:
            print("LightRAG index already complete", flush=True)

        async def ask(mode, question):
            return await rag.aquery(
                question,
                param=QueryParam(
                    mode=mode,
                    enable_rerank=False,
                    response_type="One short paragraph",
                    user_prompt=SHORT_ANSWER,
                ),
            )

        summary = await _query_modes(
            "lightrag",
            questions,
            os.path.join(out_dir, "answers"),
            ["naive", "local", "global", "hybrid"],
            ask,
        )
    finally:
        await rag.finalize_storages()
    payload = _summary_payload("lightrag", questions, summary)
    write_json(os.path.join(out_dir, "summary.json"), payload)
    return payload


def _summary_payload(system: str, questions: list, rouge: dict) -> dict:
    if system == "lightrag":
        import lightrag
        package = "lightrag-hku"
        version = getattr(lightrag, "__version__", None)
    else:
        import importlib.metadata as metadata
        package = "graphrag"
        version = metadata.version("graphrag")
    return {
        "system": system,
        "package": package,
        "package_version": version,
        "benchmark": "GraphRAG-Bench",
        "corpus": "medical",
        "n_questions": len(questions),
        "context_budget": "program default, not the 1800-character cap",
        "answer_model": "gpt-5.6-luna",
        "embedding_model": "text-embedding-3-small",
        "note": (
            "Official package. Not the homemade chunk neighborhood or theme split."
        ),
        "rouge_l": rouge,
    }


def graphrag_project(out_dir: str) -> str:
    """Project root that already contains settings.yaml.

    `graphrag init` for this corpus wrote revision_runs/official/graphrag_medical.
    The runner asks for revision_runs/official/graphrag. Either directory is
    accepted so indexing does not start in an empty folder.
    """
    base = Path(out_dir).resolve()
    candidates = [base / "graphrag", base / "graphrag_medical"]
    for path in candidates:
        if (path / "settings.yaml").is_file():
            # Absolute path. GraphRAG changes directory during indexing.
            return str(path)
    raise SystemExit(
        "No GraphRAG settings.yaml under "
        + " or ".join(str(path) for path in candidates)
        + ". Initialize the project before indexing."
    )


async def run_graphrag(questions: list, text: str, root: str, api_key: str) -> dict:
    import pandas as pd
    from graphrag.api import basic_search, build_index, global_search, local_search
    from graphrag.config.load_config import load_config

    os.environ["GRAPHRAG_API_KEY"] = api_key
    input_dir = os.path.join(root, "input")
    os.makedirs(input_dir, exist_ok=True)
    source = Path(input_dir) / "medical.txt"
    encoded = text.encode("utf-8")
    if not source.is_file() or source.stat().st_size != len(encoded):
        source.write_text(text, encoding="utf-8")
    # The init command writes a placeholder key. Leaving it in place would
    # replace the real key when the config loader reads the project .env.
    placeholder = Path(root) / ".env"
    if placeholder.is_file():
        contents = placeholder.read_text(encoding="utf-8")
        if "GRAPHRAG_API_KEY=<API_KEY>" in contents or contents.strip() == "GRAPHRAG_API_KEY=":
            placeholder.unlink()

    root = str(Path(root).resolve())
    output = os.path.join(root, "output")
    table_names = (
        "entities",
        "communities",
        "community_reports",
        "text_units",
        "relationships",
    )
    indexed = os.path.isdir(os.path.join(output, "lancedb")) and all(
        os.path.exists(os.path.join(output, f"{name}.parquet")) for name in table_names
    )
    if indexed:
        print("GraphRAG index already present", flush=True)
    else:
        config = load_config(root)
        # The API path does not run the CLI's embedding-dimension probe.
        config.vector_store.vector_size = 1536
        for schema in (config.vector_store.index_schema or {}).values():
            schema.vector_size = 1536
        print("GraphRAG indexing", flush=True)
        results = await build_index(config, verbose=True)
        failed = [item for item in results if item.error is not None]
        if failed:
            raise SystemExit(
                f"GraphRAG index failed in {failed[0].workflow}: {failed[0].error}"
            )

    config = load_config(root)

    def table(name: str) -> pd.DataFrame:
        path = os.path.join(output, f"{name}.parquet")
        if not os.path.exists(path):
            raise SystemExit(f"GraphRAG did not write {path}")
        return pd.read_parquet(path)

    entities = table("entities")
    communities = table("communities")
    reports = table("community_reports")
    text_units = table("text_units")
    relationships = table("relationships")
    print(
        f"GraphRAG index: {len(entities)} entities, {len(relationships)} relationships, "
        f"{len(reports)} community reports",
        flush=True,
    )

    async def ask(mode, question):
        if mode == "local":
            response, _context = await local_search(
                config, entities, communities, reports, text_units, relationships,
                None, 2, "One short paragraph", question,
            )
        elif mode == "global":
            response, _context = await global_search(
                config, entities, communities, reports, 2, False,
                "One short paragraph", question,
            )
        elif mode == "basic":
            response, _context = await basic_search(
                config, text_units, "One short paragraph", question,
            )
        else:
            raise ValueError(mode)
        if isinstance(response, str):
            return response
        return json.dumps(response)

    summary = await _query_modes(
        "graphrag",
        questions,
        os.path.join(root, "answers"),
        ["basic", "local", "global"],
        ask,
    )
    payload = _summary_payload("graphrag", questions, summary)
    write_json(os.path.join(root, "summary.json"), payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Official LightRAG and GraphRAG on the medical corpus.")
    parser.add_argument("--system", choices=("lightrag", "graphrag", "both"), default="both")
    parser.add_argument("--questions", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model", default="gpt-5.6-luna")
    args = parser.parse_args()

    api_key = _load_env_key("OPENAI_API_KEY")
    questions = load_benchmark_rows(args.questions)
    text = _corpus_text(args.corpus)
    print(f"questions={len(questions)} corpus_chars={len(text)}", flush=True)

    async def go():
        if args.system in ("lightrag", "both"):
            lightrag_dir = os.path.join(args.out_dir, "lightrag")
            payload = await run_lightrag(questions, text, lightrag_dir, args.model, api_key)
            print(json.dumps(payload["rouge_l"], indent=2), flush=True)
        if args.system in ("graphrag", "both"):
            payload = await run_graphrag(
                questions, text, graphrag_project(args.out_dir), api_key,
            )
            print(json.dumps(payload["rouge_l"], indent=2), flush=True)

    try:
        asyncio.run(go())
    except Exception as exc:
        print(f"official baseline failed: {type(exc).__name__}: {exc}", flush=True)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
