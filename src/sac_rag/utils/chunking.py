from pathlib import Path
from typing import List, Optional, cast, Literal

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel
import logging

from sac_rag.data_models import Document
from sac_rag.utils.ai import AIModel, generate_document_summary, is_fallback_summary

logger = logging.getLogger(__name__)

_rcts_cache_instance = None
_rcts_cache_dir_cached = None


def _get_rcts_cache():
    """Return a single shared diskcache.Cache instance for RCTS splits (avoids opening 697 concurrent SQLite connections)."""
    global _rcts_cache_instance, _rcts_cache_dir_cached
    import diskcache as dc
    import os
    import shutil

    chunking_cache_dir = Path(os.environ.get("SAC_CACHE_DIR", Path.cwd() / "data" / "cache")) / "rcts_splits"
    if _rcts_cache_instance is not None and _rcts_cache_dir_cached == chunking_cache_dir:
        return _rcts_cache_instance

    os.makedirs(chunking_cache_dir, exist_ok=True)
    try:
        cache_obj = dc.Cache(str(chunking_cache_dir), size_limit=10 * (1024 ** 3), timeout=10)
        _ = cache_obj.get("test_key")
        _rcts_cache_instance = cache_obj
        _rcts_cache_dir_cached = chunking_cache_dir
        return _rcts_cache_instance
    except Exception as e:
        logger.warning(f"Corrupted or locked chunking cache at {chunking_cache_dir} (Error: {e}). Wiping...")
        try:
            shutil.rmtree(chunking_cache_dir, ignore_errors=True)
            os.makedirs(chunking_cache_dir, exist_ok=True)
            cache_obj = dc.Cache(str(chunking_cache_dir), size_limit=10 * (1024 ** 3), timeout=10)
            _rcts_cache_instance = cache_obj
            _rcts_cache_dir_cached = chunking_cache_dir
            return _rcts_cache_instance
        except Exception as e2:
            logger.warning(f"Disabling rcts_splits diskcache due to error: {e2}")
            return None


class ChunkingStrategy(BaseModel):
    strategy_name: Literal["naive", "rcts", "summary_naive", "summary_rcts"]
    chunk_size: int  # For summary strategies, this is the TOTAL target length
    chunk_overlap_ratio: float = 0.0

    # Fields for summarization - these will be None for non-summary strategies
    summary_model: Optional[AIModel] = None
    summary_prompt_template: Optional[str] = None
    prompt_target_char_length: int = 150  # Default target for LLM prompt
    summary_truncation_length: int = 170  # Default hard truncation limit
    use_cache: bool | None = True  # Whether to use cached summaries if available, 'False' will overwrite the existing cache


class Chunk(BaseModel):
    """Represents a text chunk with its source and span."""
    file_path: str
    span: tuple[int, int]  # Span refers to the original content within the document
    content: str  # Final content, possibly prepended with summary


def _chunk_naive(document_content: str, chunk_size: int) -> List[tuple[int, int]]:
    """Creates chunks of fixed character size from the given content."""
    spans = []
    if chunk_size <= 0:
        # logger.warning(f"Naive chunking called with non-positive chunk_size ({chunk_size}). Returning no spans.")
        return spans
    for i in range(0, len(document_content), chunk_size):
        spans.append((i, min(i + chunk_size, len(document_content))))
    return spans


def _chunk_recursive(document_content: str, chunk_size: int, chunk_overlap_ratio: float = 0.0) -> List[tuple[int, int]]:
    """Creates chunks using RecursiveCharacterTextSplitter from the given content."""
    if chunk_size <= 0:
        # logger.warning(f"Recursive chunking called with non-positive chunk_size ({chunk_size}). Returning no spans.")
        return []

    splitter = RecursiveCharacterTextSplitter(
        separators=[
            "\n\n", "\n", "!", "?", ".", ":", ";", ",", " ", ""
        ],
        chunk_size=chunk_size,  # This size is for the content part
        chunk_overlap=int(chunk_size * chunk_overlap_ratio),  # Overlap for the content part
        length_function=len,
        is_separator_regex=False,
        strip_whitespace=False,  # Changed from False to True as per common Langchain practice
    )
    splits = splitter.split_text(document_content)
    spans = []
    current_search_pos = 0
    for split_text in splits:
        if not split_text.strip():
            continue
        try:
            start_index = document_content.index(split_text, current_search_pos)
            end_index = start_index + len(split_text)
            spans.append((start_index, end_index))
            current_search_pos = start_index + 1
        except ValueError:
            logger.warning(
                f"Could not find exact match for RCTS split text. "  # type: ignore
                f"Split: '{split_text[:50]}...'. This split will be skipped."
            )
            # Attempting to advance current_search_pos naively if a split fails can lead to
            # missing subsequent valid splits or incorrect span calculations.
            # It's safer to skip the problematic split and log it.
            # A more sophisticated approach might use fuzzy matching or diff algorithms,
            # but that adds significant complexity.
    return spans


async def get_chunks(  # Made async
        document: Document,
        strategy_name: str,
        chunk_size: int,
        **kwargs
) -> List[Chunk]:
    """
    Splits a document into chunks based on the specified strategy.
    Supports new strategies that prepend a document summary.
    """
    final_chunks: List[Chunk] = []
    document_summary = ""
    is_summary_strategy = strategy_name.startswith("summary_")

    if not is_summary_strategy and cast(Optional[AIModel], kwargs.get("summarization_model")):
        logger.warning("Couldn't find 'summary_' in the chunking strategy name, but contains a summarization_model!")

    import os
    import hashlib

    rcts_cache = _get_rcts_cache()

    use_cache = cast(bool, kwargs.get("use_cache", True))

    # Generate a unique cache key based on the strategy, document content, and summary config
    cache_key_hasher = hashlib.md5()
    cache_key_hasher.update(strategy_name.encode('utf-8'))
    cache_key_hasher.update(str(chunk_size).encode('utf-8'))
    cache_key_hasher.update(str(kwargs.get("chunk_overlap_ratio", 0.0)).encode('utf-8'))
    if is_summary_strategy:
        summ_model = cast(Optional[AIModel], kwargs.get("summarization_model"))
        if summ_model is not None:
            cache_key_hasher.update(summ_model.model_dump_json().encode('utf-8'))
        summ_tmpl = cast(Optional[str], kwargs.get("summary_prompt_template"))
        if summ_tmpl is not None:
            cache_key_hasher.update(summ_tmpl.encode('utf-8'))
        cache_key_hasher.update(str(kwargs.get("prompt_target_char_length", 150)).encode('utf-8'))
        cache_key_hasher.update(str(kwargs.get("summary_truncation_length", 170)).encode('utf-8'))
    cache_key_hasher.update(document.content.encode('utf-8'))
    cache_key = f"{document.file_path}_{cache_key_hasher.hexdigest()}"

    cached_chunks = None
    if use_cache and rcts_cache is not None:
        try:
            cached_chunks = rcts_cache.get(cache_key)
        except Exception as e:
            logger.warning(f"Failed to read from diskcache: {e}")

    if cached_chunks is not None:
        cache_valid = True
        if is_summary_strategy and cached_chunks:
            first_content = cached_chunks[0].get("content", "")
            prefix_marker = "[document summary] "
            content_marker = "\n[content] "
            if first_content.startswith(prefix_marker) and content_marker in first_content:
                cached_summ = first_content[len(prefix_marker):first_content.index(content_marker)]
                if is_fallback_summary(cached_summ, document.content):
                    logger.warning(
                        f"Detected poisoned fallback summary in rcts_splits cache for {document.file_path}. "
                        f"Evicting and recomputing..."
                    )
                    cache_valid = False
                    try:
                        rcts_cache.delete(cache_key)
                    except Exception:
                        pass
        if cache_valid:
            return [Chunk(**c) for c in cached_chunks]

    if is_summary_strategy:
        summarization_model = cast(Optional[AIModel], kwargs.get("summarization_model"))
        summary_prompt_template = cast(Optional[str], kwargs.get("summary_prompt_template"))
        prompt_target_char_length = cast(int, kwargs.get("prompt_target_char_length", 150))
        summary_truncation_length = cast(int, kwargs.get("summary_truncation_length", 170))
        use_cache = cast(bool, kwargs.get("use_cache", True))
        summaries_base_dir = Path(os.environ.get("SAC_SUMMARIES_DIR", Path.cwd() / "data" / "summaries"))

        if not summarization_model or not summary_prompt_template:
            logger.error(
                f"Summarization model or prompt template not provided for strategy '{strategy_name}' "
                f"on document {document.file_path}. Summary step will be skipped (fallback in generate_document_summary)."
            )
        else:
            document_summary = await generate_document_summary(
                document_file_path=document.file_path,
                document_content=document.content,
                summarization_model=summarization_model,
                summary_prompt_template=summary_prompt_template,
                prompt_target_char_length=prompt_target_char_length,
                truncate_char_length=summary_truncation_length,
                use_cache=use_cache,
                summaries_output_dir_base=summaries_base_dir
            )

    # Determine content chunking details
    content_strategy_name = strategy_name.split("summary_")[-1] if is_summary_strategy else strategy_name

    # Define the format for summary prefix
    summary_prefix = f"[document summary] {document_summary}\n[content] " if is_summary_strategy and document_summary else ""

    # Perform content chunking based on the original document content
    content_spans: List[tuple[int, int]] = []
    if content_strategy_name == "naive":
        content_spans = _chunk_naive(document.content, chunk_size)
    elif content_strategy_name == "rcts":
        overlap_ratio = cast(float, kwargs.get("chunk_overlap_ratio", 0.0))  # Use 0.0 as default if not summary_rcts
        content_spans = _chunk_recursive(document.content, chunk_size, chunk_overlap_ratio=overlap_ratio)
    else:
        raise ValueError(f"Unknown base chunking strategy derived: {content_strategy_name} from {strategy_name}")

    # Construct final Chunk objects
    for span_start, span_end in content_spans:
        if span_end <= span_start:
            continue  # Should be handled by _chunk_xxx if target_size <=0, but defensive check.

        original_content_text = document.content[span_start:span_end]
        final_chunk_text = summary_prefix + original_content_text

        final_chunks.append(
            Chunk(
                file_path=document.file_path,
                span=(span_start, span_end),
                content=final_chunk_text
            )
        )

    if not final_chunks and len(document.content) > 0:  # Added condition
        len_summary_prefix = len(summary_prefix)  # This includes the "[document summary]..." and "[content]" parts
        logger.warning(
            f"No chunks were generated for document {document.file_path} (len: {len(document.content)}) with strategy {strategy_name}, total_chunk_size {chunk_size}, len summary prefix {len_summary_prefix}).")

    # Save to diskcache before returning (skip if summary strategy fell back to raw document prefix)
    should_cache_chunks = not (is_summary_strategy and is_fallback_summary(document_summary, document.content))
    if should_cache_chunks and rcts_cache is not None:
        try:
            rcts_cache.set(cache_key, [c.model_dump() for c in final_chunks])
        except Exception as e:
            logger.warning(f"Failed to write to diskcache: {e}")
    elif not should_cache_chunks:
        logger.warning(f"Skipping rcts_splits cache write for {document.file_path} because summary is a fallback prefix.")

    return final_chunks
