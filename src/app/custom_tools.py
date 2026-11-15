
"""Tasks 7 and 8: knowledge-base management tools."""

import asyncio
import time

from langchain.tools import ToolRuntime
from langchain_core.tools import ToolException, tool
from opentelemetry import metrics

from app.context import Ctx
from app.errors import to_tool_exception
from app.kb import files
from app.kb.pipeline import ingest_file
from app.kb.store import KnowledgeBase
from app.telemetry import log


_meter = metrics.get_meter("agent")

KB_STATS_CALLS = _meter.create_counter("kbstats.calls")
OUTLINE_CALLS = _meter.create_counter("outline.calls")


def _find_document(kb: KnowledgeBase, user_id: str, name: str):
    """Resolve a document name and return its stored document row."""
    exact_name = kb.resolve_doc_name(user_id, name)

    documents = kb.documents(user_id)

    if exact_name is None:
        return None, None, documents

    document = next(
        (d for d in documents if d["filename"] == exact_name),
        None,
    )
    return exact_name, document, documents


def _unknown_document(name: str, documents: list) -> ToolException:
    names = ", ".join(
        f'"{d["filename"]}"' for d in documents
    ) or "(none)"

    return ToolException(
        f"ERROR[UNKNOWN_DOCUMENT]: No document matches '{name}'. "
        f"Documents in your knowledge base: {names}. "
        "Next step: retry using one of these document names."
    )


def build_custom_tools(kb: KnowledgeBase) -> list:

    @tool
    async def kb_stats(
        runtime: ToolRuntime[Ctx],
        top_keywords: int = 5,
    ) -> str:
        """Show statistics about the calling user's knowledge base.

        Use this when the user asks how many documents, sections, or chunks
        are stored, or asks for the most common keywords.

        Args:
            top_keywords: Number of keywords to show, from 1 to 20.
        """
        started = time.perf_counter()
        status = "ok"

        try:
            if not 1 <= top_keywords <= 20:
                raise ToolException(
                    "ERROR[INVALID_INPUT]: top_keywords must be between 1 and 20. "
                    "Next step: provide a number from 1 to 20."
                )

            user_id = runtime.context.user_id
            stats = await asyncio.to_thread(kb.stats, user_id)

            if stats["documents"] == 0:
                return "The knowledge base is empty."

            keywords = stats["keywords"][:top_keywords]
            keyword_text = ", ".join(keywords) if keywords else "none"

            return (
                f"{stats['documents']} documents, "
                f"{stats['sections']} sections, "
                f"{stats['chunks']} chunks. "
                f"Top keywords: {keyword_text}."
            )

        except Exception as exc:
            status = "error"
            raise to_tool_exception(exc) from exc

        finally:
            KB_STATS_CALLS.add(1, {"status": status})
            log.info(
                "kb_stats_done",
                tool="kb_stats",
                status=status,
                duration_ms=int((time.perf_counter() - started) * 1000),
            )

    @tool
    async def document_outline(
        doc_name: str,
        runtime: ToolRuntime[Ctx],
    ) -> str:
        """Show the structure and sections of a document in the user's knowledge base.

        Use this when the user asks what a document contains, how it is
        organised, or which section covers a particular topic.

        Args:
            doc_name: The document filename from the knowledge-base list.
        """
        started = time.perf_counter()
        status = "ok"
        section_count = 0

        try:
            user_id = runtime.context.user_id

            exact_name, document, documents = await asyncio.to_thread(
                _find_document, kb, user_id, doc_name
            )

            if document is None:
                raise _unknown_document(doc_name, documents)

            sections = await asyncio.to_thread(
                kb.outline, user_id, document["doc_id"]
            )
            section_count = len(sections)

            lines = [
                f"Outline of '{exact_name}' ({section_count} sections):"
            ]

            for index, section in enumerate(sections, start=1):
                page_start = section["page_start"]
                page_end = section["page_end"]

                if page_start is None:
                    page_text = ""
                elif page_start == page_end:
                    page_text = f" (p.{page_start})"
                else:
                    page_text = f" (p.{page_start}-{page_end})"

                lines.append(
                    f"{index}. [L{section['level']}] "
                    f"{section['heading']}{page_text}: "
                    f"{section['summary']}"
                )

            return "\n".join(lines)

        except Exception as exc:
            status = "error"
            raise to_tool_exception(exc) from exc

        finally:
            OUTLINE_CALLS.add(1, {"status": status})
            log.info(
                "document_outline_done",
                tool="document_outline",
                status=status,
                duration_ms=int((time.perf_counter() - started) * 1000),
                sections=section_count,
            )

    @tool
    async def delete_document(
        doc_name: str,
        runtime: ToolRuntime[Ctx],
    ) -> str:
        """Delete one document from the calling user's knowledge base.

        Use this when the user explicitly asks to remove a document.

        Args:
            doc_name: The filename of the document to remove.
        """
        try:
            user_id = runtime.context.user_id

            exact_name, document, documents = await asyncio.to_thread(
                _find_document, kb, user_id, doc_name
            )

            if document is None:
                raise _unknown_document(doc_name, documents)

            deleted = await asyncio.to_thread(
                kb.delete_document,
                user_id,
                document["doc_id"],
            )

            if not deleted:
                raise ToolException(
                    f"ERROR[UNKNOWN_DOCUMENT]: '{exact_name}' no longer exists. "
                    "Next step: refresh the knowledge-base document list."
                )

            remaining = await asyncio.to_thread(kb.documents, user_id)

            return (
                f"Deleted '{exact_name}'. "
                f"{len(remaining)} documents left."
            )

        except Exception as exc:
            raise to_tool_exception(exc) from exc

    @tool
    async def update_document(
        doc_name: str,
        source: str,
        runtime: ToolRuntime[Ctx],
    ) -> str:
        """Replace an existing knowledge-base document with a newly uploaded version.

        Use this when the user asks to update or replace a document.
        The new upload is processed before the old version is deleted.

        Args:
            doc_name: The filename of the existing document to replace.
            source: The file_id of the newly uploaded file.
        """
        try:
            user_id = runtime.context.user_id
            session_id = runtime.context.session_id

            exact_name, document, documents = await asyncio.to_thread(
                _find_document, kb, user_id, doc_name
            )

            if document is None:
                raise _unknown_document(doc_name, documents)

            path, _uploaded_filename = files.resolve(
                session_id, source.strip()
            )

            result, existing = await ingest_file(
                kb,
                user_id,
                path,
                exact_name,
                runtime.config,
            )

            if existing:
                return f"'{exact_name}' is already up to date."

            if result is None:
                raise ToolException(
                    "ERROR[INTERNAL_ERROR]: The new document could not be processed. "
                    "Next step: upload the file again and retry."
                )

            deleted = await asyncio.to_thread(
                kb.delete_document,
                user_id,
                document["doc_id"],
            )

            if not deleted:
                raise ToolException(
                    f"ERROR[UNKNOWN_DOCUMENT]: The old version of '{exact_name}' "
                    "could not be found for replacement. "
                    "Next step: refresh the knowledge base and retry."
                )

            return (
                f"Updated '{exact_name}': "
                f"{len(result.sections)} sections, "
                f"{result.n_chunks} chunks."
            )

        except Exception as exc:
            raise to_tool_exception(exc) from exc

    for custom_tool in (
        kb_stats,
        document_outline,
        delete_document,
        update_document,
    ):
        custom_tool.handle_tool_error = True

    return [
        kb_stats,
        document_outline,
        delete_document,
        update_document,
    ]
