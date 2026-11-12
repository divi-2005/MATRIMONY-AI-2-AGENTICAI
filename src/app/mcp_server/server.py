
"""Task 9: authenticated notes and tasks MCP server."""

import json
import os
import sys

from mcp.server.fastmcp import Context, FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from app.mcp_server.taskstore import TaskError, TaskStore
from app.users import UserStore

mcp = FastMCP("tasks", host="0.0.0.0", port=int(os.getenv("MCP_PORT", "9000")))
store = TaskStore()


def current_user_id(ctx: Context) -> str:
    """Resolve the caller from the forwarded bearer token."""
    request = ctx.request_context.request
    authorization = request.headers.get("authorization", "")
    parts = authorization.split()

    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise ToolError(
            "ERROR[UNAUTHENTICATED]: Missing or malformed authentication. "
            "Next step: log in and retry."
        )

    user = UserStore().user_for_token(parts[1])
    if not user:
        raise ToolError(
            "ERROR[UNAUTHENTICATED]: Unknown or expired token. "
            "Next step: log in and retry."
        )

    return user["user_id"]


def run_store(method, *args) -> str:
    try:
        return json.dumps(method(*args))
    except TaskError as error:
        raise ToolError(str(error)) from error


@mcp.tool()
def add_note(title: str, body: str, ctx: Context) -> str:
    """Save a note. Use when the user wants to remember information.
    Args: title is the short note title; body is its content.
    """
    user_id = current_user_id(ctx)
    return run_store(store.add_note, user_id, title, body)


@mcp.tool()
def list_notes(ctx: Context) -> str:
    """List the logged-in user's notes. Use when they want to recall saved notes."""
    user_id = current_user_id(ctx)
    return run_store(store.list_notes, user_id)


@mcp.tool()
def delete_note(note_id: int, ctx: Context) -> str:
    """Delete a saved note. Use when the user asks to remove a note.
    Args: note_id is the ID returned by list_notes.
    """
    user_id = current_user_id(ctx)
    return run_store(store.delete_note, user_id, note_id)


@mcp.tool()
def add_task(title: str, ctx: Context, details: str = "") -> str:
    """Create a task. Use when the user wants to add something to their task list.
    Args: title is the task title; details is an optional description.
    New tasks start as todo.
    """
    user_id = current_user_id(ctx)
    return run_store(store.add_task, user_id, title, details)


@mcp.tool()
def list_tasks(ctx: Context, status: str = "") -> str:
    """List tasks. Use when the user wants to see their tasks.
    Args: status optionally filters by todo, in_progress, or done.
    Leave empty to list all tasks.
    """
    user_id = current_user_id(ctx)
    return run_store(store.list_tasks, user_id, status)


@mcp.tool()
def set_task_status(task_id: int, status: str, ctx: Context) -> str:
    """Update task progress.
    Use when the user wants to change a task's status.
    Args: task_id is the task ID; status is todo, in_progress, or done.
    """
    user_id = current_user_id(ctx)
    return run_store(store.set_task_status, user_id, task_id, status)


@mcp.tool()
def delete_task(task_id: int, ctx: Context) -> str:
    """Delete a task. Use when the user asks to remove a task.
    Args: task_id is the ID returned by list_tasks.
    """
    user_id = current_user_id(ctx)
    return run_store(store.delete_task, user_id, task_id)


@mcp.tool()
def task_summary(ctx: Context) -> str:
    """Summarize tasks by status. Use when the user asks for task progress."""
    user_id = current_user_id(ctx)
    return run_store(store.summary, user_id)


if __name__ == "__main__":
    mcp.run(transport="streamable-http" if "--http" in sys.argv else "stdio")
