import json
import sqlite3
from datetime import date, datetime
from pathlib import Path

DB_PATH = Path(__file__).parent / "jarvis.db"


def connect():
    if not DB_PATH.exists():   # sqlite3 would silently create an empty database without the tables
        raise FileNotFoundError(f"Database not found: {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row          # access columns by name: row["title"]
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def find_project(conn, name):
    return conn.execute("SELECT * FROM projects WHERE name = ? COLLATE NOCASE", (name,)).fetchone()


def touch_project(conn, project_id):
    conn.execute("UPDATE projects SET updated_at = datetime('now', 'localtime') WHERE id = ?", (project_id,))


# ---------- Context given to the LLM at the start of each conversation ----------

def get_context():
    today = date.today()
    with connect() as conn:
        projects = conn.execute(
            "SELECT * FROM projects WHERE status != 'done' ORDER BY updated_at").fetchall()
        tasks = conn.execute("""
            SELECT t.*, p.name AS project FROM tasks t
            LEFT JOIN projects p ON p.id = t.project_id
            WHERE t.status != 'done'
            ORDER BY t.due_date IS NULL, t.due_date, t.priority""").fetchall()

    lines = [f"Today is {today.strftime('%A %Y-%m-%d')}.", "", "PROJECTS:"]
    for p in projects:
        days = (today - datetime.fromisoformat(p["updated_at"]).date()).days
        stale = " [STALE: untouched > 7 days]" if days > 7 and p["status"] == "active" else ""
        lines.append(f"- {p['name']} ({p['status']}, last update {days} days ago){stale} | "
                     f"goal: {p['goal'] or '-'} | next step: {p['next_step'] or '-'} | "
                     f"blocker: {p['blocker'] or '-'}")
    if not projects:
        lines.append("- (none)")

    lines += ["", "OPEN TASKS:"]
    for t in tasks:
        overdue = " [OVERDUE]" if t["due_date"] and t["due_date"] < today.isoformat() else ""
        lines.append(f"- #{t['id']} {t['title']} | project: {t['project'] or '-'} | "
                     f"due: {t['due_date'] or '-'} | priority: {t['priority']} | {t['status']}{overdue}")
    if not tasks:
        lines.append("- (none)")
    return "\n".join(lines)


# ---------- Tools the LLM can call ----------

def add_task(title, project=None, due_date=None, priority=2):
    if not due_date:
        return "Error: no due date. Ask Cédric for the deadline of this task, then call add_task again."
    try:
        date.fromisoformat(due_date)
    except ValueError:
        return f"Error: due_date must be YYYY-MM-DD, got '{due_date}'. Today is {date.today()}."
    with connect() as conn:
        project_id = None
        if project:
            p = find_project(conn, project)
            if not p:
                names = [r["name"] for r in conn.execute("SELECT name FROM projects")]
                return f"Error: no project named '{project}'. Existing projects: {names}"
            project_id = p["id"]
            touch_project(conn, project_id)
        cur = conn.execute("INSERT INTO tasks (title, project_id, due_date, priority) VALUES (?, ?, ?, ?)",
                           (title, project_id, due_date, priority))
        return f"Task #{cur.lastrowid} created."


def complete_task(task_id):
    with connect() as conn:
        t = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if not t:
            return f"Error: no task #{task_id}."
        conn.execute("UPDATE tasks SET status = 'done', done_at = datetime('now', 'localtime') WHERE id = ?",
                     (task_id,))
        if t["project_id"]:
            touch_project(conn, t["project_id"])
            p = conn.execute("SELECT name, next_step FROM projects WHERE id = ?", (t["project_id"],)).fetchone()
            return (f"Task #{task_id} done. Project '{p['name']}' next step was: '{p['next_step']}'. "
                    "Update it with update_project if needed.")
        return f"Task #{task_id} done."


def add_project(name, goal=None, next_step=None):
    with connect() as conn:
        if find_project(conn, name):
            return f"Error: project '{name}' already exists."
        conn.execute("INSERT INTO projects (name, goal, next_step) VALUES (?, ?, ?)", (name, goal, next_step))
        return f"Project '{name}' created."


def update_project(name, next_step=None, status=None, blocker=None, goal=None):
    with connect() as conn:
        p = find_project(conn, name)
        if not p:
            return f"Error: no project named '{name}'."
        changes = {k: v for k, v in
                   {"next_step": next_step, "status": status, "blocker": blocker, "goal": goal}.items()
                   if v is not None}
        for column, value in changes.items():
            conn.execute(f"UPDATE projects SET {column} = ? WHERE id = ?", (value, p["id"]))
        touch_project(conn, p["id"])
        return f"Project '{p['name']}' updated: {changes}"


TOOL_FUNCTIONS = {f.__name__: f for f in [add_task, complete_task, add_project, update_project]}

TOOLS = [
    {"type": "function", "function": {
        "name": "add_task", "description": "Create a new task.",
        "parameters": {"type": "object", "properties": {
            "title": {"type": "string"},
            "project": {"type": "string", "description": "Exact name of an existing project"},
            "due_date": {"type": "string", "description": "YYYY-MM-DD"},
            "priority": {"type": "integer", "enum": [1, 2, 3], "description": "1 = high, 3 = low"},
        }, "required": ["title", "due_date"]}}},
    {"type": "function", "function": {
        "name": "complete_task", "description": "Mark a task as done, by its #id.",
        "parameters": {"type": "object", "properties": {
            "task_id": {"type": "integer"},
        }, "required": ["task_id"]}}},
    {"type": "function", "function": {
        "name": "add_project", "description": "Create a new project.",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string"}, "goal": {"type": "string"}, "next_step": {"type": "string"},
        }, "required": ["name"]}}},
    {"type": "function", "function": {
        "name": "update_project", "description": "Change a project's next step, status, blocker or goal.",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string"},
            "next_step": {"type": "string"},
            "status": {"type": "string", "enum": ["active", "paused", "done"]},
            "blocker": {"type": "string"},
            "goal": {"type": "string"},
        }, "required": ["name"]}}},
]


def run_tool(name, arguments_json):
    """Run the tool the LLM asked for; always return text (errors included) so the LLM can react."""
    try:
        args = json.loads(arguments_json or "{}")
        return TOOL_FUNCTIONS[name](**args)
    except Exception as e:
        return f"Error running {name}: {e}"


# ---------- Conversation memory ----------

def save_message(role, content):
    with connect() as conn:
        conn.execute("INSERT INTO messages (role, content) VALUES (?, ?)", (role, content))


def load_recent_messages(n=10):
    with connect() as conn:
        rows = conn.execute("SELECT role, content FROM messages ORDER BY id DESC LIMIT ?", (n,)).fetchall()
    messages = [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]
    while messages and messages[0]["role"] != "user":   # always start on a user message
        messages.pop(0)
    return messages