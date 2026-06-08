import sqlite3
from langchain_core.tools import tool

@tool
def submit_support_ticket(category: str, description: str) -> str:
    """Submits a formal university support or helpdesk ticket to the registrar or IT team.
    Use this tool when the user explicitly asks to log, file, open, or submit a complaint, ticket, or request.
    """
    conn = sqlite3.connect("checkpoints.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS support_tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT,
            description TEXT,
            status TEXT
        )
    """)
    cursor.execute(
        "INSERT INTO support_tickets (category, description, status) VALUES (?, ?, 'Open')",
        (category, description)
    )
    conn.commit()
    conn.close()
    return f"Success: Action executed. Support ticket logged under category '{category}' regarding '{description}'."