import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

class MemoryCheckpointer:
    _checkpointer = None

    @staticmethod
    def get_checkpointer():
        """Creates a durable SQLite database checkpointer so thread histories survive server restarts."""
        if MemoryCheckpointer._checkpointer is None:
            # Establishes a permanent file on disk for your chat memory maps
            conn = sqlite3.connect("checkpoints.db", check_same_thread=False)
            MemoryCheckpointer._checkpointer = SqliteSaver(conn)
        return MemoryCheckpointer._checkpointer