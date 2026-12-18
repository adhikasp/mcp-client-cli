from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from mcp import StdioServerParameters, types
import json
import aiosqlite
import uuid

from .const import CACHE_DIR, CACHE_EXPIRY_HOURS

def _cache_path(server: StdioServerParameters) -> Path:
    identity = json.dumps([server.command, server.args, str(server.cwd or Path.cwd())], ensure_ascii=False)
    return CACHE_DIR / f"{sha256(identity.encode()).hexdigest()}.json"


def get_cached_tools(server_param: StdioServerParameters) -> list[types.Tool] | None:
    try:
        cache_data = json.loads(_cache_path(server_param).read_text(encoding="utf-8"))
        cached_time = datetime.fromisoformat(cache_data["cached_at"])
        if datetime.now() - cached_time > timedelta(hours=CACHE_EXPIRY_HOURS):
            return None
        return [types.Tool.model_validate(tool) for tool in cache_data["tools"]]
    except (OSError, ValueError, TypeError, KeyError):
        return None


def save_tools_cache(server_param: StdioServerParameters, tools: list[types.Tool]) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=CACHE_DIR, mode="w", encoding="utf-8", delete=False) as handle:
            pending = Path(handle.name)
            json.dump(
                {"cached_at": datetime.now().isoformat(), "tools": [tool.model_dump(mode="json") for tool in tools]},
                handle,
            )
        try:
            pending.replace(_cache_path(server_param))
        finally:
            pending.unlink(missing_ok=True)
    except OSError:
        pass  # Caching is optional.


class ConversationManager:
    """Manages conversation persistence in SQLite database."""
    
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
    
    async def _init_db(self, db) -> None:
        """Initialize database schema.
        
        Args:
            db: The database connection object.
        """
        await db.execute("""
            CREATE TABLE IF NOT EXISTS last_conversation (
                id INTEGER PRIMARY KEY,
                thread_id TEXT NOT NULL
            )
        """)
        await db.commit()
    
    async def get_last_id(self) -> str:
        """Get the thread ID of the last conversation.
        
        Returns:
            str: The thread ID of the last conversation, or a new UUID if no conversation exists.
        """
        async with aiosqlite.connect(self.db_path) as db:
            await self._init_db(db)
            async with db.execute("SELECT thread_id FROM last_conversation LIMIT 1") as cursor:
                row = await cursor.fetchone()
            return row[0] if row else uuid.uuid4().hex
    
    async def save_id(self, thread_id: str, db = None) -> None:
        """Save thread ID as the last conversation.
        
        Args:
            thread_id (str): The thread ID to save.
            db: The database connection object (optional).
        """
        if db is None:
            async with aiosqlite.connect(self.db_path) as db:
                await self._save_id(db, thread_id)
        else:
            await self._save_id(db, thread_id)
    
    async def _save_id(self, db, thread_id: str) -> None:
        """Internal method to save thread ID.
        
        Args:
            db: The database connection object.
            thread_id (str): The thread ID to save.
        """
        async with db.cursor() as cursor:
            await self._init_db(db)
            await cursor.execute("DELETE FROM last_conversation")
            await cursor.execute(
                "INSERT INTO last_conversation (thread_id) VALUES (?)", 
                (thread_id,)
            )
            await db.commit()