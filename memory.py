import os
import json
import re
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

CHAT_FOLDER = os.getenv(
    "CHAT_FOLDER",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "chats"),
)
MEMORY_FILE = os.getenv(
    "MEMORY_FILE",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "memories.json"),
)


# Save a chat. path=None means a brand new chat, so we create a file name.
# Returns the path of the chat file
def save_chat(path, messages):
    os.makedirs(CHAT_FOLDER, exist_ok=True)

    if path is None:
        fileName = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
        path = os.path.join(CHAT_FOLDER, f"{fileName}.json")

    first_user_message = next(
        (message for message in messages if message.get("role") == "user"),
        None,
    )
    data = {
        "title": (
            first_user_message.get("content", "")[:40]
            if first_user_message
            else "(untitled)"
        ),
        "updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f"),
        "messages": messages,
    }

    # Write to a temporary file first, then replace the real file in one step
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_path, path)

    return path


# Load one chat. Returns None if the file is missing, broken or not a chat.
def load_chat(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None

    if not isinstance(data, dict) or not isinstance(data.get("messages"), list):
        return None

    return data


# List saved chats, most recently used first.
def list_chats():
    if not os.path.exists(CHAT_FOLDER):
        return []

    chats = []
    for chat_file_name in os.listdir(CHAT_FOLDER):
        if not chat_file_name.endswith(".json"):
            continue

        path = os.path.join(CHAT_FOLDER, chat_file_name)
        try:
            data = load_chat(path)
        except (OSError, json.JSONDecodeError):
            data = None
        if data is None:
            print(f"Skipped unreadable chat file: {chat_file_name}")
            continue

        chats.append(
            {
                "path": path,
                "title": data.get("title", "(untitled)"),
                "updated": data.get("updated", ""),
                "count": len(data["messages"]),
            }
        )

    chats.sort(key=lambda c: c["updated"], reverse=True)
    return chats


def _write_json(path, data):
    """Atomically write JSON data so an interrupted save does not corrupt it."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def list_memories():
    """Return saved user facts in creation order."""
    if not os.path.exists(MEMORY_FILE):
        return []

    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)
    except (OSError, json.JSONDecodeError):
        return []

    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, str) and item.strip()]


def add_memory(fact):
    """Save a fact unless the same fact is already stored."""
    fact = fact.strip()
    if not fact:
        raise ValueError("Memory cannot be empty.")

    memories = list_memories()
    if fact not in memories:
        memories.append(fact)
        _write_json(MEMORY_FILE, memories)
    return memories


def remember_user_message(message):
    """Extract explicit personal facts from a user message and persist them."""
    text = " ".join(message.strip().split())
    if not text:
        return []

    patterns = (
        (r"\b(?:my name is|i am called)\s+([^,.!?]+)", "User's name is {}"),
        (r"\b(?:my city is|i live in|i am from|i'm from)\s+([^,.!?]+)", "User lives in {}"),
        (r"\bmy job is\s+([^,.!?]+)", "User's job is {}"),
        (r"\bi work (?:at|for)\s+([^,.!?]+)", "User works at {}"),
        (r"\bi prefer\s+([^.!?]+)", "User prefers {}"),
    )
    saved = []
    for pattern, template in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if not match:
            continue

        value = re.split(
            r"\s+and\s+(?:(?:my\s+)?(?:name|city|job)\s+is|(?:my|i)\s+)",
            match.group(1),
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        value = value.strip(" .,:;")
        if value:
            fact = template.format(value)
            add_memory(fact)
            saved.append(fact)
    return saved


def remember_chat(messages):
    """Extract explicit personal facts from all user messages in a chat."""
    saved = []
    for message in messages:
        if message.get("role") != "user":
            continue
        saved.extend(remember_user_message(str(message.get("content", ""))))
    return saved


def delete_memory(index):
    """Delete a memory by its zero-based index and return the remaining facts."""
    memories = list_memories()
    if index < 0 or index >= len(memories):
        raise IndexError("Memory number does not exist.")

    memories.pop(index)
    _write_json(MEMORY_FILE, memories)
    return memories


def memory_prompt():
    """Format saved facts for inclusion in the assistant system prompt."""
    memories = list_memories()
    if not memories:
        return ""

    lines = "\n".join(f"- {fact}" for fact in memories)
    return (
        "\n\nUser memory (use only when relevant; do not mention this list unless asked):\n"
        + lines
    )



