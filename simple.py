# standard library imports
import os

# Third-party imports
from openai import OpenAI
from dotenv import load_dotenv
from types import SimpleNamespace

# Local modules
from tools import TOOLS, run_tool
from Utilities.utilities import log
from memory import (
    add_memory,
    delete_memory,
    list_chats,
    list_memories,
    load_chat,
    memory_prompt,
    remember_chat,
    remember_user_message,
    save_chat,
)



load_dotenv() #by default looks for .env file

client = OpenAI(
    base_url=os.getenv("BASE_URL", "http://127.0.0.1:11434/v1"),
    api_key=os.getenv("API_KEY", "dummy"),
)

SYSTEM_PROMPT = (
    "You are a helpful, humble assistant for Zorvex Technologies employees. "
    "Answer general questions (programming, science, advice) from your own knowledge. "
    "Use web_search with search_type=current for recent or current information, news, sources, and events; use search_type=web for general web results. "
    "Use convert_currency for exchange-rate conversions, and get_current_date or get_current_time for date/time questions. "
    "Use get_city_weather and get_user_city for weather questions. "
    "Use search_knowledge_base ONLY for questions about Zorvex policies, benefits, leave, medical cover, HR, hiring, tech processes, incident reports or travel expenses. "
    "For those company questions, call search_knowledge_base first, answer ONLY from its returned text, and cite the source like (leave_policy.txt #3). "
    "If the returned text does not contain a company answer, say exactly: I could not find this in the knowledge base. "
    "For every other question, answer helpfully from your knowledge or the appropriate live tool; do not search the knowledge base and do not use the knowledge-base fallback. "
    "Keep answers under 100 words."
)
messages = [{"role": "system", "content": SYSTEM_PROMPT + memory_prompt()}]
current_chat_path = None

# Safety limit: the max number of model rounds for ONE user question
MAX_STEPS = 5

def stream_chat(history):
    stream = client.chat.completions.create(
            model=os.getenv("MODEL", "llama3.2:latest"),
            messages=history,
            tools=TOOLS,
            stream=True,
        )

    full_response = ""
    calls = {}
    label_printed = False

    #Streaming started
    try:
        for chunk in stream:
            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta

            #1. Content Streaming : Do we have message (content) from the LLM
            if delta.content:
                if not label_printed:
                    print("🤖 Assistant: ", end="", flush=True)
                    label_printed = True
                print(delta.content, end="", flush=True)
                full_response += delta.content

            #2. Tool Calls
            for tc in (delta.tool_calls or []):
                obj = calls.setdefault(
                    tc.index,
                    SimpleNamespace(id=None, function=SimpleNamespace(name="", arguments="")),
                )
                if tc.id:
                    obj.id = tc.id
                if tc.function and tc.function.name:
                    obj.function.name += tc.function.name
                if tc.function and tc.function.arguments:
                    obj.function.arguments += tc.function.arguments

    except KeyboardInterrupt:
        raise
    
    if label_printed:
        print()  # Move to the next line after the assistant's response

    calls_list = []
    for key in sorted(calls):
        calls_list.append(calls[key])
    
    return full_response, calls_list


def build_tool_calls_payload(tool_calls):
    """
    Converts our collected tool calls into the dict format
    that the API expects inside an assistant message.
    """

    payload = []
    for tool_call in tool_calls:
        tool_call_dict = {
            "id": tool_call.id,
            "type": "function",
            "function": {
                "name": tool_call.function.name,
                "arguments": tool_call.function.arguments,
            },
        }
        payload.append(tool_call_dict)

    return payload


def reset_chat():
    """Start a new conversation while retaining the assistant instructions."""
    global messages, current_chat_path
    messages = [messages[0]]
    current_chat_path = None


def refresh_system_prompt():
    messages[0] = {"role": "system", "content": SYSTEM_PROMPT + memory_prompt()}


def print_chat_list():
    chats = list_chats()
    if not chats:
        print("No saved chats.")
        return

    for index, chat in enumerate(chats, start=1):
        print(f"{index}. {chat['title']} ({chat['updated']}, {chat['count']} messages)")


def print_memories():
    memories = list_memories()
    if not memories:
        print("No saved memories.")
        return

    for index, fact in enumerate(memories, start=1):
        print(f"{index}. {fact}")


def load_chat_entry(chat):
    """Load a listed chat and make it the active conversation."""
    global messages, current_chat_path

    try:
        loaded_chat = load_chat(chat["path"])
    except (OSError, ValueError):
        loaded_chat = None

    if loaded_chat is None:
        print("That chat could not be loaded.")
        return False

    messages = loaded_chat["messages"]
    current_chat_path = chat["path"]
    remember_chat(messages)
    refresh_system_prompt()
    print(f"Loaded: {loaded_chat.get('title', '(untitled)')}")
    return True


def choose_starting_chat():
    """Ask whether to start a new chat or resume a saved conversation."""
    chats = list_chats()
    if not chats:
        print("No saved chats found. Starting a new chat.")
        return True

    print("\nStart a conversation:")
    print("1. Start a new chat")
    print("2. Resume the latest chat")
    print("3. Choose a saved chat")
    print("4. Exit")

    while True:
        choice = input("Choose an option (1-4): ").strip()
        if choice == "1":
            reset_chat()
            return True
        if choice == "2":
            return load_chat_entry(chats[0])
        if choice == "3":
            print_chat_list()
            selection = input("Enter chat number: ").strip()
            if selection.isdigit() and 1 <= int(selection) <= len(chats):
                return load_chat_entry(chats[int(selection) - 1])
            print("That chat number does not exist.")
            continue
        if choice == "4":
            return False
        print("Please choose 1, 2, 3, or 4.")


def handle_command(user_input):
    """Handle a local chat command and return whether the main loop should continue."""
    global messages, current_chat_path

    parts = user_input.strip().split(maxsplit=1)
    command = parts[0].lower()

    if command == "/help":
        print(
            "Commands: /new, /list, /history, /load <number>, /save, "
            "/remember <fact>, /memories, /forget <number>, /help"
        )
    elif command == "/new":
        if any(message.get("role") == "user" for message in messages):
            current_chat_path = save_chat(current_chat_path, messages)
        reset_chat()
        print("Started a new chat.")
    elif command in {"/list", "/history"}:
        print_chat_list()
    elif command == "/save":
        if not any(message.get("role") == "user" for message in messages):
            print("There is no conversation to save.")
        else:
            current_chat_path = save_chat(current_chat_path, messages)
            print(f"Chat saved: {current_chat_path}")
    elif command == "/load":
        if len(parts) != 2 or not parts[1].isdigit():
            print("Usage: /load <number>")
        else:
            chats = list_chats()
            chat_index = int(parts[1]) - 1
            if chat_index < 0 or chat_index >= len(chats):
                print("That chat number does not exist.")
            else:
                load_chat_entry(chats[chat_index])
    elif command == "/remember":
        if len(parts) != 2 or not parts[1].strip():
            print("Usage: /remember <fact>")
        else:
            add_memory(parts[1])
            refresh_system_prompt()
            print("Memory saved.")
    elif command == "/memories":
        print_memories()
    elif command == "/forget":
        if len(parts) != 2 or not parts[1].isdigit():
            print("Usage: /forget <number>")
        else:
            try:
                delete_memory(int(parts[1]) - 1)
            except IndexError:
                print("That memory number does not exist.")
            else:
                refresh_system_prompt()
                print("Memory deleted.")
    else:
        return False

    return True

def main():
    global current_chat_path, messages

    try:
        if not choose_starting_chat():
            print("Goodbye!")
            return

        # Chat loop starts from here
        while True:

            user_input = input("\nPro: ")

            if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
                break
            if user_input.startswith("/"):
                handle_command(user_input)
                continue

            messages.append(
                {
                    "role": "user",
                    "content": user_input
                }
            )
            if remember_user_message(user_input):
                refresh_system_prompt()

            # Chained Tool Calling
            for step in range(MAX_STEPS):
                full_response, tool_calls = stream_chat(messages)

                if not tool_calls:
                    break

                log(f"Step {step + 1}: model requested {len(tool_calls)} tool calls")

                messages.append({
                    "role": "assistant",
                    "content": full_response,
                    "tool_calls": build_tool_calls_payload(tool_calls)
                })

                for tool_call in tool_calls:
                    result = run_tool(tool_call)
                    messages.append({
                        "role": "tool",
                        "tool_call_id" : tool_call.id,
                        "content" : str(result),
                    })

            else:
                # Ran out of steps: The model never gave the final answer
                fallback = "Sorry, I could not finish this within the step limit."
                messages.append({
                    "role": "assistant",
                    "content": fallback
                })
                print("🤖 Assistant: " + fallback)
                continue

            messages.append({
                "role": "assistant",
                "content": full_response
            })
            current_chat_path = save_chat(current_chat_path, messages)
    except (KeyboardInterrupt, EOFError):
        if any(message.get("role") == "user" for message in messages):
            current_chat_path = save_chat(current_chat_path, messages)
        print("\nStopped by user. Exiting safely.")


if __name__ == "__main__":
    main()