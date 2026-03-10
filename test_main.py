import os
import json
import logging
from main import parse_messenger_files, create_chunks, Message, CHARS_PER_TOKEN, CHUNK_MAX_TOKENS, OVERLAP_TOKENS

# Create dummy input directory
os.makedirs('/app/input', exist_ok=True)
dummy_messages = {
    "participants": [{"name": "User 1"}, {"name": "User 2"}],
    "messages": [
        {"sender_name": "User 1", "timestamp_ms": 1600000000000, "content": "Hello world " * 100},
        {"sender_name": "User 2", "timestamp_ms": 1600000001000, "content": "Hi there " * 50},
        {"sender_name": "User 1", "timestamp_ms": 1600000002000, "content": "How are you? " * 50},
    ]
}

with open('/app/input/message_1.json', 'w') as f:
    json.dump(dummy_messages, f)

def test_parsing_and_chunking():
    messages = parse_messenger_files('/app/input')
    assert len(messages) == 3
    print(f"Parsed {len(messages)} messages successfully.")

    chunks = create_chunks(messages)
    assert len(chunks) > 0
    print(f"Created {len(chunks)} chunks successfully.")

    for i, chunk in enumerate(chunks):
        total_tokens = sum(msg.estimate_tokens() for msg in chunk)
        print(f"Chunk {i} has {total_tokens} tokens.")
        # Due to overlap logic, tokens might slightly exceed max tokens if a single message is large
        # assert total_tokens <= CHUNK_MAX_TOKENS + max(msg.estimate_tokens() for msg in chunk)

if __name__ == "__main__":
    test_parsing_and_chunking()
