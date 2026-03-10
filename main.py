import os
import json
import logging
import re
from typing import List, Dict, Any, Optional
from datetime import datetime
import requests
from tqdm import tqdm
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# --- Configuration & Environment Variables ---
INPUT_DIR = os.environ.get("INPUT_DIR", "/app/input")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/app/output_wiki")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://host.docker.internal:11434")

MODEL_NAME = "llama3.1"
TEMPERATURE = 0.1
MAX_RETRIES = 3

# Chunking Constants
CHUNK_MAX_TOKENS = 3000
OVERLAP_TOKENS = 500
CHARS_PER_TOKEN = 4

# Files
WIKI_INDEX_FILE = os.path.join(OUTPUT_DIR, "wiki_index.json")
CHECKPOINT_FILE = os.path.join(OUTPUT_DIR, "checkpoint.json")

# Logging setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Prompts ---
WIKI_PAGE_GENERATION_PROMPT = """
You are an expert technical writer and archivist maintaining a structured personal Wiki.
Your task is to take an existing Wiki page (if it exists) and a new chunk of conversational chat logs, and synthesize them into a single, cohesive, updated Markdown page.

Guidelines:
1. Formatting: Use strict, standard Markdown. Use clear headings (##), bullet points for lists, and **bold** text for emphasis on key terms, names, or dates.
2. Tone: Convert casual, unstructured chat conversations into an objective, highly organized reference document. Strip out conversational filler.
3. Synthesis & Merging: Do NOT simply append new chat logs. Intelligently integrate new facts, technical details, or dates into the appropriate existing sections.
4. Structuring Data: Use Markdown tables for comparing items. Use chronological bullet points for travel itineraries or step-by-step hardware setups.

Example Output Format:
# Philippines Deployment & Travel Notes

## Overview
Logistics and technical notes regarding the RPM restoration project and Siemens systems troubleshooting.

## Technical Configuration
* **Hardware Setup:** Raspberry Pi devices (e.g., oscarpi1, oscarpi5) configured with Tailscale for remote network access.
* **Workflow:** Immersed VR utilized for virtual productivity during deployment.

## Key Personnel & Action Items
* **Michael:** Follow up regarding the new Country Manager transition.
* **Matt Klatt:** Coordinate on the upcoming Smuggling Familiarization materials.
"""

# --- Data Structures ---
class Message:
    def __init__(self, sender: str, timestamp_ms: int, text: str):
        self.sender = sender
        self.timestamp_ms = timestamp_ms
        self.timestamp = datetime.fromtimestamp(timestamp_ms / 1000.0).strftime('%Y-%m-%d %H:%M:%S')
        self.text = text

    def __repr__(self):
        return f"[{self.timestamp}] {self.sender}: {self.text}"

    def __str__(self):
        return self.__repr__()

    def estimate_tokens(self) -> int:
        return len(str(self)) // CHARS_PER_TOKEN

# --- Parsing Logic ---
def parse_messenger_files(input_dir: str) -> List[Message]:
    messages = []

    if not os.path.exists(input_dir):
        logger.warning(f"Input directory not found: {input_dir}")
        return messages

    for root, _, files in os.walk(input_dir):
        for file in files:
            if file.endswith('.json') and file.startswith('message_'):
                filepath = os.path.join(root, file)
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        data = json.load(f)

                        if 'messages' not in data:
                            continue

                        for msg in data['messages']:
                            # Filter out system messages (usually don't have sender_name or content)
                            if 'sender_name' in msg and 'content' in msg:
                                # Facebook Messenger JSON often uses latin1 encoding for strings but stores them as UTF-8
                                # This is a common quirk. Let's try to decode properly if needed.
                                try:
                                    sender = msg['sender_name'].encode('latin1').decode('utf-8')
                                except UnicodeEncodeError:
                                    sender = msg['sender_name']

                                try:
                                    content = msg['content'].encode('latin1').decode('utf-8')
                                except UnicodeEncodeError:
                                    content = msg['content']

                                timestamp_ms = msg.get('timestamp_ms', 0)
                                messages.append(Message(sender, timestamp_ms, content))
                except Exception as e:
                    logger.error(f"Error parsing {filepath}: {e}")

    # Sort chronologically
    messages.sort(key=lambda x: x.timestamp_ms)
    logger.info(f"Parsed and sorted {len(messages)} messages.")
    return messages

# --- Chunking Logic ---
def create_chunks(messages: List[Message]) -> List[List[Message]]:
    chunks = []
    current_chunk = []
    current_tokens = 0

    for msg in messages:
        msg_tokens = msg.estimate_tokens()

        if current_tokens + msg_tokens > CHUNK_MAX_TOKENS:
            chunks.append(current_chunk)

            # Calculate Overlap
            overlap_messages = []
            overlap_tokens = 0

            for past_msg in reversed(current_chunk):
                past_msg_tokens = past_msg.estimate_tokens()
                if overlap_tokens + past_msg_tokens > OVERLAP_TOKENS:
                    break
                overlap_messages.insert(0, past_msg)
                overlap_tokens += past_msg_tokens

            current_chunk = overlap_messages
            current_tokens = overlap_tokens

        current_chunk.append(msg)
        current_tokens += msg_tokens

    if current_chunk:
        chunks.append(current_chunk)

    logger.info(f"Created {len(chunks)} chunks.")
    return chunks

# --- Ollama API Integration ---
@retry(
    stop=stop_after_attempt(MAX_RETRIES),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((requests.exceptions.RequestException, ValueError)),
    reraise=True
)
def call_ollama(prompt: str, system_prompt: Optional[str] = None, response_format: Optional[str] = None) -> str:
    url = f"{OLLAMA_BASE_URL}/api/generate"
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": TEMPERATURE,
            "num_predict": 2048,
        }
    }
    if system_prompt:
        payload["system"] = system_prompt
    if response_format == "json":
        payload["format"] = "json"

    try:
        response = requests.post(url, json=payload, timeout=120)
        response.raise_for_status()
        result = response.json()
        return result.get("response", "")
    except requests.exceptions.RequestException as e:
        logger.error(f"Ollama API request failed: {e}")
        raise

# --- State & File Management (Atomic Operations) ---
def load_json(filepath: str, default: Any) -> Any:
    if os.path.exists(filepath):
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        except json.JSONDecodeError:
            logger.error(f"Corrupted JSON file at {filepath}, falling back to default.")
            return default
    return default

def atomic_write_json(filepath: str, data: Any):
    tmp_filepath = filepath + ".tmp"
    with open(tmp_filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_filepath, filepath)

def atomic_write_text(filepath: str, content: str):
    tmp_filepath = filepath + ".tmp"
    with open(tmp_filepath, 'w', encoding='utf-8') as f:
        f.write(content)
    os.replace(tmp_filepath, filepath)

def read_text(filepath: str) -> str:
    if os.path.exists(filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
    return ""

def sanitize_filename(title: str) -> str:
    # Basic sanitize to remove invalid filename chars, keep letters/numbers/spaces/hyphens
    return re.sub(r'[^\w\s-]', '', title).strip().replace(' ', '_') + ".md"

# --- Wiki State & Logic ---
def summarize_chunk(chunk_text: str) -> str:
    prompt = f"Summarize the following chat log chunk in 2-3 sentences. Focus on the main topics, events, and technical details discussed.\n\nChat Log:\n{chunk_text}"
    return call_ollama(prompt, system_prompt="You are an expert summarizer.")

def route_chunk(chunk_summary: str, wiki_index: Dict[str, str]) -> List[str]:
    system_prompt = """
You are a smart routing assistant for a personal Wiki.
Analyze the provided summary of a new chat log chunk and the existing Wiki Index.
Determine which existing pages should be updated with the new information, or if new pages should be created.
Output ONLY valid JSON containing a list of page titles under the key "target_pages".

Example:
{"target_pages": ["Philippines Travel Itinerary", "Raspberry Pi Cluster Setup", "New Project Idea"]}
"""
    prompt = f"Existing Wiki Index:\n{json.dumps(wiki_index, indent=2)}\n\nNew Chat Chunk Summary:\n{chunk_summary}\n\nDecide the target pages for this chunk (return ONLY JSON):"

    response_text = call_ollama(prompt, system_prompt=system_prompt, response_format="json")
    try:
        data = json.loads(response_text)
        return data.get("target_pages", [])
    except json.JSONDecodeError:
        logger.error(f"Failed to parse routing response as JSON: {response_text}")
        return ["Uncategorized Notes"]

def generate_page_content(page_title: str, existing_content: str, chunk_text: str) -> str:
    prompt = f"Page Title: {page_title}\n\nExisting Page Content:\n{existing_content if existing_content else '(No existing content. This is a new page.)'}\n\nNew Chat Log Chunk:\n{chunk_text}\n\nSynthesize the above into an updated Markdown page."
    return call_ollama(prompt, system_prompt=WIKI_PAGE_GENERATION_PROMPT)

def generate_page_summary(page_title: str, page_content: str) -> str:
    prompt = f"Provide a 2-3 sentence summary of the following Wiki page. The summary should describe what the page contains.\n\nPage Title: {page_title}\n\nPage Content:\n{page_content}"
    return call_ollama(prompt, system_prompt="You are an expert summarizer for Wiki pages.")

def generate_index_page(wiki_index: Dict[str, str], output_dir: str):
    content = "# Wiki Index\n\nWelcome to the personal Wiki.\n\n## Pages\n\n"
    for title, summary in wiki_index.items():
        filename = sanitize_filename(title)
        content += f"* **[{title}]({filename})**: {summary}\n"

    index_path = os.path.join(output_dir, "index.md")
    atomic_write_text(index_path, content)
    logger.info(f"Generated index page at {index_path}")

# --- Main Flow ---
def main():
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logger.info("Starting Wiki Generation Process...")

    # 1. Parse & Sort Messages
    messages = parse_messenger_files(INPUT_DIR)
    if not messages:
        logger.info("No messages found. Exiting.")
        return

    # 2. Chunking
    chunks = create_chunks(messages)

    # 3. State Management
    wiki_index = load_json(WIKI_INDEX_FILE, {})
    checkpoint = load_json(CHECKPOINT_FILE, {"last_processed_chunk": -1})
    start_idx = checkpoint.get("last_processed_chunk", -1) + 1

    logger.info(f"Loaded {len(wiki_index)} pages from Wiki index.")
    logger.info(f"Resuming from chunk {start_idx}/{len(chunks)}.")

    # 4. Processing Chunks
    for i in tqdm(range(start_idx, len(chunks)), desc="Processing Chunks", initial=start_idx, total=len(chunks)):
        chunk = chunks[i]
        chunk_text = "\n".join([str(msg) for msg in chunk])

        logger.info(f"Processing Chunk {i} ({len(chunk)} messages, ~{sum(msg.estimate_tokens() for msg in chunk)} tokens)")

        # 4a. Summarize Chunk
        logger.info("Summarizing chunk...")
        chunk_summary = summarize_chunk(chunk_text)

        # 4b. Route Chunk
        logger.info("Routing chunk to pages...")
        target_pages = route_chunk(chunk_summary, wiki_index)

        if not target_pages:
            logger.warning("No target pages generated by router, defaulting to 'Uncategorized Notes'")
            target_pages = ["Uncategorized Notes"]

        logger.info(f"Chunk targets: {target_pages}")

        # 4c. Process Pages
        for page_title in target_pages:
            filename = sanitize_filename(page_title)
            filepath = os.path.join(OUTPUT_DIR, filename)

            existing_content = read_text(filepath)

            # Generate new content
            logger.info(f"Generating content for page: {page_title}...")
            new_content = generate_page_content(page_title, existing_content, chunk_text)

            # Save atomic write
            atomic_write_text(filepath, new_content)

            # Update summary
            logger.info(f"Updating summary for page: {page_title}...")
            new_summary = generate_page_summary(page_title, new_content)

            # Update Wiki Index
            wiki_index[page_title] = new_summary

        # 4d. Save State Atomic
        atomic_write_json(WIKI_INDEX_FILE, wiki_index)

        # 4e. Update Checkpoint Atomic
        checkpoint["last_processed_chunk"] = i
        atomic_write_json(CHECKPOINT_FILE, checkpoint)

        # 4f. Regenerate Index Page
        generate_index_page(wiki_index, OUTPUT_DIR)

    logger.info("Wiki Generation Complete!")

if __name__ == "__main__":
    main()
