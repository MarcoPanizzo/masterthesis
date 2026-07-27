import os
import argparse
import json
from datetime import datetime
import requests
from typing import List, Optional

api_url = "https://seas.projects.unibz.it/llm-relay/v1/chat/completions"


def load_token(token_file: str = "token.txt") -> str:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    token_path = token_file if os.path.isabs(token_file) else os.path.join(script_dir, token_file)

    try:
        with open(token_path, 'r', encoding='utf-8') as token_handle:
            return token_handle.read().strip()
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Token file not found: {token_path}") from error


def read_file_truncate(path: str, max_chars: Optional[int]) -> str:
    try:
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            content = f.read()
            if max_chars is not None and len(content) > max_chars:
                return content[:max_chars] + '\n\n[TRUNCATED]'
            return content
    except Exception as e:
        return f"[Error reading {path}: {e}]"


def build_messages(base_prompt: str, files: List[str], max_chars: int) -> List[dict]:
    msgs = [{"role": "user", "content": base_prompt}]
    if not files:
        return msgs

    attach_intro = "\n\nAttached files follow. Analyze each paper and extract the requested property from the dataset descriptions.\n"
    msgs[0]["content"] += attach_intro

    for path in files:
        name = os.path.basename(path)
        content = read_file_truncate(path, max_chars)
        file_msg = f"=== BEGIN FILE: {name} ===\n{content}\n=== END FILE: {name} ===\n"
        msgs.append({"role": "user", "content": file_msg})

    return msgs


def extract_assistant_content(response_text: str) -> str:
    try:
        payload = json.loads(response_text)
        return payload["choices"][0]["message"]["content"]
    except (json.JSONDecodeError, KeyError, IndexError, TypeError):
        return response_text


def main():
    parser = argparse.ArgumentParser(description='Send prompt and optional files to LLM relay')
    parser.add_argument('--files', nargs='*', help='Files to attach and include in the prompt', default=[])
    parser.add_argument('--property-type', required=True, help='The dataset property type to extract (e.g. Granularity)')
    parser.add_argument('--property-definition', required=True, help='Definition of the property to extract')
    parser.add_argument('--max-chars', type=int, default=None, help='Optional max chars to include from each file; omit to include entire file')
    parser.add_argument('--token-file', default='token.txt', help='Path to a file containing the API token')
    parser.add_argument('--output-file', default=None, help='File to save LLM response into')
    args = parser.parse_args()

    base_prompt = (
        f"""
You are a researcher in the field AI-driven Software Engineering and Software Security

Your task is to analyze academic papers to extract specific properties of their datasets. 

For the paper provided below, identify the \"{args.property_type}\" of the dataset(s).
- Definition of {args.property_type}: {args.property_definition}

Rules for extraction:
1. If a paper introduces or uses multiple datasets, list each dataset separately in its own JSON object.
2. If a property has multiple applicable values, list all that apply and store them as an array of strings (e.g., ["property 1", "property 2"]). If only a single value applies, still return it inside an array with one element (e.g., ["property 1"])
3. If the paper does not explicitly state the information, infer it based on the description of the data and note it as "(Inferred)".
4. Return only a JSON file without including any conversational text, introductions, explanations, or markdown code block wrappers outside of raw JSON.

This is the template of the JSON to output, everything in all caps is a placeholder:
{{
"PROPERTY TYPE": ["PROPERTY MEASUREMENT 1", "PROPERTY MEASUREMENT 2"],
"extracted_from_sentence": ["SENTENCE 1", "SENTENCE 2", "SENTENCE 3"]
}}

Here is a JSON example output
{{
"granularity": ["file-level"],
"extracted_from_sentence": ["The dataset contains different files"]
}}

---
Paper text here
        """
    )

    messages = build_messages(base_prompt, args.files, args.max_chars)

    try:
        token = load_token(args.token_file)
    except FileNotFoundError as error:
        print(error)
        return

    output_file = args.output_file or f"qwen_response_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }

    data = {
        "model": "qwen/qwen3-next-80b",
        # "model": "qwen/qwen3.5-9b",
        # "model": "gemma-3-4b-it",
        # "model": "qwen3-1.7b",
        # "model": "",
        "messages": messages
    }

    try:
        response = requests.post(api_url, headers=headers, json=data)
        response.raise_for_status()
        response_text = response.text
        assistant_content = extract_assistant_content(response_text)
        print(assistant_content)

        try:
            with open(output_file, 'w', encoding='utf-8') as out_f:
                out_f.write(assistant_content)
        except Exception as e:
            print(f"Warning: failed to write response file: {e}")

    except requests.exceptions.RequestException as e:
        print(f"Request failed: {e}")


if __name__ == '__main__':
    main()