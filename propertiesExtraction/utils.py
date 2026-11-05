import argparse
import json
import os
from typing import Any, Dict, List, Optional


def save_data(output_file, assistant_content):
    try:
        with open(output_file, 'w', encoding='utf-8') as out_f:
            out_f.write(assistant_content)
    except Exception as e:
        print(f"Warning: failed to write response file: {e}")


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


def expand_input_paths(paths: List[str]) -> List[str]:
    expanded_paths: List[str] = []

    for input_path in paths:
        if os.path.isfile(input_path):
            expanded_paths.append(input_path)
            continue

        if os.path.isdir(input_path):
            for root, _, file_names in os.walk(input_path):
                for file_name in sorted(file_names):
                    expanded_paths.append(os.path.join(root, file_name))
            continue

        raise ValueError(f"Input path does not exist or is not accessible: {input_path}")

    if paths and not expanded_paths:
        raise ValueError("No files found in the provided --files paths")

    return expanded_paths


def load_properties(path: str) -> List[Dict[str, str]]:
    try:
        with open(path, 'r', encoding='utf-8') as properties_file:
            payload = json.load(properties_file)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Properties file not found: {path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in properties file {path}: {error}") from error

    properties: List[Dict[str, str]] = []

    if isinstance(payload, dict) and "properties" in payload:
        payload = payload["properties"]

    if isinstance(payload, dict):
        for property_type, property_definition in payload.items():
            if not isinstance(property_type, str) or not isinstance(property_definition, str):
                raise ValueError('Property file mapping must be: {"property type": "property description"}')
            properties.append({
                "property_type": property_type.strip(),
                "property_definition": property_definition.strip()
            })
    elif isinstance(payload, list):
        for idx, item in enumerate(payload):
            if not isinstance(item, dict):
                raise ValueError(f"Invalid property entry at index {idx}: expected object")

            property_type = item.get("property_type") or item.get("type") or item.get("name")
            property_definition = item.get("property_definition") or item.get("definition") or item.get("description")

            if not isinstance(property_type, str) or not property_type.strip():
                raise ValueError(f"Invalid property_type at index {idx}")
            if not isinstance(property_definition, str) or not property_definition.strip():
                raise ValueError(f"Invalid property_definition at index {idx}")

            properties.append({
                "property_type": property_type.strip(),
                "property_definition": property_definition.strip()
            })
    else:
        raise ValueError("Unsupported properties JSON format")

    if not properties:
        raise ValueError("No properties found in properties file")

    return properties


def build_messages(base_prompt: str, files: List[str], max_chars: Optional[int]) -> List[dict]:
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


def validate_assistant_json_response(assistant_content: str) -> Dict[str, Any]:
    try:
        parsed = json.loads(assistant_content)
    except json.JSONDecodeError as error:
        return {
            "is_valid": False,
            "error": f"Invalid JSON response: {error}",
            "raw_response": assistant_content
        }

    if not isinstance(parsed, dict):
        return {
            "is_valid": False,
            "error": "Invalid JSON response: top-level JSON must be an object",
            "raw_response": assistant_content
        }

    return {"is_valid": True, "parsed_json": parsed}


def parse_bool_arg(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "y", "on"}:
        return True
    if normalized in {"false", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError("Expected a boolean value: true/false")