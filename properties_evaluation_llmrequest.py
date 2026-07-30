import os
import argparse
import json
from datetime import datetime
import requests
from typing import Any, Dict, List, Optional

from utils import save_data

# api_url = "https://seas.projects.unibz.it/llm-relay/v1/chat/completions"
api_url = "http://10.12.202.52:8080/v1/chat/completions"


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
                raise ValueError("Property file mapping must be: {\"property type\": \"property description\"}")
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


def build_base_prompt(property_type: str, property_definition: str) -> str:
    return (
        f"""
You are a researcher in the field AI-driven Software Engineering and Software Security

Your task is to analyze academic papers to extract specific properties of their datasets. 

For the paper provided below, identify the \"{property_type}\" of the dataset(s).
- Definition of {property_type}: {property_definition}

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


def main():
    parser = argparse.ArgumentParser(description='Send prompt and optional files to LLM relay')
    parser.add_argument('--files', nargs='*', help='Files to attach and include in the prompt', default=[])
    parser.add_argument('--property-type', help='The dataset property type to extract (e.g. Granularity)')
    parser.add_argument('--property-definition', help='Definition of the property to extract')
    parser.add_argument('--properties-file', help='Path to a JSON file with multiple properties and descriptions')
    parser.add_argument('--max-chars', type=int, default=None, help='Optional max chars to include from each file; omit to include entire file')
    parser.add_argument('--token-file', default='token.txt', help='Path to a file containing the API token')
    parser.add_argument('--output-file', default=None, help='File to save LLM response into')
    parser.add_argument('--model', default='qwen/qwen3-next-80b', help='Model to use for the request', choices=['qwen/qwen3-next-80b', 'qwen/qwen3.5-9b', 'gemma-3-4b-it', 'qwen3-1.7b', 'qwen/qwen3.6-35b-a3b', 'google/gemma-4-12b', 'google/gemma-4-31b'])
    parser.add_argument('--check-json', type=parse_bool_arg, default=True, help='Enable/disable JSON integrity checks for LLM responses (default: true). Example: --check-json false')
    args = parser.parse_args()
    try:
        from tqdm import tqdm
    except ImportError:
        parser.error("tqdm is required for progress bars. Install it with: pip install tqdm")

    if args.properties_file:
        try:
            properties = load_properties(args.properties_file)
        except (FileNotFoundError, ValueError) as error:
            parser.error(str(error))
    else:
        if not args.property_type and not args.property_definition:
            parser.error("Provide --properties-file or both --property-type and --property-definition.")
        if not args.property_type or not args.property_definition:
            parser.error("--property-type and --property-definition must be provided together.")
        properties = [{"property_type": args.property_type, "property_definition": args.property_definition}]
    try:
        input_files = expand_input_paths(args.files)
    except ValueError as error:
        parser.error(str(error))

    try:
        token = load_token(args.token_file)
    except FileNotFoundError as error:
        print(error)
        return

    output_file = args.output_file or f"response_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{args.model.replace('/', '_')}.txt"

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }

    aggregated_results: Dict[str, Any] = {}
    single_response_content: Optional[str] = None
    invalid_json_found = False

    with tqdm(input_files, desc="Papers", unit="paper") as papers_bar:
        for file_path in papers_bar:
            file_key = os.path.basename(file_path)
            aggregated_results[file_key] = {}
            papers_bar.set_postfix_str(file_key)

            with tqdm(
                properties,
                desc=f"Properties for {file_key}",
                unit="property",
                leave=False,
                position=1
            ) as properties_bar:
                for property_spec in properties_bar:
                    property_type = property_spec["property_type"]
                    property_definition = property_spec["property_definition"]
                    base_prompt = build_base_prompt(property_type, property_definition)
                    messages = build_messages(base_prompt, [file_path], args.max_chars)
                    data = {
                        "model": args.model,
                        "messages": messages
                    }

                    try:
                        response = requests.post(api_url, headers=headers, json=data)
                        response.raise_for_status()
                    except requests.exceptions.RequestException as error:
                        error_message = f"Request failed for file '{file_key}' and property '{property_type}': {error}"
                        tqdm.write(error_message)
                        aggregated_results[file_key][property_type] = {"error": error_message}
                        continue

                    assistant_content = extract_assistant_content(response.text)
                    single_response_content = assistant_content
                    if args.check_json:
                        validation_result = validate_assistant_json_response(assistant_content)
                        if not validation_result["is_valid"]:
                            invalid_json_found = True
                            tqdm.write(
                                f"Invalid JSON for file '{file_key}' and property '{property_type}': "
                                f"{validation_result['error']}"
                            )
                            aggregated_results[file_key][property_type] = {
                                "error": validation_result["error"],
                                "raw_response": validation_result["raw_response"]
                            }
                            continue

                        aggregated_results[file_key][property_type] = validation_result["parsed_json"]
                    else:
                        aggregated_results[file_key][property_type] = assistant_content

    should_aggregate_output = (
        len(input_files) > 1 or
        args.properties_file is not None or
        len(properties) > 1 or
        invalid_json_found
    )
    if should_aggregate_output:
        save_data(output_file, json.dumps(aggregated_results, ensure_ascii=False, indent=2))
    elif single_response_content is not None:
        save_data(output_file, single_response_content)
    else:
        save_data(output_file, json.dumps(aggregated_results, ensure_ascii=False, indent=2))




if __name__ == '__main__':
    main()