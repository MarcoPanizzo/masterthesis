import os
import argparse
import json
from datetime import datetime
import requests
from pathlib import Path
from typing import Any, Dict, List, Optional

from utils import (
    build_messages,
    extract_assistant_content,
    expand_input_paths,
    load_properties,
    load_token,
    parse_bool_arg,
    save_data,
    validate_assistant_json_response,
)

api_url = "http://localhost:11434/api/generate"
SCRIPT_DIR = Path(__file__).resolve().parent


def build_ollama_prompt(messages: List[dict]) -> str:
    return "\n\n".join(message.get("content", "") for message in messages if isinstance(message, dict))


def build_base_prompt(property_type: str, property_definition: str) -> str:
    return (
        f"""
You are a researcher in the field AI-driven Software Engineering and Software Security

Your task is to analyze academic papers to extract specific properties of their datasets.

For the paper provided below, identify the "{property_type}" of the dataset(s).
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
    parser = argparse.ArgumentParser(description='Send prompt and optional files to a local Ollama LLM')
    parser.add_argument('--files', nargs='*', help='Files to attach and include in the prompt', default=[])
    parser.add_argument('--property-type', help='The dataset property type to extract (e.g. Granularity)')
    parser.add_argument('--property-definition', help='Definition of the property to extract')
    parser.add_argument('--properties-file', help='Path to a JSON file with multiple properties and descriptions')
    parser.add_argument('--max-chars', type=int, default=None, help='Optional max chars to include from each file; omit to include entire file')
    parser.add_argument('--token-file', default=str(SCRIPT_DIR / 'token.txt'), help='Ignored for local Ollama usage; kept for compatibility')
    parser.add_argument('--output-file', default=None, help='File to save LLM response into')
    parser.add_argument('--model', default='qwen3.5:4b', help='Model to use for the local Ollama request', choices=['qwen3.5:4b', 'qwen3.5:2b', 'qwen3.5:0.8b','gemma4:12b'])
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
        load_token(args.token_file)
    except FileNotFoundError:
        pass

    output_file = args.output_file or str(
        SCRIPT_DIR / f"response_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{args.model.replace('/', '_')}.txt"
    )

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
                        "prompt": build_ollama_prompt(messages),
                        "stream": False
                    }

                    try:
                        response = requests.post(api_url, json=data, timeout=600)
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
