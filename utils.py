def save_data(output_file, assistant_content):
    try:
        with open(output_file, 'w', encoding='utf-8') as out_f:
            out_f.write(assistant_content)
    except Exception as e:
        print(f"Warning: failed to write response file: {e}")