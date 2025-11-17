import sys
from tools.tool_03 import fetch_text
from tools.tool_04 import describe_text

def main(url):
    try:
        # Step 1: Fetch text/html content from the URL
        fetched_text = fetch_text(url=url, timeout=10.0)
    except Exception as e:
        print(f"Error in fetch_text: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        # Step 2: Generate a concise description of the fetched text (max 3 sentences)
        text_description = describe_text(text=fetched_text, max_sentences=3)
    except Exception as e:
        print(f"Error in describe_text: {e}", file=sys.stderr)
        sys.exit(1)

    # Output the description
    print(text_description)
    return text_description

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python jarvis.py <url>", file=sys.stderr)
        sys.exit(1)
    url = sys.argv[1]
    main(url)