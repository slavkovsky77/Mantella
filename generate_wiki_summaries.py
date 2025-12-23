"""
Generate wiki summaries from Fandom XML export.

1. Export pages from https://fallout.fandom.com/wiki/Special:Export
2. Save XML to data/Fallout4/wiki/
3. Run this script to generate .txt summaries for each character

The generated .txt files will be loaded by wiki_fetcher.py at runtime.
"""
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

# Config
WIKI_DIR = Path("data/Fallout4/wiki")
OUTPUT_DIR = WIKI_DIR  # Same folder, .txt files alongside .xml


def parse_xml_export(xml_path: Path) -> dict[str, str]:
    """Parse MediaWiki XML export and return {page_title: wikitext}"""
    pages = {}
    
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    # Handle namespace
    ns = {'mw': 'http://www.mediawiki.org/xml/export-0.11/'}
    
    for page in root.findall('.//mw:page', ns):
        title_elem = page.find('mw:title', ns)
        text_elem = page.find('.//mw:text', ns)
        
        if title_elem is not None and text_elem is not None and text_elem.text:
            title = title_elem.text
            wikitext = text_elem.text
            pages[title] = wikitext
            print(f"  Found: {title} ({len(wikitext)} chars)")
    
    return pages


def clean_wikitext(wikitext: str) -> str:
    """Remove wiki markup, keep readable text."""
    text = wikitext
    
    # Remove infobox and templates at start
    text = re.sub(r'\{\{Infobox.*?\}\}\s*', '', text, flags=re.DOTALL)
    text = re.sub(r'\{\{Quotation\|.*?\}\}\s*', '', text, flags=re.DOTALL)
    
    # Remove categories
    text = re.sub(r'\[\[Category:.*?\]\]', '', text)
    
    # Remove language links
    text = re.sub(r'\[\[(de|es|fr|hu|pt|ru|uk|zh):.*?\]\]', '', text)
    
    # Convert wiki links [[Page|text]] -> text, [[Page]] -> Page
    text = re.sub(r'\[\[([^|\]]+)\|([^\]]+)\]\]', r'\2', text)
    text = re.sub(r'\[\[([^\]]+)\]\]', r'\1', text)
    
    # Remove refs
    text = re.sub(r'<ref[^>]*>.*?</ref>', '', text, flags=re.DOTALL)
    text = re.sub(r'<ref[^/]*/?>', '', text)
    
    # Remove templates like {{Icon|dead}}, {{tooltip|...|...}}
    text = re.sub(r'\{\{Icon\|[^}]+\}\}', '', text)
    text = re.sub(r'\{\{[Tt]ooltip\|([^|]+)\|[^}]+\}\}', r'\1', text)
    text = re.sub(r'\{\{Cut\}\}', '[cut content]', text)
    text = re.sub(r'\{\{[Ii]n\|[^}]+\}\}', '', text)
    text = re.sub(r'\{\{ID\|[^}]+\}\}', '', text)
    
    # Remove remaining templates
    text = re.sub(r'\{\{[^}]+\}\}', '', text)
    
    # Convert headers
    text = re.sub(r'====([^=]+)====', r'\n\1:', text)
    text = re.sub(r'===([^=]+)===', r'\n\1:', text)
    text = re.sub(r'==([^=]+)==', r'\n## \1\n', text)
    
    # Remove HTML tags
    text = re.sub(r'<br\s*/?>', '\n', text)
    text = re.sub(r'<[^>]+>', '', text)
    
    # Clean up whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' +', ' ', text)
    text = text.strip()
    
    return text


def extract_with_llm(wikitext: str, character_name: str, client, model: str) -> str:
    """Use LLM to extract structured character info."""
    # Clean the wikitext first
    cleaned = clean_wikitext(wikitext)
    
    # No truncation - Gemini can handle massive context
    
    prompt = f"""Extract character info from this Fallout 4 wiki page for "{character_name}".


Return in this exact format (no bullet points, no dashes, no quotes):

<wiki>
<overview>
One paragraph: who they are, their role, location.
</overview>

<background>
One paragraph covering their history, family, occupation, and any significant events. Keep it focused on what matters for roleplaying conversations.
</background>

<personality>
One paragraph describing their demeanor, emotional state, quirks, and how they treat others.
</personality>

<relationships>
Sometimes there is a section about relationships or companion reactions which lists relationships.
List key relationships, one per line in format "Name: relationship description"
</relationships>

<dialogue>
Example characteristic lines showing how they speak.
Just the raw dialogue text.
</dialogue>
</wiki>

Keep the total output under 4000 characters. Be concise but include the essential details.
No dashes or bullets. Just Name: description

Wiki text:
{cleaned}"""

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=32000,
    )
    
    result = response.choices[0].message.content
    
    if not result:
        return None
    
    # Extract wiki tags - handle any whitespace/encoding
    match = re.search(r'<wiki>.*</wiki>', result, re.DOTALL)
    if match:
        return postprocess_wiki(match.group(0))
    
    # If no closing tag, try to get from start
    if '<wiki>' in result:
        start = result.find('<wiki>')
        return postprocess_wiki(result[start:])
    
    return None


def postprocess_wiki(content: str) -> str:
    """Clean up wiki content - remove quotes, dashes, etc."""
    lines = content.split('\n')
    cleaned = []
    
    for line in lines:
        # Remove leading dashes/bullets
        line = re.sub(r'^[\s]*[-•]\s*', '', line)
        # Remove quotation marks
        line = line.replace('"', '').replace('"', '').replace('"', '')
        line = line.replace("'", "'").replace("'", "'")
        cleaned.append(line)
    
    return '\n'.join(cleaned)


def main():
    print("=" * 60)
    print("Wiki Summary Generator")
    print("=" * 60)
    
    # Find XML files
    xml_files = list(WIKI_DIR.glob("*.xml"))
    if not xml_files:
        print(f"No XML files found in {WIKI_DIR}")
        print("Export pages from https://fallout.fandom.com/wiki/Special:Export")
        return
    
    print(f"Found {len(xml_files)} XML file(s)")
    
    # Parse all XML files
    all_pages = {}
    for xml_path in xml_files:
        print(f"\nParsing {xml_path.name}...")
        pages = parse_xml_export(xml_path)
        all_pages.update(pages)
    
    print(f"\nTotal pages: {len(all_pages)}")
    
    # Check which ones need processing
    to_process = []
    for title in all_pages:
        safe_name = title.replace(' ', '_').replace('/', '_').replace(':', '_')
        output_path = OUTPUT_DIR / f"{safe_name}.txt"
        if not output_path.exists():
            to_process.append((title, safe_name, output_path))
    
    print(f"Already processed: {len(all_pages) - len(to_process)}")
    print(f"Need to process: {len(to_process)}")
    
    if not to_process:
        print("\nAll pages already processed!")
        return
    
    # Initialize LLM
    print("\nInitializing LLM...")
    client = None
    try:
        from openai import OpenAI
        
        # Try to get API key from Mantella's key file
        api_key = None
        key_file = Path("GPT_SECRET_KEY.txt")
        if key_file.exists():
            api_key = key_file.read_text().strip()
            print(f"Using API key from {key_file}")
        
        if api_key:
            # Check if it's OpenRouter key
            if api_key.startswith("sk-or-"):
                client = OpenAI(
                    api_key=api_key,
                    base_url="https://openrouter.ai/api/v1"
                )
                model = "google/gemini-2.5-pro"  # Best Gemini
                print(f"Using OpenRouter with model: {model}")
            else:
                client = OpenAI(api_key=api_key)
                print(f"Using OpenAI with model: {model}")
        else:
            print("No API key found. Create GPT_SECRET_KEY.txt")
            
    except ImportError:
        print("OpenAI not installed. Run: pip install openai")
    except Exception as e:
        print(f"Failed to initialize LLM: {e}")
    
    if not client:
        print("\nFalling back to cleaned wikitext only (no LLM extraction)...")
    
    # Process each page
    success = 0
    failed = 0
    
    for title, safe_name, output_path in to_process:
        print(f"\nProcessing: {title}...", end=" ")
        
        wikitext = all_pages[title]
        
        if client:
            try:
                result = extract_with_llm(wikitext, title, client, model)
                if result:
                    output_path.write_text(result, encoding='utf-8')
                    print(f"OK ({len(result)} chars)")
                    success += 1
                else:
                    print("LLM returned empty")
                    failed += 1
            except Exception as e:
                print(f"Error: {e}")
                failed += 1
            
            # Rate limit
            time.sleep(1)
        else:
            # Just save cleaned wikitext
            cleaned = clean_wikitext(wikitext)
            output_path.write_text(cleaned, encoding='utf-8')
            print(f"OK (cleaned text, {len(cleaned)} chars)")
            success += 1
    
    print("\n" + "=" * 60)
    print(f"Done! Success: {success}, Failed: {failed}")
    print(f"Output: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()

