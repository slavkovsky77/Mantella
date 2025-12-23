"""
Wiki Fetcher - Loads pre-generated wiki summaries for characters.

The .txt files are generated offline by generate_wiki_summaries.py from Fandom XML exports.
"""
import logging
from pathlib import Path
from typing import Optional


class WikiFetcher:
    """Loads pre-generated wiki summaries for characters."""
    
    WIKI_DIR = Path("data/Fallout4/wiki")
    
    def __init__(self, cache_folder: str = None, config=None):
        pass
    
    def set_llm_client(self, llm_client):
        pass
    
    def get_character_wiki(self, bio_url: str, character_name: str) -> Optional[str]:
        """Load pre-generated wiki summary for a character."""
        if not bio_url or not bio_url.strip():
            return None
        
        page_name = self._get_page_name(bio_url)
        if not page_name:
            return None
        
        wiki_path = self.WIKI_DIR / f"{page_name}.txt"
        
        if not wiki_path.exists():
            logging.debug(f"[WIKI] No file for {character_name or page_name}")
            return None
        
        try:
            content = wiki_path.read_text(encoding='utf-8')
            logging.info(f"[WIKI] Loaded {character_name or page_name} ({len(content)} chars)")
            return content
        except Exception as e:
            logging.warning(f"[WIKI] Failed to load {page_name}: {e}")
            return None
    
    def _get_page_name(self, bio_url: str) -> Optional[str]:
        """Extract page name from bio_url."""
        if not bio_url:
            return None
        
        if bio_url.startswith('/wiki/'):
            name = bio_url[6:]
        elif '/wiki/' in bio_url:
            name = bio_url.split('/wiki/')[-1]
        else:
            name = bio_url
        
        return name.replace(' ', '_')
