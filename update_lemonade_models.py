# -*- coding: utf-8 -*-
# web_scraper_toolkit.py
"""
Web Scraper Toolkit
Created by: Debra Ray
Last Updated: September 26, 2025

A reusable Python class to simplify common web scraping tasks.
This toolkit provides a robust starting point for scraping projects,
handling page requests, header management, and data extraction into
common formats like pandas DataFrames.
"""
import requests
import pandas as pd
from bs4 import BeautifulSoup, Tag
import json
import os
import argparse
import sys
from typing import List, Optional, Dict

class Scraper:
    """
    A general-purpose class to scrape data from a URL.
    It handles fetching content, parsing HTML, and extracting data into
    structured formats.
    """
    def __init__(self, url: str, headers_path: Optional[str] = None):
        """Initializes the Scraper with a target URL and optional headers path.

        Args:
            url (str): The URL of the website to be scraped.
            headers_path (Optional[str], optional): Path to a JSON file
                containing request headers. Defaults to None.
        """
        self.url = url
        self.headers = self._load_headers(path=headers_path)
        self._page_content = None
        print(f"Scraper initialized for URL: {self.url}")

    def _load_headers(self, path: Optional[str]) -> Dict:
        """Loads headers from a JSON file or provides a default.

        Args:
            path (Optional[str]): The file path to a JSON file containing
                request headers.

        Returns:
            Dict: A dictionary of request headers.
        """
        if path:
            try:
                with open(path, 'r') as header_file:
                    return json.load(header_file)
            except FileNotFoundError:
                print(f"Warning: Header file not found at {path}. Using default header.")
            except json.JSONDecodeError:
                print(f"Warning: Could not decode JSON from {path}. Using default header.")
        
        # Return a default header if no path or if file loading fails
        return {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }

    def _get_page_content(self) -> Optional[bytes]:
        """Fetches page content on demand and caches it for future calls.

        Returns:
            Optional[bytes]: The page content as bytes if successful,
            otherwise None.
        """
        if self._page_content is None:
            try:
                print("Fetching page content...")
                response = requests.get(self.url, headers=self.headers)
                response.raise_for_status()
                self._page_content = response.content
                print("Successfully fetched page content.")
            except requests.exceptions.RequestException as e:
                print(f"Error: Failed to fetch URL: {self.url}. Details: {e}")
                return None
        return self._page_content

    def get_soup(self) -> Optional[BeautifulSoup]:
        """Returns a BeautifulSoup object of the page content.

        Uses the 'lxml' parser for performance.

        Returns:
            Optional[BeautifulSoup]: A BeautifulSoup object if parsing is
            successful, otherwise None.
        """
        content = self._get_page_content()
        if content:
            try:
                return BeautifulSoup(content, 'lxml')
            except Exception as e:
                print(f"Error: Failed to create BeautifulSoup object. Details: {e}")
        return None

    def get_all_tables_as_dfs(self) -> List[pd.DataFrame]:
        """Parses all HTML tables on a page into a list of pandas DataFrames.

        This is highly effective for pages with structured `<table>` elements.

        Returns:
            List[pd.DataFrame]: A list of DataFrames, where each DataFrame
            represents an HTML table found on the page. Returns an empty
            list if no tables are found.
        """
        content = self._get_page_content()
        if content:
            try:
                tables = pd.read_html(content)
                return tables
            except ValueError:
                print(f"Info: No HTML tables found at {self.url}.")
                return []
        return []

    def extract_custom_data(self, parent_selector: str, child_selectors: Dict[str, str]) -> List[Dict]:
        """Extracts custom data based on CSS selectors.

        It finds all 'parent' elements and then extracts 'child' elements
        from within each one.

        Args:
            parent_selector (str): The CSS selector for the main container
                elements (e.g., 'div.product-card').
            child_selectors (Dict[str, str]): A dictionary mapping data keys
                to CSS selectors for the child elements (e.g.,
                {'name': 'h2.title', 'price': 'span.price'}).

        Returns:
            List[Dict]: A list of dictionaries, where each dictionary
            represents a scraped item.
        """
        soup = self.get_soup()
        if not soup:
            return []

        extracted_data = []
        parent_elements = soup.select(parent_selector)
        
        if not parent_elements:
            print(f"Info: No elements found with parent selector: '{parent_selector}'")
            return []

        print(f"Found {len(parent_elements)} parent elements. Extracting child data...")
        for parent in parent_elements:
            data_row = {}
            for key, selector in child_selectors.items():
                element = parent.select_one(selector)
                data_row[key] = element.text.strip() if element else None
            extracted_data.append(data_row)
            
        return extracted_data

def run_demos():
    """Runs the built-in example usage demos.

    This function is executed when the script is run without any
    command-line arguments.
    """
    # DEMO 1: Scraping HTML tables from Wikipedia
    print("\n--- DEMO 1: Scraping all HTML tables from a Wikipedia page ---")
    wiki_url = 'https://en.wikipedia.org/wiki/List_of_S%26P_500_companies'
    wiki_scraper = Scraper(wiki_url)
    all_tables = wiki_scraper.get_all_tables_as_dfs()

    if all_tables:
        # Wikipedia pages often have multiple tables; the main one is usually the first or second.
        sp500_table = all_tables[0]
        print("Successfully scraped S&P 500 company table:")
        print(sp500_table.head())
        # You could now save this to CSV: sp500_table.to_csv('sp500_companies.csv')

    print("\n" + "="*50 + "\n")

    # DEMO 2: Scraping custom structured data from a blog
    print("--- DEMO 2: Scraping custom data using CSS selectors ---")
    blog_url = 'https://quotes.toscrape.com/' # A website built for scraping practice
    blog_scraper = Scraper(blog_url)

    # Define the structure of the data we want.
    # We want a list of all quotes on the page.
    parent_selector = 'div.quote'
    child_selectors = {
        'text': 'span.text',
        'author': 'small.author',
        'tags': 'div.tags'
    }

    quotes_data = blog_scraper.extract_custom_data(parent_selector, child_selectors)

    if quotes_data:
        print(f"Successfully scraped {len(quotes_data)} quotes.")
        # Print the first two quotes as an example
        for quote in quotes_data[:2]:
            print(quote)
        
        # You could now save this to a DataFrame and then CSV:
        # quotes_df = pd.DataFrame(quotes_data)
        # quotes_df.to_csv('scraped_quotes.csv')

def main():
    """Parses command-line arguments and runs the scraper in CLI mode.

    This function is executed when the script is run with command-line
    arguments.
    """
    parser = argparse.ArgumentParser(
        description="A versatile web scraping toolkit.",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
-----------------------------------------------------------------------
Usage Examples:

  To run the built-in demos (no arguments needed):
    python web_scraper_toolkit.py

-----------------------------------------------------------------------
"""
    )
    # Core arguments
    parser.add_argument('--url', required=True, help='The URL to scrape.')
    parser.add_argument('--out', default='scraped_data.csv', help='Path for the output CSV file.')
    parser.add_argument('--headers', help='Optional path to a JSON file with custom request headers.')
    parser.add_argument('--mode', choices=['table', 'custom'], required=True, 
                        help="The scraping mode to use:\n"
                             "  'table'  - Scrape structured HTML tables. Requires --index. \n"
                             "  'custom' - Scrape custom data using CSS selectors. Requires --parent and --child. ")

    # Arguments for 'table' mode
    parser.add_argument('--index', type=int, default=0, help="Index of the HTML table to scrape (for 'table' mode).")

    # Arguments for 'custom' mode
    parser.add_argument('--parent', help="CSS selector for the parent/container elements (for 'custom' mode).")
    parser.add_argument('--child', action='append', 
                        help="Child selector in 'key:selector' format. Can be specified multiple times (for 'custom' mode).")

    args = parser.parse_args()

    # Initialize the scraper
    scraper = Scraper(args.url, headers_path=args.headers)
    
    if args.mode == 'table':
        print(f"\n--- Scraping in 'table' mode ---")
        all_tables = scraper.get_all_tables_as_dfs()

        if all_tables:
            if args.index < len(all_tables):
                table_to_save = all_tables[args.index]
                table_to_save.to_csv(args.out, index=False)
                print(f"\nSuccessfully saved table at index {args.index} to '{args.out}'")
            else:
                print(f"Error: Table index {args.index} is out of range. Only {len(all_tables)} tables were found.")
        else:
            print("No tables found to save.")

    elif args.mode == 'custom':
        # Validate that required arguments for custom mode are present
        if not args.parent or not args.child:
            parser.error("--parent and --child are required for 'custom' mode.")
            return

        print(f"\n--- Scraping in 'custom' mode ---")
        try:
            child_selectors = dict(item.split(':', 1) for item in args.child)
        except ValueError:
            print("Error: Invalid format for --child argument. Use 'key:selector'.")
            return

        custom_data = scraper.extract_custom_data(args.parent, child_selectors)
        if custom_data:
            df = pd.DataFrame(custom_data)
            df.to_csv(args.out, index=False)
            print(f"\nSuccessfully saved {len(custom_data)} items to '{args.out}'")
        else:
            print("No data extracted to save.")



def scrape_lemonade_models():
    """Scrape category, model_name, and url_link from the Lemonade Server Models page."""
    url = "https://lemonade-server.ai/docs/server/server_models/"
    scraper = Scraper(url)

    # Step 1: Extract categories
    soup = scraper.get_soup()
    if not soup:
        print("Failed to fetch the webpage.")
        return
    
    model_info = scraper.get_all_tables_as_dfs()
    model_info = model_info.to_dict()

    write_models_to_json(model_info)

def extract_categories(soup):
    categories = []
    for category in soup.select("h3[id]"):
        categories.append({
            "category": category.text.strip(),
            "category_id": category["id"]  # Capture the ID for matching
        })
    return categories

def extract_model_info(soup):
    """
    Extract model information from details elements under H3 categories.

    Structure:
        <h3>Category Name</h3>
        <details>
            <summary>Model Name</summary>
            <table>Key-Value pairs (Checkpoint, Recipe, Labels, Size)</table>
        </details>
        <details>...</details>

    Returns:
        dict: {model_name: {"category": str, "checkpoint": str, "recipe": str,
                           "labels": str, "size_gb": str, "hf_model_path": str}}
    """
    models = {}

    for details in soup.select("details"):
        # Extract model name from summary
        summary = details.select_one("summary")
        if not summary:
            continue
        model_name = summary.text.strip()

        # Find parent category (H3 above this details element)
        parent_category = details.find_previous("h3")
        category = parent_category.text.replace("\ud83d\udd25 ", "").strip() if parent_category else "Unknown"

        # Extract table data (Checkpoint, Recipe, Labels, Size)
        table = details.select_one("table")
        table_data = {}

        if not table:
            continue # Skip if no table found

        rows = table.find_all("tr")
        for row in rows[1:]:  # Skip header row
            cells = row.find_all("td")
            if len(cells) == 2:
                key = cells[0].text.strip()
                value = cells[1].text.strip()
                table_data[key] = value

        # Extract HuggingFace URL link if present
        url_link = details.select_one("a[href*='huggingface.co']")

        models[model_name] = {
            "category": category,
            "hf_model_path": url_link["href"] if url_link else None
        }.update(table_data)

    return models

def write_models_to_json(models):
    """Write scraped model data to JSON file.

    Args:
        models (dict): Dictionary of model information
    """
    output_path = "models/lemonade_models.json"

    # Ensure models directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(models, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    scrape_lemonade_models()

