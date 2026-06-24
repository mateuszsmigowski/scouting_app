import urllib.parse
import unicodedata
import requests
from bs4 import BeautifulSoup
import streamlit as st


def normalize_name(name: str) -> str:
    """
    Removes accents and special characters from a player's name.
    Transfermarkt's search engine handles normalized strings better.

    :param name: The original player name.
    :type name: str
    :return: The normalized, ASCII-encoded name.
    :rtype: str
    """
    if not isinstance(name, str):
        return ""

    # Normalize Unicode characters to their base ASCII form
    return (
        unicodedata.normalize("NFKD", name)
        .encode("ASCII", "ignore")
        .decode("utf-8")
        .strip()
    )


def _extract_market_value(html_content: bytes) -> tuple[str, str | None, str]:
    """
    Parses HTML content to extract the player's market value.
    Extracting this logic adheres to the Single Responsibility Principle.

    :param html_content: The raw HTML content from the HTTP response.
    :type html_content: bytes
    :return: A tuple containing (status, market_value, message).
    :rtype: tuple[str, str | None, str]
    """
    soup = BeautifulSoup(html_content, "html.parser")

    table = soup.find("table", class_="items")
    if not table:
        return "error", None, "Player not found in TM database."

    tbody = table.find("tbody")
    rows = tbody.find_all("tr") if tbody else []

    if not rows:
        return "error", None, "No search results found."

    first_row = rows[0]
    tds = first_row.find_all("td")
    market_value = None

    # Search backwards for the cell containing the euro symbol
    for td in reversed(tds):
        text = td.text.strip()
        if "€" in text:
            market_value = text
            break

    # Check if the player exists but has no market value (e.g., retired or missing data)
    if not market_value:
        last_cell_text = tds[-1].text.strip()
        if last_cell_text == "-":
            return "warning", None, "No official market value available."
        else:
            market_value = last_cell_text

    return "success", market_value, "Market value found successfully."


# Streamlit decorator: caches the result for a specific player name for 24 hours (86400 seconds)
# show_spinner=False because we will handle UI loading indicators manually in the app
@st.cache_data(ttl=86400, show_spinner=False)
def get_transfermarkt_value(player_name: str) -> dict[str, str | None]:
    """
    Fetches the market value of a player from Transfermarkt.

    :param player_name: The name of the player to search for.
    :type player_name: str
    :return: A standardized dictionary containing 'status', 'value', and 'message'.
    :rtype: dict[str, str | None]
    """
    if not player_name:
        return {
            "status": "error",
            "value": None,
            "message": "Empty player name provided.",
        }

    clean_name = normalize_name(player_name)
    query = urllib.parse.quote(clean_name)
    url = f"https://www.transfermarkt.com/schnellsuche/ergebnis/schnellsuche?query={query}"

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
    }

    try:
        response = requests.get(url, headers=headers, timeout=10)

        # Handle network errors or Cloudflare blocks
        if response.status_code != 200:
            return {
                "status": "error",
                "value": None,
                "message": f"Access blocked (Status {response.status_code}).",
            }

        # Delegate HTML parsing to a specialized function
        status, value, message = _extract_market_value(response.content)

        return {"status": status, "value": value, "message": message}

    except requests.exceptions.Timeout:
        return {
            "status": "error",
            "value": None,
            "message": "Timeout while connecting to TM.",
        }
    except Exception as e:
        return {
            "status": "error",
            "value": None,
            "message": f"Unexpected error: {str(e)[:30]}...",
        }


# ==========================================
# Testing Script (only runs when executing this file directly)
# ==========================================
if __name__ == "__main__":
    test_players = [
        "Robert Lewandowski",
        "Lamine Yamal",
        "João Félix",  # Test non-English letters normalization
        "Gracz Ktory Nie Istnieje 123",
    ]

    print("--- SCRAPER TESTING ---\n")
    for player in test_players:
        print(f"Searching for: {player}...")
        result = get_transfermarkt_value(player)

        if result["status"] == "success":
            print(f"✅ SUCCESS! Market Value: {result['value']}\n")
        elif result["status"] == "warning":
            print(f"⚠️ WARNING! {result['message']}\n")
        else:
            print(f"❌ ERROR! {result['message']}\n")
