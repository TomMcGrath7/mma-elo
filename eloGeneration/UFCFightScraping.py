"""Scrape completed UFC events and fight details from UFCStats."""

from pathlib import Path
import time
import warnings

from bs4 import BeautifulSoup
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

BASE_URL = "http://ufcstats.com/statistics/events/completed?page="
DEFAULT_TIMEOUT = 15
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_FACTOR = 1.0
DEFAULT_MAX_PAGES = 200
RETRY_STATUS_FORCELIST = (429, 500, 502, 503, 504)
MIN_FIGHT_COLUMNS = 10


def normalize_text(text):
    """Collapse internal whitespace/newlines and trim ends."""
    if text is None:
        return ""
    return " ".join(str(text).split())


def normalize_result(text):
    """Normalize fight result cells, collapsing repeated tokens like 'draw\\n\\n\\ndraw'."""
    normalized = normalize_text(text).lower()
    if not normalized:
        return ""
    tokens = normalized.split()
    if len(set(tokens)) == 1:
        return tokens[0]
    return " ".join(tokens)


def create_session(
    max_retries=DEFAULT_MAX_RETRIES,
    backoff_factor=DEFAULT_BACKOFF_FACTOR,
    status_forcelist=RETRY_STATUS_FORCELIST,
):
    """Create a requests Session configured with retry and exponential backoff."""
    retry = Retry(
        total=max_retries,
        connect=max_retries,
        read=max_retries,
        status=max_retries,
        backoff_factor=backoff_factor,
        status_forcelist=status_forcelist,
        allowed_methods=("GET", "HEAD"),
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session = requests.Session()
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def fetch_soup(url, session=None, timeout=DEFAULT_TIMEOUT):
    """Fetch a URL with explicit timeout and HTTP status checking, returning BeautifulSoup."""
    client = session if session is not None else requests
    response = client.get(url, timeout=timeout)
    response.raise_for_status()
    return BeautifulSoup(response.content, "html.parser")


def get_page_html(page_number, session=None, timeout=DEFAULT_TIMEOUT, base_url=BASE_URL):
    """Fetch one completed-events listing page."""
    return fetch_soup(f"{base_url}{page_number}", session=session, timeout=timeout)


def parse_event_list(soup):
    """Extract event metadata from a completed-events listing page."""
    event_list = soup.find_all("a", class_="b-link b-link_style_black")
    event_dates = soup.find_all("span", class_="b-statistics__date")

    events = []
    for event, date in zip(event_list, event_dates):
        event_url = event.get("href")
        if not event_url:
            continue
        events.append(
            {
                "event_name": normalize_text(event.get_text()),
                "event_url": event_url,
                "event_date": normalize_text(date.get_text()),
            }
        )
    return events


def parse_fight_row(fight_row, event_name, event_date):
    """Parse a single UFCStats fight table row, returning None for malformed/short rows."""
    fight_data = fight_row.find_all("td")
    if len(fight_data) < MIN_FIGHT_COLUMNS:
        return None

    fighter_tags = fight_data[1].find_all("p")
    if len(fighter_tags) < 2:
        return None

    return {
        "event": normalize_text(event_name),
        "event_date": normalize_text(event_date),
        "fighter_1": normalize_text(fighter_tags[0].get_text()),
        "fighter_2": normalize_text(fighter_tags[1].get_text()),
        "result": normalize_result(fight_data[0].get_text()),
        "method": normalize_text(fight_data[7].get_text()),
        "round": normalize_text(fight_data[8].get_text()),
        "time": normalize_text(fight_data[9].get_text()),
        "weight_class": normalize_text(fight_data[6].get_text()) or "Unknown",
    }


def scrape_events(
    session,
    max_pages=DEFAULT_MAX_PAGES,
    timeout=DEFAULT_TIMEOUT,
    delay_seconds=1.0,
    base_url=BASE_URL,
):
    """Scrape all completed UFC event listing pages with pagination safety guards."""
    all_events = []
    seen_urls = set()

    for page_number in range(1, max_pages + 1):
        soup = get_page_html(page_number, session=session, timeout=timeout, base_url=base_url)
        page_events = parse_event_list(soup)
        if not page_events:
            break

        new_events = [event for event in page_events if event["event_url"] not in seen_urls]
        if not new_events:
            break

        for event in new_events:
            seen_urls.add(event["event_url"])
        all_events.extend(new_events)

        if delay_seconds > 0:
            time.sleep(delay_seconds)

    return all_events


def scrape_fights_for_event(event_row, session, timeout=DEFAULT_TIMEOUT):
    """Scrape and parse all fight rows from a single event page."""
    event_soup = fetch_soup(event_row["event_url"], session=session, timeout=timeout)
    fight_table = event_soup.find("tbody")
    if not fight_table:
        return []

    fights = []
    for fight_row in fight_table.find_all("tr"):
        parsed = parse_fight_row(fight_row, event_row["event_name"], event_row["event_date"])
        if parsed is not None:
            fights.append(parsed)
    return fights


def main(
    output_path=None,
    timeout=DEFAULT_TIMEOUT,
    max_retries=DEFAULT_MAX_RETRIES,
    backoff_factor=DEFAULT_BACKOFF_FACTOR,
    max_pages=DEFAULT_MAX_PAGES,
    delay_seconds=1.0,
):
    csv_path = (
        Path(output_path)
        if output_path is not None
        else Path(__file__).resolve().parent / "ufcfights.csv"
    )
    all_fights = []

    with create_session(max_retries=max_retries, backoff_factor=backoff_factor) as session:
        print("Scraping event pages...")
        all_events = scrape_events(
            session,
            max_pages=max_pages,
            timeout=timeout,
            delay_seconds=delay_seconds,
        )
        events_df = pd.DataFrame(all_events)

        print("Scraping fight details...")
        try:
            for _, row in tqdm(
                events_df.iterrows(), total=events_df.shape[0], desc="Events Progress"
            ):
                try:
                    all_fights.extend(scrape_fights_for_event(row, session, timeout=timeout))
                except requests.RequestException as exc:
                    warnings.warn(
                        f"Skipping event {row.get('event_name')!r} after HTTP error: {exc}",
                        UserWarning,
                        stacklevel=2,
                    )
                if delay_seconds > 0:
                    time.sleep(delay_seconds)
        finally:
            if all_fights:
                pd.DataFrame(all_fights).to_csv(csv_path, index=False)

    print(f"Scraping completed. Data saved to {csv_path}")


if __name__ == "__main__":
    main()
