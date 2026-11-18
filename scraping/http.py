"""Small HTTP helper: one session, polite User-Agent, retries with back-off."""
from __future__ import annotations

import time

import requests

SESSION = requests.Session()
SESSION.headers["User-Agent"] = "dsde-cctv-student-project/1.0 (course project, low volume)"


def get_json(url: str, params: dict | None = None, *, tries: int = 5, timeout: int = 120,
             method: str = "GET", data: dict | None = None) -> dict:
    """GET (or POST form data) and return parsed JSON, retrying on network errors, 429 and 5xx."""
    for attempt in range(1, tries + 1):
        try:
            if method == "POST":
                r = SESSION.post(url, data=data, timeout=timeout)
            else:
                r = SESSION.get(url, params=params, timeout=timeout)
            if r.status_code in (429, 502, 503, 504):
                raise requests.HTTPError(f"{r.status_code} from {url}")
            r.raise_for_status()
            js = r.json()
            if js is None:  # Traffy sometimes answers 200 with a bare `null` under load
                raise ValueError("empty JSON body")
            return js
        except (requests.RequestException, ValueError) as err:
            if attempt == tries:
                raise
            wait = 5 * attempt
            print(f"  retry {attempt}/{tries} in {wait}s: {err}")
            time.sleep(wait)
    raise RuntimeError("unreachable")
