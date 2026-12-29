"""Focused unit tests for Glicko-2 rating math, parsing, sorting, and scraper guards."""

import math
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock
import warnings

from bs4 import BeautifulSoup
import pandas as pd
import requests

ELO_DIR = Path(__file__).resolve().parents[1] / "eloGeneration"
if str(ELO_DIR) not in sys.path:
    sys.path.insert(0, str(ELO_DIR))

import GlickoEloSystem as glicko  # noqa: E402
import UFCFightScraping as scraper  # noqa: E402


class TestGlicko2Math(unittest.TestCase):
    def test_glickman_worked_example(self):
        # Mark E. Glickman (2022), "Example of the Glicko-2 system":
        # Player 1500/200/0.06, tau=0.5 vs (1400/30, 1), (1550/100, 0), (1700/300, 0).
        opponents = [
            (1400.0, 30.0, 1.0),
            (1550.0, 100.0, 0.0),
            (1700.0, 300.0, 0.0),
        ]
        new_rating, new_rd, new_sigma = glicko.update_glicko2_player(
            1500.0, 200.0, 0.06, opponents, tau=0.5
        )
        self.assertAlmostEqual(new_rating, 1464.06, delta=0.01)
        self.assertAlmostEqual(new_rd, 151.52, delta=0.01)
        self.assertAlmostEqual(new_sigma, 0.05999, delta=0.0001)

    def test_volatility_bounded_and_positive_on_extreme_upset(self):
        phi = 350.0 / glicko.GLICKO2_SCALE
        sigma = glicko.update_volatility(phi=phi, delta=25.0, v=4.0, sigma=0.06, tau=0.5)
        self.assertTrue(math.isfinite(sigma))
        self.assertGreater(sigma, 0.0)
        self.assertLess(sigma, 1.0)

    def test_volatility_raises_when_iteration_limit_exhausted(self):
        phi = 200.0 / glicko.GLICKO2_SCALE
        with self.assertRaises(RuntimeError):
            glicko.update_volatility(
                phi=phi, delta=-0.4834, v=1.7785, sigma=0.06, tau=0.5, max_iterations=1
            )

    def test_inactivity_only_period_preserves_rating_and_grows_rd(self):
        new_rating, new_rd, new_sigma = glicko.update_glicko2_player(
            1525.0, 100.0, 0.06, []
        )
        self.assertEqual(new_rating, 1525.0)
        self.assertGreater(new_rd, 100.0)
        self.assertEqual(new_sigma, 0.06)

    def test_fight_update_uses_prefight_values_symmetrically(self):
        store = glicko._make_ratings_store()
        dt = pd.Timestamp("2024-01-01")

        glicko.update_fight(store, "A", "B", "Lightweight", dt, 1.0, 0.0)

        a = store["Lightweight"]["A"]
        b = store["Lightweight"]["B"]
        # Equal starting ratings/RDs/sigmas must produce symmetric zero-sum rating shifts.
        self.assertAlmostEqual(a["rating"] - 1500.0, 1500.0 - b["rating"], places=9)
        self.assertAlmostEqual(a["rd"], b["rd"], places=9)
        self.assertAlmostEqual(a["volatility"], b["volatility"], places=9)
        self.assertGreater(a["volatility"], 0.01)
        self.assertLess(a["volatility"], 0.2)

    def test_process_fights_gives_equal_shift_for_ko_and_decision(self):
        df = pd.DataFrame(
            [
                {
                    "event_date": "January 1, 2024",
                    "fighter_1": "KO Winner",
                    "fighter_2": "KO Loser",
                    "result": "win",
                    "method": "KO/TKO",
                    "weight_class": "Welterweight",
                },
                {
                    "event_date": "January 1, 2024",
                    "fighter_1": "Dec Winner",
                    "fighter_2": "Dec Loser",
                    "result": "win",
                    "method": "U-DEC",
                    "weight_class": "Welterweight",
                },
            ]
        )
        ratings, _ = glicko.process_fights(df, newest_first=True)
        by_name = ratings.set_index("fighter")
        self.assertAlmostEqual(
            by_name.loc["KO Winner", "rating"],
            by_name.loc["Dec Winner", "rating"],
            places=9,
        )

    def test_rd_decay_respects_bounds(self):
        grown = glicko.calculate_rd_decay(100.0, 12.0, volatility=0.06)
        self.assertGreater(grown, 100.0)
        self.assertLessEqual(grown, glicko.RD_INIT)
        capped = glicko.calculate_rd_decay(340.0, 1000.0, volatility=0.06)
        self.assertEqual(capped, glicko.RD_INIT)
        floored = glicko.calculate_rd_decay(10.0, 0.0, volatility=0.06)
        self.assertEqual(floored, glicko.RD_MIN)


class TestResultNormalizationAndSorting(unittest.TestCase):
    def test_normalize_result_handles_multiline_draw_nc_and_nan(self):
        self.assertEqual(glicko.normalize_result("draw\n\n\ndraw"), "draw")
        self.assertEqual(glicko.normalize_result("draw draw"), "draw")
        self.assertEqual(glicko.normalize_result("  nc\n\n\nnc  "), "nc")
        self.assertEqual(glicko.normalize_result("NC NC"), "nc")
        self.assertEqual(glicko.normalize_result("No   Contest"), "no contest")
        self.assertEqual(glicko.normalize_result("WIN"), "win")
        self.assertEqual(glicko.normalize_result(float("nan")), "")
        self.assertEqual(glicko.normalize_result(None), "")

    def test_process_fights_handles_multiline_draw_nc_and_nan_fields(self):
        df = pd.DataFrame(
            [
                {
                    "event_date": "January 3, 2024",
                    "fighter_1": "Alice",
                    "fighter_2": "Bob",
                    "result": "nc\n\n\nnc",
                    "method": float("nan"),
                    "weight_class": float("nan"),
                },
                {
                    "event_date": "January 2, 2024",
                    "fighter_1": "Alice",
                    "fighter_2": "Bob",
                    "result": "draw\n\n\ndraw",
                    "method": "M-DEC",
                    "weight_class": "Flyweight",
                },
                {
                    "event_date": "January 1, 2024",
                    "fighter_1": "Alice",
                    "fighter_2": "Bob",
                    "result": "win",
                    "method": "KO/TKO\n\n\nPunch",
                    "weight_class": "Flyweight",
                },
            ]
        )
        ratings, peaks = glicko.process_fights(df, newest_first=True)
        self.assertEqual(list(ratings.columns), glicko.RATING_COLUMNS)
        self.assertEqual(list(peaks.columns), glicko.PEAK_RATING_COLUMNS)
        # NC should not create a separate Unknown weight class entry or alter ratings.
        self.assertEqual(set(ratings["weight_class"]), {"Flyweight"})

        by_name = ratings.set_index("fighter")
        alice_after_win = glicko._make_ratings_store()
        glicko.update_fight(
            alice_after_win, "Alice", "Bob", "Flyweight", pd.Timestamp("2024-01-01"), 1.0, 0.0
        )
        win_rating = alice_after_win["Flyweight"]["Alice"]["rating"]
        loss_rating = alice_after_win["Flyweight"]["Bob"]["rating"]
        # After drawing Bob on Jan 2, higher-rated Alice drops below her Jan 1 peak
        # and lower-rated Bob rises above his Jan 1 post-loss rating.
        self.assertLess(by_name.loc["Alice", "rating"], win_rating)
        self.assertAlmostEqual(by_name.loc["Alice", "peak_rating"], win_rating, places=9)
        self.assertGreater(by_name.loc["Bob", "rating"], loss_rating)
        self.assertLess(by_name.loc["Bob", "rating"], 1500.0)

    def test_same_day_sort_replays_newest_first_cards_deterministically(self):
        # Row 0 is the final (C beats A), row 1 is the opening bout (A beats B).
        df = pd.DataFrame(
            [
                {
                    "event_date": "November 12, 1993",
                    "fighter_1": "C",
                    "fighter_2": "A",
                    "result": "win",
                    "method": "SUB",
                    "weight_class": "Open Weight",
                },
                {
                    "event_date": "November 12, 1993",
                    "fighter_1": "A",
                    "fighter_2": "B",
                    "result": "win",
                    "method": "KO/TKO",
                    "weight_class": "Open Weight",
                },
            ]
        )
        ratings, _ = glicko.process_fights(df, newest_first=True)
        by_name = ratings.set_index("fighter")
        # If A beat B first, C beat an already-elevated A, so C ends strictly above
        # the single-win rating against an unrated 1500 opponent.
        baseline = glicko._make_ratings_store()
        glicko.update_fight(
            baseline, "C", "A", "Open Weight", pd.Timestamp("1993-11-12"), 1.0, 0.0
        )
        self.assertGreater(by_name.loc["C", "rating"], baseline["Open Weight"]["C"]["rating"])

        # With newest_first=False, input order is preserved stably.
        ordered = glicko.sort_fights_chronologically(df, newest_first=False)
        self.assertEqual(list(ordered["fighter_1"]), ["C", "A"])

    def test_sort_drops_nat_dates_with_warning(self):
        df = pd.DataFrame(
            [
                {"event_date": "bad date", "fighter_1": "X", "fighter_2": "Y"},
                {"event_date": "January 1, 2024", "fighter_1": "A", "fighter_2": "B"},
            ]
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ordered = glicko.sort_fights_chronologically(df, newest_first=True)
        self.assertEqual(len(ordered), 1)
        self.assertEqual(ordered.loc[0, "fighter_1"], "A")
        self.assertTrue(any("event_date" in str(w.message) for w in caught))


class TestUFCScraperHelpers(unittest.TestCase):
    def _make_row(self, num_cols, fighters_html="<p>Alice</p><p>Bob</p>"):
        cells = []
        for idx in range(num_cols):
            if idx == 0:
                cells.append("<td><p>draw</p>\n\n<p>draw</p></td>")
            elif idx == 1:
                cells.append(f"<td>{fighters_html}</td>")
            elif idx == 6:
                cells.append("<td>Strawweight\n</td>")
            elif idx == 7:
                cells.append("<td>KO/TKO\n\n\n      Punch</td>")
            elif idx == 8:
                cells.append("<td> 2 </td>")
            elif idx == 9:
                cells.append("<td> 3:45 </td>")
            else:
                cells.append("<td>--</td>")
        soup = BeautifulSoup(f"<tr>{''.join(cells)}</tr>", "html.parser")
        return soup.find("tr")

    def test_parse_fight_row_rejects_short_rows(self):
        for col_count in (0, 6, 7, 8, 9):
            row = self._make_row(col_count)
            self.assertIsNone(scraper.parse_fight_row(row, "UFC 1", "Nov 12, 1993"))

    def test_parse_fight_row_rejects_missing_second_fighter(self):
        row = self._make_row(10, fighters_html="<p>Only One</p>")
        self.assertIsNone(scraper.parse_fight_row(row, "UFC 1", "Nov 12, 1993"))

    def test_parse_fight_row_collapses_whitespace_and_normalizes_result(self):
        row = self._make_row(10)
        parsed = scraper.parse_fight_row(row, " UFC   Test\n", " Jan 1, 2025 ")
        self.assertEqual(
            parsed,
            {
                "event": "UFC Test",
                "event_date": "Jan 1, 2025",
                "fighter_1": "Alice",
                "fighter_2": "Bob",
                "result": "draw",
                "method": "KO/TKO Punch",
                "round": "2",
                "time": "3:45",
                "weight_class": "Strawweight",
            },
        )

    def test_parse_event_list_skips_anchor_without_href(self):
        html = """
        <div>
          <a class="b-link b-link_style_black">Missing Href</a>
          <span class="b-statistics__date">Jan 1, 2025</span>
          <a class="b-link b-link_style_black" href="http://example.com/e1">Real Event</a>
          <span class="b-statistics__date">Jan 2, 2025</span>
        </div>
        """
        events = scraper.parse_event_list(BeautifulSoup(html, "html.parser"))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event_url"], "http://example.com/e1")

    def test_create_session_configures_retry_and_backoff(self):
        with scraper.create_session(max_retries=4, backoff_factor=0.5) as session:
            for scheme in ("http://", "https://"):
                adapter = session.get_adapter(f"{scheme}ufcstats.com")
                retry = adapter.max_retries
                self.assertEqual(retry.total, 4)
                self.assertEqual(retry.backoff_factor, 0.5)
                self.assertIn(429, retry.status_forcelist)
                self.assertIn(503, retry.status_forcelist)

    def test_fetch_soup_passes_timeout_and_raises_for_status(self):
        mock_session = MagicMock()
        mock_resp = MagicMock()
        mock_resp.content = b"<html><body>ok</body></html>"
        mock_session.get.return_value = mock_resp

        soup = scraper.fetch_soup("http://example.com", session=mock_session, timeout=7)
        self.assertEqual(soup.get_text(), "ok")
        mock_session.get.assert_called_once_with("http://example.com", timeout=7)
        mock_resp.raise_for_status.assert_called_once_with()

        mock_resp.raise_for_status.side_effect = requests.HTTPError("500")
        with self.assertRaises(requests.HTTPError):
            scraper.fetch_soup("http://example.com", session=mock_session, timeout=7)

    def test_scrape_events_stops_on_duplicate_page(self):
        html = """
        <div>
          <a class="b-link b-link_style_black" href="http://example.com/e1">Event 1</a>
          <span class="b-statistics__date">Jan 2, 2025</span>
        </div>
        """
        mock_session = MagicMock()
        mock_resp = MagicMock()
        mock_resp.content = html.encode("utf-8")
        mock_session.get.return_value = mock_resp

        events = scraper.scrape_events(
            mock_session, max_pages=10, timeout=5, delay_seconds=0
        )
        self.assertEqual(len(events), 1)
        self.assertEqual(mock_session.get.call_count, 2)


if __name__ == "__main__":
    unittest.main()
