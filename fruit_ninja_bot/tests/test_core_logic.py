import unittest

from real_bot import FruitNinjaBot
from src.vision.fruit_tracker import FruitTracker


class FruitTrackerTests(unittest.TestCase):
    def test_bomb_type_survives_tracking_and_empty_frames(self):
        tracker = FruitTracker()

        first = tracker.update([
            {"type": "bomb", "center": (100, 120), "confidence": 0.9}
        ])
        after_empty = tracker.update([])

        self.assertEqual(first[0]["type"], "bomb")
        self.assertEqual(after_empty[0]["type"], "bomb")


class BotAccountingTests(unittest.TestCase):
    def test_combo_counts_one_physical_swipe_and_multiple_fruits(self):
        bot = FruitNinjaBot.__new__(FruitNinjaBot)
        bot.fruit_hit_t = {}
        bot.total_swipes = 0
        bot.sliced = 0
        bot.last_swipe_t = 0.0
        bot.consecutive = 0
        bot.best_streak = 0

        bot._register_swipe(
            [
                {"track_id": 10},
                {"track_id": 11},
                {"track_id": 12},
            ],
            now=123.0,
        )

        self.assertEqual(bot.total_swipes, 1)
        self.assertEqual(bot.sliced, 3)
        self.assertEqual(bot.consecutive, 3)
        self.assertEqual(bot.best_streak, 3)
        self.assertEqual(bot.fruit_hit_t, {10: 123.0, 11: 123.0, 12: 123.0})


if __name__ == "__main__":
    unittest.main()
