"""
Unit tests for the agent's tools.

We test the TOOLS — calculator, current_time, roll_dice, send_email, and
check_inbox — because their own logic is pure and predictable. We do NOT test
the live LLM or AgentMail network calls: external services can be slow, rate-
limited, or change their response shape, so we fake (mock) those calls and
just check that OUR code sends/parses them correctly.

Run these with:
    ./venv/bin/python -m unittest -v
"""

import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from agent import calculator, current_time, roll_dice, send_email, check_inbox


class TestCalculator(unittest.TestCase):
    def test_addition(self):
        self.assertEqual(calculator("10 + 2"), "12")

    def test_multiplication(self):
        self.assertEqual(calculator("1487 * 23"), "34201")

    def test_order_of_operations(self):
        # Parentheses and precedence should work like normal math.
        self.assertEqual(calculator("(3 + 4) * 2"), "14")

    def test_rejects_non_math_code(self):
        # The safety net: the calculator must refuse anything that isn't
        # plain arithmetic, so the model can't trick it into running code.
        with self.assertRaises(ValueError):
            calculator("__import__('os').system('echo hacked')")


class TestCurrentTime(unittest.TestCase):
    def test_returns_nonempty_string(self):
        result = current_time()
        self.assertIsInstance(result, str)
        self.assertTrue(len(result) > 0)


class TestRollDice(unittest.TestCase):
    def test_reproducible_with_a_seed(self):
        # Seeding the random generator makes the "random" rolls predictable,
        # so we can test exactly. We compute what the rolls SHOULD be using
        # the same seed, then check the tool produced them.
        random.seed(42)
        result = roll_dice(sides=6, count=3)

        random.seed(42)
        expected = [random.randint(1, 6) for _ in range(3)]

        self.assertIn(str(expected), result)
        self.assertIn(f"total: {sum(expected)}", result)

    def test_values_stay_within_range(self):
        # Roll a 6-sided die many times; every result must be 1..6.
        for _ in range(100):
            random.seed()  # truly random each time
            result = roll_dice(sides=6, count=1)
            value = int(result.split("[")[1].split("]")[0])
            self.assertGreaterEqual(value, 1)
            self.assertLessEqual(value, 6)


class TestSendEmail(unittest.TestCase):
    @patch("agent._get_inbox_id", return_value="agent@agentmail.to")
    @patch("agent.agentmail_client")
    def test_sends_with_expected_arguments(self, mock_client, mock_get_inbox_id):
        result = send_email("you@example.com", "Hi", "Hello there")

        mock_client.inboxes.messages.send.assert_called_once_with(
            "agent@agentmail.to",
            to="you@example.com",
            subject="Hi",
            text="Hello there",
        )
        self.assertIn("you@example.com", result)
        self.assertIn("Hi", result)


class TestCheckInbox(unittest.TestCase):
    @patch("agent._get_inbox_id", return_value="agent@agentmail.to")
    @patch("agent.agentmail_client")
    def test_formats_messages(self, mock_client, mock_get_inbox_id):
        fake_message = SimpleNamespace(
            from_="someone@example.com",
            subject="Hello",
            extracted_text="Just saying hi.",
            text=None,
            preview=None,
        )
        mock_client.inboxes.messages.list.return_value = SimpleNamespace(
            messages=[fake_message]
        )

        result = check_inbox(limit=5)

        mock_client.inboxes.messages.list.assert_called_once_with(
            "agent@agentmail.to", limit=5
        )
        self.assertIn("someone@example.com", result)
        self.assertIn("Hello", result)
        self.assertIn("Just saying hi.", result)

    @patch("agent._get_inbox_id", return_value="agent@agentmail.to")
    @patch("agent.agentmail_client")
    def test_reports_empty_inbox(self, mock_client, mock_get_inbox_id):
        mock_client.inboxes.messages.list.return_value = SimpleNamespace(messages=[])

        result = check_inbox()

        self.assertEqual(result, "No messages in the inbox.")


if __name__ == "__main__":
    unittest.main()
