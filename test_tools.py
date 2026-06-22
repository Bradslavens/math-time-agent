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

import json
import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from agent import calculator, current_time, roll_dice, run_agent, send_email, check_inbox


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

    def test_rejects_excessive_count(self):
        # A model tricked (e.g. by prompt injection) into requesting a huge
        # count shouldn't be able to hang/exhaust memory on the process.
        with self.assertRaises(ValueError):
            roll_dice(sides=6, count=10_000_000)

    def test_rejects_excessive_sides(self):
        with self.assertRaises(ValueError):
            roll_dice(sides=10_000_000, count=1)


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
            preview="Just saying hi.",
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


class TestWatchEmailToolSafety(unittest.TestCase):
    def test_reply_tools_exclude_email_tools(self):
        from watch_email import _REPLY_TOOLS_SPEC, _REPLY_TOOL_FUNCTIONS

        names = {t["function"]["name"] for t in _REPLY_TOOLS_SPEC}
        self.assertNotIn("send_email", names)
        self.assertNotIn("check_inbox", names)
        self.assertNotIn("send_email", _REPLY_TOOL_FUNCTIONS)
        self.assertNotIn("check_inbox", _REPLY_TOOL_FUNCTIONS)

        # Sanity check we didn't accidentally strip everything.
        self.assertIn("calculator", names)
        self.assertIn("current_time", names)

    @patch("watch_email._get_inbox_id", return_value="agent@agentmail.to")
    @patch("watch_email.send_email")
    @patch("watch_email.run_agent")
    @patch("watch_email.agentmail_client")
    def test_skips_message_from_own_inbox(self, mock_client, mock_run_agent, mock_send_email, mock_get_inbox_id):
        from watch_email import _handle_message

        own_message = SimpleNamespace(
            from_="agent@agentmail.to",
            subject="loop?",
            extracted_text="hello",
            text=None,
            message_id="m1",
        )

        _handle_message("agent@agentmail.to", own_message)

        mock_run_agent.assert_not_called()
        mock_send_email.assert_not_called()

    @patch("watch_email._ALLOWED_SENDERS", {"trusted@example.com"})
    @patch("watch_email.send_email")
    @patch("watch_email.run_agent")
    @patch("watch_email.agentmail_client")
    def test_ignores_sender_not_on_allow_list(self, mock_client, mock_run_agent, mock_send_email):
        from watch_email import _handle_message

        stranger_message = SimpleNamespace(
            from_="Stranger <stranger@example.com>",
            subject="hi",
            extracted_text="What time is it?",
            text=None,
            message_id="m2",
        )

        _handle_message("agent@agentmail.to", stranger_message)

        mock_run_agent.assert_not_called()
        mock_send_email.assert_not_called()
        mock_client.inboxes.messages.update.assert_called_once_with(
            "agent@agentmail.to", "m2", add_labels=["read"], remove_labels=["unread"]
        )

    @patch("watch_email._ALLOWED_SENDERS", {"trusted@example.com"})
    @patch("watch_email.send_email")
    @patch("watch_email.run_agent", return_value="It's noon.")
    @patch("watch_email.agentmail_client")
    def test_replies_to_sender_on_allow_list(self, mock_client, mock_run_agent, mock_send_email):
        from watch_email import _handle_message

        trusted_message = SimpleNamespace(
            from_="Trusted <trusted@example.com>",
            subject="hi",
            extracted_text="What time is it?",
            text=None,
            message_id="m3",
        )

        _handle_message("agent@agentmail.to", trusted_message)

        mock_run_agent.assert_called_once()
        mock_send_email.assert_called_once_with("Trusted <trusted@example.com>", "Re: hi", "It's noon.")


class TestRunAgentToolErrorHandling(unittest.TestCase):
    @patch("agent.client")
    def test_tool_error_is_reported_back_to_model_not_raised(self, mock_client):
        # Simulate the model requesting a tool call with bad args (e.g. it
        # got talked into passing an out-of-range value), then recovering
        # once it sees the error message instead of crashing the process.
        bad_call = SimpleNamespace(
            id="call_1",
            function=SimpleNamespace(
                name="roll_dice", arguments=json.dumps({"count": 10_000_000})
            ),
        )
        first_response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[bad_call], content=None))]
        )
        final_response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=None, content="I can't roll that many dice."))]
        )
        mock_client.chat.completions.create.side_effect = [first_response, final_response]

        result = run_agent("Roll 10 million dice")

        self.assertEqual(result, "I can't roll that many dice.")


if __name__ == "__main__":
    unittest.main()
