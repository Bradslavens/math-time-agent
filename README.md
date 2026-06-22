# Simple AI Agent

A tiny example AI agent in Python. It uses an LLM (via [OpenRouter](https://openrouter.ai))
plus a handful of toy tools — a calculator, a clock, a dice roller, and email
(via [AgentMail](https://agentmail.to)) — to show the core agent loop:

> ask the LLM → it requests a tool → we run the tool → feed the result back → repeat until done.

## Setup

1. **Install dependencies:**
   ```bash
   ./venv/bin/pip install openai agentmail python-dotenv
   ```

2. **Set your API keys** (so they aren't written in the code).

   Copy `.env.example` to `.env` and fill in your real keys:
   ```bash
   cp .env.example .env
   ```
   ```
   OPENROUTER_API_KEY=sk-or-your-key-here
   AGENTMAIL_API_KEY=am_your-key-here
   ```
   `.env` is gitignored, so your keys never get committed. Get an AgentMail
   key by signing up at https://agentmail.to and generating one from the
   console dashboard.

3. **Run it:**
   ```bash
   python agent.py
   ```

   Then try: `What's 1487 * 23, and what time is it?`
   Or: `Check my inbox for new emails.` / `Send an email to a@b.com saying hi.`

## Emailing the agent a question

`watch_email.py` lets you email the agent directly and get an answer back —
e.g. send "What is 2+3 and what time is it?" to the agent's inbox address and
it replies with the answer.

Run it in its own terminal, separate from `agent.py`:
```bash
./venv/bin/python watch_email.py
```

It polls the inbox every 15 seconds for unread mail, answers each one using
the same agent loop as the chat, replies via email, and marks the message as
read. Find the agent's email address by running `python -c "from agent import _get_inbox_id; print(_get_inbox_id())"`,
or check the AgentMail console. Stop it with `Ctrl+C`.

**Only trusted senders get auto-replies.** Set `ALLOWED_SENDERS` in `.env` to
a comma-separated list of email addresses; anyone else's mail gets marked
read and ignored, with no reply or LLM call. This is on top of (not instead
of) any allow list you configure in the AgentMail console — two independent
checks are safer than one. Leave `ALLOWED_SENDERS` blank to disable the local
check (not recommended).

While replying to email, the model can use `calculator`/`current_time`/`roll_dice`
but NOT `send_email`/`check_inbox` — that's deliberate, so it can't trigger
extra emails or a reply loop on its own.

## How it works

- `agent.py` is heavily commented — read it top to bottom.
- The tools (`calculator`, `current_time`, `roll_dice`, `send_email`, `check_inbox`)
  are just normal Python functions.
- `TOOLS_SPEC` describes those functions to the model in JSON so it knows they exist.
- `run_agent()` is the loop that ties it all together.
- The agent gets one persistent AgentMail inbox the first time an email tool
  is used (created via a fixed `client_id`, so re-running the agent reuses the
  same inbox instead of creating a new one each time).

## Changing the model

The model is set near the top of `agent.py`:

```python
MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
```

It must be a model that supports **tool calling**. OpenRouter's free model
lineup changes often; if a model returns a 404 ("No endpoints found") or an
error about tools not being supported, try one of these instead (browse more
at https://openrouter.ai/models):

- `meta-llama/llama-3.3-70b-instruct:free` — free, reliable for tools
- `openai/gpt-oss-120b:free` — free
- `openai/gpt-4o-mini` — a few cents, very reliable (needs OpenRouter credit)

You can list currently-available free models that support tools by fetching
`https://openrouter.ai/api/v1/models` and filtering on price `0` plus `tools`
in `supported_parameters`.

## Extending it

Add a new tool in three steps:
1. Write a normal Python function.
2. Add it to `TOOL_FUNCTIONS`.
3. Describe it in `TOOLS_SPEC`.

That's it — the loop already knows how to call any tool you register.
