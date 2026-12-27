# LLM Tool Agent Demo

A small "Reason + Act" agent: for each question it decides whether to use a tool, runs the tool, reads the result and then gives a final answer.

> **The source code is private.** This page shows what the project does and how well it works.
> Code walkthroughs and a demo are available on request:
> [email me](mailto:rahulg1397rg@gmail.com?subject=Code%20access%3A%20llm-tool-agent-demo) or send a message on [LinkedIn](https://www.linkedin.com/in/rahul-gupta-49508b144/).

## What it does

- **Agent loop:** thought, action, observation, final answer, with every step recorded.
- **Pluggable model:** runs offline with a deterministic stand-in, and any OpenAI-compatible or local LLM can be plugged in.
- **Safe calculator tool:** parses the expression itself and allows only arithmetic, so it can never run arbitrary code.
- **Knowledge lookup tool:** a local stand-in for a search or vector database.

## Results

Deterministic, so every test is reproducible.

## Tech stack

Python (standard library) · pytest

## Status

Complete demo project with automated tests.

## Access to the code

The full source code is in a private repository. Access is given on request, read-only:
[email me](mailto:rahulg1397rg@gmail.com?subject=Code%20access%3A%20llm-tool-agent-demo) or send a message on [LinkedIn](https://www.linkedin.com/in/rahul-gupta-49508b144/).

## License

Copyright (c) 2026 Rahul Gupta. All rights reserved. See [LICENSE](LICENSE).
