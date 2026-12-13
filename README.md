# Study Buddy — a small AI study buddy

A minimal AI study assistant:

- an **agent loop**: agent talks to an AI model and executes the tool requested by the model.
- a **custom MCP server**: exposing two tools over MCP.
- **RAG retrieval**: the agent retrieves matching sections of study notes.
- **live data**: a Wikipedia topic summary lookup tool the model can call when the notes
  do not cover a topic.

## Install

1. Create an isolated environment (or install dependencies directly):

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

   Invoke the program with `.\.venv\Scripts\python.exe`, or
   activate the environment first (`.venv\Scripts\Activate.ps1`) and use `python`.

2. 

## Usage

```powershell
.\.venv\Scripts\python.exe agent.py
```