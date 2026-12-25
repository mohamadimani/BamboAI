# BamboAI

A learning-by-building project for developing a personal AI agent with Python.

## Project goals

BamboAI will grow incrementally from a small command-line assistant into a tool-using agent with memory and the ability to work with user-provided knowledge.

## Development environment

- Windows 11
- Python 3.12 (recommended project interpreter)
- Git
- Visual Studio Code

## Setup

1. Clone the repository:

   ```powershell
   git clone https://github.com/mohamadimani/BamboAI.git
   cd BamboAI
   ```

2. Create and activate a virtual environment:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Copy `.env.example` to `.env` and add your model-provider credentials when we configure the first model connection.

5. Run the starter application:

   ```powershell
   python main.py
   ```

## Security

Never commit `.env`, API keys, passwords, or other secrets. The `.env` file is excluded by `.gitignore`.

## Learning approach

Each milestone should include a working implementation, a small test, and an explanation of the underlying concepts.
