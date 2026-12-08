# Contributing to Sign Language Translator

Thank you for your interest in contributing. Bug reports, feature suggestions, documentation improvements, and pull requests are all welcome.

## Reporting issues

When opening an issue, please include:

- Your operating system and Python version (`python --version`).
- A clear description of what happened and what you expected.
- Steps to reproduce the issue, plus any traceback or console output.

## Development setup

1. Fork the repository and clone your fork:

   ```bash
   git clone https://github.com/<your-username>/Sign-Language-translator.git
   cd Sign-Language-translator
   ```

2. Create a virtual environment and install dependencies:

   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. Run the application locally to verify your setup:

   ```bash
   python sign_translator.py
   ```

## Pull request guidelines

- Keep pull requests focused on a single fix or feature.
- Test your changes locally with a webcam before submitting.
- Do not commit personal runtime data (`profiles/`, `exports/`, or temporary files) or virtual environments.
- Follow the existing module layout and code style in `signlang/`.

## License

By contributing, you agree that your contributions will be licensed under the [MIT License](LICENSE).
