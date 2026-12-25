"""BamboAI command-line entry point."""

from dotenv import load_dotenv
import os


def main() -> None:
    """Start the BamboAI application."""
    load_dotenv()

    print("=" * 40)
    print(" BamboAI - Personal AI Agent")
    print("=" * 40)
    print("Environment loaded.")

    if os.getenv("OPENAI_API_KEY"):
        print("Model API key: detected")
    else:
        print("Model API key: not configured yet")
        print("We will configure the model connection in the next milestone.")

    print("\nBamboAI project setup is working.")


if __name__ == "__main__":
    main()
