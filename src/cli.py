"""Command-line interface for the spelling corrector."""

import sys
from src.loader import load_corrector


def main():
    """Run the interactive spell checker CLI."""
    print("=" * 60)
    print("  Spelling Corrector - Interactive CLI")
    print("=" * 60)
    print()

    corrector = load_corrector(verbose=True)
    print()
    print("Commands:")
    print("  Type text     -> correct spelling")
    print("  !detail TEXT  -> show corrections with confidence")
    print("  !segment TEXT -> split concatenated words")
    print("  quit / exit   -> exit")
    print()

    try:
        while True:
            text = input(">>> ")

            if text.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break

            if not text.strip():
                continue

            # Detail mode
            if text.startswith('!detail '):
                raw = text[8:]
                details = corrector.correct_sentence_detailed(raw)
                for d in details:
                    if not d['is_word']:
                        continue
                    status = "CHANGED" if d['changed'] else "ok"
                    conf = f"{d['confidence']:.0%}"
                    line = f"  {d['original']:20s} -> {d['corrected']:20s}  [{status}] confidence={conf}"
                    if d['alternatives']:
                        alts = ', '.join(
                            f"{a['word']}({a['confidence']:.0%})"
                            for a in d['alternatives'][:3]
                        )
                        line += f"  alts: {alts}"
                    print(line)
                corrected = ''.join(d['corrected'] for d in details)
                print(f"\n  Result: {corrected}")
                print()
                continue

            # Segment mode
            if text.startswith('!segment '):
                raw = text[9:]
                result = corrector.segment(raw)
                print(f"  {result}")
                print()
                continue

            # Normal correction
            corrected = corrector.correct_sentence(text)
            if corrected == text:
                print(f"  No corrections needed.")
            else:
                print(f"  {corrected}")
            print()

    except KeyboardInterrupt:
        print("\n\nGoodbye!")
        sys.exit(0)


if __name__ == "__main__":
    main()
