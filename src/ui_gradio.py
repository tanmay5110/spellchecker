"""Gradio web interface for the spelling corrector."""

import gradio as gr
from src.loader import load_corrector


# ---------------------------------------------------------------------------
# Correction functions exposed to the UI
# ---------------------------------------------------------------------------

def correct_text(text: str) -> tuple:
    """Correct full text and return (corrected_text, diff_html, details_md)."""
    if not text or not text.strip():
        return "", "", ""

    corrector = load_corrector()
    details = corrector.correct_sentence_detailed(text.strip())

    corrected = ''.join(d['corrected'] for d in details)

    # Build diff HTML — red strikethrough for original, green for correction
    diff_parts = []
    for d in details:
        if d['changed']:
            diff_parts.append(
                f'<span style="color:#e74c3c;text-decoration:line-through">{d["original"]}</span>'
                f'<span style="color:#27ae60;font-weight:bold"> {d["corrected"]}</span>'
            )
        else:
            diff_parts.append(d['original'])
    diff_html = ''.join(diff_parts)

    # Build details markdown table
    word_details = [d for d in details if d['is_word']]
    if any(d['changed'] for d in word_details):
        lines = ["| Original | Corrected | Confidence | Alternatives |",
                 "|----------|-----------|------------|--------------|"]
        for d in word_details:
            if d['changed']:
                conf = f"{d['confidence']:.0%}"
                alts = ', '.join(
                    f"{a['word']} ({a['confidence']:.0%})"
                    for a in d['alternatives'][:3]
                )
                lines.append(f"| {d['original']} | **{d['corrected']}** | {conf} | {alts} |")
        details_md = '\n'.join(lines)
    else:
        details_md = "*No corrections needed — all words look correct!*"

    return corrected, diff_html, details_md


def correct_single_word(word: str) -> str:
    """Correct a single word and show top suggestions."""
    if not word or not word.strip():
        return ""

    corrector = load_corrector()
    word = word.strip()
    suggestions = corrector.corrections_with_confidence(word.lower(), top_n=5)

    lines = []
    for i, (candidate, confidence, dist) in enumerate(suggestions):
        cased = corrector.match_case(word, candidate)
        marker = " ✓" if i == 0 else ""
        lines.append(f"{cased}  —  {confidence:.0%} confidence  (edit dist: {dist}){marker}")

    return '\n'.join(lines)


def segment_text(text: str) -> str:
    """Segment concatenated text into words."""
    if not text or not text.strip():
        return ""
    corrector = load_corrector()
    return corrector.segment(text.strip())


# ---------------------------------------------------------------------------
# UI Layout
# ---------------------------------------------------------------------------

def build_ui() -> gr.Blocks:
    """Build and return the Gradio Blocks UI."""

    css = """
    .diff-output { font-size: 1.15em; line-height: 1.8; padding: 12px; }
    .gr-button-primary { min-width: 120px; }
    """

    with gr.Blocks(
        title="Spell Checker",
        theme=gr.themes.Soft(),
        css=css,
    ) as demo:

        gr.Markdown(
            "# ✏️ Spell Checker\n"
            "Fast, accurate spelling correction powered by SymSpell, "
            "phonetic matching, keyboard-aware scoring, and bigram context."
        )

        # Tab 1: Full Sentence Correction
        with gr.Tab("📝 Sentence Correction"):
            with gr.Row():
                with gr.Column(scale=1):
                    sentence_input = gr.Textbox(
                        label="Input Text",
                        placeholder="Type or paste text with spelling errors...",
                        lines=4,
                    )
                    with gr.Row():
                        check_btn = gr.Button("Check Spelling", variant="primary")
                        clear_btn = gr.Button("Clear")

                with gr.Column(scale=1):
                    sentence_output = gr.Textbox(
                        label="Corrected Text",
                        lines=4,
                        interactive=False,
                    )

            gr.Markdown("### Changes")
            diff_output = gr.HTML(
                label="Diff",
                elem_classes=["diff-output"],
            )
            details_output = gr.Markdown(label="Details")

            # Examples
            gr.Examples(
                examples=[
                    ["Ths is a smple sentense with som speling errors."],
                    ["I love Pythn programing! Its realy grate."],
                    ["The qick brown fox jumps ovr the laxy dog."],
                    ["Definately going to seperate the enviroment from the goverment."],
                    ["Speling is dificult but practise makes perfact."],
                ],
                inputs=sentence_input,
            )

            check_btn.click(
                fn=correct_text,
                inputs=sentence_input,
                outputs=[sentence_output, diff_output, details_output],
            )
            clear_btn.click(
                fn=lambda: ("", "", "", ""),
                outputs=[sentence_input, sentence_output, diff_output, details_output],
            )

        # Tab 2: Single Word Lookup
        with gr.Tab("🔍 Word Lookup"):
            with gr.Row():
                word_input = gr.Textbox(
                    label="Word",
                    placeholder="Type a single word...",
                    lines=1,
                )
                word_output = gr.Textbox(
                    label="Suggestions (best first)",
                    lines=5,
                    interactive=False,
                )

            word_btn = gr.Button("Look Up", variant="primary")
            word_btn.click(
                fn=correct_single_word,
                inputs=word_input,
                outputs=word_output,
            )

            gr.Examples(
                examples=["speling", "definately", "accomodate", "wierd", "recieve"],
                inputs=word_input,
            )

        # Tab 3: Word Segmentation
        with gr.Tab("✂️ Word Segmentation"):
            with gr.Row():
                seg_input = gr.Textbox(
                    label="Concatenated Text",
                    placeholder="e.g. helloworld, ilovepython",
                    lines=1,
                )
                seg_output = gr.Textbox(
                    label="Segmented",
                    lines=1,
                    interactive=False,
                )
            seg_btn = gr.Button("Segment", variant="primary")
            seg_btn.click(
                fn=segment_text,
                inputs=seg_input,
                outputs=seg_output,
            )

            gr.Examples(
                examples=["helloworld", "ilovepythonprogramming", "thequickbrownfox"],
                inputs=seg_input,
            )

    return demo


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    """Launch the Gradio web interface."""
    # Pre-load the corrector so the first request is fast
    print("Loading spell corrector...")
    load_corrector(verbose=True)
    print()

    demo = build_ui()
    demo.launch(share=False)


if __name__ == "__main__":
    main()
