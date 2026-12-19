"""Extract the fixed lesson sections as text for the offline reader. Never embed raw HTML."""

import re


def read_lesson(text: str) -> dict[str, str]:
    parts = re.split(r"^## (.+)$", text, flags=re.MULTILINE)
    sections = {name: body.strip() for name, body in zip(parts[1::2], parts[2::2], strict=True)}
    start = "Where we start" if "Where we start" in sections else "The bottleneck before this change"
    required = [start, "The idea", "Predict before you run", "The diff", "What to expect", "What happened"]
    if list(sections) != required or len(parts) != 1 + len(required) * 2:
        raise ValueError(f"unexpected lesson headings in {text.splitlines()[0] if text else 'empty lesson'}")
    question, _, answer = sections["Predict before you run"].partition("<details><summary>Answer</summary>")
    snippet = re.search(r"^```(?:cpp|diff)\n(.+?)\n```$", sections["The diff"], re.MULTILINE | re.DOTALL)
    if not snippet or not answer.endswith("</details>"):
        raise ValueError("missing code or answer in lesson")
    lesson = {
        "start": sections[start],
        "idea": sections["The idea"],
        "question": question.strip(),
        "answer": answer.removesuffix("</details>").strip(),
        "code": snippet[1],
        "prediction": sections["What to expect"],
        "outcome": sections["What happened"].partition("<!-- results:begin -->")[0].strip(),
    }
    if not all(lesson.values()):
        raise ValueError("empty lesson section")
    return lesson
