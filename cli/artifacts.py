"""Finite reports and escaped, lossless source rendering."""

import html
import json
from pathlib import Path


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def render_heatmap(result, *, title="Gadsby source scores"):
    """Render every source character, leaving uncovered text explicitly unknown."""
    text = result["text"]
    pieces, cursor = [], 0
    for span in sorted(result.get("spans", []), key=lambda item: item["start"]):
        start, end = span["start"], span["end"]
        if not isinstance(start, int) or not isinstance(end, int) or not cursor <= start < end <= len(text):
            raise ValueError("Heatmap spans must be ordered, nonoverlapping source intervals")
        if start > cursor:
            pieces.append('<span class="unknown">' + html.escape(text[cursor:start]) + '</span>')
        label = span.get("label", "unknown")
        if label not in {"human", "assisted", "generated"}:
            label = "unknown"
        probabilities = span.get("probabilities")
        detail = label if probabilities is None else f"{label}: {probabilities}"
        pieces.append(f'<span class="{label}" title="{html.escape(detail, quote=True)}">'
                      + html.escape(text[start:end]) + '</span>')
        cursor = end
    if cursor < len(text):
        pieces.append('<span class="unknown">' + html.escape(text[cursor:]) + '</span>')
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>{html.escape(title)}</title><style>'
        'body{max-width:76rem;margin:3rem auto;padding:0 1.5rem;font:16px/1.65 system-ui;'
        'color:#20262b;background:#faf9f6}pre{white-space:pre-wrap;overflow-wrap:anywhere;'
        'font:inherit;border:1px solid #ccd3d8;padding:1.4rem;background:white}'
        '.human{background:#d3eddf}.assisted{background:#fff0be}'
        '.generated{background:#ffd3cb}.unknown{background:#eee;color:#444}'
        '</style><body>'
        f'<h1>{html.escape(title)}</h1>'
        '<p>Raw model probabilities. Green: human; yellow: assisted; red: generated; '
        'gray: unknown or uncovered. These labels do not establish authorship.</p><pre>'
        + ''.join(pieces) + '</pre></body></html>\n'
    )


def save_score(output_dir, result, *, title="Gadsby source scores"):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "result.json", result)
    (output / "heatmap.html").write_text(render_heatmap(result, title=title), encoding="utf-8")
