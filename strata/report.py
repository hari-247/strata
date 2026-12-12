"""Render an actual Strata answer and its saved crops as a standalone HTML report."""
import argparse
import base64
from html import escape
import json
from pathlib import Path
import re


def render(question, result):
    if result["status"] != "grounded" or not result["answer"]:
        raise ValueError("An evidence-checked answer is required.")
    blocks = []
    for source in result["citations"]:
        ident = escape(source["id"])
        caption = escape(source.get("caption") or "Book passage")
        if source.get("image_file"):
            data = Path(source["image_file"]).read_bytes()
            if not data.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("Expected a PNG returned by the figure tool.")
            encoded = base64.b64encode(data).decode()
            blocks.append(f'<figure><img src="data:image/png;base64,{encoded}" alt="{caption}">'
                          f'<figcaption>{caption} · PDF page {source["page"]} · {ident}</figcaption></figure>')
        else:
            blocks.append(f'<p class="source">PDF page {source["page"]} · {ident} · {caption}</p>')
    answer = escape(re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", result["answer"]))
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Strata · Answer report</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#eef0eb;color:#1f2d27;font:17px/1.55 system-ui,sans-serif}}
main{{width:min(920px,calc(100% - 40px));margin:26px auto;padding:28px 36px;background:#fffdf7;border:1px solid #d5d9cf;border-radius:14px}}
header{{border-bottom:1px solid #d5d9cf;padding-bottom:12px;display:flex;align-items:baseline;justify-content:space-between;gap:12px}}
h1{{font:38px Georgia,serif;margin:0}}h2{{font:25px Georgia,serif;margin:14px 0 2px}}p{{margin:5px 0 12px}}
small,.source,figcaption{{color:#475e51}}.answer{{white-space:pre-wrap}}
figure{{margin:15px 0 0;padding:13px;border:1px solid #d5d9cf;border-radius:8px}}
img{{display:block;max-width:100%;max-height:480px;margin:auto}}figcaption{{margin-top:6px;font-size:14px;text-align:center}}
</style><main><header><h1>Strata</h1><small>Source report · {escape(result["model"])}</small></header>
<h2>Question</h2><p>{escape(question)}</p>
<h2>Answer</h2><p class="answer">{answer}</p>
<h2>Sources</h2>{''.join(blocks)}</main></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--question", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(render(args.question, json.loads(args.result.read_text())), encoding="utf-8")


if __name__ == "__main__":
    main()
