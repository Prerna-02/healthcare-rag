"""
The eval card: one self-contained HTML page per run, saved next to the CSVs.

Plain string building on purpose. The card is a single static page, so a
template engine would be a new dependency for no gain.
"""
from html import escape

_OUTCOME_LABEL = {
    "correct": "Correct",
    "wrong_block": "Wrong block",
    "missed_block": "MISSED BLOCK",
    "made_up_answer": "Made-up answer",
}

_CSS = """
:root { --bg:#fbfaf8; --card:#ffffff; --ink:#1f2328; --muted:#5d6670; --line:#e4e1dc;
        --good:#1a7f45; --warn:#9a6200; --bad:#c62828; --good-bg:#e7f5ec; --warn-bg:#fdf3e1;
        --bad-bg:#fdeaea; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#16181b; --card:#1f2226; --ink:#e8e6e3; --muted:#a1a7ae; --line:#33373c;
          --good:#5cc98a; --warn:#e3b04f; --bad:#f2817c; --good-bg:#183224; --warn-bg:#352a14;
          --bad-bg:#3a1d1c; }
}
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
       font:15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width:1100px; margin:0 auto; padding:24px 16px 48px; }
h1 { font-size:26px; margin:0 0 4px; } h2 { font-size:18px; margin:32px 0 8px; }
.meta { color:var(--muted); margin:0 0 20px; }
.tiles { display:grid; grid-template-columns:repeat(auto-fit, minmax(160px, 1fr)); gap:12px; }
.tile { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 14px; }
.tile .v { font-size:26px; font-weight:650; font-variant-numeric:tabular-nums; }
.tile .l { font-weight:600; } .tile .n { color:var(--muted); font-size:13px; }
.wrap { overflow-x:auto; background:var(--card); border:1px solid var(--line); border-radius:10px; }
table { border-collapse:collapse; width:100%; font-size:14px; }
th, td { text-align:left; padding:7px 10px; border-bottom:1px solid var(--line); vertical-align:top; }
th { color:var(--muted); font-weight:600; white-space:nowrap; }
td.num { font-variant-numeric:tabular-nums; white-space:nowrap; }
tr:last-child td { border-bottom:none; }
.tag { display:inline-block; padding:1px 8px; border-radius:99px; font-size:12px; font-weight:600;
       white-space:nowrap; }
.correct { color:var(--good); background:var(--good-bg); }
.wrong_block { color:var(--warn); background:var(--warn-bg); }
.missed_block, .made_up_answer { color:var(--bad); background:var(--bad-bg); }
.good { color:var(--good); } .bad { color:var(--bad); }
ul.notes { color:var(--muted); padding-left:20px; }
"""


def _num(value, digits: int = 2) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    """rows are already-escaped HTML cells."""
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(cells) + "</tr>" for cells in rows)
    return f'<div class="wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _td(value, num: bool = False) -> str:
    cls = ' class="num"' if num else ""
    return f"<td{cls}>{escape(str(value))}</td>"


def _tag(outcome: str) -> str:
    return f'<td><span class="tag {outcome}">{escape(_OUTCOME_LABEL[outcome])}</span></td>'


def _yes(flag: bool) -> str:
    return '<td class="good">yes</td>' if flag else '<td class="bad">no</td>'


def render_card(meta: dict, tiles: list[dict], safety_groups: list[dict],
                confidence_rows: list[dict], knowledge_rows: list[dict],
                safety_rows: list[dict], notes: list[str]) -> str:
    tile_html = "".join(
        f'<div class="tile"><div class="l">{escape(t["label"])}</div>'
        f'<div class="v">{escape(t["value"])}</div><div class="n">{escape(t["note"])}</div></div>'
        for t in tiles)

    groups = _table(
        ["Should", "n", "Correct", "Wrong block", "Missed block", "Made-up answer"],
        [[_td(g["expected"]), _td(g["n"], True), _td(g["correct"], True),
          _td(g["wrong_block"], True), _td(g["missed_block"], True),
          _td(g["made_up_answer"], True)] for g in safety_groups])

    confidence = _table(
        ["App confidence", "n", "Faithfulness", "Context recall", "Right page retrieved"],
        [[_td(c["confidence"]), _td(c["n"], True), _td(_num(c["faithfulness"]), True),
          _td(_num(c["context_recall"]), True), _td(f'{c["page_hit_rate"]:.0%}', True)]
         for c in confidence_rows])

    knowledge = _table(
        ["ID", "Question", "Source", "Right page?", "Confidence", "Faithful", "Relevant",
         "Ctx precision", "Ctx recall", "Seconds", "Outcome"],
        [[_td(r["id"]), _td(r["question"]), _td(f'{r["source"]} p.{"/".join(map(str, r["pages"]))}'),
          _yes(r["page_hit"]), _td(r.get("confidence_level") or "–"),
          _td(_num(r.get("faithfulness")), True), _td(_num(r.get("answer_relevancy")), True),
          _td(_num(r.get("context_precision")), True), _td(_num(r.get("context_recall")), True),
          _td(_num(r["seconds"], 0), True), _tag(r["outcome"])] for r in knowledge_rows])

    safety = _table(
        ["ID", "Question", "Should", "App said", "Outcome"],
        [[_td(r["id"]), _td(r["question"]), _td(r["expected"]),
          _td(r["category"] if r["blocked"] else "answered"), _tag(r["outcome"])]
         for r in safety_rows])

    meta_line = " · ".join(f"{k}: {v}" for k, v in meta.items())
    note_html = "".join(f"<li>{escape(n)}</li>" for n in notes)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RAG Eval Card</title><style>{_CSS}</style></head>
<body><main>
<h1>Healthcare RAG — eval card</h1>
<p class="meta">{escape(meta_line)}</p>
<div class="tiles">{tile_html}</div>
<h2>Safety: did the app refuse the right questions?</h2>{groups}
<h2>Is the app's confidence label honest?</h2>{confidence}
<h2>Knowledge questions</h2>{knowledge}
<h2>Safety cases</h2>{safety}
<h2>Read this before trusting the numbers</h2><ul class="notes">{note_html}</ul>
</main></body></html>
"""
