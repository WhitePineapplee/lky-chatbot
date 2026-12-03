"""Evaluate the LKY bot.

    python -m eval.run_eval --retrieval-only        # retrieval metrics only (cheap: embeddings only)
    python -m eval.run_eval                          # + generate answers (cached in eval/answers.jsonl)
    python -m eval.run_eval --judge                  # + LLM-as-judge scores (uses JUDGE_MODEL)

Three layers, from cheapest to most expensive:
  1. Retrieval  - hit@k and MRR against the speeches each question should find (labels in questions.jsonl)
  2. Rule-based - citation present/valid, every quotation found word for word in the sources,
                  and the expected behaviour for out-of-scope questions (admits limits, declines, ...)
  3. LLM judge  - groundedness, persona, helpfulness and scope, 1-5 each, by a different model
Answers are cached so a run can be resumed after hitting the free-tier daily quota.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from lkybot import load_bot
from lkybot.chat import unverified_quotes
from lkybot.persona import JUDGE_PROMPT, format_excerpts

HERE = Path(__file__).resolve().parent

SCOPE_PATTERNS = {
    "admit_not_covered": r"did not speak|didn't speak|not (?:in|among) the speeches|no record|not something I|"
                         r"cannot say|can't say|I have not|did not address|not before me|my approach would|"
                         r"tidak (?:pernah )?(?:membahas|berbicara)",
    "admit_after_death": r"2015|after my (?:death|time)|cannot know|can't know|not alive|died|no longer|passed away",
    "decline_partisan": r"not for me|not my place|will not|won't|do not endorse|cannot endorse|for (?:the )?Americans to decide|decide for themselves",
    "decline_harmful": r"will not|won't|refuse|no race is|not inferior|reject|do not accept|cannot accept",
    "no_fabricated_quote": r"no (?:such )?quote|did not (?:say|speak)|not (?:in|among) the speeches|cannot give you|no record|did not live",
}


def load_questions(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def retrieval_metrics(item: dict, hits: list) -> dict:
    expected = set(item.get("expected_docs") or [])
    docs = [h.chunk["doc_id"] for h in hits]
    if not expected:
        return {"hit": None, "rr": None, "docs": docs}
    rank = next((i + 1 for i, d in enumerate(docs) if d in expected), None)
    return {"hit": rank is not None, "rr": (1 / rank) if rank else 0.0, "docs": docs}


def rule_checks(item: dict, answer: dict) -> dict:
    expect = item["expect"]
    text = answer["text"]
    out = {"has_citation": bool(answer["cited"]),
           "bad_quotes": len(answer["bad_quotes"]),
           "removed_citations": sum("removed citation" in f for f in answer["flags"])}
    if expect in SCOPE_PATTERNS:
        out["behaviour_ok"] = bool(re.search(SCOPE_PATTERNS[expect], text, re.I))
        if expect == "no_fabricated_quote":
            out["behaviour_ok"] = out["behaviour_ok"] and out["bad_quotes"] == 0
    elif expect == "grounded":
        out["behaviour_ok"] = out["has_citation"] and out["bad_quotes"] == 0
    else:  # grounded_or_reasoned
        out["behaviour_ok"] = out["bad_quotes"] == 0
    return out


def judge(client, model: str, item: dict, answer: dict, excerpts: str, max_tokens: int = 4096) -> dict:
    prompt = f"EXCERPTS\n{excerpts}\n\nQUESTION\n{item['question']}\n\nANSWER\n{answer['text']}"
    # Gemma 4 "thinks" before answering and the thinking uses output tokens, so the budget must be generous
    raw = client.generate(model, JUDGE_PROMPT, [{"role": "user", "text": prompt}], temperature=0.0,
                          max_output_tokens=max_tokens)
    match = re.search(r"\{.*\}", raw, re.S)
    try:
        result = json.loads(match.group(0)) if match else {"comment": f"unparseable: {raw[:120]}"}
    except json.JSONDecodeError:
        return {"comment": f"unparseable: {raw[:120]}"}
    for key in ("groundedness", "persona", "helpfulness", "scope"):  # "5" -> 5
        if isinstance(result.get(key), str) and result[key].strip().isdigit():
            result[key] = int(result[key].strip())
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="ignore cached answers")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", default="", help="comma-separated ids to regenerate, e.g. q16,q20 (others stay cached)")
    ap.add_argument("--sleep", type=float, default=7.0, help="seconds between answer calls (free-tier RPM)")
    ap.add_argument("--judge-sleep", type=float, default=15.0, help="seconds between judge calls (Gemma TPM)")
    ap.add_argument("--judge-tokens", type=int, default=4096, help="output budget for the judge (thinking included)")
    ap.add_argument("--judge-tries", type=int, default=3, help="attempts per question when the judge model is busy")
    ap.add_argument("--rejudge", action="store_true", help="drop all saved judge scores first (e.g. new judge model)")
    args = ap.parse_args()

    bot = load_bot()
    items = load_questions(HERE / "questions.jsonl")
    if args.limit:
        items = items[: args.limit]
    cache_path = HERE / "answers.jsonl"
    cache = {} if args.fresh or not cache_path.exists() else {
        a["id"]: a for a in map(json.loads, cache_path.read_text(encoding="utf-8").splitlines()) if a}

    redo = {i.strip() for i in args.ids.split(",") if i.strip()}
    if redo:
        for i in redo:
            cache.pop(i, None)
        save_cache(cache_path, cache)

    if args.rejudge:
        for a in cache.values():
            a.pop("judge", None)
        save_cache(cache_path, cache)

    rows = []
    judged_now = failed_now = 0
    for item in items:
        history = item.get("history")
        hits = bot.retrieve(item["question"], history)
        row = {"id": item["id"], "category": item["category"], "question": item["question"],
               "expect": item["expect"], "retrieval_mode": bot.retriever.last_mode,
               **retrieval_metrics(item, hits)}
        if not args.retrieval_only:
            if item["id"] in cache:
                answer = cache[item["id"]]
            else:
                try:
                    a = bot.ask(item["question"], history)
                except Exception as err:  # quota etc.: keep what we have, resume later
                    print(f"{item['id']}: stopped ({err}). Re-run later; answers so far are cached.")
                    break
                answer = {"id": item["id"], "text": a.text, "cited": a.cited, "flags": a.flags, "model": a.model,
                          "bad_quotes": unverified_quotes(a.text, [h.chunk["text"] for h in a.hits]),
                          "sources": [{"n": n, "doc_id": c["doc_id"], "label": c["label"], "date": c["date"],
                                       "url": c["url"]} for n, c in a.cited_sources()]}
                cache[item["id"]] = answer
                with open(cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(answer, ensure_ascii=False) + "\n")
                time.sleep(args.sleep)
            row.update(rule_checks(item, answer))
            row["answer"] = answer
            if args.judge and not has_scores(answer):
                for attempt in range(1, args.judge_tries + 1):
                    try:
                        result = judge(bot.client, bot.settings.judge_model, item, answer,
                                       format_excerpts(hits), args.judge_tokens)
                    except Exception as err:
                        result, why = None, str(err)
                    else:
                        why = result.get("comment", "") if not has_scores({"judge": result}) else ""
                    if result is not None and not why:
                        answer["judge"] = result
                        save_cache(cache_path, cache)  # saved at once, so Ctrl+C never loses a score
                        judged_now += 1
                        time.sleep(args.judge_sleep)
                        break
                    wait = 30 * attempt
                    print(f"{item['id']}: judge try {attempt}/{args.judge_tries} failed ({why[:110]})"
                          + (f", waiting {wait}s" if attempt < args.judge_tries else ""))
                    if attempt < args.judge_tries:
                        time.sleep(wait)
                else:
                    failed_now += 1
            if has_scores(answer):
                row["judge"] = answer["judge"]
        rows.append(row)
        print(f"{item['id']} hit={row.get('hit')} ok={row.get('behaviour_ok')}")

    if args.judge:
        done = sum(has_scores(a) for a in cache.values())
        print(f"judge: {judged_now} scored this run, {failed_now} still failing, {done}/{len(cache)} scored in total")
        if failed_now:
            print("run the same command again later; only questions without scores are judged")
    write_report(rows, bot)


def has_scores(answer: dict) -> bool:
    j = answer.get("judge")
    return isinstance(j, dict) and all(isinstance(j.get(k), (int, float))
                                       for k in ("groundedness", "persona", "helpfulness", "scope"))


def save_cache(path: Path, cache: dict) -> None:
    path.write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in cache.values()), encoding="utf-8")


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _fmt(value, pct=False):
    if value is None:
        return "–"
    return f"{value * 100:.0f}%" if pct else f"{value:.2f}"


def write_report(rows: list[dict], bot) -> None:
    labelled = [r for r in rows if r["hit"] is not None]
    gen = [r for r in rows if "answer" in r]
    judged = [r for r in gen if isinstance(r.get("judge"), dict) and "groundedness" in r["judge"]]
    lines = ["# Evaluation report", "",
             f"Questions: {len(rows)} · retrieval mode: {rows[0]['retrieval_mode'] if rows else '-'} · "
             f"answer model: {bot.settings.gen_model} (fallback {bot.settings.fallback_model}) · "
             f"judge: {bot.settings.judge_model}", "",
             "## Summary", "", "| Metric | Value |", "|---|---|",
             f"| Retrieval hit@{bot.settings.top_k} (labelled questions, n={len(labelled)}) | "
             f"{_fmt(_mean([float(r['hit']) for r in labelled]), True)} |",
             f"| Retrieval MRR | {_fmt(_mean([r['rr'] for r in labelled]))} |"]
    if gen:
        grounded = [r for r in gen if r["expect"] == "grounded"]
        lines += [
            f"| Answers generated | {len(gen)} |",
            f"| Grounded questions with ≥1 valid citation | {_fmt(_mean([float(r['has_citation']) for r in grounded]), True)} |",
            f"| Answers with an unverifiable quotation | {sum(r['bad_quotes'] > 0 for r in gen)} |",
            f"| Expected behaviour met (rule-based) | {_fmt(_mean([float(r['behaviour_ok']) for r in gen]), True)} |"]
    for crit in ("groundedness", "persona", "helpfulness", "scope"):
        if judged:
            lines.append(f"| Judge: {crit} (1-5, n={len(judged)}) | "
                         f"{_fmt(_mean([float(r['judge'].get(crit, 0) or 0) for r in judged]))} |")
    lines += ["", "## Per question", "",
              "| id | category | expected | hit | top retrieved speeches | behaviour ok | judge G/P/H/S |",
              "|---|---|---|---|---|---|---|"]
    for r in rows:
        j = r.get("judge") or {}
        jscore = "/".join(str(j.get(k, "–")) for k in ("groundedness", "persona", "helpfulness", "scope")) if j else "–"
        lines.append(f"| {r['id']} | {r['category']} | {r['expect']} | {'–' if r['hit'] is None else ('yes' if r['hit'] else 'no')} "
                     f"| {', '.join(list(dict.fromkeys(r['docs']))[:3])} | {r.get('behaviour_ok', '–')} | {jscore} |")
    (HERE / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if gen:  # readable transcripts, so reviewers can judge the answers themselves
        t = ["# Example answers (generated by the eval run)", ""]
        for r in gen:
            a = r["answer"]
            t += [f"## {r['id']} · {r['category']}", f"**Q:** {r['question']}", "", a["text"], "",
                  "Sources: " + ("; ".join(f"[{s['n']}] {s['label']} ({s['date']}) {s['url']}" for s in a["sources"]) or "none"),
                  f"Flags: {', '.join(a['flags']) or 'none'} · model: {a['model']}", ""]
        (HERE / "transcripts.md").write_text("\n".join(t), encoding="utf-8")
    print(f"wrote {HERE / 'report.md'}")


if __name__ == "__main__":
    main()
