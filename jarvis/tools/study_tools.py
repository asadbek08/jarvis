"""Study & productivity generators: MCQs (interactive HTML + MD + JSON) and Flashcards (Anki + interactive HTML)."""

from __future__ import annotations

import html
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from jarvis.config import JarvisSettings
from jarvis.llm.openrouter_pool import OpenRouterFreePool
from jarvis.tools.base import ToolRegistry, ToolResult, ToolSpec


def _load_source_material(source: str) -> str:
    """Accept either a local file path (PDF/DOCX/MD/TXT) or raw study text."""
    candidate = Path(os.path.expanduser(source.strip()))
    if len(source) < 400 and "\n" not in source and candidate.exists() and candidate.is_file():
        suffix = candidate.suffix.lower()
        if suffix == ".pdf":
            reader = PdfReader(str(candidate))
            return "\n\n".join((p.extract_text() or "") for p in reader.pages)[:30000]
        if suffix == ".docx":
            try:
                import docx  # type: ignore

                doc = docx.Document(str(candidate))
                return "\n".join(p.text for p in doc.paragraphs)[:30000]
            except ImportError:
                pass
        return candidate.read_text(encoding="utf-8", errors="replace")[:30000]
    return source[:30000]


def _extract_json_array(raw: str) -> list[dict[str, Any]]:
    raw = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", raw, re.DOTALL)
    if fence:
        raw = fence.group(1)
    else:
        start = raw.find("[")
        end = raw.rfind("]")
        if start != -1 and end != -1:
            raw = raw[start : end + 1]
    parsed = json.loads(raw)
    if not isinstance(parsed, list):
        raise ValueError("Expected a JSON array from model.")
    return parsed


def _slug(title: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", title.lower()).strip("_")
    return s[:48] or f"study_{int(time.time())}"


def _render_mcq_html(
    title: str,
    questions: list[dict[str, Any]],
    scoring: str = "standard",
) -> str:
    data_json = json.dumps(questions, ensure_ascii=False)
    safe_title = html.escape(title)
    scoring_mode = "polito" if (scoring or "").strip().lower() == "polito" else "standard"
    scoring_badge = (
        '<span class="pill" title="Single-choice: +2 correct, -1 wrong, 0 skip; Multi-choice: partial credit">PoliTo Scoring (+2 / -1 / 0)</span>'
        if scoring_mode == "polito"
        else ""
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{safe_title} — JARVIS Interactive Quiz</title>
<style>
  :root {{
    --bg: #050b16; --panel: #0c1628; --panel2: #0f1d35; --border: rgba(56,189,248,0.24);
    --accent: #38bdf8; --accent2: #22d3ee; --ok: #10b981; --err: #f43f5e; --warn: #f59e0b;
    --text: #eef6ff; --muted: #a6bdd8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: Inter, system-ui, -apple-system, sans-serif;
    background: radial-gradient(circle at top, #0a1830 0%, var(--bg) 60%);
    color: var(--text); margin: 0; padding: 1.35rem 1.25rem 4rem; min-height: 100vh;
  }}
  .wrap {{ max-width: 900px; margin: 0 auto; }}
  .header {{
    position: sticky; top: 0; z-index: 20;
    background: rgba(5,11,22,0.94); backdrop-filter: blur(14px);
    border: 1px solid var(--border); border-radius: 14px;
    padding: 0.95rem 1.2rem; margin-bottom: 1.2rem;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.75rem;
    box-shadow: 0 12px 30px rgba(0,0,0,0.45);
  }}
  h1 {{ margin: 0; font-size: 1.22rem; color: var(--accent2); letter-spacing: 0.02em; }}
  .sub {{ font-size: 0.82rem; color: var(--muted); margin-top: 3px; }}
  .hud-pills {{ display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap; }}
  .pill {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.74rem;
    padding: 0.34rem 0.72rem; border-radius: 999px;
    background: rgba(56,189,248,0.1); border: 1px solid var(--border); color: var(--text);
  }}
  .pill.accent {{ background: rgba(34,211,238,0.18); border-color: var(--accent2); color: #cffafe; font-weight: 700; }}
  .progress-track {{
    width: 100%; height: 6px; background: rgba(148,163,184,0.18); border-radius: 999px; overflow: hidden; margin-top: 0.45rem;
  }}
  .progress-fill {{ height: 100%; width: 0%; background: linear-gradient(90deg, var(--accent), var(--ok)); transition: width 0.25s ease; }}
  .btn {{
    border: 1px solid var(--border); background: var(--panel2); color: var(--text);
    padding: 0.52rem 1rem; border-radius: 10px; font-weight: 600; font-size: 0.84rem;
    cursor: pointer; transition: 0.16s;
  }}
  .btn:hover {{ border-color: var(--accent); background: rgba(56,189,248,0.16); }}
  .btn.primary {{
    background: linear-gradient(135deg, #0ea5e9, #22d3ee); color: #031524; border: none; font-weight: 800;
    box-shadow: 0 0 18px rgba(34,211,238,0.35);
  }}
  .btn.primary:hover {{ filter: brightness(1.08); }}
  .btn.ok {{ background: rgba(16,185,129,0.18); border-color: var(--ok); color: #a7f3d0; }}
  .btn:disabled {{ opacity: 0.45; cursor: not-allowed; }}
  .results-banner {{
    display: none; background: linear-gradient(145deg, rgba(12,24,46,0.96), rgba(7,16,32,0.98));
    border: 1px solid var(--accent); border-radius: 16px; padding: 1.35rem; margin-bottom: 1.3rem;
    box-shadow: 0 0 36px rgba(56,189,248,0.18);
  }}
  .results-banner.open {{ display: block; }}
  .res-top {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 1rem; }}
  .grade-circle {{
    width: 82px; height: 82px; border-radius: 50%; display: flex; flex-direction: column;
    align-items: center; justify-content: center; font-weight: 800; font-size: 1.55rem;
    border: 3px solid var(--ok); background: rgba(16,185,129,0.12); color: #6ee7b7; flex-shrink: 0;
  }}
  .grade-circle.mid {{ border-color: var(--warn); background: rgba(245,158,11,0.12); color: #fcd34d; }}
  .grade-circle.low {{ border-color: var(--err); background: rgba(244,63,94,0.12); color: #fda4af; }}
  .topic-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 0.6rem; margin-top: 1rem; }}
  .topic-chip {{
    background: rgba(15,29,53,0.88); border: 1px solid var(--border); border-radius: 10px; padding: 0.6rem 0.75rem;
    font-size: 0.8rem;
  }}
  .topic-bar {{ height: 5px; border-radius: 99px; background: rgba(148,163,184,0.2); margin-top: 0.35rem; overflow: hidden; }}
  .topic-bar > div {{ height: 100%; border-radius: 99px; }}
  .res-actions {{ display: flex; flex-wrap: wrap; gap: 0.6rem; margin-top: 1.1rem; }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 1.2rem 1.3rem; margin-bottom: 1rem; transition: border-color 0.2s;
  }}
  .card.answered {{ border-color: rgba(56,189,248,0.5); }}
  .card.graded-ok {{ border-color: rgba(16,185,129,0.7); }}
  .card.graded-err {{ border-color: rgba(244,63,94,0.7); }}
  .q-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 0.75rem; margin-bottom: 0.85rem; }}
  .q-text {{ font-weight: 650; font-size: 1.02rem; line-height: 1.48; color: #f8fbff; }}
  .q-badges {{ display: flex; flex-wrap: wrap; gap: 0.35rem; flex-shrink: 0; }}
  .q-tag {{
    font-family: ui-monospace, monospace; font-size: 0.68rem; text-transform: uppercase;
    padding: 0.22rem 0.56rem; border-radius: 999px; white-space: nowrap;
    background: rgba(56,189,248,0.14); color: #7dd3fc; border: 1px solid var(--border);
  }}
  .q-tag.multi {{ background: rgba(167,139,250,0.16); color: #ddd6fe; border-color: rgba(167,139,250,0.4); }}
  .opt {{
    display: flex; align-items: flex-start; gap: 0.75rem; width: 100%; text-align: left;
    background: rgba(8,15,29,0.92); color: var(--text); border: 1px solid rgba(148,163,184,0.28);
    border-radius: 11px; padding: 0.72rem 0.9rem; margin: 0.45rem 0; cursor: pointer;
    font-size: 0.94rem; line-height: 1.42; transition: all 0.14s ease;
  }}
  .opt:hover:not(:disabled) {{ border-color: var(--accent); background: rgba(56,189,248,0.1); }}
  .opt-key {{
    width: 24px; height: 24px; border-radius: 6px; display: inline-flex; align-items: center; justify-content: center;
    font-family: ui-monospace, monospace; font-size: 0.76rem; font-weight: 700; flex-shrink: 0;
    background: rgba(148,163,184,0.16); color: #cbd5e1; border: 1px solid rgba(148,163,184,0.32);
  }}
  .opt.selected {{ border-color: var(--accent2); background: rgba(34,211,238,0.16); box-shadow: 0 0 0 1px rgba(34,211,238,0.38); }}
  .opt.selected .opt-key {{ background: var(--accent2); color: #031524; border-color: var(--accent2); }}
  .opt.correct {{ background: rgba(6,78,59,0.7) !important; border-color: var(--ok) !important; }}
  .opt.correct .opt-key {{ background: var(--ok); color: #022c22; border-color: var(--ok); }}
  .opt.wrong {{ background: rgba(127,29,29,0.6) !important; border-color: var(--err) !important; }}
  .opt.wrong .opt-key {{ background: var(--err); color: #fff; border-color: var(--err); }}
  .exp {{
    margin-top: 0.85rem; padding: 0.85rem 1rem; background: rgba(5,12,24,0.95);
    border-left: 3px solid var(--accent); border-radius: 8px; display: none;
    color: #dce8f8; font-size: 0.88rem; line-height: 1.52;
  }}
  .exp.ok {{ border-left-color: var(--ok); }}
  .exp.err {{ border-left-color: var(--err); }}
  .exp.show {{ display: block; }}
  .footer-bar {{
    margin-top: 1.5rem; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.8rem;
    padding: 1rem 1.2rem; background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
  }}
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div>
      <h1>{safe_title}</h1>
      <div class="sub" id="modeHint">Select an option for each question, then click <strong>Submit Quiz &amp; Get Feedback</strong></div>
    </div>
    <div class="hud-pills">
      {scoring_badge}
      <span class="pill" id="timerPill">00:00</span>
      <span class="pill accent" id="progressPill">0 / {len(questions)} Selected</span>
      <button class="btn" id="modeToggleBtn" onclick="toggleInstantMode()" title="Switch between Exam Submit mode and Instant Check mode">Mode: Exam</button>
      <button class="btn primary" id="topSubmitBtn" onclick="submitQuiz()">Submit Quiz</button>
    </div>
    <div class="progress-track"><div class="progress-fill" id="progressFill"></div></div>
  </div>

  <div class="results-banner" id="resultsBanner">
    <div class="res-top">
      <div style="display:flex;align-items:center;gap:1rem;">
        <div class="grade-circle" id="gradeCircle">A</div>
        <div>
          <div style="font-size:1.25rem;font-weight:800;" id="scoreHeadline">Score: 0 / {len(questions)}</div>
          <div style="color:var(--muted);font-size:0.88rem;margin-top:0.2rem;" id="feedbackHeadline"></div>
        </div>
      </div>
      <div class="pill" id="timeSummaryPill">Time: 00:00</div>
    </div>
    <div class="topic-grid" id="topicBreakdown"></div>
    <div class="res-actions">
      <button class="btn primary" id="coachBtn" onclick="sendToJarvisCoaching()">Get JARVIS Voice &amp; AI Coaching</button>
      <button class="btn ok" id="retryMissedBtn" style="display:none;" onclick="retryMissedOnly()">Retry Missed Questions</button>
      <button class="btn" onclick="retakeAll()">Retake Full Quiz</button>
    </div>
  </div>

  <div id="quiz"></div>

  <div class="footer-bar" id="footerBar">
    <div class="sub" id="footerHint">Select answers above to grade your attempt and unlock detailed feedback.</div>
    <button class="btn primary" id="bottomSubmitBtn" onclick="submitQuiz()">Submit Quiz &amp; Get Feedback</button>
  </div>
</div>

<script>
const ALL_QUESTIONS = {data_json};
const SCORING_MODE = {json.dumps(scoring_mode)};
let activeQuestions = ALL_QUESTIONS.map((q, i) => ({{ ...q, _origIdx: i }}));
let selections = {{}}; // qIdx -> array of chosen option indices
let submitted = false;
let instantMode = false;
let startedAt = Date.now();
let lastSummary = null;

function formatTime(sec) {{
  const m = String(Math.floor(sec / 60)).padStart(2, '0');
  const s = String(sec % 60).padStart(2, '0');
  return `${{m}}:${{s}}`;
}}

setInterval(() => {{
  if (submitted) return;
  const elapsed = Math.floor((Date.now() - startedAt) / 1000);
  document.getElementById('timerPill').textContent = formatTime(elapsed);
}}, 1000);

function matchOptionIdx(opts, rawAns) {{
  const ans = String(rawAns || '').trim();
  const ansUpper = ans.toUpperCase();
  for (let i = 0; i < opts.length; i++) {{
    const letter = String.fromCharCode(65 + i);
    const opt = String(opts[i] || '').trim();
    if (ansUpper === letter || ansUpper.startsWith(letter + ')') || ansUpper.startsWith(letter + '.')) return i;
    if (opt.toUpperCase() === ansUpper || opt.toUpperCase().startsWith(ansUpper + ')') || opt.toUpperCase().startsWith(ansUpper + '.')) return i;
  }}
  return -1;
}}

function getCorrectIndices(item) {{
  const opts = item.options || [];
  const rawList = Array.isArray(item.answers) && item.answers.length
    ? item.answers
    : (Array.isArray(item.answer) ? item.answer : String(item.answer || '').split(/\\s*[,;]\\s*/).filter(Boolean));
  const found = [];
  for (const r of rawList) {{
    const idx = matchOptionIdx(opts, r);
    if (idx >= 0 && !found.includes(idx)) found.push(idx);
  }}
  return found.length ? found.sort((a, b) => a - b) : [0];
}}

function isMultiQuestion(item) {{
  if (item.multiple_choice || item.multi_select) return true;
  return getCorrectIndices(item).length > 1;
}}

function cleanOptionText(opt, idx) {{
  const letter = String.fromCharCode(65 + idx);
  return String(opt || '').replace(new RegExp('^' + letter + '[\\\\)\\\\.\\\\:\\\\-]\\\\s*', 'i'), '');
}}

function updateProgress() {{
  const total = activeQuestions.length;
  const count = Object.values(selections).filter(arr => Array.isArray(arr) && arr.length > 0).length;
  document.getElementById('progressPill').textContent = submitted
    ? (lastSummary && SCORING_MODE === 'polito'
        ? `Points: ${{lastSummary.points}} / ${{lastSummary.max_points}}`
        : `Score: ${{lastSummary ? lastSummary.correct : 0}} / ${{total}}`)
    : `${{count}} / ${{total}} Selected`;
  document.getElementById('progressFill').style.width = `${{total ? Math.round((count / total) * 100) : 0}}%`;
  document.getElementById('footerHint').textContent = count < total
    ? `${{total - count}} question${{total - count === 1 ? '' : 's'}} remaining — you can submit anytime.`
    : 'All questions answered! Click Submit Quiz & Get Feedback to see your detailed diagnosis.';
}}

function toggleInstantMode() {{
  if (submitted) return;
  instantMode = !instantMode;
  document.getElementById('modeToggleBtn').textContent = instantMode ? 'Mode: Instant' : 'Mode: Exam';
  document.getElementById('modeHint').innerHTML = instantMode
    ? '<strong>Instant Check Mode:</strong> Click an option to immediately check &amp; see its explanation.'
    : 'Select an option for each question, then click <strong>Submit Quiz &amp; Get Feedback</strong>.';
}}

function renderQuiz() {{
  const root = document.getElementById('quiz');
  root.innerHTML = '';
  activeQuestions.forEach((item, idx) => {{
    const multi = isMultiQuestion(item);
    const chosen = selections[idx] || [];
    const card = document.createElement('div');
    card.className = 'card' + (chosen.length ? ' answered' : '');
    card.id = 'qcard-' + idx;

    const head = document.createElement('div');
    head.className = 'q-head';
    const qEl = document.createElement('div');
    qEl.className = 'q-text';
    qEl.textContent = `${{idx + 1}}. ${{item.question}}`;
    head.appendChild(qEl);

    const badges = document.createElement('div');
    badges.className = 'q-badges';
    if (item.source_ref) {{
      const sTag = document.createElement('span');
      sTag.className = 'q-tag';
      sTag.textContent = item.source_ref;
      badges.appendChild(sTag);
    }}
    if (multi) {{
      const mTag = document.createElement('span');
      mTag.className = 'q-tag multi';
      mTag.textContent = 'Multi-Select';
      badges.appendChild(mTag);
    }}
    if (item.topic) {{
      const tag = document.createElement('span');
      tag.className = 'q-tag';
      tag.textContent = item.topic;
      badges.appendChild(tag);
    }}
    if (badges.childNodes.length) head.appendChild(badges);
    card.appendChild(head);

    const correctIdxs = getCorrectIndices(item);
    (item.options || []).forEach((opt, oIdx) => {{
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'opt' + (chosen.includes(oIdx) ? ' selected' : '');
      btn.dataset.qidx = idx;
      btn.dataset.oidx = oIdx;
      const letter = String.fromCharCode(65 + oIdx);
      btn.innerHTML = `<span class="opt-key">${{letter}}</span><span>${{escapeHtml(cleanOptionText(opt, oIdx))}}</span>`;
      btn.onclick = () => selectOption(idx, oIdx, correctIdxs, multi);
      card.appendChild(btn);
    }});

    const exp = document.createElement('div');
    exp.className = 'exp';
    exp.id = 'qexp-' + idx;
    const correctLetters = correctIdxs.map(ci => String.fromCharCode(65 + ci)).join(', ');
    exp.innerHTML = `<strong>Correct Answer (${{correctLetters}}):</strong> ${{escapeHtml(item.explanation || 'Review this concept in your notes.')}}`;
    card.appendChild(exp);
    root.appendChild(card);
  }});
  updateProgress();
}}

function escapeHtml(s) {{
  return String(s || '').replace(/[&<>"]/g, c => ({{ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }}[c]));
}}

function selectOption(qIdx, oIdx, correctIdxs, multi) {{
  if (submitted) return;
  const card = document.getElementById('qcard-' + qIdx);
  if (instantMode && !multi && card.dataset.locked === '1') return;

  if (multi) {{
    const cur = new Set(selections[qIdx] || []);
    if (cur.has(oIdx)) cur.delete(oIdx); else cur.add(oIdx);
    selections[qIdx] = Array.from(cur).sort((a, b) => a - b);
  }} else {{
    selections[qIdx] = [oIdx];
  }}
  card.classList.toggle('answered', selections[qIdx].length > 0);
  const btns = card.querySelectorAll('.opt');
  btns.forEach((b, i) => b.classList.toggle('selected', selections[qIdx].includes(i)));

  if (instantMode && !multi) {{
    card.dataset.locked = '1';
    const isRight = correctIdxs.length === 1 && correctIdxs[0] === oIdx;
    btns.forEach((b, i) => {{
      b.disabled = true;
      if (correctIdxs.includes(i)) b.classList.add('correct');
      else if (i === oIdx && !isRight) b.classList.add('wrong');
    }});
    card.classList.add(isRight ? 'graded-ok' : 'graded-err');
    const exp = document.getElementById('qexp-' + qIdx);
    exp.classList.add('show', isRight ? 'ok' : 'err');
    const answeredCount = Object.values(selections).filter(a => a && a.length).length;
    if (answeredCount === activeQuestions.length) {{
      submitQuiz();
      return;
    }}
  }}
  updateProgress();
}}

function submitQuiz() {{
  if (submitted) return;
  submitted = true;
  const elapsedSec = Math.floor((Date.now() - startedAt) / 1000);
  let correct = 0;
  let totalPoints = 0;
  let maxPoints = 0;
  const missed = [];
  const topicStats = {{}};

  activeQuestions.forEach((item, idx) => {{
    const correctIdxs = getCorrectIndices(item);
    const chosenIdxs = selections[idx] || [];
    const multi = isMultiQuestion(item);
    const exactMatch = chosenIdxs.length === correctIdxs.length && chosenIdxs.every((v, i) => v === correctIdxs[i]);
    const topic = (item.topic || 'Core Concepts').trim();
    if (!topicStats[topic]) topicStats[topic] = {{ ok: 0, total: 0 }};
    topicStats[topic].total++;

    let qPts = 0;
    const qMax = SCORING_MODE === 'polito' ? (multi ? 3 : 2) : 1;
    maxPoints += qMax;
    if (SCORING_MODE === 'polito') {{
      if (!chosenIdxs.length) qPts = 0;
      else if (!multi) qPts = exactMatch ? 2 : -1;
      else {{
        const rightPicked = chosenIdxs.filter(i => correctIdxs.includes(i)).length;
        const wrongPicked = chosenIdxs.filter(i => !correctIdxs.includes(i)).length;
        qPts = Math.max(-1, Number(((rightPicked / correctIdxs.length) * qMax - wrongPicked).toFixed(2)));
      }}
    }} else {{
      qPts = exactMatch ? 1 : 0;
    }}
    totalPoints += qPts;

    if (exactMatch) {{
      correct++;
      topicStats[topic].ok++;
    }} else {{
      missed.push({{
        index: idx + 1,
        question: item.question,
        topic,
        chosen: chosenIdxs.length ? chosenIdxs.map(ci => item.options[ci] || '').join(' ; ') : '(Unanswered)',
        correct: correctIdxs.map(ci => item.options[ci] || '').join(' ; '),
        explanation: item.explanation || '',
        rawItem: item
      }});
    }}

    const card = document.getElementById('qcard-' + idx);
    card.classList.add(exactMatch ? 'graded-ok' : 'graded-err');
    card.querySelectorAll('.opt').forEach((b, i) => {{
      b.disabled = true;
      if (correctIdxs.includes(i)) b.classList.add('correct');
      else if (chosenIdxs.includes(i)) b.classList.add('wrong');
    }});
    const exp = document.getElementById('qexp-' + idx);
    const correctLetters = correctIdxs.map(ci => String.fromCharCode(65 + ci)).join(', ');
    const ptsBadge = SCORING_MODE === 'polito' ? ` (${{qPts >= 0 ? '+' : ''}}${{qPts}} / ${{qMax}} pts)` : '';
    const prefix = exactMatch
      ? `<span style="color:#34d399;font-weight:700;">✓ Correct!${{ptsBadge}}</span> `
      : (!chosenIdxs.length
        ? `<span style="color:#fbbf24;font-weight:700;">○ Skipped.${{ptsBadge}}</span> `
        : `<span style="color:#fb7185;font-weight:700;">✗ Incorrect.${{ptsBadge}}</span> `);
    exp.innerHTML = `${{prefix}}<strong>Answer (${{correctLetters}}):</strong> ${{escapeHtml(item.explanation || '')}}`;
    exp.classList.add('show', exactMatch ? 'ok' : 'err');
  }});

  const total = activeQuestions.length;
  const pct = total ? Math.round((correct / total) * 100) : 0;
  const grade = pct >= 90 ? 'A+' : pct >= 80 ? 'A' : pct >= 70 ? 'B' : pct >= 60 ? 'C' : 'D';
  const msg = pct >= 90 ? 'Outstanding mastery! You nailed almost every concept.'
    : pct >= 75 ? 'Strong performance! Review the highlighted explanations below to lock in 100%.'
    : pct >= 55 ? 'Solid start — focus on the weak topics highlighted below and retry missed questions.'
    : 'Needs targeted review — click "Get JARVIS Voice & AI Coaching" for a step-by-step walkthrough of what you missed.';

  const gc = document.getElementById('gradeCircle');
  gc.textContent = grade;
  gc.className = 'grade-circle' + (pct >= 80 ? '' : pct >= 60 ? ' mid' : ' low');
  const ptsRounded = Number(totalPoints.toFixed(2));
  document.getElementById('scoreHeadline').textContent = SCORING_MODE === 'polito'
    ? `Score: ${{ptsRounded}} / ${{maxPoints}} pts (${{correct}} / ${{total}} exact — ${{pct}}%)`
    : `Score: ${{correct}} / ${{total}} (${{pct}}%)`;
  document.getElementById('feedbackHeadline').textContent = msg;
  document.getElementById('timeSummaryPill').textContent = `Time: ${{formatTime(elapsedSec)}}`;

  const tb = document.getElementById('topicBreakdown');
  tb.innerHTML = Object.entries(topicStats).map(([t, st]) => {{
    const tp = Math.round((st.ok / st.total) * 100);
    const col = tp >= 80 ? '#10b981' : tp >= 50 ? '#f59e0b' : '#f43f5e';
    return `<div class="topic-chip">
      <div style="display:flex;justify-content:space-between;gap:0.5rem;">
        <strong>${{escapeHtml(t)}}</strong>
        <span style="color:${{col}};font-family:monospace;">${{st.ok}}/${{st.total}} (${{tp}}%)</span>
      </div>
      <div class="topic-bar"><div style="width:${{tp}}%;background:${{col}};"></div></div>
    </div>`;
  }}).join('');

  document.getElementById('retryMissedBtn').style.display = missed.length ? 'inline-flex' : 'none';
  document.getElementById('topSubmitBtn').disabled = true;
  document.getElementById('bottomSubmitBtn').disabled = true;
  document.getElementById('resultsBanner').classList.add('open');

  lastSummary = {{
    title: {json.dumps(title)},
    correct,
    total,
    points: ptsRounded,
    max_points: maxPoints,
    percent: pct,
    grade,
    elapsed: formatTime(elapsedSec),
    weak_topics: Object.entries(topicStats).filter(([, s]) => s.ok < s.total).map(([t]) => t),
    missed: missed.map(m => ({{ index: m.index, topic: m.topic, question: m.question, chosen: m.chosen, correct: m.correct }}))
  }};
  updateProgress();
  window.scrollTo({{ top: 0, behavior: 'smooth' }});

  try {{
    window.parent.postMessage({{ type: 'jarvis_quiz_completed', summary: lastSummary, auto_coach: true }}, '*');
  }} catch (e) {{}}
}}

function sendToJarvisCoaching() {{
  if (!lastSummary) return;
  try {{
    window.parent.postMessage({{ type: 'jarvis_quiz_coach_request', summary: lastSummary }}, '*');
  }} catch (e) {{}}
}}

function retryMissedOnly() {{
  if (!lastSummary) return;
  const missedQuestions = [];
  activeQuestions.forEach((item, idx) => {{
    const ci = getCorrectIndices(item);
    const ch = selections[idx] || [];
    const exact = ch.length === ci.length && ch.every((v, i) => v === ci[i]);
    if (!exact) missedQuestions.push(item);
  }});
  if (!missedQuestions.length) return;
  activeQuestions = missedQuestions;
  resetState();
}}

function retakeAll() {{
  activeQuestions = ALL_QUESTIONS.map((q, i) => ({{ ...q, _origIdx: i }}));
  resetState();
}}

function resetState() {{
  selections = {{}};
  submitted = false;
  lastSummary = null;
  startedAt = Date.now();
  document.getElementById('resultsBanner').classList.remove('open');
  document.getElementById('topSubmitBtn').disabled = false;
  document.getElementById('bottomSubmitBtn').disabled = false;
  renderQuiz();
}}

renderQuiz();
</script>
</body>
</html>"""


def _render_flashcards_html(title: str, cards: list[dict[str, Any]]) -> str:
    data_json = json.dumps(cards, ensure_ascii=False)
    safe_title = html.escape(title)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{safe_title} — Jarvis Flashcards</title>
<style>
  body {{ font-family: Inter, system-ui, sans-serif; background: #0b1020; color: #e2e8f0; display: flex; flex-direction: column; align-items: center; padding: 2rem; margin: 0; }}
  h1 {{ color: #38bdf8; margin-bottom: .25rem; }}
  .sub {{ color: #94a3b8; margin-bottom: 1.5rem; }}
  .card {{ width: min(680px, 92vw); min-height: 280px; background: #131c31; border: 1px solid #334155; border-radius: 18px;
          padding: 2rem; display: flex; flex-direction: column; justify-content: center; align-items: center; text-align: center;
          cursor: pointer; box-shadow: 0 18px 40px rgba(0,0,0,.4); transition: transform .15s; }}
  .card:hover {{ border-color: #38bdf8; }}
  .badge {{ font-size: .78rem; text-transform: uppercase; letter-spacing: .1em; color: #38bdf8; margin-bottom: 1rem; }}
  .text {{ font-size: 1.3rem; line-height: 1.55; white-space: pre-wrap; }}
  .controls {{ margin-top: 1.5rem; display: flex; gap: .75rem; flex-wrap: wrap; justify-content: center; }}
  button {{ background: #1e293b; color: #e2e8f0; border: 1px solid #334155; padding: .65rem 1.2rem; border-radius: 10px; cursor: pointer; font-weight: 600; }}
  button:hover {{ border-color: #38bdf8; background: #0f172a; }}
  .progress {{ margin-top: 1rem; color: #94a3b8; }}
</style>
</head>
<body>
  <h1>{safe_title}</h1>
  <div class="sub">Click card or press Space to flip • Arrow keys to navigate</div>
  <div class="card" id="card" onclick="flip()">
    <div class="badge" id="side">FRONT</div>
    <div class="text" id="text"></div>
  </div>
  <div class="controls">
    <button onclick="prev()">← Prev</button>
    <button onclick="flip()">Flip (Space)</button>
    <button onclick="next()">Next →</button>
    <button onclick="shuffle()">Shuffle</button>
  </div>
  <div class="progress" id="progress"></div>
<script>
let cards = {data_json};
let idx = 0, showBack = false;
function render() {{
  if (!cards.length) return;
  document.getElementById('side').textContent = showBack ? 'BACK (ANSWER)' : 'FRONT (QUESTION)';
  document.getElementById('text').textContent = showBack ? cards[idx].back : cards[idx].front;
  document.getElementById('progress').textContent = `Card ${{idx + 1}} of ${{cards.length}}`;
}}
function flip() {{ showBack = !showBack; render(); }}
function next() {{ idx = (idx + 1) % cards.length; showBack = false; render(); }}
function prev() {{ idx = (idx - 1 + cards.length) % cards.length; showBack = false; render(); }}
function shuffle() {{ cards.sort(() => Math.random() - 0.5); idx = 0; showBack = false; render(); }}
document.addEventListener('keydown', e => {{
  if (e.code === 'Space') {{ e.preventDefault(); flip(); }}
  if (e.code === 'ArrowRight') next();
  if (e.code === 'ArrowLeft') prev();
}});
render();
</script>
</body>
</html>"""


def register_study_tools(
    registry: ToolRegistry,
    settings: JarvisSettings,
    llm_pool: OpenRouterFreePool,
) -> None:
    async def generate_mcqs(
        source: str = "",
        count: int = 10,
        difficulty: str = "medium",
        title: str = "Practice Quiz",
        questions: list[dict[str, Any]] | None = None,
        scoring: str = "standard",
        topic: str = "",
    ) -> ToolResult:
        eff_source = (source or topic or "").strip()
        model_used = "pre-authored"
        if isinstance(questions, list) and len(questions) > 0:
            final_questions = [q for q in questions if isinstance(q, dict) and q.get("question") and q.get("options")]
            if not final_questions:
                return ToolResult(ok=False, output="Provided `questions` list had no valid {question, options, answer} objects.")
        else:
            if not eff_source:
                return ToolResult(ok=False, output="Provide either `questions` (pre-extracted list) or `source` (topic/text/file path).")
            material = _load_source_material(eff_source)
            prompt = (
                f"Create exactly {count} high-quality multiple-choice questions at '{difficulty}' difficulty "
                "based on the material below. Return ONLY a valid JSON array where each element has:\n"
                '{"question": "...", "topic": "short subtopic label", "options": ["A) ...", "B) ...", "C) ...", "D) ..."], '
                '"answer": "A", "explanation": "clear concise explanation of why the answer is right and others are wrong"}\n\n'
                f"MATERIAL:\n{material}"
            )
            resp = await llm_pool.chat_completion(
                messages=[
                    {"role": "system", "content": "You are an expert professor generating exam-grade MCQs. Output ONLY valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                task_type="study",
                temperature=0.3,
            )
            final_questions = _extract_json_array(resp.content)
            model_used = resp.model_used

        out_dir = settings.outputs_dir / "study"
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = f"mcq_{_slug(title)}_{int(time.time())}"

        json_path = out_dir / f"{stem}.json"
        md_path = out_dir / f"{stem}.md"
        html_path = out_dir / f"{stem}.html"

        json_path.write_text(json.dumps(final_questions, indent=2, ensure_ascii=False), encoding="utf-8")

        md_lines = [f"# {title}\n"]
        for i, q in enumerate(final_questions, 1):
            md_lines.append(f"**{i}. {q.get('question', '')}**")
            for opt in q.get("options", []):
                md_lines.append(f"- {opt}")
            ans_str = ", ".join(q["answers"]) if isinstance(q.get("answers"), list) else str(q.get("answer", ""))
            md_lines.append(f"\n> **Answer:** {ans_str} — {q.get('explanation', '')}\n")
        md_path.write_text("\n".join(md_lines), encoding="utf-8")
        html_path.write_text(_render_mcq_html(title, final_questions, scoring=scoring), encoding="utf-8")

        web_url = f"/outputs/study/{html_path.name}"
        reopen_directive = f'::jarvis-study{{file="study/{html_path.name}" title="{title.replace(chr(34), chr(39))}" kind="mcq"}}'
        return ToolResult(
            ok=True,
            output=(
                f"Opened full-screen interactive Study Modal with {len(final_questions)} MCQs ({model_used}).\n"
                f"Include this button line in your reply so the user can also reopen the modal anytime:\n"
                f"{reopen_directive}\n"
                f"- Interactive Quiz URL: {web_url}\n"
                f"- Markdown + Answer Key: {md_path}\n"
                f"- JSON: {json_path}"
            ),
            data={
                "kind": "mcq",
                "title": title,
                "count": len(final_questions),
                "web_url": web_url,
                "directive": reopen_directive,
                "html_path": str(html_path),
                "md_path": str(md_path),
                "json_path": str(json_path),
                "model": model_used,
            },
        )

    async def generate_flashcards(
        source: str = "",
        count: int = 15,
        deck_name: str = "Jarvis Study Deck",
        cards: list[dict[str, Any]] | None = None,
        topic: str = "",
    ) -> ToolResult:
        eff_source = (source or topic or "").strip()
        model_used = "pre-authored"
        if isinstance(cards, list) and len(cards) > 0:
            final_cards = [c for c in cards if isinstance(c, dict) and c.get("front") and c.get("back")]
            if not final_cards:
                return ToolResult(ok=False, output="Provided `cards` list had no valid {front, back} objects.")
        else:
            if not eff_source:
                return ToolResult(ok=False, output="Provide either `cards` (pre-authored list) or `source` (topic/text/file path).")
            material = _load_source_material(eff_source)
            prompt = (
                f"Create exactly {count} concise, high-retention study flashcards from the material below. "
                'Return ONLY a valid JSON array where each object has: {"front": "question/concept", "back": "clear concise answer", "tag": "topic"}.\n\n'
                f"MATERIAL:\n{material}"
            )
            resp = await llm_pool.chat_completion(
                messages=[
                    {"role": "system", "content": "You create Anki-style spaced repetition flashcards. Output ONLY valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                task_type="study",
                temperature=0.3,
            )
            final_cards = _extract_json_array(resp.content)
            model_used = resp.model_used

        out_dir = settings.outputs_dir / "study"
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = f"flashcards_{_slug(deck_name)}_{int(time.time())}"

        tsv_path = out_dir / f"{stem}_anki.tsv"
        html_path = out_dir / f"{stem}.html"
        json_path = out_dir / f"{stem}.json"

        tsv_lines = []
        for c in final_cards:
            front = str(c.get("front", "")).replace("\t", " ").replace("\n", "<br>")
            back = str(c.get("back", "")).replace("\t", " ").replace("\n", "<br>")
            tag = str(c.get("tag", "jarvis")).replace(" ", "_")
            tsv_lines.append(f"{front}\t{back}\t{tag}")
        tsv_path.write_text("\n".join(tsv_lines), encoding="utf-8")
        json_path.write_text(json.dumps(final_cards, indent=2, ensure_ascii=False), encoding="utf-8")
        html_path.write_text(_render_flashcards_html(deck_name, final_cards), encoding="utf-8")

        extra_apkg = ""
        apkg_path_str = ""
        try:
            import genanki  # type: ignore

            model = genanki.Model(
                1607392319,
                "Jarvis Basic Card",
                fields=[{"name": "Front"}, {"name": "Back"}],
                templates=[
                    {
                        "name": "Card 1",
                        "qfmt": "{{Front}}",
                        "afmt": '{{FrontSide}}<hr id="answer">{{Back}}',
                    }
                ],
            )
            deck = genanki.Deck(abs(hash(deck_name)) % (10**9), deck_name)
            for c in final_cards:
                deck.add_note(
                    genanki.Note(
                        model=model,
                        fields=[str(c.get("front", "")), str(c.get("back", ""))],
                    )
                )
            apkg_path = out_dir / f"{stem}.apkg"
            genanki.Package(deck).write_to_file(str(apkg_path))
            apkg_path_str = str(apkg_path)
            extra_apkg = f"\n- Anki Package (.apkg): {apkg_path}"
        except Exception:
            pass

        web_url = f"/outputs/study/{html_path.name}"
        reopen_directive = f'::jarvis-study{{file="study/{html_path.name}" title="{deck_name.replace(chr(34), chr(39))}" kind="flashcards"}}'
        return ToolResult(
            ok=True,
            output=(
                f"Opened full-screen interactive Flashcards Modal with {len(final_cards)} cards ({model_used}).\n"
                f"Include this button line in your reply so the user can also reopen the deck anytime:\n"
                f"{reopen_directive}\n"
                f"- Interactive Deck URL: {web_url}\n"
                f"- Anki Import File (.tsv): {tsv_path}{extra_apkg}\n"
                f"- JSON: {json_path}"
            ),
            data={
                "kind": "flashcards",
                "title": deck_name,
                "count": len(final_cards),
                "web_url": web_url,
                "directive": reopen_directive,
                "html_path": str(html_path),
                "tsv_path": str(tsv_path),
                "apkg_path": apkg_path_str,
                "json_path": str(json_path),
                "model": model_used,
            },
        )

    registry.register(
        ToolSpec(
            name="generate_mcqs",
            description=(
                "Launch JARVIS's full-screen interactive Study Modal for multiple-choice quizzes (with grading, "
                "PoliTo or standard scoring, multi-select, topic breakdown, retry-missed, and AI coaching). "
                "Pass `questions=[...]` directly when you already extracted authentic exam questions, OR pass `source` (topic/file path)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "Topic, lecture text, or local file path (PDF/DOCX/TXT/MD)."},
                    "topic": {"type": "string", "description": "Alias for source."},
                    "count": {"type": "integer", "description": "Number of MCQs when generating from source (default 10)."},
                    "difficulty": {"type": "string", "enum": ["easy", "medium", "hard"]},
                    "title": {"type": "string", "description": "Quiz title."},
                    "scoring": {"type": "string", "enum": ["standard", "polito"], "description": "Scoring mode ('standard' or 'polito' for +2/-1/0)."},
                    "questions": {
                        "type": "array",
                        "description": "Optional pre-extracted list of {question, options, answer/answers, topic, source_ref, multiple_choice, explanation}.",
                        "items": {"type": "object"},
                    },
                },
            },
            handler=generate_mcqs,
            category="study",
            risk_level="low",
        )
    )

    registry.register(
        ToolSpec(
            name="generate_flashcards",
            description=(
                "Launch JARVIS's full-screen interactive Flashcards Modal + Anki export (.tsv/.apkg). "
                "Pass `cards=[{front, back, tag}]` directly or pass `source` (notes/topic/file path)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "Topic, lecture text, or local file path (PDF/DOCX/TXT/MD)."},
                    "topic": {"type": "string", "description": "Alias for source."},
                    "count": {"type": "integer", "description": "Number of flashcards when generating from source (default 15)."},
                    "deck_name": {"type": "string", "description": "Flashcard deck name."},
                    "cards": {
                        "type": "array",
                        "description": "Optional pre-authored list of {front, back, tag}.",
                        "items": {"type": "object"},
                    },
                },
            },
            handler=generate_flashcards,
            category="study",
            risk_level="low",
        )
    )
