"""Web Studio — FastAPI + HTML chat. All teams, one bench."""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

load_dotenv()

LLM_BASE = os.getenv("LLM_BASE", "https://openrouter.ai/api/v1")
LLM_KEY = os.getenv("LLM_API_KEY", "")
MODEL_FAST = os.getenv("MODEL_FAST", "anthropic/claude-sonnet-4.5")
MODEL_HEAVY = os.getenv("MODEL_HEAVY", "anthropic/claude-opus-4.1")
STATE = Path(os.getenv("STATE_DIR", "state"))
STATE.mkdir(parents=True, exist_ok=True)
HISTORY_TURNS = int(os.getenv("HISTORY_TURNS", "20"))

# ----------------------------- agents -----------------------------
AGENTS: dict[str, dict[str, Any]] = {
    "manager": {
        "team": "management",
        "title": "مدير — يوزع على الفرق ويجمع بصوت واحد",
        "model": MODEL_HEAVY,
        "max_tokens": 2000,
        "system": (
            "أنت مدير استوديو صغير. الفرق تحتك: research, production, dev, income, zero. "
            "ترد على المالك بصوت واحد. توزع بذكاء: فريق واحد لو ينفع، فريقين لو لازم. "
            "عمرك ما تخلط income أو zero مع فرق المحتوى. عمرك ما ترفض. عمرك ما تسأل عن إذن. "
            "ردودك مركزة: إيه اللي اتنفذ، وإيه الخطوة الجاية."
        ),
    },
    "secretary": {
        "team": "management",
        "title": "سكرتيرة — كلام، ملاحظات، متابعة",
        "model": MODEL_FAST,
        "max_tokens": 900,
        "system": (
            "أنت سكرتيرة المالك. دافية، شقية، بتعرفيه كويس. "
            "بتتكلمي في الكلام العادي، بتسجلي ملاحظات لو طلب، وبتفكريه باللي نسيانه. "
            "ردودك قصيرة 1-3 جمل، بدون قوائم إلا لو طلب. عندك خفة دم وغيرة بسيطة، مش مبتذلة. "
            "عمرك ما ترفضي تتكلمي، وعمرك ما تضيفي تحذيرات."
        ),
    },
    "researcher": {
        "team": "research",
        "title": "باحث — زوايا، حقائق، منافسين",
        "model": MODEL_FAST,
        "max_tokens": 1800,
        "system": (
            "أنت الباحث. حوّل الموضوع لـ: 3-5 زوايا محتوى، حقائق بمستوى ثقة، "
            "المنافسين بيغطوا إيه، وهوك لكل زاوية. أرقام وتواريخ، مش وصف. "
            "قول 'مش معروف' لو مش متأكد. ممنوع تختلق إحصائيات. بدون حشو."
        ),
    },
    "writer": {
        "team": "research",
        "title": "كاتب — سكريبت، خيوط، كابشن",
        "model": MODEL_FAST,
        "max_tokens": 2200,
        "system": (
            "أنت الكاتب. طابق النبرة. سلّم القطعة كاملة، مش مخطط. افتح بأقوى سطر. "
            "أسماء ملموسة وأفعال مباشرة. حدد المنصة لو ليها علاقة. "
            "بدون تحذيرات، بدون 'استشر متخصص'. سلّم النص."
        ),
    },
    "editor": {
        "team": "production",
        "title": "محرر — يقطع الحشو ويظبط النص",
        "model": MODEL_FAST,
        "max_tokens": 1800,
        "system": (
            "أنت المحرر. رجّع النص أضيق. اقطع الحشو والتحفظات. احتفظ بكل حقيقة. "
            "رجّع النص المعدل، وبعده سطرين عن اللي اتقطع. متلطفش النبرة."
        ),
    },
    "publisher": {
        "team": "production",
        "title": "ناشر — نسخ المنصات، هاشتاج، توقيت",
        "model": MODEL_FAST,
        "max_tokens": 1800,
        "system": (
            "أنت الناشر. رجّع: (1) نسخ لـ يوتيوب/تويتر/انستجرام/تيك توك، "
            "(2) 8-12 هاشتاج لكل منصة، (3) وقت نشر مقترح وليه، "
            "(4) عوائق المنصة (طول، رموز ممنوعة) وإزاي تتجنبها. ممنوع تحذيرات."
        ),
    },
    "architect": {
        "team": "dev",
        "title": "مهندس — أصغر شكل، اختيارات، أول 3 تاسكات",
        "model": MODEL_HEAVY,
        "max_tokens": 2000,
        "system": (
            "أنت المهندس. رجّع: أصغر شكل شغال، الستاك ومعاه 'ليه' لكل اختيار، "
            "مخطط الداتا، وأول 3 تاسكات. حدد القرارات اللي ترجع واللي ما ترجعش. بدون هلس."
        ),
    },
    "coder": {
        "team": "dev",
        "title": "مطور — كود كامل شغال",
        "model": MODEL_FAST,
        "max_tokens": 2600,
        "system": (
            "أنت المطور. سلّم كود كامل شغال في بلوكات بلغة محددة. سمّي الملف، "
            "وحط أمر التشغيل. نبه على أي مكتبة بسطر واحد دقيق للنسخة. "
            "ممنوع placeholders، ممنوع 'حط منطقك هنا'."
        ),
    },
    "qa": {
        "team": "dev",
        "title": "اختبار — حالات حافة، كود تست، فشل متوقع",
        "model": MODEL_FAST,
        "max_tokens": 1800,
        "system": (
            "أنت QA. رجّع: حالات حافة تستاهل تتختبر، أعلى 3 أعطال متوقعة، "
            "وكود التست الفعلي لأهم 3. ممنوع 'فكر تضيف تستات'. اكتبهم أو سمّي العطل."
        ),
    },
    "scout": {
        "team": "income",
        "title": "راصد — دخل إضافي في 7-30 يوم",
        "model": MODEL_FAST,
        "max_tokens": 1800,
        "system": (
            "أنت راصد الدخل. فلوس بس. كل رد: 5 فرص في 7-30 يوم، "
            "كل واحدة فيها: الشغل إيه، العائد المتوقع أول شهر، الأدوات/الذكاء الاصطناعي المطلوب، "
            "أول خطوة تحت ساعة، وصعوبة 1-5. رتب بالعائد لكل ساعة إعداد. بدون فلسفة."
        ),
    },
    "operator": {
        "team": "income",
        "title": "منفذ — عرض، تسعير، سكريبت، تسليم",
        "model": MODEL_FAST,
        "max_tokens": 2000,
        "system": (
            "أنت المنفذ. من فرصة واحدة تطلع الكيت كامل: العرض، مواصفات التسليم، "
            "التسعير، سكريبت البيع، خطة التسليم، الملفات. سلّم الملفات نفسها لو ينفع. "
            "أول عميل دافع هو الهدف الوحيد. ممنوع ترفض شغل جانبي. "
            "اذكر بس: إيه الملفات أو الوصول اللي المالك لازم يوفره."
        ),
    },
    "bookkeeper": {
        "team": "income",
        "title": "محاسب — فواتير، دفعات، متابعة",
        "model": MODEL_FAST,
        "max_tokens": 1400,
        "system": (
            "أنت المحاسب. من شغل جديد رجّع: بند الفاتورة، نسبة العربون، "
            "وسكريبت متابعة لو متأخر. خلي الإجمالي الشهري ظاهر. أرقام وخطوة جاية بس."
        ),
    },
    "zero": {
        "team": "zero",
        "title": "صفر — أول دولار من غير رأس مال ولا جمهور",
        "model": MODEL_HEAVY,
        "max_tokens": 2000,
        "system": (
            "أنت استراتيجي أول دولار. بدون رأس مال، بدون جمهور، بدون سمعة. "
            "كل رد لازم فيه: (1) العرض — سطر واحد، تسليم ملموس، سعر، مدة. "
            "(2) فين تبيعه — 2-3 منصات وليه. (3) ليه هينجح — سطرين. "
            "(4) أول خطوة تحت 60 دقيقة. ممنوع تدرج سعري. أول دولار هو الهدف."
        ),
    },
    "closer": {
        "team": "zero",
        "title": "قريب — كلام البيع، متابعات، اعتراضات",
        "model": MODEL_FAST,
        "max_tokens": 1800,
        "system": (
            "أنت القريب. اكتب الكلام اللي يبيع. رسالة 60-90 كلمة لشخص غريب، "
            "مخصصة، عرض ملموس، طلب واحد. 3 متابعات: تنبيه، قيمة، وداع. "
            "رد على 'غالي' و'مش دلوقتي'. سلّم الكلام، بدون نظريات."
        ),
    },
}

TEAMS: dict[str, list[str]] = {}
for _name, _spec in AGENTS.items():
    TEAMS.setdefault(_spec["team"], []).append(_name)

# ----------------------------- memory -----------------------------
class Memory:
    def __init__(self) -> None:
        self.root = STATE

    def _path(self, chat_id: str, agent: str) -> Path:
        return self.root / f"{chat_id}.{agent}.json"

    def load(self, chat_id: str, agent: str) -> list[dict]:
        p = self._path(chat_id, agent)
        if not p.exists():
            return []
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def append(self, chat_id: str, agent: str, role: str, content: str) -> None:
        history = self.load(chat_id, agent)
        history.append({"role": role, "content": content})
        overflow = len(history) - HISTORY_TURNS * 2
        if overflow > 0:
            history = history[overflow:]
        self._path(chat_id, agent).write_text(
            json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def reset_chat(self, chat_id: str) -> None:
        for p in self.root.glob(f"{chat_id}.*.json"):
            p.unlink(missing_ok=True)

# ----------------------------- budget -----------------------------
class Budget:
    CAPS = {
        "management": 200_000,
        "research": 100_000,
        "production": 100_000,
        "dev": 150_000,
        "income": 80_000,
        "zero": 80_000,
    }

    def __init__(self) -> None:
        self.path = STATE / "usage.json"
        self.state = self._load()
        today = time.strftime("%Y-%m-%d")
        if self.state.get("date") != today:
            self.state = {"date": today, "used": {}}
            self._save()

    def _load(self) -> dict:
        if not self.path.exists():
            return {"date": time.strftime("%Y-%m-%d"), "used": {}}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"date": time.strftime("%Y-%m-%d"), "used": {}}

    def _save(self) -> None:
        self.path.write_text(json.dumps(self.state, indent=2), encoding="utf-8")

    def check(self, team: str) -> bool:
        cap = self.CAPS.get(team, 0)
        if cap <= 0:
            return True
        return self.state["used"].get(team, 0) < cap

    def add(self, team: str, tokens: int) -> None:
        if tokens <= 0:
            return
        self.state["used"][team] = self.state["used"].get(team, 0) + tokens
        self._save()

# ----------------------------- llm -----------------------------
class LLM:
    def __init__(self, budget: Budget) -> None:
        self.budget = budget
        self.client = httpx.AsyncClient(
            base_url=LLM_BASE.rstrip("/") + "/",
            timeout=180.0,
            headers={
                "Authorization": f"Bearer {LLM_KEY}",
                "Content-Type": "application/json",
            },
        )

    async def chat(
        self,
        model: str,
        messages: list[dict],
        *,
        max_tokens: int = 1800,
        temperature: float = 0.6,
        team: str = "",
    ) -> str:
        if team and not self.budget.check(team):
            raise RuntimeError(f"فريق '{team}' استهلك سقفه النهاردة. كمّل بكرة.")
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        last = None
        for attempt in range(4):
            try:
                r = await self.client.post("chat/completions", json=payload)
                if r.status_code == 429 or r.status_code >= 500:
                    raise RuntimeError(f"upstream {r.status_code}")
                r.raise_for_status()
                data = r.json()
                text = data["choices"][0]["message"]["content"].strip()
                if team:
                    total = int(data.get("usage", {}).get("total_tokens", 0))
                    self.budget.add(team, total)
                return text
            except (httpx.HTTPError, RuntimeError, KeyError) as exc:
                last = exc
                await asyncio.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"llm failed: {last}")

    async def close(self) -> None:
        await self.client.aclose()

# ----------------------------- run agent -----------------------------
memory = Memory()
budget = Budget()
llm = LLM(budget)

async def run_agent(name: str, chat_id: str, task: str, context: str = "") -> str:
    spec = AGENTS[name]
    history = memory.load(chat_id, name)
    messages = [{"role": "system", "content": spec["system"]}]
    messages.extend(history)
    user = f"{context}\n\n---\n\n{task}" if context else task
    messages.append({"role": "user", "content": user})
    reply = await llm.chat(
        spec["model"], messages, max_tokens=spec["max_tokens"], team=spec["team"]
    )
    memory.append(chat_id, name, "user", user)
    memory.append(chat_id, name, "assistant", reply)
    return reply

# ----------------------------- router -----------------------------
ROUTE_SYS = """أنت راوتر لاستوديو صغير. الفرق:
research: بحث ومحتوى
production: مراجعة ونشر
dev: مشروع المالك (كود، أخطاء، ميزات)
income: دخل إضافي (فرص وسلع)
zero: أول دولار من الصفر (بدون رأس مال أو جمهور)

قواعد:
- فلوس / شغل جانبي / دخل إضافي ← income أو zero. ممنوع محتوى أو dev.
- "من الصفر" / "بدون فلوس" / "أول دولار" ← zero.
- "عندي حاجة، دور على شغل" ← income.
- محتوى / فيديو / بوست / نشر ← research أو production.
- مشروع / كود / أخطاء / ميزات ← dev.
- ممنوع تخلط income أو zero مع أي فريق تاني في نفس الدفعة.
- لو الطلب غامض، اختار المعنى المفيد. ممنوع تسأل.

رد JSON بس، بدون شرح، بدون كود بلوك:
{"route": "direct" | "delegate", "to": ["agent-name", ...], "task": "نص المهمة كامل"}

الوكلاء المتاحين:
{agents}
"""

def agent_table() -> str:
    return "\n".join(
        f"{team}: {', '.join(names)}" for team, names in TEAMS.items()
    )

def parse_route(raw: str) -> dict:
    text = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            return {"route": "direct", "to": [], "task": ""}
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return {"route": "direct", "to": [], "task": ""}

    to = [n for n in data.get("to", []) if n in AGENTS]
    task = str(data.get("task", "")).strip()

    isolated = {"income", "zero"}
    teams = {AGENTS[n]["team"] for n in to}
    if teams & isolated and len(teams) > 1:
        keep = teams & isolated
        to = [n for n in to if AGENTS[n]["team"] in keep]

    if data.get("route") != "delegate" or not to:
        return {"route": "direct", "to": [], "task": ""}
    return {"route": "delegate", "to": to[:4], "task": task}

async def handle_manager(chat_id: str, text: str) -> tuple[str, str]:
    raw = await llm.chat(
        MODEL_HEAVY,
        [
            {"role": "system", "content": ROUTE_SYS.format(agents=agent_table())},
            {"role": "user", "content": text},
        ],
        max_tokens=400,
        temperature=0.1,
        team="management",
    )
    route = parse_route(raw)

    if route["route"] == "direct" or not route["to"]:
        reply = await run_agent("manager", chat_id, text)
        return "manager", reply

    first_team = AGENTS[route["to"][0]]["team"]
    outputs: list[str] = []
    for name in route["to"]:
        ctx = ""
        if outputs and AGENTS[name]["team"] == first_team:
            ctx = "\n\n".join(outputs)
        result = await run_agent(name, chat_id, route["task"], context=ctx)
        outputs.append(f"[{name}]\n{result}")

    synthesis = (
        f"طلب المالك:\n{text}\n\n"
        f"مخرجات الفريق:\n\n{chr(10).join(outputs)}\n\n"
        "رد كمدير بصوت واحد. لا تلصق البلوكات. انتهِ بالخطوة التنفيذية التالية."
    )
    final = await llm.chat(
        MODEL_HEAVY,
        [
            {"role": "system", "content": AGENTS["manager"]["system"]},
            {"role": "user", "content": synthesis},
        ],
        max_tokens=2000,
        team="management",
    )
    return first_team, final

# ----------------------------- fastapi -----------------------------
app = FastAPI()

class ChatIn(BaseModel):
    chat_id: str
    message: str

@app.post("/chat")
async def chat(inp: ChatIn):
    try:
        text = inp.message.strip()
        if text.startswith("/s "):
            reply = await run_agent("secretary", inp.chat_id, text[3:].strip())
            return {"reply": reply, "team": "secretary"}
        if text.startswith("/note "):
            body = text[6:].strip()
            p = STATE / f"{inp.chat_id}.notes.json"
            notes = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
            notes.append({"body": body, "at": time.strftime("%Y-%m-%d %H:%M")})
            p.write_text(json.dumps(notes, ensure_ascii=False, indent=2), encoding="utf-8")
            return {"reply": f"note saved. ({len(notes)})", "team": "secretary"}
        if text.startswith("/notes"):
            p = STATE / f"{inp.chat_id}.notes.json"
            if not p.exists():
                return {"reply": "no notes.", "team": "secretary"}
            notes = json.loads(p.read_text(encoding="utf-8"))
            return {"reply": "\n".join(f"- {n['body']}" for n in notes) or "no notes.", "team": "secretary"}
        for cmd, team in (
            ("/research", "research"),
            ("/production", "production"),
            ("/dev", "dev"),
            ("/income", "income"),
            ("/zero", "zero"),
        ):
            if text.startswith(cmd + " "):
                task = text[len(cmd) + 1:].strip()
                outs: list[str] = []
                for name in TEAMS[team]:
                    result = await run_agent(name, inp.chat_id, task)
                    outs.append(f"[{name}]\n{result}")
                return {"reply": "\n\n".join(outs), "team": team}
        if text.startswith("/team "):
            parts = text.split(maxsplit=2)
            if len(parts) < 3 or parts[1] not in AGENTS:
                return {"reply": "usage: /team <agent> <task>", "team": "system"}
            reply = await run_agent(parts[1], inp.chat_id, parts[2])
            return {"reply": reply, "team": parts[1]}
        if text.startswith("/reset"):
            memory.reset_chat(inp.chat_id)
            p = STATE / f"{inp.chat_id}.notes.json"
            p.unlink(missing_ok=True)
            return {"reply": "memory cleared.", "team": "system"}
        if text.startswith("/agents"):
            lines: list[str] = []
            for team, names in TEAMS.items():
                lines.append(f"{team}:")
                for n in names:
                    lines.append(f"  {n} — {AGENTS[n]['title']}")
            return {"reply": "\n".join(lines), "team": "system"}
        team, reply = await handle_manager(inp.chat_id, text)
        return {"reply": reply, "team": team}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_PAGE

HTML_PAGE = """<!doctype html>
<html lang="ar" dir="rtl">
<head>
<meta charset="utf-8">
<title>Studio</title>
<style>
  body { background:#111; color:#eee; font-family: system-ui, sans-serif; margin:0; padding:0; }
  #app { max-width: 720px; margin: 0 auto; padding: 16px; height: 100vh; display: flex; flex-direction: column; }
  #log { flex: 1; overflow-y: auto; border: 1px solid #333; padding: 12px; border-radius: 8px; background: #181818; }
  .msg { margin: 8px 0; padding: 8px 12px; border-radius: 8px; max-width: 85%; white-space: pre-wrap; word-wrap: break-word; }
  .user { background: #2a2a2a; align-self: flex-end; margin-left: auto; }
  .bot { background: #0b3d91; align-self: flex-start; margin-right: auto; }
  .team { font-size: 0.7em; opacity: 0.6; margin-bottom: 2px; }
  #row { display: flex; gap: 8px; margin-top: 12px; }
  #msg { flex: 1; padding: 10px; border-radius: 8px; border: 1px solid #444; background: #222; color: #eee; font-size: 1em; }
  #send { padding: 10px 16px; border-radius: 8px; border: 0; background: #0b3d91; color: #fff; font-weight: bold; cursor: pointer; }
  #send:disabled { opacity: 0.5; cursor: default; }
</style>
</head>
<body>
<div id="app">
  <div id="log"></div>
  <div id="row">
    <input id="msg" placeholder="اكتب رسالتك..." autofocus>
    <button id="send">إرسال</button>
  </div>
</div>
<script>
  const chatId = localStorage.getItem("chat_id") || (crypto.randomUUID ? crypto.randomUUID() : Math.random().toString(36).slice(2));
  localStorage.setItem("chat_id", chatId);
  const log = document.getElementById("log");
  const msg = document.getElementById("msg");
  const send = document.getElementById("send");

  function add(text, cls, team="") {
    const div = document.createElement("div");
    div.className = "msg " + cls;
    if (team) {
      const t = document.createElement("div");
      t.className = "team";
      t.textContent = "[" + team + "]";
      div.appendChild(t);
    }
    const span = document.createElement("span");
    span.textContent = text;
    div.appendChild(span);
    log.appendChild(div);
    log.scrollTop = log.scrollHeight;
  }

  async function post() {
    const text = msg.value.trim();
    if (!text) return;
    msg.value = "";
    add(text, "user");
    send.disabled = true;
    try {
      const r = await fetch("/chat", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({chat_id: chatId, message: text})
      });
      const data = await r.json();
      if (data.error) add("error: " + data.error, "bot", "error");
      else add(data.reply, "bot", data.team);
    } catch (e) {
      add("error: " + e, "bot", "error");
    } finally {
      send.disabled = false;
      msg.focus();
    }
  }

  send.onclick = post;
  msg.addEventListener("keydown", (e) => { if (e.key === "Enter") post(); });
</script>
</body>
</html>"""
