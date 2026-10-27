"use strict";

/* Shared client logic for all DiagnoSim screens. */
/* Apply data-pct="NN" to element width on load (replaces Jinja inline styles) */
document.querySelectorAll("[data-pct]").forEach((el) => {
    el.style.width = el.dataset.pct + "%";
});
async function post(url, body) {
    const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body || {}),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok)
        throw new Error(data.error || `Request failed (${res.status})`);
    return data;
}

function goto(url) {
    window.location.href = url;
}

/* ------------------ SETUP ------------------ */
const setupForm = document.getElementById("setup-form");
if (setupForm) {
    const generateBtn = document.getElementById("generate-btn");
    const errBox = document.getElementById("setup-error");

    generateBtn.addEventListener("click", async () => {
        errBox.textContent = "";
        generateBtn.disabled = true;
        const original = generateBtn.textContent;
        generateBtn.textContent = "Preparing patient…";

        const picked = document.querySelector(
            'input[name="discipline"]:checked',
        );
        const discipline = picked ? picked.value : "General Practitioner";
        const focus = (document.getElementById("focus").value || "").trim();

        try {
            const data = await post("/api/start", { discipline, focus });
            goto(data.next);
        } catch (err) {
            errBox.textContent = err.message;
            generateBtn.disabled = false;
            generateBtn.textContent = original;
        }
    });
}

/* ------------------ MEET ------------------ */
const beginBtn = document.getElementById("begin-btn");
if (beginBtn) {
    beginBtn.addEventListener("click", async () => {
        beginBtn.disabled = true;
        const original = beginBtn.textContent;
        beginBtn.textContent = "Starting…";
        try {
            const data = await post("/api/begin");
            goto(data.next);
        } catch (err) {
            alert(err.message);
            beginBtn.disabled = false;
            beginBtn.textContent = original;
        }
    });
}

/* ------------------ INTERVIEW ------------------ */
const chatForm = document.getElementById("chat-form");
if (chatForm) {
    const input = document.getElementById("chat-input");
    const sendBtn = document.getElementById("send-btn");
    const log = document.getElementById("chat-log");
    const qFill = document.getElementById("q-fill");
    const qCount = document.getElementById("q-count");
    const qRemaining = document.getElementById("q-remaining");
    const pinList = document.getElementById("pin-list");
    const pinCount = document.getElementById("pin-count");
    const readyBtn = document.getElementById("ready-btn");

    function scrollChat() {
        log.scrollTop = log.scrollHeight;
    }
    scrollChat();

    function appendMessage(role, text, sender, messageId) {
        const wrap = document.createElement("div");
        wrap.className = `msg msg-${role}`;
        if (messageId) wrap.dataset.messageId = messageId;
        const meta = document.createElement("div");
        meta.className = "msg-meta";
        meta.textContent = sender || "";
        const body = document.createElement("div");
        body.className = "msg-body";
        body.textContent = text;
        wrap.appendChild(meta);
        wrap.appendChild(body);
        if (role === "patient" && messageId) {
            const actions = document.createElement("div");
            actions.className = "msg-actions";
            const btn = document.createElement("button");
            btn.className = "pin-btn";
            btn.dataset.messageId = messageId;
            btn.dataset.label = "Observation";
            btn.textContent = "Pin as evidence";
            actions.appendChild(btn);
            wrap.appendChild(actions);
        }
        log.appendChild(wrap);
        scrollChat();
    }

    function applySummary(s) {
        if (!s) return;
        qCount.textContent = `${s.questions_asked} questions asked`;
        qRemaining.textContent = `${s.remaining} / ${s.questions_budget} remaining`;
        qFill.style.width = `${(s.questions_asked / s.questions_budget) * 100}%`;
        pinCount.textContent = s.pin_count;
    }

    function renderPin(pin, messageId) {
        const wrap = document.createElement("div");
        wrap.className = "pin-item";
        wrap.dataset.pinId = pin.id;
        wrap.innerHTML = `
      <div class="pin-top">
        <span class="pill-sm">${pin.category}</span>
        <span class="pin-id">${pin.id}</span>
      </div>
      <div class="pin-text">${escapeHtml(pin.text)}</div>
      <div class="pin-footer">
        <span class="muted-tiny">Patient, turn ${pin.turn}</span>
        <button class="unpin" data-pin-id="${pin.id}" data-message-id="${messageId}">Remove</button>
      </div>`;
        pinList.appendChild(wrap);
    }

    function escapeHtml(str) {
        return String(str).replace(
            /[&<>"']/g,
            (m) =>
                ({
                    "&": "&amp;",
                    "<": "&lt;",
                    ">": "&gt;",
                    '"': "&quot;",
                    "'": "&#39;",
                })[m],
        );
    }

    // Send message
    chatForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const text = input.value.trim();
        if (!text) return;

        input.value = "";
        sendBtn.disabled = true;
        appendMessage("doctor", text, "You");

        try {
            const data = await post("/api/message", { message: text });
            appendMessage(
                "patient",
                data.reply.text,
                data.reply.sender_name,
                data.reply.message_id,
            );
            applySummary(data.summary);
            if (data.ended) {
                appendMessage("system", "The patient ended the interview.", "");
                readyBtn.disabled = true;
                input.disabled = true;
                sendBtn.disabled = true;
                setTimeout(() => goto("/review"), 1500);
            }
        } catch (err) {
            appendMessage("system", err.message, "");
        } finally {
            sendBtn.disabled = false;
            input.focus();
        }
    });

    // Pin/unpin via delegated clicks
    document.body.addEventListener("click", async (e) => {
        const pinBtn = e.target.closest(".pin-btn");
        if (pinBtn) {
            const messageId = pinBtn.dataset.messageId;
            const label = prompt(
                "Label this evidence (e.g. Onset, Severity, Family):",
                "Observation",
            );
            if (label === null) return;
            try {
                const data = await post("/api/pin", {
                    message_id: messageId,
                    label: label || "Observation",
                    category: label || "Other",
                });
                renderPin(data.pin, messageId);
                applySummary(data.summary);
                pinBtn.disabled = true;
                pinBtn.textContent = `Pinned as ${data.pin.id}`;
            } catch (err) {
                alert(err.message);
            }
            return;
        }

        const unpinBtn = e.target.closest(".unpin");
        if (unpinBtn && unpinBtn.dataset.pinId) {
            try {
                await post("/api/unpin", { id: unpinBtn.dataset.pinId });
                const item = document.querySelector(
                    `.pin-item[data-pin-id="${unpinBtn.dataset.pinId}"]`,
                );
                if (item) item.remove();
                const pinBtn = document.querySelector(`.pin-btn[data-message-id="${unpinBtn.dataset.messageId}"]`);
                if(pinBtn) {
                    pinBtn.disabled = false;
                    pinBtn.textContent = "Pin as evidence";
                }
            } catch (err) {
                alert(err.message);
            }
        }
    });

    // Ready to diagnose
    if (readyBtn) {
        readyBtn.addEventListener("click", () => goto("/reason"));
    }
}

/* ------------------ REASON ------------------ */
const candidateForm = document.getElementById("candidate-form");
if (candidateForm) {
    candidateForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const name = document.getElementById("candidate-name").value.trim();
        const confidence =
            parseInt(
                document.getElementById("candidate-confidence").value,
                10,
            ) || 25;
        if (!name) return;

        try {
            const data = await post("/api/candidate", { name, confidence });
            // Re-render list
            const list = document.getElementById("candidate-list");
            list.innerHTML = "";
            data.differential.forEach((c, i) => {
                const div = document.createElement("div");
                div.className = "candidate";

                const divInner = div.appendChild(document.createElement("div"));
                divInner.classList.add("candidate-head");
                divInner.appendChild(document.createElement("strong")).textContent = c.name;
                const remBut = divInner.appendChild(document.createElement("button"));
                remBut.dataset.index = i;
                remBut.textContent = "Remove";
                remBut.classList.add("unpin");
                
                const divMeta = document.createElement("div");
                divMeta.classList.add("candidate-meta");
                divMeta.appendChild(document.createElement("span")).textContent = `Confidence: ${c.confidence}%`
                div.appendChild(divMeta);

                list.appendChild(div);
            });
            document.getElementById("candidate-name").value = "";
        } catch (err) {
            alert(err.message);
        }
    });

    document.body.addEventListener("click", async (e) => {
        const btn = e.target.closest(".unpin");
        if (btn && btn.dataset.index !== undefined) {
            try {
                const data = await post("/api/candidate/remove", {
                    index: parseInt(btn.dataset.index, 10),
                });
                const list = document.getElementById("candidate-list");
                list.innerHTML = "";
                data.differential.forEach((c, i) => {
                const div = document.createElement("div");
                div.className = "candidate";

                const divInner = div.appendChild(document.createElement("div"));
                divInner.classList.add("candidate-head");
                divInner.appendChild(document.createElement("strong")).textContent = c.name;
                const remBut = divInner.appendChild(document.createElement("button"));
                remBut.dataset.index = i;
                remBut.textContent = "Remove";
                remBut.classList.add("unpin");
                
                const divMeta = document.createElement("div");
                divMeta.classList.add("candidate-meta");
                divMeta.appendChild(document.createElement("span")).textContent = `Confidence: ${c.confidence}%`
                div.appendChild(divMeta);

                list.appendChild(div);
            });
            } catch (err) {
                alert(err.message);
            }
        }
    });
}

/* ------------------ ASSESS ------------------ */
const assessForm = document.getElementById("assess-form");
if (assessForm) {
    assessForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const submitBtn = assessForm.querySelector("button[type=submit]");
        if (submitBtn.disabled) return;

        const guess = document.getElementById("assess-guess").value.trim();
        const confidence = parseInt(
            document.getElementById("assess-confidence").value,
            10,
        );
        const reasoning = document
            .getElementById("assess-reasoning")
            .value.trim();
        const errBox = document.getElementById("assess-error");
        errBox.textContent = "";

        if (!guess) {
            errBox.textContent = "Please enter a final diagnosis.";
            return;
        }

        submitBtn.disabled = true;
        const original = submitBtn.textContent;
        submitBtn.textContent = "Grading your interview…";

        try {
            const data = await post("/api/assess", {
                guess,
                confidence,
                reasoning,
            });
            if (data && data.attempt) {
                storeAttemptData(data.attempt);
            }
            goto(data.next);
        } catch (err) {
            errBox.textContent = err.message;
            submitBtn.disabled = false;
            submitBtn.textContent = original;
        }
    });
}

/* ------------------ PAST ATTEMPTS ------------------ */
function loadAttemptTables(prevData) {
    if(!prevData) prevData = JSON.parse(
        localStorage.getItem("previous-attempts-json") || "[]",
    );

    for (const table of document.getElementsByTagName("past-attempts-table")) {
        table.textContent = '';

        const actualTable = document.createElement("table");
        actualTable.classList.add("attempts");
        
        const thead = document.createElement("thead");
        thead.innerHTML = `<tr><th>Specialty</th><th>Diagnosis</th><th>Score</th><th>Date</th></tr>`;
        actualTable.appendChild(thead);

        const tbody = document.createElement("tbody");
        actualTable.appendChild(tbody);
        for(const attempt of prevData) {
            const tr = document.createElement("tr");
            tr.appendChild(document.createElement("td")).textContent = attempt.discipline_key;
            tr.appendChild(document.createElement("td")).textContent = (attempt.feedback || {}).disease;
            tr.appendChild(document.createElement("td")).textContent = (attempt.feedback || {}).total + " / 100";
            tr.appendChild(document.createElement("td")).textContent = (new Date(attempt.started_at)).toDateString();
            tbody.appendChild(tr);
        }
        table.appendChild(actualTable);
    }


}

const pastAttemptStats = document.getElementById("attempt-history--stats");
if(pastAttemptStats) {
    const prevData = JSON.parse(
        localStorage.getItem("previous-attempts-json") || "[]",
    );

    const count = prevData.length;
    const average = prevData.reduce((acc, x)=>acc + x.feedback.total || 0, 0) / count;
    const latest = prevData[0].feedback.total;
    const specialities = prevData.reduce((acc, x)=>acc.add(x.discipline_key), new Set());

    document.getElementById("stats--count").textContent = count;
    document.getElementById("stats--average").textContent = Math.round(average);
    document.getElementById("stats--latest").textContent = latest;
    document.getElementById("stats--specialties").textContent = specialities.size;
    document.getElementById("stats--specialties--detail").textContent = Array.from(specialities).slice(0, 3).join(", ");

    loadAttemptTables(prevData);
} else {
    loadAttemptTables();
}

function storeAttemptData(data) {
    const prevData = JSON.parse(
        localStorage.getItem("previous-attempts-json") || "[]",
    );
    prevData.unshift(data);
    if(data.length > 15) {
        data.pop();
    }
    localStorage.setItem("previous-attempts-json", JSON.stringify(prevData));
}

/* ------------------ KEEP BUILDING ------------------ */
document.body.addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-action='retry']");
    if (!btn) return;
    btn.disabled = true;
    const original = btn.textContent;
    btn.textContent = "Preparing…";
    try {
        const data = await post("/api/retry");
        goto(data.next);
    } catch (err) {
        alert(err.message);
        btn.disabled = false;
        btn.textContent = original;
    }
});

/* ------------------ confidence label helper ------------------ */
function confWord(v) {
    const n = parseInt(v, 10);
    if (n < 25) return "Uncertain";
    if (n < 50) return "Guarded";
    if (n < 75) return "Moderately confident";
    if (n < 95) return "Fairly confident";
    return "Very confident";
}
window.confWord = confWord;
