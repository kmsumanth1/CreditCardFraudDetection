const $ = (s) => document.querySelector(s);
const FEATURES = Array.from({ length: 28 }, (_, i) => `V${i + 1}`);

async function api(path, opts) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") msg = body.detail;
      else if (Array.isArray(body.detail)) msg = body.detail.map((d) => `${d.loc.slice(1).join(".")}: ${d.msg}`).join("; ");
    } catch (_) {}
    throw new Error(msg);
  }
  return res.status === 204 ? null : res.json();
}

const money = (n) => Number(n).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const pct = (n, d = 1) => (n * 100).toFixed(d) + "%";

function showError(msg) {
  const el = $("#error");
  el.textContent = msg || "";
  el.hidden = !msg;
}

/* ---------- status + model info ---------- */
async function checkHealth() {
  const el = $("#status");
  try {
    await api("/api/health");
    el.className = "status ok";
    el.lastElementChild.textContent = "Model online";
  } catch {
    el.className = "status down";
    el.lastElementChild.textContent = "Server unreachable";
  }
}

async function loadModelInfo() {
  try {
    const m = await api("/api/model-info");
    const items = [
      ["Model", m.model], ["Recall", pct(m.recall)], ["Precision", pct(m.precision)],
      ["F1 score", m.f1], ["ROC-AUC", m.roc_auc], ["PR-AUC", m.pr_auc],
      ["Fraud threshold", m.threshold], ["Training rows", m.rows.toLocaleString()],
    ];
    const dl = $("#metrics");
    dl.replaceChildren();
    for (const [k, v] of items) {
      const wrap = document.createElement("div");
      const dt = document.createElement("dt"); dt.textContent = k;
      const dd = document.createElement("dd"); dd.textContent = v;
      wrap.append(dt, dd); dl.append(wrap);
    }
    if (m.data_source === "synthetic") {
      const b = $("#banner");
      b.textContent = "This demo model was trained on synthetic data. Add data/creditcard.csv and run python train.py to train on the real Kaggle dataset.";
      b.hidden = false;
    }
  } catch { /* shown by status pill */ }
}

/* ---------- stats + history ---------- */
async function refreshStats() {
  const s = await api("/api/stats");
  $("#s-total").textContent = s.total.toLocaleString();
  $("#s-fraud").textContent = s.frauds.toLocaleString();
  $("#s-rate").textContent = pct(s.fraud_rate);
  $("#s-amt").textContent = money(s.flagged_amount);
}

async function refreshTable() {
  const list = await api("/api/transactions?limit=15");
  const body = $("#rows");
  body.replaceChildren();
  if (!list.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 5; td.className = "muted";
    td.textContent = "Nothing here yet. Check a transaction to see it listed.";
    tr.append(td); body.append(tr);
    return;
  }
  for (const t of list) {
    const tr = document.createElement("tr");
    const cells = [
      ["#" + t.id, ""],
      [new Date(t.created_at.endsWith("Z") || t.created_at.includes("+") ? t.created_at : t.created_at + "Z").toLocaleString(), ""],
      [money(t.amount), "num"],
      [pct(t.probability), "num"],
    ];
    for (const [text, cls] of cells) {
      const td = document.createElement("td"); td.textContent = text; if (cls) td.className = cls; tr.append(td);
    }
    const td = document.createElement("td");
    const pill = document.createElement("span");
    pill.className = "pill " + t.label;
    pill.textContent = t.label === "fraud" ? "Fraud" : "Legitimate";
    td.append(pill); tr.append(td); body.append(tr);
  }
}

/* ---------- dial ---------- */
const COLORS = { low: "var(--mint)", medium: "var(--amber)", high: "var(--coral)" };
function showResult(t) {
  const dial = $("#dial-box");
  dial.style.setProperty("--p", (t.probability * 100).toFixed(1));
  dial.style.setProperty("--c", COLORS[t.risk]);
  $("#dial-value").textContent = pct(t.probability, 0);
  if (t.label === "fraud") {
    $("#verdict").textContent = "Likely fraud";
    $("#verdict-sub").textContent = `Risk is ${t.risk}. Hold the transaction and verify with the cardholder.`;
  } else {
    $("#verdict").textContent = "Looks legitimate";
    $("#verdict-sub").textContent = t.risk === "medium"
      ? "Risk is medium. It passed the threshold, but consider a second check."
      : "Risk is low. No action needed.";
  }
}

/* ---------- actions ---------- */
async function loadSample(kind) {
  showError("");
  try {
    const row = await api(`/api/sample?kind=${kind}`);
    $("#amount").value = Number(row.Amount).toFixed(2);
    $("#time").value = Math.round(row.Time);
    const f = {};
    for (const k of FEATURES) f[k] = row[k];
    $("#features").value = JSON.stringify(f, null, 1);
  } catch (e) { showError(e.message); }
}

$("#load-legit").addEventListener("click", () => loadSample("legit"));
$("#load-fraud").addEventListener("click", () => loadSample("fraud"));

$("#form").addEventListener("submit", async (e) => {
  e.preventDefault();
  showError("");
  const amount = parseFloat($("#amount").value);
  if (Number.isNaN(amount) || amount < 0) return showError("Enter an amount of 0 or more.");
  let features = {};
  const raw = $("#features").value.trim();
  if (raw) {
    try { features = JSON.parse(raw); }
    catch { return showError("The features box must be valid JSON, for example {\"V1\": -1.36}."); }
  }
  const btn = $("#check");
  btn.disabled = true; btn.textContent = "Checking…";
  try {
    const t = await api("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ amount, time: parseFloat($("#time").value) || 0, features }),
    });
    showResult(t);
    await Promise.all([refreshStats(), refreshTable()]);
  } catch (err) { showError(err.message); }
  finally { btn.disabled = false; btn.textContent = "Check transaction"; }
});

$("#clear").addEventListener("click", async () => {
  if (!confirm("Delete all saved checks? This cannot be undone.")) return;
  try {
    await api("/api/transactions", { method: "DELETE" });
    await Promise.all([refreshStats(), refreshTable()]);
  } catch (e) { showError(e.message); }
});

checkHealth();
loadModelInfo();
refreshStats().catch(() => {});
refreshTable().catch(() => {});
