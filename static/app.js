const $ = id => document.getElementById(id);
let active = null, conversations = [], busy = false;

async function request(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json();
  if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Request failed.");
  return data;
}
function jsonPost(data) {
  return {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(data)};
}
function controls() {
  $("question").disabled = !active || busy;
  $("send").disabled = !active || busy;
  $("file").disabled = busy;
  $("new").disabled = busy;
  $("conversations").querySelectorAll("button").forEach(b => b.disabled = busy);
}
function message(role, text, sources = []) {
  const box = document.createElement("div"); box.className = "bubble " + role;
  const label = document.createElement("span"); label.className = "role";
  label.textContent = role === "user" ? "YOU" : role === "error" ? "ERROR" : "ASSISTANT";
  box.append(label, document.createTextNode(text));
  if (sources.length) {
    const details = document.createElement("details");
    const summary = document.createElement("summary"); summary.textContent = "Retrieved passages";
    details.append(summary);
    sources.forEach(s => {
      const row = document.createElement("div"); row.className = "source";
      row.textContent = "Page " + s.page + "\n" + s.text; details.append(row);
    });
    box.append(details);
  }
  $("messages").append(box);
}
function renderList() {
  const nav = $("conversations"); nav.replaceChildren();
  if (!conversations.length) {
    const empty = document.createElement("p"); empty.className = "note";
    empty.textContent = "No saved chats yet."; nav.append(empty); return;
  }
  conversations.forEach(c => {
    const row = document.createElement("div");
    row.className = "chat-row" + (active?.id === c.id ? " selected" : "");
    const open = document.createElement("button"); open.className = "open-chat";
    const title = document.createElement("b"); title.textContent = c.title;
    const sub = document.createElement("small"); sub.textContent = c.name;
    open.append(title, sub); open.onclick = () => run(() => openChat(c.id));
    const del = document.createElement("button"); del.className = "delete-chat";
    del.textContent = "×"; del.title = "Delete conversation"; del.setAttribute("aria-label", "Delete " + c.title);
    del.onclick = () => {
      if (del.dataset.confirm !== "yes") {
        del.dataset.confirm = "yes"; del.textContent = "Delete?"; return;
      }
      run(async () => {
        await request("/api/conversations/" + c.id, {method:"DELETE"});
        if (active?.id === c.id) active = null;
        await refreshList();
        if (!active && conversations.length) await openChat(conversations[0].id);
        else if (!active) renderChat();
      });
    };
    row.append(open, del); nav.append(row);
  });
}
function renderChat() {
  $("messages").replaceChildren();
  if (!active) {
    $("doc").textContent = "No conversation selected";
    message("assistant", "Upload a PDF to start a conversation.");
    $("hint").textContent = "Upload a PDF or open a previous chat.";
    return;
  }
  $("doc").textContent = active.name + " · " + active.pages + " pages";
  if (!active.messages.length) message("assistant", "Your PDF is ready. Ask a question.");
  active.messages.forEach(m => message(m.role, m.content, m.sources || []));
  $("hint").textContent = "Recent messages are included in this conversation.";
  $("messages").lastElementChild?.scrollIntoView({block:"nearest"});
}
async function refreshList() {
  conversations = (await request("/api/conversations")).conversations; renderList();
}
async function openChat(id) {
  active = await request("/api/conversations/" + id);
  renderChat(); renderList();
}
async function run(fn) {
  if (busy) return;
  busy = true; controls();
  try { await fn(); }
  catch (e) { message("error", e.message); }
  finally { busy = false; controls(); }
}
async function upload(file) {
  if (!file || busy) return;
  if (!file.name.toLowerCase().endsWith(".pdf") || file.size > 30 * 1024 * 1024) {
    message("error", "Choose a PDF up to 30 MB."); return;
  }
  await run(async () => {
    $("hint").textContent = "Indexing and saving PDF…";
    const form = new FormData(); form.append("file", file);
    const chat = await request("/api/upload", {method:"POST", body:form});
    active = chat; renderChat(); await refreshList();
  });
  $("file").value = "";
}
$("file").addEventListener("change", e => upload(e.target.files[0]));
for (const event of ["dragenter","dragover","dragleave","drop"]) {
  $("drop").addEventListener(event, e => {
    e.preventDefault(); $("drop").classList.toggle("over", event === "dragenter" || event === "dragover");
    if (event === "drop") upload(e.dataTransfer.files[0]);
  });
}
$("new").onclick = () => {
  if (!active) { $("file").click(); return; }
  run(async () => {
    active = await request("/api/conversations", jsonPost({document_id:active.document_id}));
    renderChat(); await refreshList();
  });
};
$("form").addEventListener("submit", e => {
  e.preventDefault();
  const question = $("question").value.trim();
  if (!question || !active || busy) return;
  const chatId = active.id;
  $("question").value = ""; message("user", question);
  run(async () => {
    $("hint").textContent = "Searching and generating on your computer…";
    const result = await request("/api/chat", jsonPost({conversation_id:chatId, question}));
    message("assistant", result.answer, result.sources);
    await refreshList();
  }).finally(() => {
    $("hint").textContent = "Recent messages are included in this conversation.";
    $("question").focus();
  });
});
run(async () => {
  await refreshList();
  if (conversations.length) await openChat(conversations[0].id);
  else renderChat();
});
