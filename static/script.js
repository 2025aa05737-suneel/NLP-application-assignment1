// Frontend logic (Layer 1): sends the text to Flask with fetch() and renders the JSON response.
// All user text is inserted with textContent / createTextNode, never innerHTML, so it cannot inject markup.
(() => {
  const $ = (id) => document.getElementById(id);
  const input = $("text"), checkBtn = $("check"), clearBtn = $("clear"), sampleBtn = $("sample");
  const modeSel = $("mode"), errorBox = $("error"), results = $("results"), summary = $("summary");
  const copyBtn = $("copy"), count = $("count");

  const SAMPLE =
    "She go to college every day. They was playing cricket. I am interested on NLP. " +
    "The results of the experiment is significant. I have seen him yesterday. " +
    "The students completed their assignments.";
  const EMPTY_HTML = "Results appear here. Enter some text and select Check Grammar.";
  let correctedText = "";

  // ---------------------------------------------------------------- small DOM helpers
  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }
  function showError(msg) { errorBox.textContent = msg; errorBox.hidden = false; }
  function hideError() { errorBox.hidden = true; errorBox.textContent = ""; }
  function setBusy(busy) {
    checkBtn.disabled = busy;
    checkBtn.textContent = busy ? "Checking…" : "Check Grammar";
    if (busy) summary.textContent = "Checking your text. The first request can take longer while the model loads.";
  }
  function resetOutput() {
    results.replaceChildren(el("p", "empty", EMPTY_HTML));
    summary.textContent = "";
    copyBtn.hidden = true;
    correctedText = "";
  }

  // ---------------------------------------------------------------- rendering
  // Draw one side of a sentence. side = "orig" marks errors in red, side = "corr" marks fixes in green.
  function renderSide(container, segments, side) {
    segments.forEach((seg) => {
      const text = side === "orig" ? seg.orig : seg.corr;
      if (seg.type === "equal") {
        if (seg.lead_space) container.appendChild(document.createTextNode(" "));
        container.appendChild(document.createTextNode(text));
        return;
      }
      if (!text && side === "corr") return;              // a deleted word leaves nothing to show
      if (seg.lead_space) container.appendChild(document.createTextNode(" "));
      const mark = el("mark", side === "orig" ? "err" : "fix");
      mark.title = `${seg.category}: ${seg.explanation}`;
      if (!text) {                                       // a missing word on the original side
        mark.classList.add("gap");
        mark.textContent = "^";
        mark.setAttribute("aria-label", "missing word");
      } else {
        mark.textContent = text;
      }
      container.appendChild(mark);
    });
  }

  function renderRow(item) {
    const row = el("article", item.has_error ? "row" : "row ok");

    const pair = el("div", "pair");
    const lineO = el("p", "line");
    lineO.appendChild(el("span", "tag", "Original"));
    const textO = el("span", "text");
    renderSide(textO, item.segments, "orig");
    lineO.appendChild(textO);

    const lineC = el("p", "line");
    lineC.appendChild(el("span", "tag", "Corrected"));
    const textC = el("span", "text");
    renderSide(textC, item.segments, "corr");
    lineC.appendChild(textC);
    pair.append(lineO, lineC);
    row.appendChild(pair);

    const notes = el("ul", "notes");
    if (item.errors.length === 0) {
      const li = el("li");
      li.appendChild(el("span", "okmsg", "No error found. This sentence is unchanged."));
      notes.appendChild(li);
    } else {
      item.errors.forEach((err) => {
        const li = el("li");
        li.appendChild(el("span", "chip", err.category));
        const body = el("div");
        const swap = el("span", "swap");
        if (err.original_text) swap.appendChild(el("del", "", err.original_text));
        if (err.original_text && err.corrected_text) swap.appendChild(document.createTextNode(" → "));
        if (err.corrected_text) swap.appendChild(el("ins", "", err.corrected_text));
        if (!err.original_text) swap.insertBefore(document.createTextNode("add "), swap.firstChild);
        if (!err.corrected_text) swap.insertBefore(document.createTextNode("remove "), swap.firstChild);
        body.appendChild(swap);
        body.appendChild(el("span", "why", err.explanation));
        li.appendChild(body);
        notes.appendChild(li);
      });
    }
    row.appendChild(notes);

    if (item.rejected_edits && item.rejected_edits.length) {
      const d = el("details", "kept");
      d.appendChild(el("summary", "", `${item.rejected_edits.length} suggested change(s) not applied`));
      const ul = el("ul");
      item.rejected_edits.forEach((r) => {
        const from = r.original_text || "(nothing)";
        const to = r.corrected_text || "(nothing)";
        ul.appendChild(el("li", "", `"${from}" → "${to}": ${r.reason}.`));
      });
      d.appendChild(ul);
      row.appendChild(d);
    }
    return row;
  }

  function render(data) {
    const s = data.summary || {};
    results.replaceChildren(...data.results.map(renderRow));
    const n = data.results.length;
    const bad = s.sentences_with_errors ?? data.results.filter((r) => r.has_error).length;
    summary.textContent = n === 0
      ? "No sentences were found in the text."
      : `${n} sentence${n === 1 ? "" : "s"} checked, ${bad} need${bad === 1 ? "s" : ""} changes.`;
    correctedText = data.results.map((r) => r.corrected).join(" ");
    copyBtn.hidden = n === 0;
  }

  // ---------------------------------------------------------------- talking to Flask
  async function check() {
    const text = input.value.trim();
    if (!text) {
      showError("Enter at least one sentence before selecting Check Grammar.");
      input.focus();
      return;
    }
    hideError();
    setBusy(true);
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 180000);
    try {
      const res = await fetch("/correct", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, mode: modeSel.value }),
        signal: controller.signal,
      });
      let data;
      try {
        data = await res.json();
      } catch (_) {
        showError("The server sent a response that is not valid JSON. Check the Flask console for errors.");
        resetOutput();
        return;
      }
      if (!res.ok) {
        showError((data && data.error) || `The server returned an error (HTTP ${res.status}).`);
        resetOutput();
        return;
      }
      if (!data || !Array.isArray(data.results)) {
        showError("The server response is missing the 'results' list, so it cannot be shown.");
        resetOutput();
        return;
      }
      render(data);
    } catch (err) {
      if (err && err.name === "AbortError") {
        showError("The request took too long and was cancelled. Try again, or use the rule-based method.");
      } else {
        showError("Cannot reach the grammar server. Make sure the Flask app is running, then try again.");
      }
      resetOutput();
    } finally {
      clearTimeout(timer);
      setBusy(false);
    }
  }

  // ---------------------------------------------------------------- events
  checkBtn.addEventListener("click", check);
  clearBtn.addEventListener("click", () => { input.value = ""; updateCount(); hideError(); resetOutput(); input.focus(); });
  sampleBtn.addEventListener("click", () => { input.value = SAMPLE; updateCount(); input.focus(); });
  input.addEventListener("input", updateCount);
  input.addEventListener("keydown", (e) => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") check(); });
  copyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(correctedText);
      copyBtn.textContent = "Copied";
    } catch (_) {
      copyBtn.textContent = "Copy failed";
    }
    setTimeout(() => { copyBtn.textContent = "Copy corrected text"; }, 1500);
  });

  function updateCount() { count.textContent = `${input.value.length} / 5000 characters`; }
  updateCount();
})();
