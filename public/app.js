import { initRefraction } from "/glass.js";

const byId = (id) => document.getElementById(id);
const [form, search, chips, bar, sheet, title, body, about, dark] =
  ["form", "search", "chips", "bar", "result", "result-title", "result-body", "about", "dark"].map(byId);
const boxes = [...form.querySelectorAll("input[name=symptom]")];
const groups = [...form.querySelectorAll(".group")];
const example = ["continuous_feel_of_urine", "bladder_discomfort", "foul_smell_of urine"];
const chosen = () => boxes.filter((box) => box.checked);
const nameOf = (box) => box.parentElement.textContent.trim();
const cross = byId("cross").content;
let latest = 0; // a response for an older request is ignored

function update() {
  const selected = chosen();
  bar.hidden = !selected.length;
  byId("count").textContent = `${selected.length} selected`;
  chips.replaceChildren(...selected.map((box, index) => {
    const item = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "chip";
    button.append(nameOf(box), cross.cloneNode(true));
    button.setAttribute("aria-label", `Remove ${nameOf(box)}`);
    button.addEventListener("click", () => {
      box.checked = false;
      update();
      const rest = chips.querySelectorAll("button");
      (rest[Math.min(index, rest.length - 1)] || search).focus();
    });
    item.append(button);
    return item;
  }));
}

function filter() {
  const term = search.value.trim().toLowerCase();
  for (const box of boxes) box.parentElement.hidden = !nameOf(box).toLowerCase().includes(term);
  for (const group of groups) group.hidden = !group.querySelector("label:not([hidden])");
  byId("no-match").hidden = groups.some((group) => !group.hidden);
  // Results start under the top bar, wherever the list had been scrolled to.
  if (form.getBoundingClientRect().top < 0) form.scrollIntoView();
}

function element(tag, text, className = "") {
  const el = document.createElement(tag);
  el.textContent = text;
  el.className = className;
  return el;
}

function show(heading, ...parts) {
  title.textContent = heading;
  body.replaceChildren(...parts);
  if (!sheet.open) sheet.showModal();
}

function marks(count, of) {
  const row = element("div", "", "marks");
  row.setAttribute("aria-hidden", "true"); // the sentence below says the same
  for (let i = 0; i < of; i++) row.append(element("span", "", i < count ? "on" : ""));
  return row;
}

async function find() {
  const selected = chosen().map((box) => box.value);
  if (!selected.length) return;
  const request = ++latest;
  show("Finding the closest match", element("p", "Comparing your ticks with the training rows..."));
  let response, data;
  try {
    response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ symptoms: selected }),
    });
    data = await response.json().catch(() => null);
  } catch {
    response = null;
  }
  if (request !== latest) return;
  const fail = (message) => {
    const retry = element("button", "Try again", "btn btn-primary");
    retry.type = "button";
    retry.addEventListener("click", () => { title.focus(); find(); });
    show("No result", element("p", message), retry);
  };
  if (!response) {
    fail(navigator.onLine
      ? "Could not reach the server. Check your connection and try again."
      : "You are offline. Reconnect and try again.");
  } else if (response.status === 429) {
    fail("Too many requests. Wait a moment, then try again.");
  } else if (response.status >= 400 && response.status < 500) {
    fail(data?.error || "The request was rejected. Reload the page and try again.");
  } else if (!response.ok || !data || data.prediction === undefined) {
    fail("The server had a problem. Please try again in a moment.");
  } else if (data.prediction === null) {
    show("No clear match",
      element("p", "The most similar training rows share none of the symptoms you ticked. Add more symptoms and try again."),
      element("p", "The model only knows 41 labels, and this says nothing about what you have.", "small"));
  } else {
    // Not the bare name of a condition as a headline: that would read like a diagnosis.
    show(`Closest label: ${data.prediction}`,
      element("p", "The closest match in the training data, not a diagnosis."),
      marks(data.neighbours, data.of),
      element("p", `${data.neighbours} of the ${data.of} nearest training rows had this label.`, "lead"),
      element("p", "Ties are common and are broken arbitrarily.", "small"),
      element("p", "The model only knows 41 labels, so the closest one can still be wrong.", "small"));
  }
}

form.addEventListener("change", update);
form.addEventListener("submit", (event) => { event.preventDefault(); find(); });
search.addEventListener("input", filter);
byId("clear").addEventListener("click", () => {
  for (const box of boxes) box.checked = false;
  update();
  search.focus();
});
byId("example").addEventListener("click", () => {
  for (const box of boxes) box.checked = example.includes(box.value);
  update();
});
byId("info").addEventListener("click", () => {
  dark.checked = document.documentElement.dataset.theme === "dark";
  about.showModal();
});
dark.addEventListener("change", () => {
  const theme = dark.checked ? "dark" : "light";
  document.documentElement.dataset.theme = theme;
  try { localStorage.setItem("theme", theme); } catch {} // private mode: lasts until reload
});
for (const dialog of [sheet, about]) {
  dialog.querySelector(".close").addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", (event) => { if (event.target === dialog) dialog.close(); }); // the backdrop
}
sheet.addEventListener("close", () => latest++);

// The page keeps clear of the bars, whatever height their text wraps to.
const sizes = new ResizeObserver((entries) => {
  for (const { target } of entries) {
    document.documentElement.style.setProperty(`--${target.dataset.size}`, `${target.offsetHeight}px`);
  }
});
document.querySelectorAll("[data-size]").forEach((el) => sizes.observe(el));
addEventListener("pageshow", update); // a browser may restore ticks on reload and after Back
initRefraction();
