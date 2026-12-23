// Runs in <head> before first paint, so there is no flash. Follows the system until the switch is used.
(() => {
  const system = matchMedia("(prefers-color-scheme: dark)");
  function apply() {
    let saved;
    try { saved = localStorage.getItem("theme"); } catch {}
    document.documentElement.dataset.theme = saved === "dark" || saved === "light" ? saved : system.matches ? "dark" : "light";
  }
  apply();
  system.addEventListener("change", apply);
  addEventListener("storage", apply);
})();
