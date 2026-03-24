// Add "Vignettes" link to the Documenter.jl navbar
document.addEventListener("DOMContentLoaded", function () {
  var nav = document.querySelector("#documenter .docs-main .docs-navbar");
  if (!nav) return;
  var link = document.createElement("a");
  link.className = "docs-right";
  link.href = "vignettes/index.html";
  link.style.cssText = "padding: 0 1em; font-weight: 700; color: #3489da;";
  link.textContent = "Vignettes";
  nav.appendChild(link);
});
