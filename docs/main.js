const taskButtons = document.querySelectorAll(".timeline button");
const steps = document.querySelectorAll(".step");
const toggle = document.querySelector("#toggle");
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

// Match the post's 1.5 s reveals, 250 ms fade and 4.5 s reading time.
const revealDelay = 1500;
const holdDelay = 250 + 4500;
let current = 0;
let pending = [];
let playing = false;
let started = false;
let inView = false;
let timer;
let deadline;
let remaining;

function showTask(index, animate) {
  started = animate;
  current = index;
  taskButtons.forEach((button, i) => {
    button.setAttribute("aria-pressed", i === index);
    steps[i].setAttribute("aria-hidden", i !== index);
  });
  const parts = [...steps[index].querySelectorAll("[data-reveal]")];
  parts.forEach((part) => part.classList.toggle("pending", animate));
  pending = animate ? parts : [];
  remaining = revealDelay;
}

function schedule() {
  if (timer !== undefined) {
    clearTimeout(timer);
    timer = undefined;
    remaining = Math.max(0, deadline - performance.now());
  }
  if (playing && inView && !document.hidden) {
    deadline = performance.now() + remaining;
    timer = setTimeout(advance, remaining);
  }
}

function setPlayback(play) {
  playing = play;
  schedule();
  toggle.querySelector("use").setAttribute("href", play ? "#pause" : "#play");
  toggle.querySelector("span").textContent = play
    ? "Pause"
    : started
      ? "Resume"
      : current === steps.length - 1
        ? "Replay"
        : "Play";
}

function advance() {
  timer = undefined;
  if (!pending.length) {
    showTask(current + 1, true);
  } else {
    pending.shift().classList.remove("pending");
    remaining = pending.length ? revealDelay : holdDelay;
  }
  if (!pending.length && current === steps.length - 1) {
    started = false;
    setPlayback(false);
  } else schedule();
}

function startTask(index, animate) {
  setPlayback(false);
  showTask(index, animate);
  setPlayback(animate);
}

taskButtons.forEach((button, i) =>
  button.addEventListener("click", () => startTask(i, !reducedMotion.matches)),
);
toggle.addEventListener("click", () => {
  if (started) setPlayback(!playing);
  else startTask(current === steps.length - 1 ? 0 : current, true);
});

const visibility = new IntersectionObserver(([entry]) => {
  inView = entry.isIntersecting;
  schedule();
});
visibility.observe(document.querySelector(".demo"));
document.addEventListener("visibilitychange", schedule);
startTask(0, !reducedMotion.matches);

// Table 1. Each row is [Database mean, SD, Poker mean, SD].
const methods = ["ICL", "ICL + ReAct", "ACE", "DC", "Mem0", "Tycho (adapted)", "EBM"];
const rewards = [
  [
    [16.79, 1.71, 78.4, 98.41],
    [20.83, 6.43, 60.2, 48.96],
    [13.69, 2.27, 76.34, 65.35],
    [21.76, 1.34, 12.4, 25.63],
    [17.17, 2.24, 55.98, 22.32],
    [19.53, 0.52, 290.9, 349.85],
    [25.16, 3.08, 141.06, 101.08],
  ],
  [
    [17.89, 1.19, 172.82, 26.4],
    [19.13, 2.63, 193.28, 29.81],
    [19.69, 2.17, 206.56, 45.81],
    [21.11, 3.13, 110.38, 32.63],
    [12.16, 0.84, 203.32, 38.08],
    [16.48, 2.21, 223.32, 23.09],
    [23.41, 3.33, 238.16, 76.26],
  ],
  [
    [22.55, 4.01, 89.9, 14.75],
    [27.13, 1.51, 85.84, 17.7],
    [20.44, 2.86, 89.9, 23.82],
    [23.12, 2.78, 56.52, 36.59],
    [21.29, 2.59, 98.97, 14.44],
    [25.45, 1.5, 143.52, 38.99],
    [28.61, 1.52, 159.12, 49.51],
  ],
];

const modelButtons = document.querySelectorAll(".models button");
function showResults(index) {
  modelButtons.forEach((button, i) => button.setAttribute("aria-pressed", i === index));
  document.querySelector("#charts").innerHTML = ["Database · 40 questions", "Poker · 60 hands (BB)"]
    .map((title, task) => {
      const rows = rewards[index].map((values, i) => {
        const mean = values[2 * task];
        const sd = values[2 * task + 1];
        return `<div><span>${methods[i]}</span>
        <meter min="0" max="${task ? 300 : 30}" value="${mean}" aria-hidden="true"></meter>
        <b>${mean.toFixed(2)} <span>± ${sd.toFixed(2)}</span></b></div>`;
      });
      return `<div class="bars"><h3>${title}</h3>${rows.join("")}</div>`;
    })
    .join("");
}
modelButtons.forEach((button, i) => button.addEventListener("click", () => showResults(i)));
showResults(0);

const copy = document.querySelector("#copy-citation");
let resetCopy;
copy.addEventListener("click", async () => {
  const source = document.querySelector("#bibtex");
  const label = copy.querySelector("span");
  try {
    await navigator.clipboard.writeText(source.textContent);
    label.textContent = "Copied";
  } catch {
    window.getSelection().selectAllChildren(source);
    label.textContent = "Selected · copy manually";
  }
  clearTimeout(resetCopy);
  resetCopy = setTimeout(() => {
    label.textContent = "Copy BibTeX";
  }, 2500);
});

const links = [...document.querySelectorAll(".navlinks a")];
const sections = links.map((link) => document.querySelector(link.hash));
function updateNavigation() {
  const atEnd = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2;
  const active = atEnd
    ? links.length - 1
    : sections.findLastIndex((section) => section.getBoundingClientRect().top <= 120);
  links.forEach((link, i) => {
    if (i === active) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  });
}
window.addEventListener("scroll", updateNavigation, { passive: true });
updateNavigation();
