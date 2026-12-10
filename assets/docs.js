/* ============================================================
   Shared docs chrome:
     1. left nav  <- concepts.json
     2. right TOC <- h2/h3 in <main>
     3. scroll-spy on the TOC
     4. copy buttons on code blocks
     5. mobile nav toggle
   Every page just links this file; no per-page wiring needed.
   ============================================================ */

(function () {
  "use strict";

  /* ---------- tiny helpers ---------- */
  const $ = (s, r) => (r || document).querySelector(s);
  const $$ = (s, r) => Array.from((r || document).querySelectorAll(s));

  // How many levels up to the repo root. A concept page sets
  // <body data-root=".."> ; the landing page uses "." (the default).
  const ROOT = (document.body && document.body.dataset.root) || ".";
  const CURRENT = (document.body && document.body.dataset.concept) || null;

  /* ---------- 1. left nav from concepts.json ---------- */
  async function buildNav() {
    const host = $("#conceptNav");
    if (!host) return;
    try {
      const res = await fetch(ROOT + "/concepts.json", { cache: "no-cache" });
      if (!res.ok) throw new Error("HTTP " + res.status);
      const data = await res.json();
      const list = Array.isArray(data) ? data : data.concepts || [];
      if (!list.length) throw new Error("empty manifest");

      host.innerHTML = "";
      list
        .slice()
        .sort((a, b) => String(a.id).localeCompare(String(b.id)))
        .forEach((c) => {
          const a = document.createElement("a");
          a.href = ROOT + "/" + c.folder + "/";
          a.innerHTML =
            '<span class="nav-num">' +
            String(c.id) +
            "</span>" +
            escapeHtml(c.title);
          if (c.folder === CURRENT) {
            a.classList.add("active");
            a.setAttribute("aria-current", "page");
          }
          host.appendChild(a);
        });
    } catch (err) {
      // Opened from file:// (fetch blocked) or manifest missing — degrade quietly.
      host.innerHTML =
        '<a href="' + ROOT + '/">← All concepts</a>';
      console.info("[docs] nav fallback:", err.message);
    }
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[c]));
  }

  /* ---------- 2 + 3. right TOC + scroll-spy ---------- */
  function buildToc() {
    const host = $("#tocList");
    const main = $("main");
    if (!host || !main) return;

    const heads = $$("h2[id], h3[id]", main);
    if (!heads.length) {
      const toc = $(".toc");
      if (toc) toc.style.display = "none";
      return;
    }

    host.innerHTML = "";
    heads.forEach((h) => {
      const a = document.createElement("a");
      a.href = "#" + h.id;
      a.textContent = h.dataset.toc || h.textContent.trim();
      if (h.tagName === "H3") a.classList.add("lvl-3");
      a.dataset.target = h.id;
      host.appendChild(a);
    });

    const links = $$("a", host);
    const byId = new Map(links.map((a) => [a.dataset.target, a]));

    function mark(id) {
      links.forEach((a) => a.classList.remove("active"));
      const a = byId.get(id);
      if (a) a.classList.add("active");
    }

    // Scroll-spy: track the last heading whose top is above the fold line.
    const headerH = 52;
    let ticking = false;

    function spy() {
      ticking = false;
      const line = headerH + 40;
      let current = heads[0].id;
      for (const h of heads) {
        if (h.getBoundingClientRect().top <= line) current = h.id;
        else break;
      }
      // At the very bottom, light up the last entry regardless.
      if (window.innerHeight + window.scrollY >= document.body.offsetHeight - 4) {
        current = heads[heads.length - 1].id;
      }
      mark(current);
    }

    window.addEventListener(
      "scroll",
      () => {
        if (!ticking) {
          ticking = true;
          requestAnimationFrame(spy);
        }
      },
      { passive: true }
    );
    window.addEventListener("resize", spy, { passive: true });
    spy();
  }

  /* ---------- 4. copy buttons ---------- */
  function addCopyButtons() {
    $$(".codeblock").forEach((block) => {
      if ($(".copy", block)) return;
      const pre = $("pre", block);
      if (!pre) return;

      const btn = document.createElement("button");
      btn.className = "copy";
      btn.type = "button";
      btn.textContent = "Copy";
      btn.setAttribute("aria-label", "Copy code to clipboard");

      btn.addEventListener("click", async () => {
        const text = pre.innerText;
        try {
          if (navigator.clipboard && window.isSecureContext) {
            await navigator.clipboard.writeText(text);
          } else {
            const ta = document.createElement("textarea");
            ta.value = text;
            ta.style.position = "fixed";
            ta.style.opacity = "0";
            document.body.appendChild(ta);
            ta.select();
            document.execCommand("copy");
            document.body.removeChild(ta);
          }
          btn.textContent = "Copied";
        } catch (e) {
          btn.textContent = "Failed";
        }
        setTimeout(() => (btn.textContent = "Copy"), 1400);
      });

      block.appendChild(btn);
    });
  }

  /* ---------- 5. mobile nav toggle ---------- */
  function wireNavToggle() {
    const btn = $("#navToggle");
    const sb = $(".sidebar");
    if (!btn || !sb) return;

    btn.setAttribute("aria-expanded", "false");
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const open = sb.classList.toggle("open");
      btn.setAttribute("aria-expanded", String(open));
    });
    document.addEventListener("click", (e) => {
      if (sb.classList.contains("open") && !sb.contains(e.target) && e.target !== btn) {
        sb.classList.remove("open");
        btn.setAttribute("aria-expanded", "false");
      }
    });
    sb.addEventListener("click", (e) => {
      if (e.target.tagName === "A") {
        sb.classList.remove("open");
        btn.setAttribute("aria-expanded", "false");
      }
    });
  }

  /* ---------- optional: KaTeX auto-render ---------- */
  function renderMath() {
    if (typeof window.renderMathInElement !== "function") return;
    try {
      window.renderMathInElement(document.body, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "\\[", right: "\\]", display: true },
          { left: "$", right: "$", display: false },
          { left: "\\(", right: "\\)", display: false },
        ],
        ignoredTags: ["script", "noscript", "style", "textarea", "pre", "code", "option"],
        throwOnError: false,
      });
    } catch (e) {
      console.info("[docs] KaTeX skipped:", e.message);
    }
  }

  /* ---------- optional: highlight.js ---------- */
  function highlight() {
    if (!window.hljs) return;
    try {
      $$(".codeblock pre code").forEach((el) => window.hljs.highlightElement(el));
    } catch (e) {
      console.info("[docs] hljs skipped:", e.message);
    }
  }

  /* ---------- nice-to-have: remember scroll per page ---------- */
  function rememberScroll() {
    const key = "docs:scroll:" + location.pathname;
    try {
      if (!location.hash) {
        const y = parseInt(sessionStorage.getItem(key) || "0", 10);
        if (y > 0) window.scrollTo(0, y);
      }
      window.addEventListener(
        "beforeunload",
        () => {
          try { sessionStorage.setItem(key, String(window.scrollY)); } catch (e) {}
        },
        { passive: true }
      );
    } catch (e) {
      /* storage blocked — ignore */
    }
  }

  /* ---------- boot ---------- */
  function init() {
    wireNavToggle();
    addCopyButtons();
    buildNav();
    renderMath();
    highlight();
    // TOC after math/highlight so heading geometry is settled.
    buildToc();
    rememberScroll();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }

  /* ---------- shared Chart.js theme helper ---------- */
  window.docsChartTheme = function () {
    const cs = getComputedStyle(document.documentElement);
    const v = (n, f) => (cs.getPropertyValue(n) || f).trim();
    return {
      grid: v("--gridline", "#e7e7e7"),
      baseline: v("--baseline", "#c2c2c2"),
      ink: v("--text-primary", "#191919"),
      ink2: v("--text-secondary", "#666666"),
      surface: v("--surface-1", "#ffffff"),
      s1: v("--series-1", "#257de0"),
      s2: v("--series-2", "#f47230"),
      s3: v("--series-3", "#00b894"),
      font: "system-ui, -apple-system, 'Segoe UI', sans-serif",
    };
  };
})();
