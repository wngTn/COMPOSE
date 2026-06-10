/* COMPOSE project page — minimal vanilla JS (no frameworks, no build step).
   1) Copy-to-clipboard for the BibTeX block.
   2) Scroll-spy: highlight the active section in the sidebar table of contents. */
(function () {
  "use strict";

  /* ---- Copy-to-clipboard: wire every [data-copy] block (currently the BibTeX) ---- */
  Array.prototype.forEach.call(document.querySelectorAll("[data-copy]"), function (copyBtn) {
    var sourceId = copyBtn.getAttribute("data-copy");
    var source = document.getElementById(sourceId);
    copyBtn.addEventListener("click", function () {
      if (!source) return;
      var text = source.innerText.trim();
      var done = function () {
        var label = copyBtn.querySelector(".copy-label");
        var original = label ? label.textContent : "";
        copyBtn.classList.add("is-copied");
        if (label) label.textContent = "Copied";
        window.setTimeout(function () {
          copyBtn.classList.remove("is-copied");
          if (label) label.textContent = original;
        }, 1800);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(done, fallbackCopy.bind(null, text, done));
      } else {
        fallbackCopy(text, done);
      }
    });
  });

  function fallbackCopy(text, done) {
    var ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "absolute";
    ta.style.left = "-9999px";
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand("copy"); done(); } catch (e) { /* no-op */ }
    document.body.removeChild(ta);
  }

  var prefersReducedMotion =
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ---- Scroll-spy: drives BOTH the sidebar TOC and the mobile chip nav ---- */
  // Group every nav link (desktop + mobile) by the section id it targets.
  var navLinks = Array.prototype.slice.call(
    document.querySelectorAll(".toc__link, .mobile-nav__link")
  );

  if (navLinks.length && "IntersectionObserver" in window) {
    var linksById = {};
    navLinks.forEach(function (link) {
      var id = (link.getAttribute("href") || "").replace(/^#/, "");
      if (!id) return;
      (linksById[id] = linksById[id] || []).push(link);
    });

    // The sections we track, in document order (so "last above the line" is well-defined).
    var sections = Object.keys(linksById)
      .map(function (id) { return document.getElementById(id); })
      .filter(Boolean);
    sections.sort(function (a, b) {
      return a.getBoundingClientRect().top - b.getBoundingClientRect().top;
    });

    // Reading-line scroll-spy: the active section is the last one whose top edge is
    // above ~28% of the viewport (a line near the top). Picking by rect.top instead of
    // max intersectionRatio stops short sections (e.g. Citation) from stealing focus
    // from tall ones (e.g. Benchmarks).
    function updateActive() {
      var line = window.innerHeight * 0.28;
      var activeId = null;
      sections.forEach(function (el) {
        if (el.getBoundingClientRect().top <= line) { activeId = el.id; }
      });
      // Before the first section crosses the line, keep the first section active.
      if (!activeId && sections.length) { activeId = sections[0].id; }
      navLinks.forEach(function (l) { l.removeAttribute("aria-current"); });
      if (activeId && linksById[activeId]) {
        linksById[activeId].forEach(function (l) { l.setAttribute("aria-current", "true"); });
      }
    }

    // Keep the IntersectionObserver to wake the spy only while sections are near the
    // viewport; the active choice is made by comparing rect.top to the reading line.
    var spy = new IntersectionObserver(function () {
      updateActive();
    }, { rootMargin: "0px 0px -60% 0px", threshold: [0, 0.01, 1] });

    sections.forEach(function (el) { spy.observe(el); });
    window.addEventListener("scroll", updateActive, { passive: true });
    window.addEventListener("resize", updateActive);
    updateActive();
  }

  /* ---- Headline stat count-up (no-ops under prefers-reduced-motion) ---- */
  (function () {
    var nums = Array.prototype.slice.call(document.querySelectorAll(".stat__num[data-count]"));
    if (!nums.length || prefersReducedMotion || !("IntersectionObserver" in window)) return;

    function animate(el) {
      var target = parseFloat(el.getAttribute("data-count"));
      if (isNaN(target)) return;
      var decimals = (el.getAttribute("data-decimals") | 0);
      var prefix = el.getAttribute("data-prefix") || "";
      var valueSpan = el.querySelector(".stat__value");
      if (!valueSpan) return;
      var duration = 900, start = null;
      function step(ts) {
        if (start === null) start = ts;
        var p = Math.min((ts - start) / duration, 1);
        var eased = 1 - Math.pow(1 - p, 3); // ease-out cubic
        var current = (target * eased).toFixed(decimals);
        valueSpan.textContent = prefix + current;
        if (p < 1) window.requestAnimationFrame(step);
        else valueSpan.textContent = prefix + target.toFixed(decimals);
      }
      window.requestAnimationFrame(step);
    }

    var counter = new IntersectionObserver(function (entries, obs) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) {
          animate(entry.target);
          obs.unobserve(entry.target); // run once
        }
      });
    }, { threshold: 0.6 });

    nums.forEach(function (el) { counter.observe(el); });
  })();
})();

/* 3) Lightbox: click any figure image to enlarge it. */
(function () {
  "use strict";
  var lb = document.getElementById("lightbox");
  if (!lb) return;
  var lbImg = lb.querySelector(".lightbox__img");
  var closeBtn = lb.querySelector(".lightbox__close");
  var lastFocus = null;
  function open(img) {
    lastFocus = document.activeElement;
    lbImg.src = img.currentSrc || img.src;
    lbImg.alt = img.alt || "";
    lb.hidden = false;
    document.body.style.overflow = "hidden";
    closeBtn.focus();
  }
  function close() {
    lb.hidden = true;
    lbImg.removeAttribute("src");
    document.body.style.overflow = "";
    if (lastFocus && lastFocus.focus) lastFocus.focus();
  }
  document.querySelectorAll(".main figure img").forEach(function (img) {
    img.tabIndex = 0;
    img.setAttribute("role", "button");
    img.setAttribute("aria-label", (img.alt ? img.alt + " — " : "") + "click to enlarge");
    img.addEventListener("click", function () { open(img); });
    img.addEventListener("keydown", function (e) {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(img); }
    });
  });
  closeBtn.addEventListener("click", close);
  lb.addEventListener("click", function (e) { if (e.target !== lbImg) close(); });
  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape" && !lb.hidden) close();
  });
})();

/* 4) Open every external link in a new tab. */
(function () {
  "use strict";
  document.querySelectorAll("a[href]").forEach(function (a) {
    if (/^https?:\/\//i.test(a.getAttribute("href") || "")) {
      a.target = "_blank";
      a.rel = "noopener noreferrer";
    }
  });
})();

/* 6) Light / dark theme toggle. The anti-flash script in <head> already set
   document.documentElement.dataset.theme before paint (stored choice, else the
   OS preference). Here we keep the button icon/label and <meta theme-color> in
   sync, flip + persist on click, and live-follow the OS until the user picks. */
(function () {
  "use strict";
  var root = document.documentElement;
  var btn = document.querySelector("[data-theme-toggle]");
  var meta = document.querySelector('meta[name="theme-color"]');

  function current() {
    return root.dataset.theme === "dark" ? "dark" : "light";
  }

  function syncMeta() {
    if (!meta) return;
    // Read the resolved --paper for whichever theme is active.
    var paper = getComputedStyle(root).getPropertyValue("--paper").trim();
    if (paper) meta.setAttribute("content", paper);
  }

  function reflect() {
    if (!btn) return;
    // In dark we show a moon and offer to switch to light, and vice versa.
    var next = current() === "dark" ? "light" : "dark";
    btn.setAttribute("aria-label", "Switch to " + next + " theme");
    btn.setAttribute("aria-pressed", current() === "dark" ? "true" : "false");
  }

  function apply(theme, persist) {
    root.dataset.theme = theme === "dark" ? "dark" : "light";
    if (persist) {
      try { localStorage.setItem("theme", root.dataset.theme); } catch (e) { /* no-op */ }
    }
    syncMeta();
    reflect();
  }

  // Initial paint already happened; just sync the chrome to it.
  syncMeta();
  reflect();

  if (btn) {
    btn.addEventListener("click", function () {
      apply(current() === "dark" ? "light" : "dark", true);
    });
  }

  // Live-follow the OS scheme until the user makes an explicit choice.
  if (window.matchMedia) {
    var mq = window.matchMedia("(prefers-color-scheme: dark)");
    var onChange = function (e) {
      var chosen;
      try { chosen = localStorage.getItem("theme"); } catch (err) { chosen = null; }
      if (chosen) return; // user picked manually — stop following the system
      apply(e.matches ? "dark" : "light", false);
    };
    if (mq.addEventListener) { mq.addEventListener("change", onChange); }
    else if (mq.addListener) { mq.addListener(onChange); }
  }
})();

/* 7) Teaser video: click the video itself (or Enter/Space when focused) to
   toggle play/pause. It autoplays muted; when paused, the browser shows its own
   play affordance over the frame. */
(function () {
  "use strict";
  var video = document.querySelector(".teaser-video");
  if (!video) return;
  var figure = video.closest(".figure--video");

  function reflect() {                       // show the paused badge only while paused
    if (figure) figure.classList.toggle("is-paused", video.paused);
  }
  function toggle() {
    if (video.paused) { video.play(); } else { video.pause(); }
  }
  video.addEventListener("click", toggle);
  video.addEventListener("keydown", function (e) {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); }
  });
  video.addEventListener("play", reflect);
  video.addEventListener("pause", reflect);

  // Custom seek bar (below the video): smooth fill via requestAnimationFrame
  // (timeupdate is too coarse and looks jagged); drag/click to scrub, arrow keys
  // seek when focused.
  var scrub = figure ? figure.querySelector(".video-scrub") : null;
  if (scrub) {
    var setFill = function () {
      var pct = video.duration ? (scrub.value / video.duration) * 100 : 0;
      scrub.style.setProperty("--p", pct.toFixed(2) + "%");
    };
    var syncMax = function () {
      if (video.duration && isFinite(video.duration)) { scrub.max = video.duration; }
    };
    video.addEventListener("loadedmetadata", syncMax);
    syncMax();
    var rafId = 0;
    var tick = function () {
      if (!scrub.matches(":active")) { scrub.value = video.currentTime; setFill(); }
      rafId = video.paused ? 0 : requestAnimationFrame(tick);
    };
    video.addEventListener("play", function () { if (!rafId) rafId = requestAnimationFrame(tick); });
    video.addEventListener("pause", setFill);
    scrub.addEventListener("input", function () {
      if (video.duration) { video.currentTime = scrub.value; }
      setFill();
    });
    if (!video.paused && !rafId) { rafId = requestAnimationFrame(tick); }
    setFill();
  }

  // Start automatically — muted, so browsers allow it. Force play() too (the
  // autoplay attribute alone is flaky).
  var playing = video.play();
  if (playing && typeof playing.catch === "function") { playing.catch(function () {}); }
  reflect();
})();
