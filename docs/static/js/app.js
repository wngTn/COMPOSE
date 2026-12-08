'use strict';

// The worked example and charts have complete static figures until they approach the viewport.
const enhancements = document.querySelectorAll('[data-enhancement]');
function loadEnhancement(section) {
  const script = document.createElement('script');
  script.src = section.dataset.enhancement;
  document.head.append(script);
}
if ('IntersectionObserver' in window) {
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      observer.unobserve(entry.target);
      loadEnhancement(entry.target);
    }
  }, { rootMargin: '600px 0px' });
  enhancements.forEach(section => observer.observe(section));
} else {
  enhancements.forEach(loadEnhancement);
}

const copyButton = document.querySelector('#copy-citation');
const citation = document.querySelector('#bibtex');
const copyStatus = document.querySelector('#copy-status');
if (copyButton && citation) {
  copyButton.hidden = false;
  copyButton.addEventListener('click', async () => {
    try {
      if (!navigator.clipboard) throw new Error('Clipboard unavailable');
      await navigator.clipboard.writeText(citation.textContent.trim());
      copyStatus.textContent = 'Citation copied.';
    } catch {
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(citation);
      selection.removeAllRanges();
      selection.addRange(range);
      citation.parentElement.focus();
      copyStatus.textContent = 'Citation selected. Press Ctrl+C or ⌘C to copy.';
    }
  });
}

const figureDialog = document.querySelector('#figure-dialog');
if (figureDialog && typeof figureDialog.showModal === 'function') {
  const figureImage = document.querySelector('#enlarged-figure');
  let trigger;
  document.querySelectorAll('img[data-figure]').forEach(image => {
    image.classList.add('zoomable');
    image.tabIndex = 0;
    image.setAttribute('role', 'button');
    image.setAttribute('aria-label', `Enlarge: ${image.dataset.title}`);
    image.addEventListener('keydown', event => {
      if (event.key !== 'Enter' && event.key !== ' ') return;
      event.preventDefault();
      image.click();
    });
    image.addEventListener('click', () => {
      trigger = image;
      figureImage.src = image.dataset.source;
      figureImage.alt = image.dataset.alt;
      document.querySelector('#figure-dialog-title').textContent = image.dataset.title;
      figureDialog.showModal();
      document.body.classList.add('figure-open');
      document.querySelector('.dialog-image-area').scrollTo(0, 0);
      document.querySelector('#close-figure').focus();
    });
  });
  document.querySelector('#close-figure').addEventListener('click', () => figureDialog.close());
  figureDialog.addEventListener('click', event => {
    const bounds = figureDialog.getBoundingClientRect();
    if (event.target === figureDialog && (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom)) figureDialog.close();
  });
  figureDialog.addEventListener('close', () => {
    document.body.classList.remove('figure-open');
    trigger?.focus();
  });
}

const themeToggle = document.querySelector('#theme-toggle');
if (themeToggle) {
  const systemTheme = matchMedia('(prefers-color-scheme: dark)');
  const applyTheme = theme => {
    document.documentElement.dataset.theme = theme;
    themeToggle.setAttribute('aria-label', `Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`);
    document.querySelector('meta[name="theme-color"]').content = getComputedStyle(document.documentElement).getPropertyValue('--bg').trim();
  };
  themeToggle.hidden = false;
  applyTheme(document.documentElement.dataset.theme || 'light');
  themeToggle.addEventListener('click', () => {
    const theme = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    applyTheme(theme);
    try { localStorage.setItem('compose-theme', theme); } catch { /* Theme still works without storage. */ }
  });
  systemTheme.addEventListener('change', event => {
    let saved;
    try { saved = localStorage.getItem('compose-theme'); } catch { /* Use system preference. */ }
    if (!saved) applyTheme(event.matches ? 'dark' : 'light');
  });
}

const video = document.querySelector('#teaser-video');
const player = document.querySelector('#teaser-player');
if (video && player) {
  const start = document.querySelector('#video-start');
  const toggle = document.querySelector('#video-toggle');
  const seek = document.querySelector('#video-seek');
  const fullscreen = document.querySelector('#video-fullscreen');
  const openingScene = 4.2;
  let pendingSeek = null;
  let inView = !('IntersectionObserver' in window);
  let userPaused = false;
  // JavaScript ties autoplay to visibility. Native controls handle playback without JavaScript.
  video.autoplay = false;
  const clock = value => `${Math.floor(value / 60)}:${String(Math.floor(value % 60)).padStart(2, '0')}`;
  const update = () => {
    const duration = Number.isFinite(video.duration) ? video.duration : 57;
    seek.max = duration;
    seek.value = video.currentTime;
    seek.setAttribute('aria-valuetext', `${clock(video.currentTime)} of ${clock(Math.round(duration))}`);
    document.querySelector('#video-time').textContent = clock(video.currentTime);
    document.querySelector('#video-duration').textContent = clock(Math.round(duration));
    player.classList.toggle('playing', !video.paused);
    start.hidden = video.controls || !video.paused;
    toggle.setAttribute('aria-label', video.paused ? 'Play teaser' : 'Pause teaser');
  };
  const playPause = async () => {
    if (video.paused) {
      userPaused = false;
      try { await video.play(); } catch (error) {
        if (error.name === 'AbortError') return;
        // Preserve native playback as a fallback if the custom play request fails.
        video.controls = true;
        player.classList.remove('enhanced');
        start.hidden = true;
        document.querySelector('#video-controls').hidden = true;
      }
    } else {
      userPaused = true;
      video.pause();
    }
  };
  start.addEventListener('click', () => { toggle.focus(); playPause(); });
  toggle.addEventListener('click', playPause);
  video.addEventListener('click', () => { if (!video.controls) playPause(); });
  ['play', 'pause', 'ended', 'timeupdate', 'loadedmetadata'].forEach(event => video.addEventListener(event, update));
  seek.addEventListener('input', () => {
    const position = Number(seek.value);
    if (video.readyState > 0) video.currentTime = position;
    else {
      pendingSeek = position;
      video.preload = 'metadata';
      video.load();
    }
  });
  video.addEventListener('loadedmetadata', () => {
    if (pendingSeek !== null) { video.currentTime = pendingSeek; pendingSeek = null; }
  });
  seek.addEventListener('pointerdown', () => { if (video.readyState === 0) { video.preload = 'metadata'; video.load(); } });
  fullscreen.hidden = !player.requestFullscreen && !video.webkitEnterFullscreen;
  fullscreen.addEventListener('click', async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else if (player.requestFullscreen) await player.requestFullscreen();
      else if (video.webkitEnterFullscreen) video.webkitEnterFullscreen();
    } catch { /* Native fullscreen may be unavailable in embedded browsers. */ }
  });
  document.addEventListener('fullscreenchange', () => fullscreen.setAttribute('aria-label', document.fullscreenElement ? 'Exit video fullscreen' : 'Enter video fullscreen'));
  // The film opens on a title card that repeats the page heading, so the first play starts just after it.
  let skippedTitle = false;
  video.addEventListener('play', () => {
    if (skippedTitle) return;
    skippedTitle = true;
    if (video.currentTime < 0.5) {
      if (video.readyState > 0) video.currentTime = openingScene;
      else video.addEventListener('loadedmetadata', () => { video.currentTime = openingScene; }, { once: true });
    }
  });
  video.controls = false;
  video.muted = true;
  player.classList.add('enhanced');
  document.querySelector('#video-controls').hidden = false;
  update();

  const syncPlayback = () => {
    if (video.controls) return;
    if (!inView || document.hidden || userPaused) {
      video.pause();
      return;
    }
    if (video.ended || !video.paused) return;
    video.play().catch(() => { /* Leave playback to the user's play button. */ });
  };
  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver(([entry]) => {
      inView = entry.isIntersecting;
      syncPlayback();
    });
    // A fragment can initially lay out at the top, then scroll to its destination.
    if (location.hash && document.readyState !== 'complete') {
      window.addEventListener('load', () => requestAnimationFrame(() => observer.observe(video)), { once: true });
    } else {
      observer.observe(video);
    }
  } else {
    syncPlayback();
  }
  document.addEventListener('visibilitychange', syncPlayback);
}

const zoomImage = document.querySelector('#enlarged-figure');
if (zoomImage && figureDialog) {
  const viewport = document.querySelector('.dialog-image-area');
  const resetZoom = () => {
    viewport.classList.remove('zoomed');
    zoomImage.setAttribute('aria-label', 'Zoom into figure');
    zoomImage.setAttribute('aria-pressed', 'false');
    viewport.scrollTo(0, 0);
  };
  const toggleZoom = event => {
    const bounds = zoomImage.getBoundingClientRect();
    const mouseClick = event.type === 'click' && event.detail > 0;
    const x = mouseClick ? (event.clientX - bounds.left) / bounds.width : .5;
    const y = mouseClick ? (event.clientY - bounds.top) / bounds.height : .5;
    const zoomed = viewport.classList.toggle('zoomed');
    zoomImage.setAttribute('aria-label', zoomed ? 'Fit figure to window' : 'Zoom into figure');
    zoomImage.setAttribute('aria-pressed', String(zoomed));
    if (zoomed) {
      viewport.scrollTo(x * zoomImage.clientWidth - viewport.clientWidth / 2, y * zoomImage.clientHeight - viewport.clientHeight / 2);
    } else viewport.scrollTo(0, 0);
  };
  zoomImage.addEventListener('click', toggleZoom);
  zoomImage.addEventListener('keydown', event => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      toggleZoom(event);
    }
  });
  figureDialog.addEventListener('close', resetZoom);
}
