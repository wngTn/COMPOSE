'use strict';

(() => {
  const pair = document.querySelector('#matching-figures');
  if (!pair) return;
  const controls = document.querySelector('#match-controls');
  const reset = controls.querySelector('button');
  const help = controls.querySelector('#match-help');
  const views = [...pair.querySelectorAll('.match-view')];
  const touch = matchMedia('(pointer: coarse)');
  const panels = [];
  let active = false;
  let lastSurface;

  function showDragHint() {
    if (!('IntersectionObserver' in window) || matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    const hint = controls.querySelector('.match-gesture');
    const observer = new IntersectionObserver(([entry]) => {
      if (entry.intersectionRatio < 0.6) return;
      observer.disconnect();
      hint.classList.add('is-tracing');
    }, { threshold: 0.6 });
    const dismiss = () => {
      observer.disconnect();
      hint.classList.remove('is-tracing');
    };
    observer.observe(hint);
    for (const event of ['pointerdown', 'keydown', 'webglcontextlost']) {
      pair.addEventListener(event, dismiss, { capture: true, once: true });
    }
    hint.addEventListener('animationend', event => {
      if (event.animationName === 'match-orbit') dismiss();
    });
  }

  async function load() {
    const T = await import('./vendor/three-scene.js');
    const loader = new T.GLTFLoader().setMeshoptDecoder(T.MeshoptDecoder);
    const model = await loader.loadAsync(pair.dataset.model);
    // Both paper renders use this lens and camera pose. Sharing the camera keeps gestures in sync.
    const camera = model.cameras[0];
    const target = new T.Vector3(...model.asset.extras.orbitTarget);
    camera.updateWorldMatrix(true, false);
    const initialPosition = camera.getWorldPosition(new T.Vector3());
    camera.removeFromParent();
    camera.position.copy(initialPosition);

    function draw() {
      if (!active) return;
      for (const { renderer, scene } of panels) renderer.render(scene, camera);
    }
    function setActive(value) {
      active = value;
      pair.classList.toggle('is-exploring', value);
      reset.hidden = !value;
      help.textContent = touch.matches
        ? (value ? 'Drag to rotate · Pinch to zoom' : 'Tap either view to explore in 3D')
        : 'Drag either view to rotate · Scroll to zoom';
      for (const { renderer, orbit } of panels) {
        orbit.enableZoom = value;
        renderer.domElement.style.touchAction = value ? 'none' : 'pan-y';
      }
      draw();
    }
    function restore() {
      setActive(false);
      camera.position.copy(initialPosition);
      for (const { orbit } of panels) {
        orbit.target.copy(target);
        orbit.update();
      }
    }
    for (const view of views) {
      const scene = model.scenes.find(s => s.name === view.dataset.scene);
      if (!scene) throw new Error('Missing matching figure');
      const renderer = new T.WebGLRenderer({ antialias: true, alpha: false });
      renderer.setPixelRatio(Math.min(2, Math.max(1.5, window.devicePixelRatio || 1)));
      renderer.setClearColor(0xcecece);
      const canvas = renderer.domElement;
      const orbit = new T.OrbitControls(camera, canvas);
      orbit.target.copy(target);
      orbit.enablePan = false;
      orbit.minDistance = 2;
      orbit.maxDistance = 18;
      orbit.maxPolarAngle = Math.PI * 0.495;
      orbit.update();
      orbit.addEventListener('change', draw);
      panels.push({ renderer, scene, orbit });

      canvas.tabIndex = 0;
      canvas.setAttribute('role', 'group');
      canvas.setAttribute('aria-roledescription', 'interactive 3D figure');
      canvas.setAttribute('aria-label', view.closest('figure').querySelector('.caption-title').textContent);
      canvas.setAttribute('aria-describedby', 'match-help match-keys');
      view.append(canvas);
      // A vertical swipe on a still figure scrolls the page. A tap enters the touch viewer.
      let firstTouch;
      canvas.addEventListener('pointerdown', event => {
        lastSurface = canvas;
        if (event.pointerType === 'touch' && !active && event.isPrimary) {
          firstTouch = { x: event.clientX, y: event.clientY };
        } else if (event.button === 0) {
          setActive(true);
        }
      }, true);
      canvas.addEventListener('pointermove', event => {
        if (!firstTouch || active) return;
        const dx = Math.abs(event.clientX - firstTouch.x);
        if (dx > 6 && dx > Math.abs(event.clientY - firstTouch.y)) setActive(true);
      }, true);
      canvas.addEventListener('pointerup', event => {
        if (firstTouch && Math.hypot(event.clientX - firstTouch.x, event.clientY - firstTouch.y) < 8) setActive(true);
        firstTouch = null;
      });
      canvas.addEventListener('pointercancel', () => {
        firstTouch = null;
        if (!active) restore();
      });
      canvas.addEventListener('keydown', event => {
        if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', '+', '=', '-', 'Enter', ' ', 'Home', 'Escape'].includes(event.key)) return;
        event.preventDefault();
        lastSurface = canvas;
        if (event.key === 'Home' || event.key === 'Escape') return restore();
        setActive(true);
        switch (event.key) {
          case 'ArrowLeft': orbit.rotateLeft(0.12); break;
          case 'ArrowRight': orbit.rotateLeft(-0.12); break;
          case 'ArrowUp': orbit.rotateUp(0.1); break;
          case 'ArrowDown': orbit.rotateUp(-0.1); break;
          case '+': case '=': orbit.dollyIn(0.85); break;
          case '-': orbit.dollyOut(0.85); break;
        }
      });
      canvas.addEventListener('webglcontextlost', () => {
        restore();
        controls.hidden = true;
        for (const panel of panels) panel.renderer.domElement.hidden = true;
      });
      canvas.addEventListener('webglcontextrestored', () => {
        if (panels.some(panel => panel.renderer.getContext().isContextLost())) return;
        for (const panel of panels) panel.renderer.domElement.hidden = false;
        controls.hidden = false;
      });
    }
    function resize() {
      for (const { renderer } of panels) {
        const { clientWidth, clientHeight } = renderer.domElement;
        if (clientWidth && clientHeight) renderer.setSize(clientWidth, clientHeight, false);
      }
      draw();
    }
    const observer = new ResizeObserver(resize);
    for (const view of views) observer.observe(view);
    reset.addEventListener('click', () => {
      restore();
      lastSurface?.focus({ preventScroll: true });
    });
    controls.hidden = false;
    restore();
    resize();
    showDragHint();
  }

  function start() {
    load().catch(() => {
      for (const { renderer, orbit } of panels) {
        orbit.dispose();
        renderer.domElement.remove();
        renderer.dispose();
      }
      pair.classList.remove('is-exploring');
      controls.hidden = true;
    });
  }
  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) return;
      observer.disconnect();
      start();
    }, { rootMargin: '350px' });
    observer.observe(pair);
  } else {
    start();
  }
})();
