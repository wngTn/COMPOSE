const personPalette = ['#4385bd', '#c38d29', '#249579', '#bd648b', '#8971bb', '#cc6945'];

export function personColor(id) {
  return personPalette[id] ?? `hsl(${(id * 137.508) % 360} 52% 49%)`;
}

// SVG path for normalized image coordinates. Low-confidence and invisible joints can be absent.
export function skeletonPath(points, edges, width, height) {
  const parts = [];
  for (const [i, j] of edges) {
    const a = points[i], b = points[j];
    if (a && b) parts.push('M', a[0] * width, a[1] * height, 'L', b[0] * width, b[1] * height);
  }
  return parts.join(' ');
}

// Both methods use the same person IDs within a frame, but can list people in different orders.
export function comparisonScene(frame) {
  const mvpose = new Map(frame.mvpose.map(person => [person.id, person]));
  const compose = frame.compose.map(person => {
    const other = mvpose.get(person.id);
    if (!other) return person;
    const joints = person.joints.map((joint, i) =>
      joint.map((coordinate, axis) => (coordinate + other.joints[i][axis]) / 2));
    const shared = { id: person.id, joints };
    mvpose.set(person.id, shared);
    return shared;
  });
  return { edges: frame.edges, truth: frame.truth, compose, mvpose: [...mvpose.values()] };
}

// Orthographic orbit in the dataset's metric frame, with Z up.
export function createPoseScene(canvas, resetButton) {
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas unavailable');

  const clamp = (v, min, max) => Math.min(max, Math.max(min, v));
  const pointers = new Map();
  let shot, method, truth, traced, home, view;
  let queued = false;

  function redraw() {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; if (shot) draw(); });
  }

  function draw() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const pw = Math.round(w * dpr), ph = Math.round(h * dpr);
    if (canvas.width !== pw || canvas.height !== ph) { canvas.width = pw; canvas.height = ph; }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.lineCap = ctx.lineJoin = 'round';
    const baseScale = Math.min((w - 40) / home.width, (h - 72) / home.height);
    const scale = baseScale * view.zoom;
    const cy = Math.cos(view.yaw), sy = Math.sin(view.yaw);
    const ct = Math.cos(view.tilt), st = Math.sin(view.tilt);
    function project([x, y, z]) {
      const along = -sy * x + cy * y, vertical = z - home.z;
      return { x: w / 2 + scale * (cy * x + sy * y),
        y: h / 2 - 7 - scale * (ct * vertical + st * along), depth: st * vertical - ct * along };
    }
    function line(a, b) {
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    }
    const styles = getComputedStyle(canvas);
    const color = key => styles.getPropertyValue(key).trim();
    const outline = color('--pose-outline'), surface = color('--surface');
    ctx.lineWidth = 0.8;
    ctx.strokeStyle = color('--pose-grid');
    ctx.setLineDash([]);
    for (let t = -home.floor; t <= home.floor; t += 0.5) {
      const end = Math.sqrt(home.floor ** 2 - t ** 2);
      line(project([t, -end, 0]), project([t, end, 0]));
      line(project([-end, t, 0]), project([end, t, 0]));
    }

    const marks = [], annotations = [];
    function addPeople(people, reference) {
      for (const person of people) {
        if (reference && traced !== null && person.id !== traced) continue;
        const points = person.joints.map(project);
        const ink = personColor(person.id);
        const dimmed = traced !== null && person.id !== traced;
        for (const [i, j] of shot.edges) {
          const a = points[i], b = points[j];
          const mark = { a, b, ink, dimmed, depth: (a.depth + b.depth) / 2 };
          (reference ? annotations : marks).push(mark);
        }
        if (!reference) {
          for (const a of points) marks.push({ a, ink, dimmed, depth: a.depth + 0.002 });
        }
      }
    }
    addPeople(shot[method], false);
    if (truth) addPeople(shot.truth, true);
    // Draw the reference first so close agreement leaves a continuous reconstructed limb.
    ctx.setLineDash([3, 4]);
    for (const { a, b, ink } of annotations) {
      ctx.lineWidth = 2.8; ctx.strokeStyle = surface; line(a, b);
      ctx.lineWidth = 1.4; ctx.strokeStyle = ink; line(a, b);
    }
    ctx.setLineDash([]);
    const weight = clamp(scale * 0.03, 2.5, 6);
    for (const { a, b, ink, dimmed } of marks.sort((a, b) => a.depth - b.depth)) {
      ctx.globalAlpha = dimmed ? 0.27 : 1;
      if (b) {
        const length = Math.hypot(b.x - a.x, b.y - a.y);
        if (length < 0.01) continue;
        const dx = (b.y - a.y) / length * weight / 2;
        const dy = (a.x - b.x) / length * weight / 2;
        const side = dx + dy > 0 ? 1 : -1;
        const shading = ctx.createLinearGradient(a.x - side*dx, a.y - side*dy, a.x + side*dx, a.y + side*dy);
        shading.addColorStop(0, ink);
        shading.addColorStop(0.55, ink);
        shading.addColorStop(1, outline);
        ctx.lineWidth = weight; ctx.strokeStyle = shading; line(a, b);
      } else {
        ctx.beginPath(); ctx.arc(a.x, a.y, weight * 0.84, 0, Math.PI * 2);
        ctx.fillStyle = ink; ctx.fill();
        ctx.lineWidth = 0.75; ctx.strokeStyle = outline; ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
    resetButton.hidden = view.zoom === 1 && view.yaw === home.yaw && view.tilt === home.tilt;
  }

  function setFrame(frame, yaw, tilt) {
    shot = frame;
    const points = [...shot.truth, ...shot.compose, ...shot.mvpose].flatMap(p => p.joints);
    const top = Math.max(...points.map(p => p[2]));
    const z = top / 2;
    const halfWidth = Math.max(...points.map(([x, y]) => Math.abs(x * Math.cos(yaw) + y * Math.sin(yaw))));
    const halfHeight = Math.max(...points.map(([x, y, h]) =>
      Math.abs((h - z) * Math.cos(tilt) + (-x * Math.sin(yaw) + y * Math.cos(yaw)) * Math.sin(tilt))));
    const radius = Math.max(...points.map(([x, y]) => Math.hypot(x, y)));
    home = { yaw, tilt, zoom: 1, width: 2 * halfWidth, height: 2 * halfHeight, z,
      floor: Math.ceil((radius + 0.3) * 2) / 2 };
    reset();
  }
  function reset() { view = { yaw: home.yaw, tilt: home.tilt, zoom: 1 }; redraw(); }
  function zoom(factor) { view.zoom = clamp(view.zoom * factor, 0.65, 2.8); redraw(); }
  function orbit(dx, dy) {
    view.yaw += dx; view.tilt = clamp(view.tilt + dy, 0.025, Math.PI / 2 - 0.03); redraw();
  }
  function separation() {
    const [a, b] = pointers.values(); return Math.hypot(b.x - a.x, b.y - a.y);
  }
  canvas.addEventListener('pointerdown', e => {
    if (e.button !== 0 || pointers.size >= 2) return;
    canvas.focus({ preventScroll: true });
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  });
  canvas.addEventListener('pointermove', e => {
    const prev = pointers.get(e.pointerId);
    if (!prev) return;
    const distance = pointers.size === 2 ? separation() : 0;
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pointers.size === 2) { if (distance > 1) zoom(separation() / distance); }
    else orbit((prev.x - e.clientX) * 0.009, (e.clientY - prev.y) * 0.007);
  });
  canvas.addEventListener('lostpointercapture', e => pointers.delete(e.pointerId));
  canvas.addEventListener('wheel', e => {
    if (document.activeElement !== canvas && !e.ctrlKey) return;
    e.preventDefault();
    const amount = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? canvas.clientHeight : 1);
    zoom(Math.exp(-clamp(amount, -200, 200) * 0.003));
  }, { passive: false });
  canvas.addEventListener('keydown', e => {
    switch (e.key) {
      case 'ArrowLeft': orbit(-0.15, 0); break;
      case 'ArrowRight': orbit(0.15, 0); break;
      case 'ArrowUp': orbit(0, 0.1); break;
      case 'ArrowDown': orbit(0, -0.1); break;
      case '+': case '=': zoom(1.2); break;
      case '-': zoom(1 / 1.2); break;
      case 'Home': reset(); break;
      default: return;
    }
    e.preventDefault();
  });
  resetButton.addEventListener('click', () => {
    reset();
    canvas.focus({ preventScroll: true });
  });
  new ResizeObserver(redraw).observe(canvas);
  new MutationObserver(redraw).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  return {
    setFrame,
    show(selection, overlay, person = null) {
      method = selection; truth = overlay; traced = person; redraw();
    }
  };
}
