import { personColor, skeletonPath } from './scene-viewer.js';

const svgNS = 'http://www.w3.org/2000/svg';
const methodNames = { compose: 'COMPOSE-BP', mvpose: 'MvPose' };

function applyMethod(photo, method) {
  for (const group of photo.querySelectorAll('g[data-row]')) {
    const id = group.dataset[method];
    if (id === undefined) {
      delete group.dataset.person;
      group.style.removeProperty('--person-color');
    } else {
      group.dataset.person = id;
      group.style.setProperty('--person-color', personColor(Number(id)));
    }
  }
}

function cameraPhoto(camera, base, edges, method, large) {
  const box = document.createElement('span');
  box.className = 'match-photo';
  const image = new Image();
  image.alt = '';
  image.width = camera.size[0];
  image.height = camera.size[1];
  image.decoding = 'async';
  image.src = base + camera.id + (large ? '-view.webp' : '-thumb.webp');
  const svg = document.createElementNS(svgNS, 'svg');
  const width = 1000, height = width * image.height / image.width;
  svg.setAttribute('viewBox', '0 0 ' + width + ' ' + height);
  svg.setAttribute('aria-hidden', 'true');
  for (const { row, compose, mvpose, points } of camera.detections) {
    if (compose === null && mvpose === null) continue;
    const group = document.createElementNS(svgNS, 'g');
    group.dataset.row = row;
    if (compose !== null) group.dataset.compose = compose;
    if (mvpose !== null) group.dataset.mvpose = mvpose;
    const bones = document.createElementNS(svgNS, 'path');
    bones.setAttribute('d', skeletonPath(points, edges, width, height));
    group.append(bones);
    const hit = bones.cloneNode();
    hit.setAttribute('class', 'match-pick');
    // Keep an isolated observed joint visible when its adjacent joint failed the confidence threshold.
    for (const point of points) {
      if (!point) continue;
      const dot = document.createElementNS(svgNS, 'circle');
      dot.setAttribute('cx', point[0] * width);
      dot.setAttribute('cy', point[1] * height);
      dot.setAttribute('r', 2);
      group.append(dot);
    }
    group.append(hit);
    svg.append(group);
  }
  box.append(image, svg);
  applyMethod(box, method);
  return box;
}

export function createCameraMatches(asset, onTrace) {
  const get = id => document.getElementById(id);
  const panel = get('pose-matches');
  const people = get('pose-match-people'), grid = get('pose-match-grid'), count = get('pose-match-count');
  const retry = get('pose-match-retry'), dialog = get('pose-camera-dialog');
  const cache = new Map();
  let dataset, method, frame, cameras, selected = null, hovered, inspected = 0;
  let generation = 0;
  const person = () => hovered === undefined ? selected : hovered;
  const base = () => asset + 'views/' + dataset + '/';
  const observed = (cam, id) => cam.detections.some(d => d[method] === id);

  function highlight(box, id) {
    for (const group of box.querySelectorAll('g[data-row]')) {
      const owner = group.dataset.person;
      group.classList.toggle('is-traced', owner !== undefined && (id === null || owner === String(id)));
    }
  }

  function paint(notify = true) {
    const id = person();
    if (cameras) {
      const reconstructed = frame[method].some(p => p.id === id);
      let total = 0;
      for (const [i, link] of Array.from(grid.children).entries()) {
        const cam = cameras[i], matched = id !== null && observed(cam, id);
        total += Number(matched);
        highlight(link, id);
        link.querySelector('.match-absent').hidden = matched || !reconstructed;
        const trace = id === null ? '' : '. Person ' + (id + 1) + (matched ? ' matched.' : ' has no match.');
        link.setAttribute('aria-label', 'Enlarge camera ' + cam.number + trace);
      }
      for (const input of people.querySelectorAll('input')) {
        input.nextElementSibling.classList.toggle('is-traced', input.value === String(id ?? 'all'));
      }
      const sameRows = reconstructed && cameras.every(cam =>
        cam.detections.every(d => (d.compose === id) === (d.mvpose === id)));
      if (id === null) count.textContent = frame[method].length + ' people · ' + cameras.length + ' cameras';
      else if (reconstructed) count.textContent = total + ' of ' + cameras.length + ' views' + (sameRows ? ' · Same detections in both methods' : '');
      else count.textContent = methodNames[method] + ' did not reconstruct person ' + (id + 1);
      if (dialog.open) updateInspector(id);
    }
    if (notify) onTrace();
  }

  function buildGallery() {
    const ids = frame.truth.map(p => p.id).sort((a, b) => a - b);
    const labels = [null, ...ids].map(id => {
      const label = document.createElement('label');
      const input = document.createElement('input');
      input.type = 'radio'; input.name = 'pose-match-person'; input.value = id ?? 'all';
      input.checked = id === selected;
      input.setAttribute('aria-label', id === null ? 'All people' : 'Person ' + (id + 1));
      const number = document.createElement('span');
      number.textContent = id === null ? 'All' : id + 1;
      if (id !== null) label.style.setProperty('--person-color', personColor(id));
      label.append(input, number);
      label.addEventListener('pointerenter', e => {
        if (e.pointerType === 'mouse') { hovered = id; paint(); }
      });
      return label;
    });
    people.querySelectorAll('label').forEach(label => label.remove());
    people.append(...labels);
    const tiles = cameras.map((cam, index) => {
      const link = document.createElement('a');
      link.href = base() + cam.id + '-view.webp';
      link.dataset.index = index;
      const caption = document.createElement('span');
      caption.className = 'match-camera-name';
      const absent = document.createElement('small');
      absent.className = 'match-absent'; absent.textContent = 'No match';
      caption.append('Camera ' + cam.number, absent);
      link.append(cameraPhoto(cam, base(), frame.edges, method, false), caption);
      return link;
    });
    grid.replaceChildren(...tiles);
  }

  async function load() {
    const current = ++generation, dir = base();
    cameras = null;
    grid.replaceChildren();
    people.hidden = true; retry.hidden = true;
    count.textContent = 'Loading camera matches…';
    panel.setAttribute('aria-busy', 'true');
    try {
      if (!cache.has(dir)) {
        const request = fetch(dir + 'matches.json').then(response => {
          if (!response.ok) throw new Error('Camera matches unavailable');
          return response.json();
        }).catch(error => { cache.delete(dir); throw error; });
        cache.set(dir, request);
      }
      const data = await cache.get(dir);
      if (current !== generation) return;
      if (data.sequence !== frame.sequence || data.frame !== frame.frame || data.cameras.length !== frame.cameraCount) {
        cache.delete(dir);
        throw new Error('Camera matches belong to another frame');
      }
      cameras = data.cameras;
      buildGallery();
      people.hidden = false;
      paint();
    } catch {
      if (current !== generation) return;
      count.textContent = 'Couldn’t load the camera matches.';
      retry.hidden = false;
    } finally {
      if (current === generation) panel.removeAttribute('aria-busy');
    }
  }

  retry.addEventListener('click', load);
  people.addEventListener('change', e => {
    selected = e.target.value === 'all' ? null : Number(e.target.value);
    hovered = undefined;
    paint();
  });
  people.addEventListener('pointerleave', () => {
    if (hovered !== undefined) { hovered = undefined; paint(); }
  });

  // Invisible, wider strokes follow the actual detected limbs for mouse and touch picking.
  grid.addEventListener('pointermove', e => {
    if (e.pointerType !== 'mouse') return;
    const hit = e.target.closest('.match-pick')?.closest('g[data-person]');
    const next = hit ? Number(hit.dataset.person) : undefined;
    if (next !== hovered) { hovered = next; paint(); }
  });
  grid.addEventListener('pointerleave', () => {
    if (hovered !== undefined) { hovered = undefined; paint(); }
  });
  function selectDetection(target) {
    const hit = target.closest('.match-pick')?.closest('g[data-person]');
    if (!hit) return;
    selected = Number(hit.dataset.person);
    hovered = undefined;
    people.querySelector('input[value="' + selected + '"]').checked = true;
    paint();
  }
  function updateInspector(id) {
    const cam = cameras[inspected];
    const box = get('pose-inspect-photo');
    highlight(box, id);
    box.querySelector('img').alt = '2D pose detections in camera ' + cam.number + '.';
    const name = methodNames[method];
    const status = get('pose-inspect-status');
    if (id === null) {
      const n = cam.detections.filter(d => d[method] !== null).length;
      status.textContent = name + ' · ' + n + (n === 1 ? ' matched detection' : ' matched detections');
    } else if (frame[method].some(p => p.id === id)) {
      status.textContent = name + ' · Person ' + (id + 1) + (observed(cam, id) ? ' · Matched detection' : ' · No match in this view');
    } else status.textContent = name + ' did not reconstruct person ' + (id + 1);
  }
  function inspect(index) {
    inspected = (index + cameras.length) % cameras.length;
    const cam = cameras[inspected];
    const photo = cameraPhoto(cam, base(), frame.edges, method, true);
    get('pose-inspect-photo').replaceChildren(photo);
    get('pose-inspect-title').textContent = (dataset === 'panoptic' ? 'CMU Panoptic' : 'EgoHumans') + ' · Camera ' + cam.number;
    updateInspector(person());
  }
  grid.addEventListener('click', e => {
    const link = e.target.closest('a');
    if (!link || !dialog.showModal || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    selectDetection(e.target);
    inspect(Number(link.dataset.index));
    dialog.showModal();
  });
  get('pose-camera-prev').addEventListener('click', () => inspect(inspected - 1));
  get('pose-camera-next').addEventListener('click', () => inspect(inspected + 1));
  get('pose-inspect-photo').addEventListener('click', e => selectDetection(e.target));
  dialog.addEventListener('keydown', e => {
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
      e.preventDefault(); inspect(inspected + (e.key === 'ArrowLeft' ? -1 : 1));
    }
  });
  dialog.addEventListener('click', e => { if (e.target === dialog) dialog.close(); });

  return {
    get person() { return person(); },
    setContext(key, data, nextMethod) {
      if (key === dataset && nextMethod === method) return;
      method = nextMethod;
      hovered = undefined;
      if (key === dataset) {
        applyMethod(grid, method);
        if (dialog.open) applyMethod(get('pose-inspect-photo'), method);
        paint(false);
        return;
      }
      if (dialog.open) dialog.close();
      dataset = key; frame = data; cameras = null;
      selected = null;
      load();
    }
  };
}
