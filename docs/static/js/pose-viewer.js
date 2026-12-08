'use strict';

(async () => {
  const viewer = document.querySelector('#pose-viewer');
  const asset = 'static/models/reconstructed/';
  const [frames, { comparisonScene, createPoseScene }, { createCameraMatches }] = await Promise.all([
    fetch(asset + 'frames.json').then(response => {
      if (!response.ok) throw new Error('Pose data unavailable');
      return response.json();
    }),
    import('./scene-viewer.js'),
    import('./camera-matches.js')
  ]);
  const get = id => viewer.querySelector('#' + id);
  const canvas = get('pose-canvas');
  const scene = createPoseScene(canvas, get('pose-reset'));
  const truth = get('pose-truth');
  const descriptions = {
    panoptic: {
      compose: 'COMPOSE-BP reconstructs all six people, including the person drinking from a cup.',
      mvpose: 'MvPose reconstructs five of the six people. The person drinking from a cup is missing.'
    },
    egohumans: {
      compose: 'COMPOSE-BP reconstructs all four people, including the two farther from the camera.',
      mvpose: 'MvPose reconstructs the two people nearest the camera and misses the two behind them.'
    }
  };
  const gallery = createCameraMatches(asset, show);
  let dataset;
  function show() {
    const next = viewer.querySelector('[name="pose-dataset"]:checked').value;
    const method = viewer.querySelector('[name="pose-method"]:checked').value;
    const frame = frames[next];
    const label = next === 'panoptic' ? 'CMU Panoptic' : 'EgoHumans';
    const methodName = method === 'compose' ? 'COMPOSE-BP' : 'MvPose';
    if (dataset !== next) {
      dataset = next;
      const comparison = comparisonScene(frame);
      if (next === 'panoptic') scene.setFrame(comparison, -0.98, 0.62);
      else scene.setFrame(comparison, 0.30, 0.24);
    }
    gallery.setContext(next, frame, method);
    const count = frame[method].length + ' of ' + frame.truth.length + ' people';
    const state = label + '. ' + methodName + ', ' + count;
    const traced = gallery.person;
    const present = frame[method].some(person => person.id === traced);
    const caption = descriptions[next][method];
    const trace = traced === null ? '' : ' Person ' + (traced + 1) + (present ? ' is selected.' : ' has no reconstruction.');
    canvas.setAttribute('aria-label', state + '. Interactive 3D poses.' + trace);
    if (get('pose-reading').textContent !== caption) get('pose-reading').textContent = caption;
    scene.show(method, truth.checked, traced);
  }

  show();
  viewer.addEventListener('change', event => {
    if (event.target.matches('[name="pose-dataset"], [name="pose-method"], #pose-truth')) show();
  });
  window.addEventListener('pageshow', show);
  viewer.hidden = false;
  document.querySelector('#pose-fallback').hidden = true;
})().catch(() => { /* The frame comparisons remain available if enhancement fails. */ });
