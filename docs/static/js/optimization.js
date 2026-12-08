'use strict';

(() => {
  const get = id => document.getElementById(id);
  const explorer = get('cover-explorer');
  if (!explorer) return;

  // Two annotated poses from 160906_pizza1, frame 460, in metres. Only the camera layout is illustrative here.
  const bones = [[0,1],[0,2],[0,3],[3,4],[4,5],[0,9],[9,10],[10,11],[2,6],[2,12],[6,7],[7,8],[12,13],[13,14]];
  const examplePoses = [
    [[-0.9846,-1.0007,1.4145], [-0.8364,-0.87,1.5768], [-0.9226,-0.9839,0.8463], [-1.0993,-0.8804,1.4131], [-1.1065,-0.7875,1.1816],
     [-0.9174,-0.82,1.3037], [-1.0026,-0.9018,0.8425], [-1.0078,-0.9324,0.4365], [-1.0238,-0.9634,0.1133], [-0.8771,-1.1291,1.4246],
     [-0.7153,-1.1651,1.243], [-0.7216,-0.9774,1.3593], [-0.8425,-1.0661,0.8501], [-0.7637,-1.063,0.4671], [-0.7425,-1.1063,0.1188]],
    [[0.6982,-0.7723,1.4594], [0.6956,-0.582,1.6483], [0.703,-0.7103,0.9141], [0.5426,-0.8587,1.4676], [0.4761,-0.9122,1.1763],
     [0.3759,-0.706,1.3108], [0.609,-0.7753,0.9142], [0.6837,-0.7939,0.5029], [0.7166,-0.7771,0.0752], [0.8696,-0.7001,1.456],
     [0.9527,-0.6782,1.1493], [0.9716,-0.5726,0.9147], [0.797,-0.6453,0.9139], [0.7703,-0.565,0.5419], [0.8359,-0.5432,0.1093]],
  ];
  const people = examplePoses.map((joints, index) => {
    const [cx, cy] = joints[2];
    const yaw = index ? 0 : .48;
    return joints.map(([x, y, z]) => [
      (x - cx) * Math.cos(yaw) - (y - cy) * Math.sin(yaw) + (index ? .72 : -.72),
      (x - cx) * Math.sin(yaw) + (y - cy) * Math.cos(yaw), z
    ]);
  });
  const position = get('cover-position');
  // Compatibility scores and the penalty are stored in hundredths, so ties in the exact objective stay exact.
  const penalty = 25;
  const fits = get('cover-fits');
  const round = get('cover-round');
  const cameraC = get('camera-c');
  const plot = get('belief-plot');
  const branchPanel = get('cover-branches');
  const fmt = number => (number / 100).toFixed(2);
  const percent = belief => (100 * belief).toFixed(1) + '%';
  const classFor = person => ['person-one', 'person-two', 'separate'][person];
  const sub = ['₁', '₂'];
  // U_i^v indexes a detection within its view. Geometry and interaction share the stable node IDs.
  const detectionLabel = { 'A₁': 'U₁¹', 'A₂': 'U₂¹', 'B₁': 'U₁²', 'B₂': 'U₂²', C: 'U₁³' };
  const hyperedgeLabel = edge => '{' + edge.members.map(node => detectionLabel[node]).join(', ') + '}';
  const hypergraph = get('cover-hypergraph');
  let count, model, history, branches, pinned, locations, traced;
  const total = cover => cover.reduce((sum, id) => sum + model.groups[id].score - penalty, 0);

  function project([x, y, z], camera) {
    const angle = [-.67, .81, 0][camera];
    const centered = x + (count === 1 && camera !== 2 ? .72 : 0);
    const across = centered * Math.cos(angle) - y * Math.sin(angle);
    const depth = centered * Math.sin(angle) + y * Math.cos(angle);
    return [125 + 65 * across, 135 - z * 69 + depth * 7];
  }
  function observedPose() {
    const targetX = 34 + Number(position.value) * 1.82;
    const projected = people[0].map(point => project(point, 2));
    return projected.map(([x, y]) => [x + targetX - projected[2][0], y]);
  }
  function skeleton(joints, tone, ghost = false) {
    const xy = i => joints[i].map(n => n.toFixed(1)).join(' ');
    const path = bones.map(([a, b]) => 'M' + xy(a) + 'L' + xy(b)).join('');
    const dots = ghost ? '' : joints.map(([x, y], i) => i === 1 ? '' :
      '<circle class="joint" cx="' + x + '" cy="' + y + '" r="2.15"/>').join('');
    return '<g class="sketch ' + tone + (ghost ? ' prediction' : '') + '">' +
      '<path class="torso" d="M' + [3, 9, 12, 6].map(xy).join('L') + 'Z"/>' +
      '<path class="bones" d="' + path + '"/>' + dots +
      '<circle class="head" cx="' + joints[1][0] + '" cy="' + (joints[1][1] - 3) + '" r="5.6"/></g>';
  }
  function cameraScene(camera) {
    const grid = [88, 98, 114, 139].map(y => 'M0 ' + y + 'H250').join('') +
      [-150, -30, 65, 160, 255, 375].map(x => 'M' + (109 + (x - 109) * .28) + ' 81L' + x + ' 156').join('');
    const poses = people.slice(0, count).map((person, i) => {
      const joints = person.map(point => project(point, camera));
      const x = joints[2][0], y = Math.max(joints[8][1], joints[14][1]);
      const node = camera === 2 ? 'C' : 'AB'[camera] + sub[i];
      const link = camera === 2 ? ' data-prediction="' + i + '"' : ' data-pose-node="' + node + '" data-node="' + node +
        '" tabindex="0" role="button" aria-label="Trace detection ' + detectionLabel[node] + '"';
      return '<g class="reference ' + classFor(i) + '"' + link + '>' +
        (camera === 2 ? '' : '<rect class="pose-hit" x="' + (x - 18) + '" y="13" width="36" height="140" rx="8"/>') +
        '<ellipse class="ground-shadow" cx="' + x +
        '" cy="' + (y + 1) + '" rx="16" ry="3"/>' + skeleton(joints, classFor(i), camera === 2) +
        '<text class="person-tag" x="' + x + '" y="149" text-anchor="middle">' + (camera === 2 ? 'Person ' + (i + 1) : detectionLabel[node]) + '</text></g>';
    });
    return '<path class="studio-grid" d="' + grid + '"/>' + poses.join('') +
      (camera === 2 ? '<g id="observed-c" data-pose-node="C"></g>' : '');
  }

  // Each camera sketch occupies the middle 80% of its 150-unit graph column.
  const inColumn = (camera, imageX) => 150 * camera + 15 + .48 * imageX;

  function buildModel() {
    const detections = ['C'];
    const groups = [];
    const observed = observedPose();
    locations = { C: [inColumn(2, observed[2][0]), count === 2 ? 94 : 104] };
    for (let i = 0; i < count; i++) {
      const a = 'A' + sub[i], b = 'B' + sub[i];
      detections.push(a, b);
      const hip = people[i][2];
      locations[a] = [inColumn(0, project(hip, 0)[0]), count === 1 ? 103 : [62, 139][i]];
      locations[b] = [inColumn(1, project(hip, 1)[0]), count === 1 ? 61 : [49, 156][i]];
      const predicted = people[i].map(point => project(point, 2));
      const mse = observed.reduce((sum, [x, y], j) =>
        sum + (x - predicted[j][0]) ** 2 + (y - predicted[j][1]) ** 2, 0) / predicted.length;
      groups.push({ members: [a, b, 'C'], score: Math.round(100 * Math.exp(-mse / (2 * 26 ** 2))), person: i });
      groups.push({ members: [a, b], score: 90, person: i });
    }
    groups.push({ members: ['C'], score: 12, person: 2 });
    groups.forEach(group => { group.outline = contour(group.members); });
    const covers = [];
    function complete(chosen, used) {
      const next = detections.find(node => !used.has(node));
      if (!next) { covers.push(chosen); return; }
      groups.forEach(({ members }, id) => {
        if (members.includes(next) && members.every(node => !used.has(node))) {
          complete([...chosen, id], new Set([...used, ...members]));
        }
      });
    }
    complete([], new Set());
    return { groups, detections, covers };
  }

  // Damped sum-product with the paper's soft coverage factor g_u^(η).
  // Each incidence carries one log-ratio in each direction. Exclude the recipient's own message.
  function beliefRounds(model, penalty, count) {
    const beta = 5;
    const eta = 6;
    const updateWeight = 0.25;
    const uncoveredWeight = Math.exp(-eta);
    const phi = model.groups.map(g => beta * (g.score - penalty) / 100);
    const links = model.groups.flatMap((g, id) => g.members.map(node => ({ id, node, offer: phi[id], reply: 0 })));
    const byGroup = model.groups.map((_, id) => links.filter(link => link.id === id));
    const byNode = model.detections.map(node => links.filter(link => link.node === node));
    function exclusionReply(neighbors, recipient) {
      const competingWeight = neighbors.reduce((sum, link) =>
        link === recipient ? sum : sum + Math.exp(link.offer), 0);
      return -Math.log(uncoveredWeight + competingWeight);
    }

    // Seed each edge with the mean local exclusion log-ratio across its views.
    for (const neighbors of byNode) {
      for (const link of neighbors) {
        link.reply = exclusionReply(neighbors, link) / byGroup[link.id].length;
      }
    }
    const history = [];
    for (let round = 0; round <= count; round++) {
      const support = byGroup.map((group, id) => phi[id] + group.reduce((sum, link) => sum + link.reply, 0));
      history.push(support.map(value => 1 / (1 + Math.exp(-value))));
      if (round === count) break;
      for (const link of links) {
        link.offer = support[link.id] - link.reply;
      }
      for (const neighbors of byNode) {
        for (const link of neighbors) {
          link.reply += updateWeight * (exclusionReply(neighbors, link) - link.reply);
        }
      }
    }
    return history;
  }

  function roundBeliefs(groups, beliefs) {
    const order = groups.map((_, id) => id).sort((a, b) => beliefs[b] - beliefs[a] || a - b);
    const used = new Set();
    return order.filter(id => {
      const members = groups[id].members;
      if (members.some(node => used.has(node))) return false;
      members.forEach(node => used.add(node));
      return true;
    });
  }

  // Offset a convex polygon by a small radius so the contour encloses its member dots.
  // Two points form a capsule. One point forms the singleton's circle.
  function contour(members) {
    const points = members.map(node => locations[node]);
    const radius = [0, 15, 20, 28][points.length];
    if (points.length === 1) {
      const [x, y] = points[0];
      return 'M' + (x - radius) + ',' + y + 'a15,15 0 1,0 30,0a15,15 0 1,0 -30,0Z';
    }
    const area = points.reduce((sum, [x, y], i) => {
      const [nx, ny] = points[(i + 1) % points.length];
      return sum + x * ny - nx * y;
    }, 0);
    if (area < 0) points.reverse();
    const normals = points.map(([x, y], i) => {
      const [nx, ny] = points[(i + 1) % points.length];
      const length = Math.hypot(nx - x, ny - y);
      return [(ny - y) * radius / length, (x - nx) * radius / length];
    });
    const corner = ([x, y], [dx, dy]) => (x + dx).toFixed(1) + ',' + (y + dy).toFixed(1);
    let path = 'M' + corner(points[0], normals[0]);
    points.forEach((_, i) => {
      const j = (i + 1) % points.length;
      path += 'L' + corner(points[j], normals[i]) + 'A' + radius + ',' + radius + ' 0 0,1 ' + corner(points[j], normals[j]);
    });
    return path + 'Z';
  }

  function graphMarkup(mode, cover = []) {
    const mini = mode === 'mini';
    const headings = mode === 'belief' ? ['View 1', 'View 2', 'View 3'].map((name, i) =>
      '<text class="graph-axis" x="' + (75 + 150 * i) + '" y="15">' + name + '</text>').join('') : '';
    const columns = mode === 'objective' ? '<path class="view-divider" d="M150 0V196 M300 0V196"/>' +
      model.detections.map(node => '<line class="view-guide" data-guide="' + node + '"/>').join('') : '';
    const edges = model.groups.map((group, id) => {
      if (mini && !cover.includes(id)) return '';
      const control = mode === 'objective' ? ' role="button" tabindex="0" aria-label="Inspect hyperedge ' + hyperedgeLabel(group) + '"' : '';
      return '<path class="hyperedge ' + classFor(group.person) + '" data-edge="' + id + '"' + control + ' d="' + group.outline + '"/>';
    }).join('');
    const nodes = model.detections.map(node => {
      const [x, y] = locations[node];
      const focus = mode === 'objective' ? ' data-node="' + node + '" role="button" tabindex="0" aria-label="Trace detection ' + detectionLabel[node] + '"' : '';
      return '<g class="graph-node" data-detection="' + node + '" transform="translate(' + x + ' ' + y + ')"' + focus + '>' +
        '<circle r="' + (mini ? 14 : 12) + '"/><text dy=".35em">' + detectionLabel[node] + '</text></g>';
    }).join('');
    const labels = mode === 'objective' ? model.groups.map((group, id) =>
      '<g class="edge-fit ' + classFor(group.person) + '" data-label="' + id + '" aria-hidden="true">' +
      (group.members.length === 1 ? '<path d="M0 -30V-9"/>' : '') +
      '<rect x="-18" y="-8" width="36" height="16" rx="4"/><text dy=".35em"></text></g>').join('') : '';
    return columns + headings + edges + nodes + labels;
  }

  function placeScores() {
    for (const label of hypergraph.querySelectorAll('[data-label]')) {
      const group = model.groups[Number(label.dataset.label)];
      const points = group.members.map(node => locations[node]);
      const [x, y] = points[points.length - 1];
      let lx = x, ly = y + 45;
      if (points.length > 1) {
        const [px, py] = points[points.length - 2];
        lx = (px + x) / 2;
        ly = (py + y) / 2;
        if (points.length === 3) ly += group.person === 0 ? -29 : 29;
      }
      label.setAttribute('transform', 'translate(' + lx + ' ' + ly + ')');
      label.querySelector('text').textContent = fmt(group.score);
    }
  }

  function syncGeometry(svg) {
    for (const path of svg.querySelectorAll('.hyperedge')) {
      path.setAttribute('d', model.groups[Number(path.dataset.edge)].outline);
    }
    for (const dot of svg.querySelectorAll('[data-detection]')) {
      dot.setAttribute('transform', 'translate(' + locations[dot.dataset.detection].join(' ') + ')');
    }
    for (const line of svg.querySelectorAll('[data-guide]')) {
      const [x, y] = locations[line.dataset.guide];
      line.setAttribute('x1', x);
      line.setAttribute('x2', x);
      line.setAttribute('y2', y);
    }
  }

  function scoreRows() {
    return model.groups.map((group, id) => {
      const cells = ['A', 'B', 'C'].map(camera => {
        const node = group.members.find(n => n.startsWith(camera));
        return node ? '<span>' + detectionLabel[node] + '</span>' : '<span class="empty-view">–</span>';
      }).join('');
      return '<button type="button" class="fit-row ' + classFor(group.person) + '" data-fit="' + id + '">' +
        cells + '<span class="fit-track"><i></i></span><b></b></button>';
    }).join('');
  }

  function traceGraph(target) {
    const chosen = branches.find(option => option.best).cover;
    const active = target ?? traced;
    const edge = typeof active === 'number' ? model.groups[active] : null;
    const emphasized = edge ? edge.members : active ? [active] : [];
    for (const path of hypergraph.querySelectorAll('.hyperedge')) {
      const id = Number(path.dataset.edge);
      const kept = chosen.includes(id);
      const relevant = edge ? active === id : !active || model.groups[id].members.includes(active);
      const hidden = !kept && active !== id;
      path.style.visibility = hidden ? 'hidden' : 'visible';
      path.setAttribute('tabindex', hidden ? '-1' : '0');
      path.setAttribute('aria-pressed', String(id === traced));
      path.setAttribute('aria-hidden', String(hidden));
      path.style.opacity = relevant ? 1 : .16;
      path.style.strokeWidth = (kept ? 2.3 : 1.3) + model.groups[id].score * .015;
      path.style.fillOpacity = kept ? .18 : .05;
      const label = hypergraph.querySelector('[data-label="' + id + '"]');
      label.style.visibility = path.style.visibility;
      label.style.opacity = path.style.opacity;
      const row = fits.children[id];
      row.classList.toggle('is-traced', Boolean(edge && active === id));
      row.classList.toggle('is-incident', !edge && active != null && relevant);
      row.setAttribute('aria-pressed', String(id === traced));
    }
    for (const dot of hypergraph.querySelectorAll('[data-node]')) {
      dot.classList.toggle('traced', emphasized.includes(dot.dataset.node));
      dot.setAttribute('aria-pressed', String(dot.dataset.node === traced));
    }
    for (const guide of hypergraph.querySelectorAll('[data-guide]')) {
      guide.classList.toggle('traced', emphasized.includes(guide.dataset.guide));
    }
    for (const pose of explorer.querySelectorAll('[data-pose-node]')) {
      pose.classList.toggle('pose-dimmed', emphasized.length > 0 && !emphasized.includes(pose.dataset.poseNode));
    }
    for (const prediction of cameraC.querySelectorAll('[data-prediction]')) {
      const belongs = emphasized.includes('C') && (!edge || edge.person === Number(prediction.dataset.prediction));
      prediction.classList.toggle('pose-dimmed', emphasized.length > 0 && !belongs);
    }
    if (edge) {
      const selected = chosen.includes(active);
      get('graph-reading').textContent = hyperedgeLabel(edge) + (selected ? ' contributes ' : ' would contribute ') +
        fmt(edge.score) + ' − ' + fmt(penalty) + ' = ' + fmt(edge.score - penalty) + '.' +
        (selected ? ' Selected in this cover.' : ' Outside the selected cover.');
    } else if (active) {
      const group = chosen.map(id => model.groups[id]).find(candidate => candidate.members.includes(active));
      get('graph-reading').textContent = detectionLabel[active] + ' belongs to the selected hyperedge ' + hyperedgeLabel(group) + '.';
    } else {
      get('graph-reading').textContent = 'Select a score to see its hyperedge.';
    }
  }

  function nameBranch(id) {
    const { person } = model.groups[id];
    return person === 2 ? 'U₁³ is a singleton' : 'U₁³ joins person ' + (person + 1);
  }
  function tokens(cover) {
    return cover.map(id => model.groups[id]).sort((a, b) => a.person - b.person).map(group => {
      const members = group.members.map(node => '<span>' + detectionLabel[node] + '</span>').join('');
      return '<span class="pose-group ' + classFor(group.person) + '" aria-label="Hyperedge ' +
        hyperedgeLabel(group) + '">' + members + '</span>';
    }).join('');
  }
  function equation(cover) {
    const terms = cover.map(id => fmt(model.groups[id].score));
    const fit = terms.length === 1 ? terms[0] : '(' + terms.join(' + ') + ')';
    return fit + ' − ' + cover.length + ' × ' + fmt(penalty) + ' = <strong>' + fmt(total(cover)) + '</strong>';
  }
  function drawObjective() {
    const best = branches.find(option => option.best);
    const observed = observedPose();
    const [headX, headY] = observed[1];
    get('observed-c').innerHTML = skeleton(observed, 'observed') +
      '<text class="observed-tag" x="' + (headX + 10) + '" y="' + headY + '">U₁³</text>';
    for (const [id, group] of model.groups.entries()) {
      const row = fits.children[id];
      const name = hyperedgeLabel(group) + ', compatibility score ' + fmt(group.score);
      row.querySelector('b').textContent = fmt(group.score);
      row.querySelector('i').style.width = group.score + '%';
      row.setAttribute('aria-label', name);
      hypergraph.querySelector('path[data-edge="' + id + '"]').setAttribute('aria-label', name);
    }
    position.setAttribute('aria-valuetext', position.value + ' percent across view 3');
    cameraC.setAttribute('aria-label', 'View 3, ' + count + ' dashed pose predictions and one observed detection. ' + nameBranch(best.id) + ' in the optimal exact cover.');
    get('cover-answer-title').textContent = nameBranch(best.id) + (branches.filter(b => b.best).length > 1 ? ' (tied)' : '');
    get('cover-groups').innerHTML = tokens(best.cover);
    get('cover-arithmetic').innerHTML = equation(best.cover);
    const alternative = branches.filter(b => b !== best).sort((a, b) => b.score - a.score)[0];
    const action = model.groups[alternative.id].person === 2 ? 'Selecting the singleton' :
      'Matching U₁³ to person ' + (model.groups[alternative.id].person + 1);
    get('cover-alternative').textContent = action + ' scores ' + fmt(alternative.score) + '.';
  }

  function inspectBranch(index) {
    const option = branches[index];
    const g = model.groups[option.id];
    const buttons = [...branchPanel.children];
    buttons.forEach((button, i) => button.classList.toggle('inspected', i === index));
    const text = g.person === 2 ? 'The singleton {U₁³} has a fixed score of ' + fmt(g.score) + '.' :
      'The three-view hyperedge for person ' + (g.person + 1) + ' has compatibility score ' + fmt(g.score) + '.';
    const n = option.cover.length;
    get('branch-reading').textContent = text + ' This cover incurs the penalty γ ' +
      (n === 1 ? 'once' : n === 2 ? 'twice' : n + ' times') + ' and scores ' + fmt(option.score) + '.';
  }
  function defaultBranch() {
    inspectBranch(pinned ?? branches.findIndex(option => option.best));
  }
  function drawBranches() {
    branches.forEach(({ id, cover, score, best }, index) => {
      const button = branchPanel.children[index];
      button.querySelector('.branch-name').textContent = nameBranch(id);
      button.querySelector('.branch-graph').innerHTML = graphMarkup('mini', cover);
      button.querySelector('.branch-score').textContent = fmt(score);
      button.querySelector('.branch-verdict').textContent = best ? 'Best score' : 'Cover score';
      button.classList.toggle('best', best);
      button.setAttribute('aria-pressed', String(index === pinned));
      button.setAttribute('aria-label', nameBranch(id) + '. Selected hyperedges: ' + cover.map(i => hyperedgeLabel(model.groups[i])).join(', ') +
        '. Score ' + fmt(score) + (best ? ', optimal.' : '.'));
    });
    defaultBranch();
  }

  const plotX = t => 43 + t * 37.5;
  const plotY = belief => 128 - belief * 107;
  function drawHistory() {
    const grid = [1, .5, 0].map(value => '<path class="plot-rule" d="M43 ' + plotY(value) + 'H493"/>' +
      '<text class="plot-label" x="35" y="' + (plotY(value) + 4) + '" text-anchor="end">' + value * 100 + '%</text>').join('');
    const ticks = [0, 3, 6, 9, 12].map(t => '<text class="plot-label" x="' + plotX(t) + '" y="149" text-anchor="middle">' + t + '</text>').join('');
    const curves = branches.map(({ id }) => '<path class="belief-curve ' + classFor(model.groups[id].person) +
      '" d="' + history.map((row, t) => (t ? 'L' : 'M') + plotX(t) + ' ' + plotY(row[id])).join(' ') + '"/>').join('');
    plot.innerHTML = grid + ticks + curves + '<g id="belief-cursor"></g>';
    get('belief-key').innerHTML = branches.map(({ id }) => '<div class="' + classFor(model.groups[id].person) +
      '"><i></i><span>' + nameBranch(id) + '</span><b></b></div>').join('');
  }
  function drawRound() {
    const t = Number(round.value), beliefs = history[t];
    const cover = roundBeliefs(model.groups, beliefs);
    const claim = cover.find(id => model.groups[id].members.includes('C'));
    const x = plotX(t);
    get('belief-graph').setAttribute('aria-label', 'Marginal beliefs at iteration ' + t + '. ' + model.groups.map((g, id) =>
      hyperedgeLabel(g) + ' ' + percent(beliefs[id])).join('. '));
    for (const path of get('belief-graph').querySelectorAll('.hyperedge')) {
      const support = beliefs[Number(path.dataset.edge)];
      path.style.strokeWidth = 1 + 5 * support;
      path.style.opacity = .24 + .76 * support;
      path.style.fillOpacity = .04 + .22 * support;
    }
    const percentages = [];
    const marks = branches.map(({ id }, index) => {
      const pct = percent(beliefs[id]);
      percentages.push(nameBranch(id) + ' ' + pct);
      get('belief-key').children[index].querySelector('b').textContent = pct;
      return '<circle class="belief-dot ' + classFor(model.groups[id].person) + '" cx="' + x +
        '" cy="' + plotY(beliefs[id]) + '" r="4.3"/>';
    });
    get('belief-cursor').innerHTML = '<path class="round-line" d="M' + x + ' 12V128"/>' + marks.join('');
    plot.setAttribute('aria-label', 'Estimated hyperedge marginal beliefs over 12 BP iterations. Iteration ' + t + '. ' + percentages.join(', '));
    get('round-value').textContent = t + ' / 12';
    round.setAttribute('aria-valuetext', 'Iteration ' + t + ' of 12');
    const favorite = branches.reduce((best, b) => beliefs[b.id] > beliefs[best.id] ? b : best).id;
    const blocker = cover.slice(0, cover.indexOf(claim)).find(id =>
      model.groups[id].members.some(node => model.groups[favorite].members.includes(node)));
    const why = favorite !== claim && blocker !== undefined ?
      'Rounding selects ' + hyperedgeLabel(model.groups[blocker]) + ' (' + percent(beliefs[blocker]) +
      '), blocking ' + hyperedgeLabel(model.groups[favorite]) + ' (' + percent(beliefs[favorite]) + '). ' : '';
    get('bp-reading').textContent = why + nameBranch(claim) + '. The rounded cover scores ' + fmt(total(cover)) + '.';
  }

  function update(rebuild = false) {
    model = buildModel();
    const ranked = [...model.covers].sort((a, b) => total(b) - total(a));
    const optimum = total(ranked[0]);
    branches = [];
    model.groups.forEach((group, id) => {
      if (!group.members.includes('C')) return;
      const cover = ranked.find(ids => ids.includes(id));
      branches.push({ id, cover, score: total(cover), best: total(cover) === optimum });
    });
    history = null;
    if (rebuild === true) {
      fits.innerHTML = scoreRows();
      hypergraph.innerHTML = graphMarkup('objective');
    }
    syncGeometry(hypergraph);
    placeScores();
    drawObjective();
    traceGraph();
    showSolver();
  }
  function changeScene() {
    count = explorer.querySelector('[name="cover-example"]:checked').value === 'two' ? 2 : 1;
    pinned = null;
    traced = null;
    get('cover-story').textContent = count === 1 ?
      'Views 1 and 2 show the same person. Drag the detection in view 3 toward or away from the predicted pose.' :
      'Views 1 and 2 each show two people. Drag the detection in view 3 toward either predicted pose to test its assignment.';
    ['camera-a', 'camera-b', 'camera-c'].forEach((id, camera) => {
      get(id).innerHTML = cameraScene(camera);
      if (camera < 2) get(id).setAttribute('aria-label', 'View ' + (camera + 1) + '. Select a pose to trace its hyperedges.');
    });
    branchPanel.style.setProperty('--branches', count + 1);
    branchPanel.innerHTML = Array.from({ length: count + 1 }, (_, index) =>
      '<button type="button" class="branch" data-index="' + index + '"><span class="branch-name"></span>' +
      '<svg class="branch-graph" viewBox="0 14 450 176" aria-hidden="true"></svg><span class="branch-total"><span class="branch-verdict"></span><strong class="branch-score"></strong></span></button>').join('');
    update(true);
  }
  function showSolver() {
    const ilp = explorer.querySelector('[name="cover-solver"]:checked').value === 'ilp';
    get('cover-ilp').hidden = !ilp;
    get('cover-bp').hidden = ilp;
    if (ilp) {
      drawBranches();
      return;
    }
    if (!history) {
      history = beliefRounds(model, penalty, Number(round.max));
      get('belief-graph').innerHTML = graphMarkup('belief');
      drawHistory();
    }
    drawRound();
  }
  explorer.querySelector('.cover-examples').addEventListener('change', changeScene);
  explorer.querySelector('.solver-switch').addEventListener('change', showSolver);
  position.addEventListener('input', update);
  round.addEventListener('input', () => { if (history) drawRound(); });

  const visuals = explorer.querySelector('.cover-visuals');
  const markSelector = '[data-node], [data-pose-node], [data-edge], [data-fit], [data-label]';
  for (const kind of ['pointerover', 'focusin', 'click', 'keydown']) {
    visuals.addEventListener(kind, event => {
      const mark = event.target.closest(markSelector);
      if (!mark) return;
      const target = mark.dataset.node ?? mark.dataset.poseNode ?? Number(mark.dataset.edge ?? mark.dataset.fit ?? mark.dataset.label);
      if (kind === 'keydown') {
        if (event.key === 'Escape') { traced = null; traceGraph(); return; }
        if (mark.tagName === 'BUTTON' || !['Enter', ' '].includes(event.key)) return;
        event.preventDefault();
      }
      if (kind === 'click' || kind === 'keydown') {
        traced = target === traced ? null : target;
        traceGraph();
      } else traceGraph(target);
    });
  }
  for (const kind of ['pointerout', 'focusout']) {
    visuals.addEventListener(kind, event => {
      if (event.target.closest(markSelector) && !event.relatedTarget?.closest?.(markSelector)) traceGraph();
    });
  }

  for (const kind of ['pointerover', 'focusin', 'click']) {
    branchPanel.addEventListener(kind, event => {
      const button = event.target.closest('button');
      if (!button) return;
      const index = Number(button.dataset.index);
      if (kind === 'click') { pinned = index; drawBranches(); }
      else inspectBranch(index);
    });
  }
  branchPanel.addEventListener('pointerleave', defaultBranch);
  branchPanel.addEventListener('focusout', event => { if (!branchPanel.contains(event.relatedTarget)) defaultBranch(); });

  // Transform screen coordinates to the SVG view box, including its aspect-ratio padding.
  function svgX(svg, event) {
    return new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse()).x;
  }
  function moveRange(control, value) {
    const next = Math.max(Number(control.min), Math.min(Number(control.max), Math.round(value)));
    if (Number(control.value) !== next) {
      control.value = next;
      control.dispatchEvent(new Event('input'));
    }
  }
  let dragOffset = 0;
  cameraC.addEventListener('pointerdown', event => {
    if (!event.isPrimary || event.button !== 0) return;
    const x = svgX(cameraC, event);
    const currentX = 34 + Number(position.value) * 1.82;
    dragOffset = Math.abs(x - currentX) < 22 ? x - currentX : 0;
    event.preventDefault();
    position.focus({ preventScroll: true });
    cameraC.setPointerCapture(event.pointerId);
    moveRange(position, (x - dragOffset - 34) / 1.82);
  });
  cameraC.addEventListener('pointermove', event => {
    if (cameraC.hasPointerCapture(event.pointerId)) {
      moveRange(position, (svgX(cameraC, event) - dragOffset - 34) / 1.82);
      traceGraph('C');
    }
  });
  cameraC.addEventListener('lostpointercapture', () => traceGraph());
  function scrub(event) { moveRange(round, (svgX(plot, event) - plotX(0)) / (plotX(1) - plotX(0))); }
  plot.addEventListener('pointermove', event => {
    if (plot.hasPointerCapture(event.pointerId)) scrub(event);
  });
  plot.addEventListener('pointerdown', event => {
    if (!event.isPrimary || event.button !== 0) return;
    plot.setPointerCapture(event.pointerId);
    scrub(event);
  });

  changeScene();
  get('cover-fallback').hidden = true;
  explorer.hidden = false;
})();
