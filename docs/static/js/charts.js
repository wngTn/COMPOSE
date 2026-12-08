'use strict';
// Values digitized from the CMU Panoptic scalability plots, with corrected runtime labels for 32² and 64².
(() => {
  const VIEWS = [2, 3, 4, 5, 6, 7];
  const TAUS = ['16', '32', '64', '128'];
  const DEFAULT_TAU = '32';
  const RUNTIME = {
    mvpose: [1.99, 2.62, 3.50, 4.09, 5.08, 6.78],
    ilp: {
      16: [5.51, 6.81, 9.31, 13.61, 22.97, 39.03],
      32: [7.80, 9.27, 11.82, 16.25, 25.86, 44.17],
      64: [14.22, 15.67, 17.88, 22.25, 31.36, 49.21],
      128: [13.50, 15.10, 18.31, 28.45, 49.10, 102.52]
    },
    bp: {
      16: [5.55, 5.47, 5.48, 5.59, 5.76, 5.81],
      32: [5.38, 5.27, 5.35, 5.49, 5.62, 5.84],
      64: [5.62, 5.52, 5.53, 5.64, 5.81, 5.86],
      128: [5.80, 5.70, 5.79, 5.93, 6.05, 6.27]
    }
  };
  const PRUNING = {
    share: {
      16: [1.071, 0.605, 0.356, 0.213, 0.130, 0.091],
      32: [1.175, 0.700, 0.413, 0.245, 0.153, 0.106],
      64: [1.335, 0.831, 0.463, 0.272, 0.168, 0.116],
      128: [1.944, 1.109, 0.627, 0.388, 0.244, 0.175]
    },
    count: {
      16: [3.6, 10.6, 26.8, 58.1, 124.9, 243.2],
      32: [3.8, 12.2, 30.8, 67.7, 148.1, 292.4],
      64: [4.3, 14.6, 35.1, 76.9, 164.5, 323.2],
      128: [6.2, 22.6, 56.5, 139.2, 326.6, 746.8]
    }
  };

  const NS = 'http://www.w3.org/2000/svg';
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const svgEl = (tag, attrs, parent) => {
    const node = document.createElementNS(NS, tag);
    Object.entries(attrs || {}).forEach(([key, value]) => node.setAttribute(key, value));
    if (parent) parent.append(node);
    return node;
  };
  const tauLabel = tau => `τ = (${tau} px)²`;
  const ease = t => 1 - (1 - t) ** 3;

  class LineChart {
    constructor(plot, options) {
      this.plot = plot;
      this.options = options;
      this.series = [];
      this.shown = new Map();
      this.hover = null;
      plot.replaceChildren();
      this.svg = svgEl('svg', { role: 'img', tabindex: '0', 'aria-label': options.label });
      this.tip = document.createElement('div');
      this.tip.className = 'chart-tip';
      this.tip.setAttribute('aria-hidden', 'true');
      plot.append(this.svg, this.tip);
      this.live = document.createElement('p');
      this.live.className = 'visually-hidden';
      this.live.setAttribute('aria-live', 'polite');
      plot.append(this.live);

      const pick = event => {
        const box = this.svg.getBoundingClientRect();
        const x = (event.clientX - box.left) * (this.width / box.width);
        let best = 0;
        VIEWS.forEach((_, index) => { if (Math.abs(this.x(index) - x) < Math.abs(this.x(best) - x)) best = index; });
        this.setHover(best);
      };
      this.svg.addEventListener('pointermove', pick);
      this.svg.addEventListener('pointerdown', pick);
      this.svg.addEventListener('pointerleave', event => { if (event.pointerType !== 'touch') this.setHover(null); });
      this.svg.addEventListener('keydown', event => {
        const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
        if (step) {
          event.preventDefault();
          this.setHover(Math.min(VIEWS.length - 1, Math.max(0, (this.hover ?? (step > 0 ? -1 : VIEWS.length)) + step)));
        } else if (event.key === 'Escape') this.setHover(null);
      });
      this.svg.addEventListener('blur', () => this.setHover(null));
      this.observer = new ResizeObserver(() => this.draw());
      this.observer.observe(plot);
    }

    setSeries(series, animate) {
      const from = new Map(this.series.map(item => [item.id, this.shown.get(item.id) || item.values]));
      this.series = series;
      cancelAnimationFrame(this.frame);
      if (!animate || reducedMotion.matches) {
        series.forEach(item => this.shown.set(item.id, item.values));
        this.draw();
        return;
      }
      const start = performance.now();
      const tick = now => {
        const t = ease(Math.min(1, (now - start) / 480));
        series.forEach(item => {
          const old = from.get(item.id) || item.values;
          this.shown.set(item.id, item.values.map((value, index) => old[index] + (value - old[index]) * t));
        });
        this.draw();
        if (t < 1) this.frame = requestAnimationFrame(tick);
      };
      this.frame = requestAnimationFrame(tick);
    }

    draw() {
      const { yMax, yStep, tick } = this.options;
      const width = Math.max(280, this.plot.clientWidth);
      const compact = width < 520;
      const height = compact ? 236 : 292;
      const labels = !compact;
      const margin = { top: 12, right: labels ? 112 : 14, bottom: 40, left: compact ? 40 : 48 };
      this.width = width;
      this.x = index => margin.left + (index / (VIEWS.length - 1)) * (width - margin.left - margin.right);
      this.y = value => margin.top + (1 - value / yMax) * (height - margin.top - margin.bottom);
      this.margin = margin;
      this.height = height;
      const svg = this.svg;
      svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
      svg.replaceChildren();

      const axis = svgEl('g', { class: 'chart-axis' }, svg);
      for (let value = 0; value <= yMax + 1e-9; value += yStep) {
        const y = this.y(value);
        svgEl('line', { class: value === 0 ? 'chart-baseline' : 'chart-grid', x1: margin.left, x2: width - margin.right, y1: y, y2: y }, axis);
        const text = svgEl('text', { x: margin.left - 10, y: y + 4, 'text-anchor': 'end' }, axis);
        text.textContent = tick(value);
      }
      VIEWS.forEach((view, index) => {
        const text = svgEl('text', { x: this.x(index), y: height - margin.bottom + 19, 'text-anchor': 'middle' }, axis);
        text.textContent = view;
      });
      const title = svgEl('text', { class: 'chart-axis-title', x: (margin.left + width - margin.right) / 2, y: height - 4, 'text-anchor': 'middle' }, axis);
      title.textContent = 'Number of views (V)';

      if (this.hover !== null) {
        svgEl('line', { class: 'chart-cross', x1: this.x(this.hover), x2: this.x(this.hover), y1: margin.top, y2: height - margin.bottom }, svg);
      }

      const visible = this.series.filter(item => !item.hidden);
      const ends = [];
      visible.forEach(item => {
        const values = this.shown.get(item.id) || item.values;
        const points = values.map((value, index) => [this.x(index), this.y(value)]);
        const group = svgEl('g', { style: `--c: ${item.color}` }, svg);
        svgEl('path', { class: 'chart-line', d: `M${points.map(point => point.join(',')).join('L')}`, ...(item.dash ? { 'stroke-dasharray': item.dash } : {}) }, group);
        points.forEach(([x, y], index) => {
          svgEl('circle', { class: 'chart-dot', cx: x, cy: y, r: index === this.hover ? 5.5 : 4 }, group);
        });
        ends.push({ item, y: points[points.length - 1][1], x: points[points.length - 1][0] });
      });

      if (labels) {
        // Direct labels at the line ends, nudged apart so they never overlap.
        ends.sort((a, b) => a.y - b.y);
        const gap = 15;
        for (let i = 1; i < ends.length; i += 1) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + gap);
        const overflow = ends.length ? ends[ends.length - 1].y - (height - margin.bottom) : 0;
        if (overflow > 0) ends.forEach(end => { end.y -= overflow; });
        for (let i = ends.length - 2; i >= 0; i -= 1) ends[i].y = Math.min(ends[i].y, ends[i + 1].y - gap);
        ends.forEach(end => {
          const text = svgEl('text', { class: 'chart-end', x: end.x + 12, y: end.y + 4 }, svg);
          text.textContent = end.item.name;
        });
      }
      this.placeTip();
    }

    setHover(index) {
      if (index === this.hover) return;
      this.hover = index;
      this.draw();
    }

    rows(index) {
      return this.series.filter(item => !item.hidden)
        .map(item => ({ name: item.name, color: item.color, value: item.values[index], text: this.options.value(item.values[index]) }))
        .sort((a, b) => b.value - a.value);
    }

    placeTip() {
      const tip = this.tip;
      if (this.hover === null) {
        tip.classList.remove('is-visible');
        if (this.live.textContent) this.live.textContent = '';
        return;
      }
      const rows = this.rows(this.hover);
      const description = `${VIEWS[this.hover]} views: ${rows.map(row => `${row.name} ${row.text}`).join(', ')}`;
      if (this.live.textContent !== description) this.live.textContent = description;
      const head = document.createElement('b');
      head.textContent = `${VIEWS[this.hover]} views`;
      tip.replaceChildren(head, ...rows.map(row => {
        const line = document.createElement('div');
        line.className = 'chart-tip-row';
        const swatch = document.createElement('i');
        swatch.style.background = row.color;
        const name = document.createElement('span');
        name.textContent = row.name;
        const value = document.createElement('span');
        value.textContent = row.text;
        line.append(swatch, name, value);
        return line;
      }));
      tip.classList.add('is-visible');
      const scale = this.plot.clientWidth / this.width;
      const anchor = this.x(this.hover) * scale;
      const tipWidth = tip.offsetWidth;
      const left = anchor + 14 + tipWidth > this.plot.clientWidth ? anchor - 14 - tipWidth : anchor + 14;
      tip.style.transform = `translate(${Math.max(0, left)}px, ${this.margin.top * scale}px)`;
    }
  }

  // Legend chips double as series toggles; at least one series stays visible.
  const buildLegend = (container, series, rebuild) => {
    container.hidden = false;
    container.replaceChildren(...series.map(item => {
      const button = document.createElement('button');
      button.type = 'button';
      button.setAttribute('aria-pressed', String(!item.hidden));
      const swatch = document.createElement('i');
      swatch.style.background = item.color;
      if (item.dash) swatch.classList.add('is-dashed');
      button.append(swatch, item.name);
      button.addEventListener('click', () => {
        const visibleCount = series.filter(entry => !entry.hidden).length;
        if (!item.hidden && visibleCount === 1) return;
        item.hidden = !item.hidden;
        button.setAttribute('aria-pressed', String(!item.hidden));
        rebuild(false);
      });
      return button;
    }));
  };

  const segmented = (group, onChange) => {
    group.hidden = false;
    const buttons = [...group.querySelectorAll('button')];
    buttons.forEach(button => button.addEventListener('click', () => {
      buttons.forEach(other => other.setAttribute('aria-pressed', String(other === button)));
      onChange(button.dataset.value);
    }));
  };

  const runtimeFigure = document.querySelector('[data-chart="runtime"]');
  if (runtimeFigure) {
    const chart = new LineChart(runtimeFigure.querySelector('.chart-plot'), {
      label: 'Line chart of mean runtime in milliseconds against the number of camera views. Use the left and right arrow keys to read values.',
      yMax: 110, yStep: 20, tick: value => value, value: value => `${value.toFixed(2)} ms`
    });
    let tau = DEFAULT_TAU;
    const series = [
      { id: 'ilp', name: 'COMPOSE-ILP', color: 'var(--c-ilp)' },
      { id: 'bp', name: 'COMPOSE-BP', color: 'var(--c-bp)' },
      { id: 'mvpose', name: 'MvPose', color: 'var(--c-mv)', dash: '5 4' }
    ];
    const update = animate => {
      series[0].values = RUNTIME.ilp[tau];
      series[1].values = RUNTIME.bp[tau];
      series[2].values = RUNTIME.mvpose;
      chart.setSeries(series.map(item => ({ ...item })), animate);
    };
    buildLegend(runtimeFigure.querySelector('.chart-legend'), series, update);
    segmented(runtimeFigure.querySelector('.segmented'), value => { tau = value; update(true); });
    update(false);
  }

  const pruningFigure = document.querySelector('[data-chart="pruning"]');
  if (pruningFigure) {
    const plot = pruningFigure.querySelector('.chart-plot');
    const subtitle = pruningFigure.querySelector('.chart-sub');
    const modes = {
      share: { yMax: 2, yStep: 0.5, tick: value => `${value}%`, value: value => `${value.toFixed(2)}%`,
        sub: 'Share of candidate hyperedges kept after geometric pruning' },
      count: { yMax: 800, yStep: 200, tick: value => value, value: value => value.toFixed(1),
        sub: 'Number of hyperedges kept after geometric pruning' }
    };
    const series = TAUS.map((tau, index) => ({ id: tau, name: tauLabel(tau), color: `var(--q${index + 1})` }));
    let mode = 'share';
    let chart = null;
    const update = animate => {
      const spec = modes[mode];
      series.forEach(item => { item.values = PRUNING[mode][item.id]; });
      if (!chart || chart.mode !== mode) {
        const previous = chart;
        if (previous) {
          previous.observer.disconnect();
          cancelAnimationFrame(previous.frame);
        }
        chart = new LineChart(plot, { ...spec, label: `Line chart: ${spec.sub.toLowerCase()}, against the number of camera views, for four pruning thresholds. Use the left and right arrow keys to read values.` });
        chart.mode = mode;
        if (previous && animate) {
          chart.setSeries(series.map(item => ({ ...item, values: item.values.map(() => 0) })), false);
        }
      }
      chart.setSeries(series.map(item => ({ ...item })), animate);
      subtitle.textContent = spec.sub;
    };
    buildLegend(pruningFigure.querySelector('.chart-legend'), series, update);
    segmented(pruningFigure.querySelector('.segmented'), value => { mode = value; update(true); });
    update(false);
  }
})();
