'use strict';

const datasetPicker = document.querySelector('.dataset-picker');
if (datasetPicker) {
  const panels = [...document.querySelectorAll('.benchmark-panel')];
  const selectDataset = () => {
    const dataset = datasetPicker.querySelector(':checked').value;
    panels.forEach(panel => { panel.hidden = panel.dataset.dataset !== dataset; });
  };
  selectDataset();
  datasetPicker.hidden = false;
  datasetPicker.addEventListener('change', selectDataset);
  window.addEventListener('pageshow', selectDataset);
}

// Tables: click a column heading to rank the methods in each group; hover traces the row and column.
document.querySelectorAll('.table-scroll table').forEach(table => {
  const headRows = [...table.tHead.rows];
  const metricRow = headRows[headRows.length - 1];
  const bodies = [...table.tBodies];
  const firstRow = bodies[0].querySelector('tr:not(.group-row)');
  const offset = firstRow.cells.length - metricRow.cells.length;
  const original = new Map(bodies.map(body => [body, [...body.rows]]));
  const value = (row, column) => {
    const number = parseFloat(row.cells[column]?.textContent);
    return Number.isFinite(number) ? number : null;
  };
  let sorted = { column: null, direction: 0 };

  [...metricRow.cells].forEach((heading, index) => {
    const column = index + offset;
    if (column === 0) return;
    const lowerIsBetter = heading.textContent.includes('↓');
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'sort-button';
    button.append(...heading.childNodes);
    heading.append(button);
    button.setAttribute('aria-label', `${button.textContent.replace(/[↑↓]/g, '').trim()}: rank methods`);
    button.addEventListener('click', () => {
      // Each click cycles: best first, worst first, paper order.
      const direction = sorted.column === column ? (sorted.direction + 1) % 3 : 1;
      sorted = { column, direction };
      metricRow.querySelector('[aria-sort]')?.removeAttribute('aria-sort');
      table.querySelectorAll('.is-sorted').forEach(cell => cell.classList.remove('is-sorted'));
      bodies.forEach(body => {
        const rows = original.get(body);
        const group = rows.filter(row => row.classList.contains('group-row'));
        const data = rows.filter(row => !row.classList.contains('group-row'));
        if (direction) {
          const better = direction === 1 ? !lowerIsBetter : lowerIsBetter;
          data.sort((a, b) => {
            const x = value(a, column);
            const y = value(b, column);
            if (x === y) return 0;
            if (x === null) return 1;
            if (y === null) return -1;
            return better ? y - x : x - y;
          });
        }
        body.replaceChildren(...group, ...data);
      });
      if (direction) {
        const best = direction === 1;
        heading.setAttribute('aria-sort', best === !lowerIsBetter ? 'descending' : 'ascending');
        table.querySelectorAll(`tbody tr:not(.group-row)`).forEach(row => row.cells[column]?.classList.add('is-sorted'));
        heading.classList.add('is-sorted');
      }
    });
  });

  table.classList.add('is-interactive');
  table.addEventListener('pointerover', event => {
    const cell = event.target.closest('td, th');
    table.querySelectorAll('.col-hover').forEach(node => node.classList.remove('col-hover'));
    if (!cell || !cell.closest('tbody') || cell.closest('.group-row')) return;
    const column = cell.cellIndex;
    if (column === 0) return;
    table.querySelectorAll('tbody tr:not(.group-row)').forEach(row => row.cells[column]?.classList.add('col-hover'));
    metricRow.cells[column - offset]?.classList.add('col-hover');
  });
  table.addEventListener('pointerleave', () => table.querySelectorAll('.col-hover').forEach(node => node.classList.remove('col-hover')));
});
