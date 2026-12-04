// Loads a precomputed data file (docs/data/<name>.json) for a demo.
// Usage: EMData.load('ch2_5').then(data => ...)
(function () {
  'use strict';
  const base = document.currentScript ? new URL('../../data/', document.currentScript.src).href : '../data/';
  window.EMData = {
    load(name) {
      return fetch(base + name + '.json').then(r => {
        if (!r.ok) throw new Error('Could not load demo data "' + name + '" (HTTP ' + r.status + ')');
        return r.json();
      });
    },
  };
})();
