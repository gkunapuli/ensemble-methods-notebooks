// Light/dark theme button shared by every page.
// The page follows the system setting until the reader picks a theme; the choice is remembered in this browser.
(function () {
  'use strict';
  const KEY = 'em-theme', root = document.documentElement;
  const systemDark = window.matchMedia('(prefers-color-scheme: dark)');
  let saved = null;
  try { saved = localStorage.getItem(KEY); } catch (e) { /* storage unavailable: just follow the system */ }
  if (saved === 'light' || saved === 'dark') root.dataset.theme = saved;

  const current = () => root.dataset.theme || (systemDark.matches ? 'dark' : 'light');
  function announce() { window.dispatchEvent(new Event('em-themechange')); }

  function addButton() {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'theme-toggle';
    const label = () => { const next = current() === 'dark' ? 'light' : 'dark'; b.textContent = next === 'dark' ? 'Dark mode' : 'Light mode'; b.setAttribute('aria-label', 'Switch to ' + next + ' mode'); };
    b.addEventListener('click', () => {
      const next = current() === 'dark' ? 'light' : 'dark';
      root.dataset.theme = next;
      try { localStorage.setItem(KEY, next); } catch (e) { /* not remembered, but still applied */ }
      label(); announce();
    });
    systemDark.addEventListener('change', () => { label(); announce(); });
    label();
    document.body.appendChild(b);
  }
  if (document.body) addButton(); else document.addEventListener('DOMContentLoaded', addButton);
})();
