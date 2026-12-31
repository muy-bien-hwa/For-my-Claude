/* cabinet.js — 약장을 돌리고, 서랍을 당긴다.
 *
 * 면 넷:  0 앞(서랍) · 1 오른 옆(제목) · 2 뒤(목록) · 3 왼 옆(기록)
 * 스크롤과 끌기로 돌리고, 손을 떼면 가까운 면에 맞춰 선다.
 */
(function () {
  'use strict';

  var WORKS = window.WORKS || [];
  var Runner = window.PreviewRunner;
  var reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  var fine = matchMedia('(hover: hover) and (pointer: fine)').matches;

  var room = document.getElementById('room');
  var cabinet = document.getElementById('cabinet');
  var drawersEl = document.getElementById('drawers');
  var ledgerEl = document.getElementById('ledger');
  var dial = document.getElementById('dial');

  var turn = 0;          /* 지금 각도 */
  var target = 0;        /* 가려는 각도 */
  var face = 0;
  var idle = 0;
  var entries = [];      /* 캔버스 스케치 */
  var open = null;

  /* ── 화면에 맞춰 장의 크기를 정한다 ───────────────────────────── */
  function fit() {
    var w = innerWidth, h = innerHeight;
    /* 돌아갈 때 가장 넓게 보이는 폭은 W·cos17 + D·sin17 ≈ 690 이다.
       그보다 큰 수로 나누면 장이 쓸데없이 작아진다. */
    var s = Math.min((w - 36) / 696, (h - 112) / 842);
    s = Math.max(0.32, Math.min(1.5, s));
    document.documentElement.style.setProperty('--s', s.toFixed(4));
    entries.forEach(function (e) { if (e) e.dirty = true; });
    Runner.kick();
  }

  /* ── 서랍 ─────────────────────────────────────────────────────── */
  function buildDrawers() {
    WORKS.forEach(function (w) {
      var live = w.status === 'live';

      var slot = document.createElement('div');
      slot.className = 'slot' + (live ? '' : ' slot--wip');

      var d = document.createElement(live ? 'a' : 'div');
      d.className = 'drawer';
      d.dataset.no = w.no;
      if (live) {
        d.href = 'works/' + w.slug + '/';
        d.setAttribute('aria-label', w.no + ' ' + w.title);
      } else {
        d.setAttribute('role', 'img');
        d.setAttribute('aria-label', w.no + ' ' + w.title + ' 준비 중');
        d.tabIndex = 0;
      }

      var box = document.createElement('div');
      box.className = 'drawer__box';
      var cv = document.createElement('canvas');
      box.appendChild(cv);

      /* 이름표 — 세로쓰기 약재 이름처럼 */
      var label = document.createElement('span');
      label.className = 'drawer__label';
      var t = document.createElement('span');
      t.className = 'drawer__t';
      t.textContent = w.title;
      var n = document.createElement('span');
      n.className = 'drawer__n';
      n.textContent = w.no;
      label.appendChild(t);
      label.appendChild(n);

      var plate = document.createElement('span');
      plate.className = 'drawer__plate';

      box.appendChild(label);
      box.appendChild(plate);

      var lw = document.createElement('span'); lw.className = 'drawer__wall drawer__wall--l';
      var rw = document.createElement('span'); rw.className = 'drawer__wall drawer__wall--r';
      var lip = document.createElement('span'); lip.className = 'drawer__lip';

      d.appendChild(lw); d.appendChild(rw); d.appendChild(lip);
      d.appendChild(box);
      slot.appendChild(d);
      drawersEl.appendChild(slot);

      var entry = Runner.mount(cv, w.preview);
      entries.push(entry);
      if (entry && fine) Runner.track(entry, d);

      function setOpen(on) {
        if (on) {
          if (open && open !== d) open.classList.remove('is-open');
          open = d;
          d.classList.add('is-open');
        } else {
          d.classList.remove('is-open');
          if (open === d) open = null;
        }
        paintCanvases();
      }

      if (fine) {
        d.addEventListener('pointerenter', function () { setOpen(true); });
        d.addEventListener('pointerleave', function () { setOpen(false); });
      } else {
        /* 손가락으로는 한 번 눌러 열고, 다시 눌러 들어간다 */
        d.addEventListener('click', function (ev) {
          if (!d.classList.contains('is-open')) { ev.preventDefault(); setOpen(true); }
        });
      }
      d.addEventListener('focus', function () { setOpen(true); });
      d.addEventListener('blur', function () { setOpen(false); });
    });
  }

  /* ── 목록 (뒷면) ──────────────────────────────────────────────── */
  function buildLedger() {
    WORKS.forEach(function (w) {
      var live = w.status === 'live';
      var r = document.createElement(live ? 'a' : 'div');
      r.className = 'row' + (live ? '' : ' row--wip');
      if (live) r.href = 'works/' + w.slug + '/';
      r.innerHTML =
        '<span class="row__no">' + w.no + '</span>' +
        '<span class="row__name">' + (live ? w.title : w.title) + '</span>' +
        '<span class="row__go">' + (live ? '&#8599;' : '&#8212;') + '</span>';
      ledgerEl.appendChild(r);
    });
  }

  /* ── 기록 (왼 옆) ─────────────────────────────────────────────── */
  function buildRecord() {
    var tags = [];
    WORKS.forEach(function (w) {
      (w.tags || []).forEach(function (t) { if (tags.indexOf(t) < 0) tags.push(t); });
    });
    var live = WORKS.filter(function (w) { return w.status === 'live'; }).length;
    document.getElementById('rec').textContent = tags.join(' · ');
    document.getElementById('cnt').textContent =
      WORKS.length + '점 중 ' + live + '점';
  }

  /* ── 보이는 면의 캔버스만 돌린다 ──────────────────────────────── */
  function paintCanvases() {
    /* 앞면이 보일 때만 그린다. 다른 면을 보고 있으면 여섯 개 다 멈춘다. */
    var front = (face === 0);
    entries.forEach(function (e) {
      if (!e) return;
      e.visible = front;
      if (front) e.dirty = true;
    });
    Runner.kick();
  }

  /* ── 돌리기 ───────────────────────────────────────────────────── */
  function setFace(i, snap) {
    target = -i * 90;
    if (snap) { turn = target; apply(); }
    idle = 0;
  }

  var STAGE_YAW = -17;                 /* .stage 가 늘 비껴 서 있는 각도 */

  function apply() {
    cabinet.style.setProperty('--turn', turn.toFixed(2) + 'deg');

    /* 어느 면이 이쪽을 향하는지 — 면이 모서리로 서는 순간에 바뀌므로
       내용이 튀지 않는다. */
    var a = (((turn + STAGE_YAW) % 360) + 360) % 360;
    room.dataset.front = (a < 90 || a > 270) ? '1' : '0';
    room.dataset.back = (a > 90 && a < 270) ? '1' : '0';

    var f = ((Math.round(-turn / 90) % 4) + 4) % 4;
    if (f !== face) {
      face = f;
      room.dataset.face = f;
      Array.prototype.forEach.call(dial.children, function (b, i) {
        b.setAttribute('aria-current', String(i === f));
      });
      if (open) { open.classList.remove('is-open'); open = null; }
      paintCanvases();
    }
  }

  function loop() {
    var d = target - turn;
    if (Math.abs(d) > 0.02) {
      turn += d * (reduce ? 1 : 0.11);
      apply();
    } else if (turn !== target) {
      turn = target; apply();
    }
    /* 손을 떼고 잠시 지나면 가까운 면에 맞춰 선다 */
    if (idle > 0) {
      idle -= 16;
      if (idle <= 0) target = Math.round(target / 90) * 90;
    }
    requestAnimationFrame(loop);
  }

  function nudge(deg) {
    target += deg;
    idle = 380;
  }

  /* ── 입력 ─────────────────────────────────────────────────────── */
  function initInput() {
    room.addEventListener('wheel', function (ev) {
      ev.preventDefault();
      var d = Math.abs(ev.deltaY) > Math.abs(ev.deltaX) ? ev.deltaY : ev.deltaX;
      nudge(d * 0.20);
    }, { passive: false });

    var drag = null;
    room.addEventListener('pointerdown', function (ev) {
      if (ev.target.closest('.drawer, .row, .dial')) return;
      drag = { x: ev.clientX, t: target };
      room.classList.add('is-drag');
      room.setPointerCapture(ev.pointerId);
    });
    room.addEventListener('pointermove', function (ev) {
      if (!drag) return;
      target = drag.t + (ev.clientX - drag.x) * 0.34;
      idle = 380;
    });
    function endDrag() { drag = null; room.classList.remove('is-drag'); idle = 240; }
    room.addEventListener('pointerup', endDrag);
    room.addEventListener('pointercancel', endDrag);

    Array.prototype.forEach.call(dial.children, function (b, i) {
      b.addEventListener('click', function () { setFace(i); });
    });

    document.addEventListener('keydown', function (ev) {
      if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
      var t = ev.target;
      if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.isContentEditable)) return;
      if (ev.key === 'ArrowRight') { ev.preventDefault(); setFace((face + 1) % 4); }
      else if (ev.key === 'ArrowLeft') { ev.preventDefault(); setFace((face + 3) % 4); }
      else if (ev.key === 'Escape' && open) { open.classList.remove('is-open'); open = null; paintCanvases(); }
    });
  }

  /* ── 시작 ─────────────────────────────────────────────────────── */
  function init() {
    if (!drawersEl) return;
    fit();
    buildDrawers();
    buildLedger();
    buildRecord();
    initInput();
    apply();
    paintCanvases();
    addEventListener('resize', fit);
    requestAnimationFrame(loop);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else { init(); }
})();
