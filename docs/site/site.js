// Scale each 816 px page to the width of its column (CSS zoom, via --z), and
// open the sidebar from the Contents button on narrow screens.
//
// On phones (the same breakpoint as site.css's narrow block) shrinking the
// whole 816 px sheet would leave body text at about 4 px. There the zoom stays
// at a readable 1.2-1.45 and the sheet's own width (--pw, in page pixels)
// narrows instead, so site.css can reflow it into one column.
(function () {
  var PAGE = 816;
  var NARROW = window.matchMedia("(max-width: 700px)");
  // Page pixels a phone sheet aims for: 11 px body text lands near 14 px.
  var NARROW_PAGE = 300;

  function fit() {
    var sheets = document.querySelector(".sheets");
    if (!sheets) return;
    var style = getComputedStyle(sheets);
    var room = sheets.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
    var root = document.documentElement.style;
    var z;
    if (NARROW.matches) {
      z = Math.max(1.2, Math.min(1.45, room / NARROW_PAGE));
      // Floor, so rounding never makes the sheet a pixel wider than its column.
      root.setProperty("--pw", Math.floor(room / z) + "px");
    } else {
      z = Math.max(0.4, Math.min(1.5, room / PAGE));
      root.removeProperty("--pw");
    }
    root.setProperty("--z", z.toFixed(3));
  }

  function nav() {
    var button = document.querySelector(".navtoggle");
    if (!button) return;
    button.addEventListener("click", function () {
      var open = document.body.classList.toggle("nav-open");
      button.setAttribute("aria-expanded", open ? "true" : "false");
    });
    // Show the current page's entry without scrolling the page itself.
    var side = document.querySelector(".sidenav");
    var current = document.querySelector(".sidenav a.on");
    if (side && current) side.scrollTop = current.offsetTop - side.clientHeight / 2;
  }

  // Copy each data table's column headings onto its cells, so site.css can
  // stack a row into a card on phones and still name every value. Tables
  // wider than four columns, or with merged cells, scroll sideways instead.
  function labelTables() {
    var tables = document.querySelectorAll(".page table.data");
    Array.prototype.forEach.call(tables, function (table) {
      var head = table.rows[0];
      if (!head || head.querySelector("td") || table.querySelector("[colspan], [rowspan]")) return;
      if (head.cells.length > 4) return;
      var labels = Array.prototype.map.call(head.cells, function (c) { return c.textContent.trim(); });
      for (var r = 1; r < table.rows.length; r++) {
        var cells = table.rows[r].cells;
        // The first cell is the row's name; it needs no label.
        for (var c = 1; c < cells.length; c++) {
          if (labels[c]) cells[c].setAttribute("data-label", labels[c]);
        }
      }
      table.classList.add("stackable");
    });
  }

  // Tap a screenshot to see it larger. The viewer clones the whole shot, so
  // the numbered pins drawn over it come along in the right places. Phones
  // open at the image's own size (the app at 1x), to pan and pinch; wider
  // windows open fitted, and a click toggles to the image's own size.
  function viewer() {
    var shots = document.querySelectorAll(".page .frame .shot, .page .menus figure img");
    if (!shots.length) return;

    var box = document.createElement("div");
    box.className = "lightbox";
    box.setAttribute("role", "dialog");
    box.setAttribute("aria-modal", "true");
    box.setAttribute("aria-label", "Enlarged screenshot");
    box.hidden = true;
    box.innerHTML = '<button class="lb-close" type="button" aria-label="Close">\u00d7</button>' +
      '<div class="lb-scroll"><div class="lb-stage"></div><p class="lb-cap"></p></div>';
    document.body.appendChild(box);
    var scroll = box.querySelector(".lb-scroll");
    var stage = box.querySelector(".lb-stage");
    var cap = box.querySelector(".lb-cap");
    var close = box.querySelector(".lb-close");
    var opener = null, natural = 0, ratio = 1, actual = false, pushed = false;

    function size() {
      var w = natural;
      if (!actual) {
        // Room for the padding above and below, and two lines of caption.
        var room = scroll.clientWidth - 32, tall = scroll.clientHeight - 140;
        w = Math.min(natural, room, tall * ratio);
      }
      stage.style.width = Math.floor(w) + "px";
      box.classList.toggle("actual", actual);
    }

    function open(shot) {
      var img = shot.tagName === "IMG" ? shot : shot.querySelector("img");
      if (!img || !img.naturalWidth) return;
      opener = shot;
      natural = img.naturalWidth;
      ratio = img.naturalWidth / img.naturalHeight;
      var copy = shot.cloneNode(true);
      copy.removeAttribute("style");
      copy.removeAttribute("tabindex");
      copy.removeAttribute("role");
      copy.removeAttribute("aria-label");
      copy.className = "lb-shot";
      stage.innerHTML = "";
      stage.appendChild(copy);
      cap.textContent = img.alt || "";
      actual = NARROW.matches;
      box.hidden = false;
      document.body.classList.add("lb-open");
      size();
      scroll.scrollTop = 0;
      scroll.scrollLeft = 0;
      close.focus();
      // Let the phone's Back button close the viewer instead of the page.
      if (window.history && history.pushState) {
        history.pushState({ lightbox: true }, "");
        pushed = true;
      }
    }

    function shut(fromHistory) {
      if (box.hidden) return;
      box.hidden = true;
      document.body.classList.remove("lb-open");
      stage.innerHTML = "";
      if (pushed && !fromHistory) history.back();
      pushed = false;
      if (opener) opener.focus();
    }

    Array.prototype.forEach.call(shots, function (shot) {
      var img = shot.tagName === "IMG" ? shot : shot.querySelector("img");
      shot.setAttribute("tabindex", "0");
      shot.setAttribute("role", "button");
      shot.setAttribute("aria-label", "Enlarge: " + ((img && img.alt) || "screenshot"));
      shot.addEventListener("click", function () { open(shot); });
      shot.addEventListener("keydown", function (e) {
        if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(shot); }
      });
    });

    close.addEventListener("click", function () { shut(false); });
    // A tap on the backdrop closes; a tap on the image toggles its size.
    scroll.addEventListener("click", function (e) {
      if (stage.contains(e.target)) {
        if (natural > scroll.clientWidth - 32) { actual = !actual; size(); }
      } else if (e.target !== cap) {
        shut(false);
      }
    });
    document.addEventListener("keydown", function (e) {
      if (!box.hidden && e.key === "Escape") shut(false);
    });
    window.addEventListener("popstate", function () { pushed = false; shut(true); });
    window.addEventListener("resize", function () { if (!box.hidden) size(); });
  }

  fit();
  nav();
  labelTables();
  viewer();
  window.addEventListener("resize", fit);
})();
