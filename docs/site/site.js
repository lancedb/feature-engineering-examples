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

  fit();
  nav();
  labelTables();
  window.addEventListener("resize", fit);
})();
