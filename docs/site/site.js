// Scale each 816 px page to the width of its column (CSS zoom, via --z), and
// open the sidebar from the Contents button on narrow screens.
(function () {
  var PAGE = 816;

  function fit() {
    var sheets = document.querySelector(".sheets");
    if (!sheets) return;
    var style = getComputedStyle(sheets);
    var room = sheets.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
    var z = Math.max(0.4, Math.min(1.5, room / PAGE));
    document.documentElement.style.setProperty("--z", z.toFixed(3));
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

  fit();
  nav();
  window.addEventListener("resize", fit);
})();
