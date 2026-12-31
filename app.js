(function () {
  "use strict";
  const buttons = Array.from(document.querySelectorAll(".mode-button"));

  function setMode(mode) {
    document.body.dataset.mode = mode;
    buttons.forEach(function (button) {
      const active = button.dataset.mode === mode;
      button.classList.toggle("active", active);
      button.setAttribute("aria-pressed", active ? "true" : "false");
    });
    document.querySelectorAll(".variant").forEach(function (variant) {
      if (variant.dataset.variant !== mode) {
        variant.querySelectorAll("audio").forEach(function (audio) {
          audio.pause();
        });
      }
    });
  }

  buttons.forEach(function (button) {
    button.addEventListener("click", function () {
      setMode(button.dataset.mode);
    });
  });
})();
