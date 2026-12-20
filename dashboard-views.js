(() => {
  const models = document.getElementById("models-view");
  const market = document.getElementById("market-monitor");
  const modelsLink = document.getElementById("show-models");
  const marketLink = document.getElementById("show-market");
  const frame = document.getElementById("market-frame");
  const render = () => {
    const onMarket = location.hash === "#market-monitor";
    models.hidden = onMarket;
    market.hidden = !onMarket;
    const current = onMarket ? marketLink : modelsLink;
    const other = onMarket ? modelsLink : marketLink;
    current.setAttribute("aria-current", "page");
    other.removeAttribute("aria-current");
    if (onMarket && !frame.hasAttribute("src")) frame.src = frame.dataset.src;
  };
  window.addEventListener("hashchange", render);
  render();
})();
