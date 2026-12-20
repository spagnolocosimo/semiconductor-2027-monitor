const assert = require("node:assert/strict");
const fs = require("node:fs");
const test = require("node:test");
const vm = require("node:vm");

function setup(hash) {
  const map = {};
  const location = { hash };
  const handlers = {};
  const elem = (name) => {
    if (map[name]) return map[name];
    const attributes = new Map();
    map[name] = {
      hidden: false, dataset: {src:"market-monitor.html#embedded"}, attributes,
      hasAttribute: (k) => attributes.has(k),
      setAttribute: (k,v) => attributes.set(k,v),
      removeAttribute: (k) => attributes.delete(k),
      set src(v) { attributes.set("src",v); },
    };
    return map[name];
  };
  vm.runInNewContext(fs.readFileSync("dashboard-views.js","utf8"),
    { location, document:{getElementById:elem}, window:{addEventListener:(k,f)=>handlers[k]=f} });
  return { map, location, handlers };
}

test("view switch keeps the models default and loads the market view once", () => {
  const {map,location,handlers}=setup("");
  assert.equal(map["market-monitor"].hidden,true);
  assert.equal(map["models-view"].hidden,false);
  assert.equal(map["market-frame"].attributes.has("src"),false);
  location.hash="#market-monitor"; handlers.hashchange();
  assert.equal(map["market-monitor"].hidden,false);
  assert.equal(map["models-view"].hidden,true);
  assert.equal(map["show-market"].attributes.get("aria-current"), "page");
  assert.equal(map["market-frame"].attributes.get("src"),"market-monitor.html#embedded");
  location.hash="#models-view"; handlers.hashchange();
  assert.equal(map["show-models"].attributes.get("aria-current"), "page");
  assert.equal(map["market-frame"].attributes.has("src"),true);
});
test("deep link opens Market Monitor immediately",()=>{
  assert.equal(setup("#market-monitor").map["market-monitor"].hidden,false);
});
