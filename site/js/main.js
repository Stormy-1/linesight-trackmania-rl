// Entry point: load the exported data, then mount each section's visual.
import { mountVideos } from "./videos.js";
import { mountEra1, mountTd3Chart } from "./charts.js";
import { mountCampaign } from "./campaign.js";
import { mountPaired } from "./paired.js";
import { mountDuel } from "./duel.js";
import { mountExplainer } from "./explainer.js";
import { mountNets } from "./nets.js";

const load = (name) => fetch(`data/${name}.json`).then((r) => {
  if (!r.ok) throw new Error(`data/${name}.json: HTTP ${r.status}`);
  return r.json();
});

function safely(label, fn) {
  try { fn(); } catch (err) { console.error(`[${label}]`, err); }
}

async function start() {
  mountVideos();
  const [replays, era1, campaign, td3, paired, explainer] = await Promise.all(
    ["replays", "era1", "campaign", "td3", "paired", "explainer"].map(load));

  safely("era1", () => mountEra1(era1));
  safely("campaign", () => mountCampaign(campaign));
  safely("explainer", () => mountExplainer(explainer));
  safely("td3", () => mountTd3Chart(td3));
  safely("nets", () => mountNets());
  safely("paired", () => mountPaired(paired));
  safely("duel", () => mountDuel(replays.stories, paired));

  // The 3D views need WebGL; keep the page working if they fail.
  import("./hero3d.js")
    .then((m) => m.mountHero(replays.hero))
    .catch((err) => console.error("[hero3d]", err));
  import("./nets3d.js")
    .then((m) => m.mountNets3d(document.getElementById("nets-3d")))
    .catch((err) => console.error("[nets3d]", err));
}

start().catch((err) => console.error(err));
