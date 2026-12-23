"use strict";

// The Ask Kiro Crew feature preview in the shell. The gateway answers for the
// switch (`preview` in its State); off, or an answer that cannot be read, is
// not offered: no chord held, no tray item, no panel, whatever the
// electron-store holds. A live run keeps its Stop until it ends.

const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const { BOUNDED, harness } = require("./desktop-agent-test-helpers");
const { ENABLED_KEY, HOTKEY_KEY } = require("../runtime/desktop-agent/index");
const { SUGGESTED_HOTKEY } = require("../runtime/desktop-agent/hotkey");
const { STATE_PATH, STOP_PATH } = require("../runtime/desktop-agent/run-stop");

const GET = "desktop-agent:get-config";
const SET = "desktop-agent:set-config";
const STORED = { [ENABLED_KEY]: true, [HOTKEY_KEY]: SUGGESTED_HOTKEY };
const labels = (h) => h.agent.trayItems().map((item) => item.label);
const held = (h) => [...h.globalShortcut.registered.keys()];

/** What the preview reads when it is not on (a read with no answer is false too, see below). */
const NOT_ON = {
  off: async () => false,
  "not a boolean": async () => "true",
};

test("an upgrade with the shortcut stored on shows nothing until the preview is on, and keeps what is stored", BOUNDED, async () => {
  for (const [name, preview] of Object.entries(NOT_ON)) {
    const h = harness({ storeValues: STORED, preview });
    await h.agent.refresh();
    assert.deepEqual(held(h), [], name);
    assert.equal(h.reservations.isReserved(SUGGESTED_HOTKEY), true, `${name}: kept for the person who chose it`);
    assert.deepEqual(labels(h), [], name);
    assert.equal(h.agent.ask(), false, name);
    assert.equal(h.made.length, 0, `${name}: no panel window`);
    const { enabled, hotkey, offered } = await h.invoke(GET, h.dashboard());
    assert.deepEqual({ enabled, hotkey, offered }, { enabled: true, hotkey: SUGGESTED_HOTKEY, offered: false }, name);
    assert.equal(h.agent.previewOff(), true, name);
    assert.deepEqual(h.store.writes, [], `${name}: the stored settings are not touched`);

    h.state.preview = async () => true;
    assert.equal((await h.invoke(GET, h.dashboard())).offered, true, name);
    assert.deepEqual(held(h), [SUGGESTED_HOTKEY], `${name}: the stored shortcut is back`);
    assert.deepEqual(labels(h), ["Ask Kiro Crew"], name);
    assert.equal(h.agent.ask(), true, name);
    assert.equal(h.agent.previewOff(), false, name);
    assert.deepEqual(h.store.writes, [], name);
  }
});

test("with the preview off the shortcut cannot be turned on, and turning it off still applies", BOUNDED, async () => {
  const h = harness({ preview: NOT_ON.off });
  assert.deepEqual(await h.invoke(SET, h.dashboard(), { enabled: true, hotkey: SUGGESTED_HOTKEY }), { ok: false, error: "unavailable" });
  assert.deepEqual(h.store.writes, []);
  const stored = harness({ storeValues: STORED, preview: NOT_ON.off });
  assert.deepEqual(await stored.invoke(SET, stored.dashboard(), { enabled: false }), { ok: true, error: "" });
  assert.equal(stored.store.data[ENABLED_KEY], false);
});

test("turning the preview off hides an idle panel and releases the shortcut", BOUNDED, async () => {
  const h = harness({ storeValues: STORED });
  await h.agent.refresh();
  assert.equal(h.agent.ask(), true);
  const win = h.panel();
  assert.equal(win.visible, true);
  h.state.preview = NOT_ON.off;
  await h.invoke(GET, h.dashboard());
  assert.equal(win.visible, false);
  assert.deepEqual(held(h), []);
  assert.deepEqual(labels(h), []);
});

/** A run live in the panel, then the preview read as *preview*. */
async function liveThen(preview) {
  const h = harness({ storeValues: STORED });
  await h.agent.refresh();
  h.agent.ask();
  const win = h.panel();
  await win.webContents.loaded;
  win.webContents.emit("did-finish-load");
  assert.equal(await h.invoke("desktop-agent:state", win.webContents, { live: true }), true);
  h.state.preview = preview;
  await h.agent.refresh();
  return { h, win };
}

test("a run live when the preview goes off keeps the panel and the tray's Stop until it ends", BOUNDED, async () => {
  for (const [name, preview] of Object.entries(NOT_ON)) {
    const { h, win } = await liveThen(preview);
    assert.equal(win.visible, true, `${name}: the panel and its Stop stay`);
    assert.deepEqual(labels(h), ["Stop"], `${name}: Stop, and no new Ask`);
    assert.deepEqual(held(h), [], name);
    h.agent.trayItems()[0].click();
    await h.agent.whenStopSettled();
    assert.deepEqual(h.gateway.seen(), [`POST ${STOP_PATH}`], name);
    assert.equal(await h.invoke("desktop-agent:state", win.webContents, { live: false }), true);
    assert.equal(win.visible, false, `${name}: the panel goes with the run`);
    assert.deepEqual(labels(h), [], name);
  }
});

test("a lost panel's stop that failed is tried again with the preview off", BOUNDED, async () => {
  const { h, win } = await liveThen(NOT_ON.off);
  h.state.token = "";
  win.webContents.emit("render-process-gone", {}, { reason: "crashed" });
  await h.agent.whenStopSettled();
  assert.deepEqual(labels(h), ["Stop"], "nothing says the run ended yet");
  h.state.token = "minted-token";
  await h.agent.refresh();
  await h.agent.whenStopSettled();
  assert.deepEqual(h.gateway.seen(), [`POST ${STOP_PATH}`]);
  assert.deepEqual(labels(h), []);
});

test("every check that finds the preview off releases the shortcut, so no press is swallowed", BOUNDED, async () => {
  for (const check of ["desktop-agent:open-ask-app", "desktop-agent:ask-mic"]) {
    const h = harness({ storeValues: STORED, openAskApp: async () => true });
    await h.agent.refresh();
    assert.deepEqual(held(h), [SUGGESTED_HOTKEY], check);
    h.state.preview = NOT_ON.off;
    const answer = await h.invoke(check, h.dashboard());
    assert.equal(answer === false || answer.granted === false, true, check);
    assert.deepEqual(held(h), [], check);
  }
});

test("a gateway this app does not run is not the preview being off", BOUNDED, async () => {
  let reads = 0;
  const h = harness({ ownership: "none", storeValues: STORED, preview: async () => { reads += 1; return true; } });
  await h.agent.refresh();
  assert.equal(h.agent.previewOff(), false, "the link keeps opening the setup page");
  assert.equal(reads, 0, "another gateway is not asked");
  h.state.ownership = "spawned";
  h.state.preview = NOT_ON.off;
  await h.agent.refresh();
  assert.equal(h.agent.previewOff(), true);
  h.agent.dispose();
  assert.equal(h.agent.previewOff(), false);
});

test("the shell reads the preview from the gateway's State: only a literal true is on", BOUNDED, async () => {
  const run = { state: "idle", reason: "", target_app: "" };
  for (const [answer, on] of [
    [{ body: { run, preview: true } }, true],
    [{ body: { run, preview: false } }, false],
    [{ body: { run } }, false],
    [{ body: { run, preview: "true" } }, false],
    [{ body: null }, false],
    [{ ok: false, status: 503 }, false],
    [null, false],
  ]) {
    const h = harness({ storeValues: STORED, preview: null });
    h.gateway.hold();
    const refreshed = h.agent.refresh();
    const read = await h.gateway.next();
    if (answer) read.respond(answer);
    else read.fail();
    await refreshed;
    assert.deepEqual(held(h), on ? [SUGGESTED_HOTKEY] : [], JSON.stringify(answer));
    assert.deepEqual(h.gateway.seen(), [`GET ${STATE_PATH}`]);
  }
  const unsigned = harness({ storeValues: STORED, preview: null });
  unsigned.state.token = "";
  await unsigned.agent.refresh();
  assert.deepEqual(held(unsigned), []);
});

test("main.js hands the link the preview's answer except in an LTS build, and the link's row is the one the page draws", () => {
  const read = (...rel) => fs.readFileSync(path.join(__dirname, "..", ...rel), "utf8");
  assert.match(read("main.js"), /previewOff: \(\) => !IS_LTS_BUILD && desktopAgent\?\.previewOff\(\) === true,/);
  const { DESKTOP_AGENT_PREVIEW_ROUTE } = require("../deep-link");
  const id = new URL(DESKTOP_AGENT_PREVIEW_ROUTE, "http://localhost").searchParams.get("highlight");
  assert.ok(read("..", "src", "pages", "settings", "FeaturePreviewsSection.tsx").includes(`settingId="${id}"`));
});
