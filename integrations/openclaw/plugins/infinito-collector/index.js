// INFINITO's passive collector for OpenClaw (OC-02): the wiring. The logic, and its tests, are in collector.js.
//
// UNVERIFIED until the live acceptance of OC-02: the name under which OpenClaw hands a plugin its own config
// (api.pluginConfig here) and the order of before_dispatch and message_received. The entry shape (definePluginEntry,
// register(api), api.on) and the hook names are the ones OpenClaw 2026.12.12's documentation gives.
import { definePluginEntry } from "openclaw/plugin-sdk/plugin-entry";
import { createCollector } from "./collector.js";

export default definePluginEntry({
  id: "infinito-collector",
  name: "INFINITO collector",
  description: "Passes the messages of the chosen channels to INFINITO on this computer; never answers.",
  register(api) {
    const collector = createCollector(api.pluginConfig ?? {}, { env: process.env, fetch: globalThis.fetch, log: api.logger });
    api.on("message_received", (event, ctx) => {
      collector.received(event, ctx);
    });
    // Passive: on a collected channel no agent runs and nothing goes out, whatever the rest of the config says.
    api.on("before_dispatch", (_event, ctx) => (collector.skipDispatch(ctx) ? { handled: true } : undefined));
    api.on("message_sending", (_event, ctx) =>
      collector.cancelOutgoing(ctx) ? { cancel: true, cancelReason: "infinito-collector is passive" } : undefined);
    api.on("reply_payload_sending", (_event, ctx) => (collector.cancelOutgoing(ctx) ? { cancel: true } : undefined));
    api.on("gateway_stop", () => collector.flush());
  },
});
