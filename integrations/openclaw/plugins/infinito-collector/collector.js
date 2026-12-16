// INFINITO's passive collector for OpenClaw (OC-02): the logic, apart from OpenClaw so node:test can check it.
//
// It turns each message OpenClaw's channel saw (the message_received hook) into one message of INFINITO's inbox on
// the same computer (src/infinito3/openclaw_inbox.py, POST /openclaw/v1/events) and posts it there, in small batches,
// over loopback only, with the token of the environment variable INFINITO_COLLECTOR_TOKEN (never in a config file).
//
// What it never does: answer, react, mark as read, download media, call a model, or read what a message says as an
// instruction. On the channels it collects it also keeps OpenClaw quiet (guards): it claims the dispatch, so no agent
// runs, and cancels any outgoing message or reply. Which of these hooks fire, and in which order, is checked live in
// the acceptance of OC-02 (docs/INFINITO_OPENCLAW_OC02_WHATSAPP_2026-12-15.md): the gateway's own configuration is
// the first barrier, these guards the second.
//
// «Sent» is a message the person wrote themself (fromMe), seen by the channel as any other: the message_sent hook is
// only what OpenClaw itself sent, which the guards cancel, so it is not collected. OpenClaw 2026.12.12 passes no
// fromMe to message_received; on WhatsApp the person's own messages are known by their sender being the linked account
// (writtenByAccount). Their direct messages to someone else never reach the hook: WhatsApp's monitor skips them.

export const VERSION = 1;
export const DEFAULT_URL = "http://127.0.0.1:18790/openclaw/v1/events";
export const TOKEN_ENV = "INFINITO_COLLECTOR_TOKEN";
export const MAX_QUEUE = 1000;
export const BATCH = 50;
const LOOPBACK = new Set(["127.0.0.1", "localhost", "[::1]"]);

function first(...values) {
  for (const value of values) {
    if (value !== undefined && value !== null && value !== "") return value;
  }
  return undefined;
}

function idOf(value) {
  if (typeof value === "number" && Number.isFinite(value)) return String(value);
  return typeof value === "string" && value.length > 0 && value.length <= 300 ? value : undefined;
}

// Milliseconds since 1970, from what the channel gave: milliseconds, seconds or an ISO date. Undefined if none.
export function millis(value) {
  if (typeof value === "number" && Number.isFinite(value) && value > 0) {
    return value < 1e12 ? Math.round(value * 1000) : Math.round(value);
  }
  if (typeof value === "string") {
    const parsed = Date.parse(value);
    return Number.isNaN(parsed) ? undefined : parsed;
  }
  if (value instanceof Date && !Number.isNaN(value.getTime())) return value.getTime();
  return undefined;
}

function mediaKinds(media) {
  if (!Array.isArray(media)) return [];
  const kinds = [];
  for (const item of media.slice(0, 50)) {
    const kind = typeof item === "string" ? item : first(item?.kind, item?.type, item?.mimeType, item?.mimetype);
    if (typeof kind === "string") kinds.push(kind.toLowerCase().split("/")[0]);
  }
  return kinds;
}

// The digits of a phone number or of a WhatsApp address (+34600…, 34600…:7@s.whatsapp.net), or undefined.
function phoneDigits(value) {
  if (typeof value !== "string") return undefined;
  const local = value.split("@")[0].split(":")[0];
  const digits = local.replace(/\D/g, "");
  return digits.length >= 6 ? digits : undefined;
}

// Whether the linked account wrote this message: its chat with itself, or its own message in a group. WhatsApp's
// metadata.to is the account (the recipient of every message it receives) and senderE164 is who wrote.
export function writtenByAccount(event, meta) {
  const own = phoneDigits(meta.to);
  return own !== undefined && own === phoneDigits(first(meta.senderE164, event.senderE164));
}

export function readConfig(raw = {}, env = {}) {
  const config = raw && typeof raw === "object" ? raw : {};
  const url = typeof config.inboxUrl === "string" ? config.inboxUrl : DEFAULT_URL;
  let parsed;
  try {
    parsed = new URL(url);
  } catch {
    return { ok: false, why: "inboxUrl is not a URL" };
  }
  if (parsed.protocol !== "http:" || !LOOPBACK.has(parsed.hostname)) {
    return { ok: false, why: "the inbox is on this computer only: http://127.0.0.1" };
  }
  const token = env[TOKEN_ENV];
  if (typeof token !== "string" || token.length < 24) {
    return { ok: false, why: `set ${TOKEN_ENV} (24 characters or more) for the gateway's process` };
  }
  const channels = Array.isArray(config.channels) && config.channels.length
    ? config.channels.filter((name) => typeof name === "string").map((name) => name.toLowerCase())
    : ["whatsapp"];
  const guards = config.guards && typeof config.guards === "object" ? config.guards : {};
  return {
    ok: true, url: parsed.toString(), token, channels: new Set(channels), texts: config.texts === true,
    skipDispatch: guards.skipDispatch !== false, cancelOutgoing: guards.cancelOutgoing !== false,
  };
}

// One message_received event and its context as one message of the inbox, or null for one it does not take.
export function toInboxEvent(event, ctx, config, now = Date.now()) {
  if (!event || typeof event !== "object" || !ctx || typeof ctx !== "object") return null;
  const channel = typeof ctx.channelId === "string" ? ctx.channelId.toLowerCase() : undefined;
  if (!channel || !config.channels.has(channel)) return null;
  const meta = event.metadata && typeof event.metadata === "object" ? event.metadata : {};
  const messageId = idOf(first(event.messageId, ctx.messageId, meta.messageId, meta.id));
  const conversationId = idOf(first(ctx.conversationId, event.threadId, meta.conversationId, meta.chatId, event.from));
  if (!messageId || !conversationId) return null;
  const fromMe = first(meta.fromMe, meta.isFromMe, event.fromMe) === true || writtenByAccount(event, meta);
  const isGroup = first(meta.isGroup, event.isGroup) === true || meta.chatType === "group" ||
    conversationId.endsWith("@g.us");
  const deleted = first(meta.deleted, meta.revoked, meta.isDeleted) === true;
  const edited = !deleted && first(meta.edited, meta.isEdited) === true;
  const at = millis(first(event.timestamp, meta.timestamp)) ?? now;
  const found = {
    v: VERSION, channel, direction: fromMe ? "sent" : "received", from_me: fromMe, type: deleted ? "delete" : edited ? "edit" : "message",
    version: edited ? String(first(meta.editVersion, at)) : 0, message_id: messageId, conversation_id: conversationId,
    account_id: idOf(ctx.accountId) ?? "default", timestamp: at, is_group: isGroup, media: mediaKinds(event.media),
  };
  const sender = first(meta.senderName, meta.pushName, meta.authorName);
  if (!fromMe && typeof sender === "string") found.sender_name = sender.slice(0, 200);
  const title = first(meta.chatTitle, meta.groupSubject, meta.conversationLabel, meta.chatName);
  if (typeof title === "string") found.chat_title = title.slice(0, 200);
  if (config.texts && !deleted && typeof event.content === "string") found.text = event.content.slice(0, 4000);
  return found;
}

// The queue between the hook and the inbox: in memory only, bounded, in order. A batch the inbox did not take stays
// for the next try; the inbox keeps each message once, so a batch sent twice is never a second one.
export function createCollector(rawConfig, { env = {}, fetch, log = console, now = () => Date.now() } = {}) {
  const config = readConfig(rawConfig, env);
  const queue = [];
  let dropped = 0;
  let sending = null;
  if (!config.ok) log?.warn?.(`infinito-collector is off: ${config.why}`);

  function collected(ctx) {
    return config.ok && typeof ctx?.channelId === "string" && config.channels.has(ctx.channelId.toLowerCase());
  }

  async function sendOnce() {
    while (queue.length) {
      const batch = queue.slice(0, BATCH);
      let response;
      try {
        response = await fetch(config.url, {
          method: "POST",
          headers: { "Content-Type": "application/json", Authorization: `Bearer ${config.token}` },
          body: JSON.stringify({ events: batch }),
        });
      } catch {
        return false; // the inbox is not there: everything waits for the next message or flush
      }
      if (!response.ok) {
        log?.warn?.(`infinito-collector: the inbox answered ${response.status}`);
        return false;
      }
      queue.splice(0, batch.length);
    }
    return true;
  }

  function flush() {
    if (!config.ok) return Promise.resolve(true);
    if (!sending) sending = sendOnce().finally(() => { sending = null; });
    return sending;
  }

  return {
    config,
    collected,
    received(event, ctx) {
      if (!config.ok) return null;
      const found = toInboxEvent(event, ctx, config, now());
      if (!found) return null;
      queue.push(found);
      if (queue.length > MAX_QUEUE) {
        queue.shift();
        dropped += 1;
      }
      flush();
      return found;
    },
    skipDispatch: (ctx) => config.ok && config.skipDispatch && collected(ctx),
    cancelOutgoing: (ctx) => config.ok && config.cancelOutgoing && collected(ctx),
    flush,
    stats: () => ({ waiting: queue.length, dropped }),
  };
}
