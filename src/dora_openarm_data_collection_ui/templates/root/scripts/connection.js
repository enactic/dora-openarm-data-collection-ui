// One stream for everything: see _events() in main.py.
const eventSource = new EventSource("/events?since={{ state_version }}&lang={{ language }}");
eventSource.addEventListener("state", () => {
  // The end screen must stay.
  if (!quitting) location.reload();
});

// When the dataflow stops, this stream is closed. Show it instead of
// leaving a page that silently does nothing. Not at once: the stream
// may reconnect by itself just after a short break. When the dataflow
// starts again, it reconnects and the "state" event reloads the page.
const CONNECTION_LOST_AFTER_MS = 4000;
let connectionLostTimer = null;
eventSource.addEventListener("error", () => {
  // This node stops after "quit". It's the expected end, not a lost
  // connection.
  if (quitting) return;
  if (connectionLostTimer) return;
  connectionLostTimer = setTimeout(() => {
    document.getElementById("connection-lost").hidden = false;
  }, CONNECTION_LOST_AFTER_MS);
});
eventSource.addEventListener("open", () => {
  clearTimeout(connectionLostTimer);
  connectionLostTimer = null;
  document.getElementById("connection-lost").hidden = true;
});
