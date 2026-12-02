const FPS_ERROR = 20;
const JITTER_WARN_MS = 10;
const JITTER_ERROR_MS = 30;
// Receipt time minus the frame's dora timestamp: transport and queue delay.
const LATENCY_WARN_MS = 50;
const LATENCY_ERROR_MS = 100;

eventSource.addEventListener("camera-stats", (e) => {
  const stats = JSON.parse(e.data);
  // Only the cameras this dataflow wired are reported; the rest of
  // the rows stay hidden instead of reading "-- Hz" forever.
  for (const row of document.querySelectorAll("[data-cam]")) {
    row.hidden = !(row.dataset.cam in stats);
    // Only a camera that stopped is listed. A low rate or jitter is shown
    // in the row's colors, so a hiccup doesn't interrupt the operator.
    const s = stats[row.dataset.cam];
    const name = row.querySelector(".cam-name").textContent;
    setAlert(
      "camera:" + row.dataset.cam,
      !row.hidden && s.fps <= 0 ? "error" : null,
      `${ALERT_TEXT.camera} ${name}: ${ALERT_TEXT.camera_not_received}`,
    );
    // Latency is a mean over the window, so it doesn't flap like jitter.
    // The text has no number, so the list isn't rebuilt every update.
    setAlert(
      "camera-latency:" + row.dataset.cam,
      !row.hidden && s.fps > 0 && s.latency_ms > LATENCY_ERROR_MS ? "warn" : null,
      `${ALERT_TEXT.camera} ${name}: ${ALERT_TEXT.latency} > ${LATENCY_ERROR_MS} ms`,
    );
  }
  document.getElementById("camera-panel").hidden =
    Object.keys(stats).length === 0;
  for (const [cam, s] of Object.entries(stats)) {
    const row = document.querySelector(`[data-cam="${cam}"]`);
    if (!row) continue;
    const fpsEl = row.querySelector(".cam-fps");
    const jitterEl = row.querySelector(".cam-jitter");
    const latencyEl = row.querySelector(".cam-latency");
    latencyEl.classList.remove("warn", "error");
    if (!s || s.fps <= 0) {
      fpsEl.textContent = "--";
      jitterEl.textContent = "--";
      latencyEl.textContent = "--";
      row.classList.add("stale");
      row.classList.remove("warn", "error");
      continue;
    }
    row.classList.remove("stale");
    // Units are in the header row.
    fpsEl.textContent = s.fps.toFixed(1);
    jitterEl.textContent = s.jitter_ms.toFixed(1);
    latencyEl.textContent = s.latency_ms.toFixed(0);
    if (s.latency_ms > LATENCY_ERROR_MS) latencyEl.classList.add("error");
    else if (s.latency_ms > LATENCY_WARN_MS) latencyEl.classList.add("warn");
    const isError = s.fps < FPS_ERROR || s.jitter_ms > JITTER_ERROR_MS;
    const isWarn = !isError && s.jitter_ms > JITTER_WARN_MS;
    row.classList.toggle("error", isError);
    row.classList.toggle("warn", isWarn);
  }
});
