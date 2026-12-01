// Warnings from the streams and the arms, listed with the errors. Unlike
// errors, they go away by themselves when their cause does.
const ALERT_TEXT = {{ {
  "errors_title": t("errors_title"),
  "check_title": t("check_title"),
  "not_received": t("not_received"),
  "camera_not_received": t("camera_not_received"),
  "camera": t("alert_camera"),
  "arm_left": t("alert_arm_left"),
  "arm_right": t("alert_arm_right"),
  "can_bus": t("can_bus"),
  "latency": t("latency"),
} | tojson }};

const liveAlerts = new Map();  // key -> {level: "error" | "warn", text}
let hasServerErrors = false;

// The panel shows while there are errors or warnings. With warnings only,
// it's yellow and asks the operator to check them.
const renderErrorsPanel = () => {
  const empty = !hasServerErrors && liveAlerts.size === 0;
  const onlyWarnings =
    !hasServerErrors && [...liveAlerts.values()].every((a) => a.level !== "error");
  const panel = document.getElementById("errors");
  const mark = document.getElementById("error-mark");
  panel.hidden = empty;
  mark.hidden = empty;
  panel.classList.toggle("warn-only", onlyWarnings);
  mark.classList.toggle("warn", onlyWarnings);
  document.getElementById("errors-title").textContent =
    onlyWarnings ? ALERT_TEXT.check_title : ALERT_TEXT.errors_title;
};

const renderAlerts = () => {
  const alerts = [...liveAlerts.values()].sort(
    (a, b) => (a.level === "error" ? 0 : 1) - (b.level === "error" ? 0 : 1),
  );
  document.getElementById("live-alerts").replaceChildren(
    ...alerts.map((a) => {
      const item = document.createElement("li");
      item.className = a.level;
      item.textContent = a.text;
      return item;
    }),
  );
  renderErrorsPanel();
};

// A null level clears the key. Only a change rebuilds the list, so that
// a selection the operator makes to copy a warning stays.
const setAlert = (key, level, text) => {
  const old = liveAlerts.get(key);
  if (!level) {
    if (!liveAlerts.delete(key)) return;
  } else {
    if (old && old.level === level && old.text === text) return;
    liveAlerts.set(key, { level, text });
  }
  renderAlerts();
};

// A stream's warning: stopped, too slow or jittery.
const setRateAlert = (key, name, s, fpsError, jitterWarnMs, jitterErrorMs) => {
  if (!s || s.fps <= 0) {
    setAlert(key, "error", `${name}: ${ALERT_TEXT.not_received}`);
  } else if (s.fps < fpsError || s.jitter_ms > jitterErrorMs) {
    setAlert(
      key,
      "error",
      `${name}: ${s.fps.toFixed(1)} Hz, Δ ${s.jitter_ms.toFixed(1)} ms`,
    );
  } else if (s.jitter_ms > jitterWarnMs) {
    setAlert(key, "warn", `${name}: Δ ${s.jitter_ms.toFixed(1)} ms`);
  } else {
    setAlert(key, null);
  }
};
