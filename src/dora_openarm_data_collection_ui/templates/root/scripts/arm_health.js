const TEMP_OK_MAX = 40;    // up to here green
const TEMP_WARM_MAX = 70;  // up to here yellow, above it red

const tempClass = (c) =>
  c <= TEMP_OK_MAX ? "ok" : c <= TEMP_WARM_MAX ? "warm" : "hot";

const setTemp = (cell, celsius) => {
  if (!cell) return;
  cell.classList.remove("ok", "warm", "hot", "unknown");
  if (celsius === undefined || celsius === null) {
    cell.textContent = "--";
    cell.classList.add("unknown");
    return;
  }
  cell.textContent = celsius + "°C";
  cell.classList.add(tempClass(celsius));
};

// DISABLED is torque off, not a fault; only the motor's own error
// codes and a motor that stopped answering are worth a colour.
const NORMAL_MOTOR_STATUS = ["ENABLED", "DISABLED"];

const setMotorStatus = (cell, status) => {
  if (!cell) return;
  cell.classList.remove("enabled", "fault", "silent");
  if (!status) {
    cell.textContent = "--";
    return;
  }
  cell.textContent = status;
  if (status === "SILENT") cell.classList.add("silent");
  else if (status === "ENABLED") cell.classList.add("enabled");
  else if (!NORMAL_MOTOR_STATUS.includes(status)) cell.classList.add("fault");
};

const setBusBadge = (panel, bus) => {
  const badge = panel.querySelector(".bus-badge");
  if (!badge || !bus) return;
  badge.classList.remove("ok", "warn", "error");
  badge.textContent =
    "BUS " + bus.state + (bus.count > 0 ? " \u00d7" + bus.count : "");
  if (bus.severity !== "unknown") badge.classList.add(bus.severity);
};

// The follower reports its state at the leader's rate (250 Hz).
const ARM_FPS_ERROR = 100;
const ARM_JITTER_WARN_MS = 10;
const ARM_JITTER_ERROR_MS = 30;

const setArmRate = (panel, s) => {
  const el = panel.querySelector(".arm-rate");
  if (!el) return;
  el.classList.remove("warn", "error", "stale");
  if (!s.fps) {
    el.textContent = "-- Hz";
    el.classList.add("stale");
    return;
  }
  el.textContent =
    s.fps.toFixed(0) + " Hz \u0394 " + s.jitter_ms.toFixed(1) + " ms";
  if (s.fps < ARM_FPS_ERROR || s.jitter_ms > ARM_JITTER_ERROR_MS) {
    el.classList.add("error");
  } else if (s.jitter_ms > ARM_JITTER_WARN_MS) {
    el.classList.add("warn");
  }
};

// Joints are named from the data rather than baked into the page. The
// last axis is always the gripper -- OpenArm's motor count is fixed
// whether it is driven in POS_FORCE or MIT mode, so this does not
// depend on which.
const jointLabel = (i, count) => (i === count - 1 ? "GRIP" : "J" + (i + 1));

const syncRows = (panel, count) => {
  const host = panel.querySelector(".temp-rows");
  if (host.children.length === count) return;
  host.replaceChildren();
  for (let i = 0; i < count; i++) {
    const row = document.createElement("div");
    row.className = "temp-row";
    row.dataset.joint = i;
    row.innerHTML =
      '<span class="joint"></span>' +
      '<span class="mos unknown">--</span>' +
      '<span class="rotor unknown">--</span>' +
      '<span class="mstatus">--</span>';
    row.querySelector(".joint").textContent = jointLabel(i, count);
    host.append(row);
  }
};

// Silent motors are skipped: their temperature is a stale one.
const setHottest = (panel, s, count) => {
  let hottest = null;
  for (let i = 0; i < count; i++) {
    if (s.motor_status?.[i] === "SILENT") continue;
    const celsius = Math.max(s.mos?.[i] ?? -Infinity, s.rotor?.[i] ?? -Infinity);
    if (celsius > -Infinity && (!hottest || celsius > hottest.celsius)) {
      hottest = { joint: jointLabel(i, count), celsius };
    }
  }
  const cell = panel.querySelector(".hottest");
  setTemp(cell, hottest?.celsius);
  if (hottest) cell.textContent = `${hottest.joint} ${hottest.celsius}°C`;
};

// The bus, a slow or jittery state stream, a motor over TEMP_WARM_MAX and
// the motors' own faults are listed with the errors.
const setArmAlerts = (side, s) => {
  const arm = side === "left" ? ALERT_TEXT.arm_left : ALERT_TEXT.arm_right;
  const key = (kind) => `arm:${side}:${kind}`;
  // A stream that stopped is listed only while its arm isn't stopped: a
  // stopped arm may have stopped it on purpose, but a started one has
  // lost its follower.
  if (s.present && (s.fps > 0 || !s.stopped)) {
    setRateAlert(
      key("rate"), arm, s, ARM_FPS_ERROR, ARM_JITTER_WARN_MS, ARM_JITTER_ERROR_MS,
    );
  } else {
    setAlert(key("rate"), null);
  }
  const severity = s.present ? s.bus?.severity : null;
  setAlert(
    key("bus"),
    severity === "error" || severity === "warn" ? severity : null,
    `${arm} ${ALERT_TEXT.can_bus}: ${s.bus?.state}`,
  );
  const count = s.present
    ? Math.max(s.mos?.length ?? 0, s.motor_status?.length ?? 0)
    : 0;
  const hot = [];
  const faults = [];
  for (let i = 0; i < count; i++) {
    const status = s.motor_status?.[i];
    const joint = jointLabel(i, count);
    if (status && !NORMAL_MOTOR_STATUS.includes(status)) {
      faults.push(`${joint} ${status}`);
    }
    // A silent motor's temperature is its last one, not a current one.
    if (status === "SILENT") continue;
    const celsius = Math.max(s.mos?.[i] ?? -Infinity, s.rotor?.[i] ?? -Infinity);
    if (celsius > TEMP_WARM_MAX) hot.push(`${joint} ${celsius}°C`);
  }
  setAlert(key("temperature"), hot.length ? "error" : null, `${arm}: ${hot.join(", ")}`);
  setAlert(key("faults"), faults.length ? "error" : null, `${arm}: ${faults.join(", ")}`);
};

eventSource.addEventListener("arm-health", (e) => {
  const health = JSON.parse(e.data);
  const anyPresent = Object.values(health).some((s) => s.present);
  document.getElementById("arm-health-panel").hidden = !anyPresent;
  for (const [side, s] of Object.entries(health)) {
    setArmAlerts(side, s);
    const panel = document.querySelector(`[data-arm="${side}"]`);
    if (!panel) continue;
    panel.hidden = !s.present;
    const count = Math.max(
      s.mos?.length ?? 0,
      s.motor_status?.length ?? 0,
    );
    syncRows(panel, count);
    setHottest(panel, s, count);
    setArmRate(panel, s);
    setBusBadge(panel, s.bus);
    for (const row of panel.querySelectorAll(".temp-row")) {
      const i = Number(row.dataset.joint);
      const status = s.motor_status?.[i];
      // A motor that stopped answering keeps its last reported
      // temperature in the driver, so showing it would present a
      // stale reading as a current one.
      const silent = status === "SILENT";
      setTemp(row.querySelector(".mos"), silent ? null : s.mos?.[i]);
      setTemp(row.querySelector(".rotor"), silent ? null : s.rotor?.[i]);
      setMotorStatus(row.querySelector(".mstatus"), status);
    }
  }
});
