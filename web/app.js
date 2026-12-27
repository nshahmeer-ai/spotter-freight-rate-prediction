const $ = (id) => document.getElementById(id);
const form = $("shipment"),
  money = (n) =>
    new Intl.NumberFormat("en-US", {
      style: "currency",
      currency: "USD",
    }).format(n);
fetch("/api/options")
  .then((r) => r.json())
  .then((x) => {
    for (const role of ["pickup", "delivery"]) {
      const def = role === "pickup" ? "Lexington" : "Fort Wayne";
      const options = x.cities.map((n) => {
        let o = document.createElement("option");
        o.value = n;
        o.textContent = n;
        o.selected = n === def;
        return o;
      });
      const other = document.createElement("option");
      other.value = "__other__";
      other.textContent = "Other / new city…";
      $(role).replaceChildren(...options, other);
    }
    $("equipment").replaceChildren(
      ...x.equipment.map((n) => {
        let o = document.createElement("option");
        o.value = n;
        o.textContent = n;
        o.selected = n === "Dry Van";
        return o;
      }),
    );
  })
  .catch(() => {
    $("error").textContent = "Unable to load model options.";
    $("error").hidden = false;
  });
let routeRequest = 0;
async function typicalRoute() {
  const id = ++routeRequest;
  const p = $("pickup").value,
    d = $("delivery").value,
    field = form.elements.namedItem("distance");
  if (p === "__other__" || d === "__other__") {
    field.value = "";
    $("route-note").textContent = "New city: enter actual road miles manually.";
    return;
  }
  $("route-note").textContent = "Checking observed training lane…";
  try {
    const r = await fetch(
      "/api/route-distance?" + new URLSearchParams({ pickup: p, delivery: d }),
    );
    if (!r.ok) throw new Error("Route lookup failed");
    const j = await r.json();
    if (id !== routeRequest) return;
    if (j.available) {
      field.value = j.distance_miles;
      $("route-note").textContent =
        "Historical median (" +
        j.observations +
        " training loads). Editable; not live routing.";
    } else {
      field.value = "";
      $("route-note").textContent =
        "No observed training lane. Enter actual road miles manually.";
    }
  } catch (e) {
    if (id === routeRequest) {
      field.value = "";
      $("route-note").textContent =
        "Route lookup unavailable. Enter actual road miles manually.";
    }
  }
}
$("route-distance").addEventListener("click", typicalRoute);
for (const role of ["pickup", "delivery"]) {
  $(role).addEventListener("change", () => {
    let isOther = $(role).value === "__other__";
    $(role + "-other-label").hidden = !isOther;
    $(role + "_other").disabled = !isOther;
    $(role + "_other").required = isOther;
    for (const field of [role + "_lat", role + "_lon"]) {
      let input = form.elements.namedItem(field);
      input.required = isOther;
      if (!isOther) input.value = "";
    }
    if (isOther) $("coordinates").open = true;
    typicalRoute();
  });
}
form.addEventListener("submit", async (e) => {
  e.preventDefault();
  $("error").hidden = true;
  $("results").hidden = true;
  $("empty").hidden = false;
  const button = form.querySelector("button");
  button.disabled = true;
  const data = {};
  for (const [k, v] of new FormData(form)) {
    if (
      [
        "distance",
        "weight",
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "actual_rate",
      ].includes(k)
    ) {
      if (v !== "") data[k] = Number(v);
    } else data[k] = v;
  }
  for (const role of ["pickup", "delivery"]) {
    if (data[role] === "__other__") data[role] = data[role + "_other"];
    delete data[role + "_other"];
  }
  try {
    const response = await fetch("/api/estimate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
    const r = await response.json();
    if (!response.ok) {
      throw new Error(
        typeof r.detail === "string"
          ? r.detail
          : r.detail
              .map((x) => x.loc.slice(1).join(".") + ": " + x.msg)
              .join("; "),
      );
    }
    $("estimate").textContent = money(r.estimated_rate);
    $("rpm").textContent = money(r.rate_per_mile);
    $("source").textContent =
      "Pickup coordinates: " +
      r.coordinate_source.pickup +
      " · Delivery: " +
      r.coordinate_source.delivery;
    $("comparison").hidden = !r.comparison;
    if (r.comparison) {
      $("actual").textContent = money(r.comparison.actual_rate);
      $("difference").textContent = money(r.comparison.absolute_error);
      $("pct").textContent = r.comparison.absolute_pct_error.toFixed(2) + "%";
    }
    $("warnings").replaceChildren(
      ...r.warnings.map((w) => {
        let li = document.createElement("li");
        li.textContent = w;
        return li;
      }),
    );
    $("empty").hidden = true;
    $("results").hidden = false;
    loadHistory();
  } catch (err) {
    $("error").textContent = err.message;
    $("error").hidden = false;
  } finally {
    button.disabled = false;
  }
});

async function loadHistory() {
  try {
    const r = await fetch("/api/history?limit=20");
    if (!r.ok) throw new Error("History unavailable");
    const j = await r.json();
    $("history-rows").replaceChildren(
      ...j.history.map((item) => {
        const tr = document.createElement("tr");
        const values = [
          item.pickup + " → " + item.delivery + " · " + item.shipment_date,
          item.distance_miles,
          item.equipment,
          money(item.estimated_rate),
          item.actual_rate === null ? "—" : money(item.actual_rate),
          item.absolute_error === null ? "—" : money(item.absolute_error),
        ];
        for (const value of values) {
          const td = document.createElement("td");
          td.textContent = value;
          tr.append(td);
        }
        return tr;
      }),
    );
    $("history-table").hidden = !j.history.length;
    $("history-status").textContent = j.history.length
      ? "Most recent " + j.history.length + " successful prediction(s)."
      : "No predictions recorded yet.";
  } catch (e) {
    $("history-status").textContent =
      "Could not load local prediction history.";
    $("history-table").hidden = true;
  }
}
$("refresh-history").addEventListener("click", loadHistory);
loadHistory();
