/* dealerflow front-end.
 *
 * Plain ES modules-free JavaScript: no bundler, no framework, no build step. HTMX handles the
 * partial swaps; this file handles the two things HTMX cannot — ECharts rendering and the SSE
 * connection.
 *
 * Design notes
 * ------------
 * - Charts are created lazily and reused. Re-fetching data calls setOption() on the existing
 *   instance rather than disposing and recreating, so zoom state survives a live update.
 * - Every tooltip states the UNIT. GEX is per 1% move, VEX per vol point, CHEX per calendar
 *   day; an unlabelled number here is worse than no number, because they look interchangeable.
 * - SSE drives a body-level `df:snapshot` event. HTMX elements listen for it via
 *   `hx-trigger="df:snapshot from:body"`, so live refresh is declarative in the templates.
 */

(function () {
  "use strict";

  var COLORS = {
    bg: "#0f1116",
    fg: "#e6e6e6",
    muted: "#8b93a7",
    grid: "#2a2f3a",
    pos: "#3ddc84",
    neg: "#ff5c5c",
    accent: "#4da3ff",
    warn: "#ffc857"
  };

  var charts = {};

  function el(id) { return document.getElementById(id); }

  function getChart(node) {
    if (!node || typeof echarts === "undefined") return null;
    var key = node.id || node.dataset.archetype;
    if (!charts[key]) {
      charts[key] = echarts.init(node, null, { renderer: "canvas" });
      window.addEventListener("resize", function () { charts[key].resize(); });
    }
    return charts[key];
  }

  function baseOption() {
    return {
      backgroundColor: "transparent",
      textStyle: { color: COLORS.fg, fontSize: 11 },
      grid: { left: 62, right: 24, top: 28, bottom: 44 },
      tooltip: {
        trigger: "axis",
        backgroundColor: "#151922",
        borderColor: COLORS.grid,
        textStyle: { color: COLORS.fg, fontSize: 12 }
      },
      xAxis: {
        axisLine: { lineStyle: { color: COLORS.grid } },
        axisLabel: { color: COLORS.muted },
        splitLine: { show: false }
      },
      yAxis: {
        axisLine: { show: false },
        axisLabel: { color: COLORS.muted },
        splitLine: { lineStyle: { color: COLORS.grid, opacity: 0.35 } }
      }
    };
  }

  /* A vertical guide line for a structural level. These are the whole reason the charts are
   * interactive: reading "spot is 1.15% below the zero-gamma level" off a picture is the point. */
  function levelLines(levels) {
    return {
      symbol: "none",
      silent: true,
      label: {
        show: true,
        formatter: function (p) { return p.name; },
        color: COLORS.muted,
        fontSize: 10,
        position: "insideEndTop"
      },
      data: (levels || []).map(function (lv) {
        return {
          name: lv.name,
          xAxis: lv.value,
          lineStyle: { color: lv.color, width: lv.name === "spot" ? 1.8 : 1.1, type: lv.name === "spot" ? "solid" : "dashed" }
        };
      })
    };
  }

  function fetchJSON(url) {
    return fetch(url, { credentials: "same-origin", headers: { Accept: "application/json" } })
      .then(function (r) {
        if (r.status === 401) { window.location = "/login"; throw new Error("unauthenticated"); }
        if (!r.ok) return r.json().then(function (b) { throw new Error(b.detail || b.error || r.statusText); });
        return r.json();
      });
  }

  function showChartError(node, message) {
    node.innerHTML = '<p class="muted small" style="padding:1rem">' + message + "</p>";
  }

  /* ------------------------------------------------------------------ exposure profile */
  function renderExposure() {
    var node = el("chart-exposure");
    if (!node) return;
    var symbol = node.dataset.symbol;
    var metric = node.dataset.metric || "gex";
    var windowPct = (el("window-range") ? el("window-range").value : 8) / 100;
    var expiry = el("expiry-filter") ? el("expiry-filter").value : "";

    var url = "/api/series/exposure/" + encodeURIComponent(symbol) +
      "?metric=" + metric + "&window=" + windowPct + (expiry ? "&expiry=" + expiry : "");

    fetchJSON(url).then(function (d) {
      var chart = getChart(node);
      if (!chart) return;
      var unit = el("exposure-unit");
      if (unit) unit.textContent = d.label + " — " + d.unit + ". Net " + d.net_bn.toFixed(2) + "bn.";

      chart.setOption({
        ...baseOption(),
        tooltip: {
          trigger: "axis",
          backgroundColor: "#151922",
          borderColor: COLORS.grid,
          textStyle: { color: COLORS.fg, fontSize: 12 },
          formatter: function (params) {
            var p = params.find(function (x) { return x.value !== null && x.value !== undefined; });
            if (!p) return "";
            return "<strong>" + Number(p.axisValue).toLocaleString() + "</strong><br>" +
              p.value.toFixed(3) + " " + d.short_unit;
          }
        },
        xAxis: {
          type: "category",
          data: d.strikes,
          axisLine: { lineStyle: { color: COLORS.grid } },
          axisLabel: { color: COLORS.muted },
          name: "Strike",
          nameLocation: "middle",
          nameGap: 28,
          nameTextStyle: { color: COLORS.muted }
        },
        yAxis: {
          type: "value",
          name: d.short_unit,
          nameTextStyle: { color: COLORS.muted, align: "left" },
          axisLine: { show: false },
          axisLabel: { color: COLORS.muted },
          splitLine: { lineStyle: { color: COLORS.grid, opacity: 0.35 } }
        },
        dataZoom: [{ type: "inside" }],
        series: [
          {
            name: "positive", type: "bar", stack: "e", data: d.positive,
            itemStyle: { color: COLORS.pos }, barMaxWidth: 14,
            markLine: levelLines(d.levels)
          },
          {
            name: "negative", type: "bar", stack: "e", data: d.negative,
            itemStyle: { color: COLORS.neg }, barMaxWidth: 14
          }
        ]
      }, true);
    }).catch(function (e) { showChartError(node, "Could not load exposure: " + e.message); });
  }

  /* ------------------------------------------------------------------ charm decay */
  function renderCharm() {
    var node = el("chart-charm");
    if (!node) return;
    var symbol = node.dataset.symbol;
    var days = node.dataset.days || 10;

    fetchJSON("/api/series/charm/" + encodeURIComponent(symbol) + "?days=" + days).then(function (d) {
      var chart = getChart(node);
      if (!chart) return;
      chart.setOption({
        ...baseOption(),
        legend: { data: ["daily flow", "cumulative", "settlement runoff"], textStyle: { color: COLORS.muted }, top: 0 },
        grid: { left: 62, right: 56, top: 34, bottom: 44 },
        xAxis: { type: "category", data: d.dates, axisLabel: { color: COLORS.muted, rotate: 40 }, axisLine: { lineStyle: { color: COLORS.grid } } },
        yAxis: [
          { type: "value", name: "$bn", nameTextStyle: { color: COLORS.muted }, axisLabel: { color: COLORS.muted }, splitLine: { lineStyle: { color: COLORS.grid, opacity: 0.35 } } },
          { type: "value", name: "settle $bn", nameTextStyle: { color: COLORS.muted }, axisLabel: { color: COLORS.muted }, splitLine: { show: false } }
        ],
        series: [
          {
            name: "daily flow", type: "bar", data: d.daily_bn,
            itemStyle: {
              color: function (p) {
                var faded = d.trading_day && d.trading_day[p.dataIndex] === false;
                var base = p.value >= 0 ? COLORS.pos : COLORS.neg;
                return faded ? base + "66" : base;
              }
            }
          },
          { name: "cumulative", type: "line", data: d.cumulative_bn, smooth: true, lineStyle: { color: COLORS.accent, width: 2 }, itemStyle: { color: COLORS.accent }, symbolSize: 4 },
          { name: "settlement runoff", type: "line", yAxisIndex: 1, data: d.settlement_bn, step: "middle", lineStyle: { color: COLORS.warn, type: "dotted" }, itemStyle: { color: COLORS.warn }, symbolSize: 3 }
        ]
      }, true);
    }).catch(function (e) { showChartError(node, "Could not load charm projection: " + e.message); });
  }

  /* ------------------------------------------------------------------ vanna ladder */
  function renderVanna() {
    var node = el("chart-vanna");
    if (!node) return;
    fetchJSON("/api/series/vanna/" + encodeURIComponent(node.dataset.symbol)).then(function (d) {
      var chart = getChart(node);
      if (!chart) return;
      chart.setOption({
        ...baseOption(),
        legend: { data: ["repriced", "linear estimate"], textStyle: { color: COLORS.muted }, top: 0 },
        grid: { left: 62, right: 24, top: 34, bottom: 44 },
        xAxis: { type: "category", data: d.shifts.map(function (s) { return (s > 0 ? "+" : "") + s; }), name: "IV shift (vol pts)", nameLocation: "middle", nameGap: 28, nameTextStyle: { color: COLORS.muted }, axisLabel: { color: COLORS.muted }, axisLine: { lineStyle: { color: COLORS.grid } } },
        yAxis: { type: "value", name: "$bn", nameTextStyle: { color: COLORS.muted }, axisLabel: { color: COLORS.muted }, splitLine: { lineStyle: { color: COLORS.grid, opacity: 0.35 } } },
        series: [
          { name: "repriced", type: "bar", data: d.flow_bn, itemStyle: { color: function (p) { return p.value >= 0 ? COLORS.pos : COLORS.neg; } }, barMaxWidth: 22 },
          { name: "linear estimate", type: "line", data: d.linear_bn, lineStyle: { color: COLORS.accent, type: "dashed" }, itemStyle: { color: COLORS.accent }, symbolSize: 4 }
        ]
      }, true);
    }).catch(function (e) { showChartError(node, "Could not load vanna scenarios: " + e.message); });
  }

  /* ------------------------------------------------------------------ term structure */
  function renderTerm() {
    var node = el("chart-term");
    if (!node) return;
    fetchJSON("/api/series/term/" + encodeURIComponent(node.dataset.symbol)).then(function (d) {
      var chart = getChart(node);
      if (!chart) return;
      var marks = [];
      if (d.vix) marks.push({ name: "VIX " + d.vix.toFixed(2), yAxis: d.vix, lineStyle: { color: COLORS.muted, type: "dashdot" } });
      chart.setOption({
        ...baseOption(),
        xAxis: { type: "category", data: d.dte, name: "Days to expiry", nameLocation: "middle", nameGap: 28, nameTextStyle: { color: COLORS.muted }, axisLabel: { color: COLORS.muted }, axisLine: { lineStyle: { color: COLORS.grid } } },
        yAxis: { type: "value", name: "ATM IV %", scale: true, nameTextStyle: { color: COLORS.muted }, axisLabel: { color: COLORS.muted }, splitLine: { lineStyle: { color: COLORS.grid, opacity: 0.35 } } },
        series: [{
          type: "line", data: d.iv_pct, smooth: true, symbolSize: 5,
          lineStyle: { color: COLORS.accent, width: 2 }, itemStyle: { color: COLORS.accent },
          areaStyle: { color: "rgba(77,163,255,0.12)" },
          markLine: { symbol: "none", silent: true, label: { color: COLORS.muted, fontSize: 10 }, data: marks }
        }]
      }, true);
    }).catch(function (e) { showChartError(node, "Could not load term structure: " + e.message); });
  }

  /* ------------------------------------------------------------------ history */
  function renderHistory() {
    var node = el("chart-history");
    if (!node) return;
    var symbol = node.dataset.symbol;
    var limit = node.dataset.limit || 200;
    fetchJSON("/api/series/history/" + encodeURIComponent(symbol) + "?limit=" + limit).then(function (d) {
      var chart = getChart(node);
      if (!chart) return;
      var labels = d.as_of.map(function (t) { return (t || "").slice(0, 16).replace("T", " "); });
      chart.setOption({
        ...baseOption(),
        legend: { data: ["spot", "zero gamma", "call wall", "put wall", "net GEX"], textStyle: { color: COLORS.muted }, top: 0 },
        grid: { left: 62, right: 62, top: 34, bottom: 60 },
        xAxis: { type: "category", data: labels, axisLabel: { color: COLORS.muted, rotate: 35 }, axisLine: { lineStyle: { color: COLORS.grid } } },
        yAxis: [
          { type: "value", name: "level", scale: true, nameTextStyle: { color: COLORS.muted }, axisLabel: { color: COLORS.muted }, splitLine: { lineStyle: { color: COLORS.grid, opacity: 0.35 } } },
          { type: "value", name: "GEX $bn", nameTextStyle: { color: COLORS.muted }, axisLabel: { color: COLORS.muted }, splitLine: { show: false } }
        ],
        dataZoom: [{ type: "inside" }, { type: "slider", bottom: 8, height: 16, borderColor: COLORS.grid, textStyle: { color: COLORS.muted } }],
        series: [
          { name: "spot", type: "line", data: d.spot, smooth: true, symbol: "none", lineStyle: { color: COLORS.accent, width: 2 } },
          { name: "zero gamma", type: "line", data: d.zero_gamma, symbol: "none", lineStyle: { color: COLORS.fg, type: "dashed", width: 1.3 } },
          { name: "call wall", type: "line", data: d.call_wall, symbol: "none", step: "end", lineStyle: { color: COLORS.pos, type: "dotted" } },
          { name: "put wall", type: "line", data: d.put_wall, symbol: "none", step: "end", lineStyle: { color: COLORS.neg, type: "dotted" } },
          { name: "net GEX", type: "bar", yAxisIndex: 1, data: d.net_gex_bn, itemStyle: { color: function (p) { return (p.value >= 0 ? COLORS.pos : COLORS.neg) + "55"; } } }
        ]
      }, true);
    }).catch(function (e) { showChartError(node, "Could not load history: " + e.message); });
  }

  /* ------------------------------------------------------------------ payoff diagrams */
  function renderPayoffs() {
    document.querySelectorAll(".payoff").forEach(function (node) {
      if (node.dataset.rendered === "1") return;
      var q = "?dte=" + node.dataset.dte + "&width=" + node.dataset.width + "&min_oi=" + node.dataset.minoi + "&min_dte=" + (node.dataset.mindte || 7);
      var url = "/api/series/payoff/" + encodeURIComponent(node.dataset.symbol) + "/" +
        encodeURIComponent(node.dataset.archetype) + q;

      fetchJSON(url).then(function (d) {
        node.dataset.rendered = "1";
        var chart = getChart(node);
        if (!chart) return;
        var marks = (d.levels || []).map(function (lv) {
          return { name: lv.name, xAxis: lv.value, lineStyle: { color: lv.color, type: lv.name === "spot" ? "solid" : "dashed", width: 1 } };
        });
        (d.breakevens || []).forEach(function (b) {
          marks.push({ name: "BE", xAxis: b, lineStyle: { color: COLORS.fg, type: "dotted", width: 1 } });
        });
        chart.setOption({
          ...baseOption(),
          grid: { left: 62, right: 24, top: 20, bottom: 38 },
          tooltip: {
            trigger: "axis", backgroundColor: "#151922", borderColor: COLORS.grid,
            textStyle: { color: COLORS.fg, fontSize: 12 },
            formatter: function (p) {
              return "<strong>" + Number(p[0].axisValue).toLocaleString() + "</strong><br>P&L $" +
                Number(p[0].value).toLocaleString(undefined, { maximumFractionDigits: 0 });
            }
          },
          xAxis: { type: "category", data: d.spots, axisLabel: { color: COLORS.muted }, axisLine: { lineStyle: { color: COLORS.grid } } },
          yAxis: { type: "value", name: "P&L $", nameTextStyle: { color: COLORS.muted }, axisLabel: { color: COLORS.muted }, splitLine: { lineStyle: { color: COLORS.grid, opacity: 0.35 } } },
          visualMap: {
            show: false, dimension: 1, seriesIndex: 0,
            pieces: [
              { lte: 0, color: COLORS.neg },
              { gt: 0, color: COLORS.pos }
            ]
          },
          series: [{
            type: "line", data: d.pnl, smooth: false, symbol: "none",
            lineStyle: { width: 2 },
            areaStyle: { opacity: 0.15 },
            markLine: { symbol: "none", silent: true, label: { color: COLORS.muted, fontSize: 9, formatter: function (p) { return p.name; } }, data: marks }
          }]
        }, true);
      }).catch(function (e) { showChartError(node, "Payoff unavailable: " + e.message); });
    });
  }

  /* ------------------------------------------------------------------ expiry filter */
  function loadExpiries() {
    var select = el("expiry-filter");
    var node = el("chart-exposure");
    if (!select || !node) return;
    fetchJSON("/api/expiries/" + encodeURIComponent(node.dataset.symbol)).then(function (d) {
      (d.expiries || []).forEach(function (e) {
        var opt = document.createElement("option");
        opt.value = e.date;
        opt.textContent = e.label + " (" + e.dte + "d)";
        select.appendChild(opt);
      });
    }).catch(function () { /* the filter is a convenience; the chart works without it */ });
  }

  /* ------------------------------------------------------------------ live updates */
  function connectEvents() {
    if (typeof EventSource === "undefined") return;
    var dot = el("live-dot");
    var source = new EventSource("/events");

    source.addEventListener("connected", function () {
      if (dot) { dot.classList.add("live"); dot.classList.remove("stale"); dot.title = "Live"; }
    });

    source.addEventListener("snapshot", function (ev) {
      var payload = {};
      try { payload = JSON.parse(ev.data); } catch (e) { /* ignore malformed frame */ }
      // Declarative refresh: templates opt in with hx-trigger="df:snapshot from:body".
      document.body.dispatchEvent(new CustomEvent("df:snapshot", { detail: payload }));
      refreshCharts();
    });

    source.onerror = function () {
      if (dot) { dot.classList.remove("live"); dot.classList.add("stale"); dot.title = "Reconnecting"; }
      // EventSource reconnects on its own; no manual retry loop needed.
    };
  }

  function refreshCharts() {
    renderExposure();
    renderCharm();
    renderVanna();
    renderTerm();
  }

  /* ------------------------------------------------------------------ wiring */
  function wireControls() {
    document.querySelectorAll(".seg[data-metric]").forEach(function (button) {
      button.addEventListener("click", function () {
        document.querySelectorAll(".seg[data-metric]").forEach(function (b) { b.classList.remove("on"); });
        button.classList.add("on");
        var node = el("chart-exposure");
        if (node) { node.dataset.metric = button.dataset.metric; renderExposure(); }
      });
    });

    var range = el("window-range");
    if (range) {
      range.addEventListener("input", function () {
        var out = el("window-out");
        if (out) out.textContent = range.value + "%";
      });
      range.addEventListener("change", renderExposure);
    }

    var expiry = el("expiry-filter");
    if (expiry) expiry.addEventListener("change", renderExposure);
  }

  function init() {
    if (typeof echarts === "undefined") {
      document.querySelectorAll(".chart, .payoff").forEach(function (n) {
        showChartError(n, "Charts unavailable — run <code>dealerflow vendor-assets</code> to download the front-end libraries.");
      });
    } else {
      renderExposure();
      renderCharm();
      renderVanna();
      renderTerm();
      renderHistory();
      renderPayoffs();
      loadExpiries();
    }
    wireControls();
    connectEvents();
  }

  // Re-render payoffs after HTMX swaps in a new candidate list.
  document.body.addEventListener("htmx:afterSwap", function () {
    if (typeof echarts !== "undefined") renderPayoffs();
  });

  // Auto-dismiss toasts.
  document.body.addEventListener("htmx:afterSwap", function (e) {
    if (e.target && e.target.id === "toast") {
      setTimeout(function () { e.target.innerHTML = ""; }, 6000);
    }
  });

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
