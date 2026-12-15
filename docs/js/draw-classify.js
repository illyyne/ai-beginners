/**
 * draw-classify.js — Cookie Classifier
 * Step-by-step guided ML demo for kids: separate good cookies from bad
 * using temperature (x) and baking time (y).
 * Pure vanilla JS, no dependencies. All UI text in French; code in English.
 */
(function () {
  "use strict";

  // ── DOM references ──────────────────────────────────────────────────
  var canvas = document.getElementById("draw-canvas");
  var ctx = canvas.getContext("2d");
  var W = canvas.width;   // 650
  var H = canvas.height;  // 520

  var stepsBar = document.getElementById("draw-steps");
  var explanationCard = document.getElementById("draw-explanation");
  var milestoneCard = document.getElementById("draw-milestone");

  var panelPlace = document.getElementById("draw-panel-place");
  var panelBoundary = document.getElementById("draw-panel-boundary");
  var panelTest = document.getElementById("draw-panel-test");

  var btnClassA = document.getElementById("draw-classA");
  var btnClassB = document.getElementById("draw-classB");
  var btnClear = document.getElementById("draw-clear");
  var nextDiv = document.getElementById("draw-next1");

  // Boundary type
  var boundaryTypeSelect = document.getElementById("draw-boundary-type");
  var paramsLinear = document.getElementById("draw-params-linear");
  var paramsRect = document.getElementById("draw-params-rect");
  var paramsEllipse = document.getElementById("draw-params-ellipse");

  // Linear params
  var slopeInput = document.getElementById("draw-slope");
  var slopeVal = document.getElementById("draw-slope-val");
  var interceptInput = document.getElementById("draw-intercept");
  var interceptVal = document.getElementById("draw-intercept-val");

  // Rect params
  var rectX1 = document.getElementById("draw-rect-x1");
  var rectX1Val = document.getElementById("draw-rect-x1-val");
  var rectX2 = document.getElementById("draw-rect-x2");
  var rectX2Val = document.getElementById("draw-rect-x2-val");
  var rectY1 = document.getElementById("draw-rect-y1");
  var rectY1Val = document.getElementById("draw-rect-y1-val");
  var rectY2 = document.getElementById("draw-rect-y2");
  var rectY2Val = document.getElementById("draw-rect-y2-val");

  // Ellipse params
  var ellCx = document.getElementById("draw-ell-cx");
  var ellCxVal = document.getElementById("draw-ell-cx-val");
  var ellCy = document.getElementById("draw-ell-cy");
  var ellCyVal = document.getElementById("draw-ell-cy-val");
  var ellW = document.getElementById("draw-ell-w");
  var ellWVal = document.getElementById("draw-ell-w-val");
  var ellH = document.getElementById("draw-ell-h");
  var ellHVal = document.getElementById("draw-ell-h-val");
  var ellRot = document.getElementById("draw-ell-rot");
  var ellRotVal = document.getElementById("draw-ell-rot-val");

  // Perf display
  var countSpan = document.getElementById("draw-count");
  var accuracySpan = document.getElementById("draw-accuracy");

  // Test
  var trainAccSpan = document.getElementById("draw-train-acc");
  var testAccSpan = document.getElementById("draw-test-acc");

  // Overfitting indicator
  var overfitDiv = document.getElementById("draw-overfit");
  var overfitIcon = document.getElementById("draw-overfit-icon");
  var overfitLabel = document.getElementById("draw-overfit-label");
  var overfitFill = document.getElementById("draw-overfit-fill");
  var overfitHint = document.getElementById("draw-overfit-hint");

  // ── Data-space constants ────────────────────────────────────────────
  var TEMP_MIN = 100, TEMP_MAX = 260;  // °C
  var TIME_MIN = 5,   TIME_MAX = 35;   // min

  // Plot area within canvas (margins for axes)
  var MARGIN = { left: 55, right: 20, top: 20, bottom: 45 };
  var PW = W - MARGIN.left - MARGIN.right;   // plot width
  var PH = H - MARGIN.top - MARGIN.bottom;   // plot height

  // ── State ───────────────────────────────────────────────────────────
  var trainPoints = [];        // {temp, time, cls: 0|1}
  var testPoints = [];         // {temp, time, cls: 0|1, predicted: 0|1}
  var currentClass = 0;        // 0 = good, 1 = bad
  var currentStep = 1;
  var boundaryType = "linear"; // "linear" | "rect" | "ellipse"
  var testVisible = false;
  var isCookieTheme = true;    // false for generic datasets (moons, xor, etc.)

  // Milestone tracking
  var milestoneTimer = null;
  var firstPointShown = false;
  var enoughPointsShown = false;
  var perfectShown = false;
  var testGeneratedShown = false;

  // Colors
  var GOOD_COLOR = "#22c55e";   // green for good cookies
  var BAD_COLOR = "#ef4444";    // red for bad cookies
  var GOOD_REGION = [34, 197, 94, 0.20];
  var BAD_REGION = [239, 68, 68, 0.20];

  var GRID_RES = 4;

  // ── Coordinate mapping (data ↔ canvas) ──────────────────────────────

  function tempToX(temp) {
    return MARGIN.left + (temp - TEMP_MIN) / (TEMP_MAX - TEMP_MIN) * PW;
  }
  function timeToY(time) {
    return MARGIN.top + PH - (time - TIME_MIN) / (TIME_MAX - TIME_MIN) * PH;
  }
  function xToTemp(x) {
    return (x - MARGIN.left) / PW * (TEMP_MAX - TEMP_MIN) + TEMP_MIN;
  }
  function yToTime(y) {
    return (MARGIN.top + PH - y) / PH * (TIME_MAX - TIME_MIN) + TIME_MIN;
  }

  // ── Step explanations ───────────────────────────────────────────────
  var STEP_INFO = {
    1: {
      icon: "🍪",
      title: "Etape 1 : Les cookies",
      text: "Tu travailles dans une boulangerie ! Pour chaque cookie, tu connais la <strong>temperature du four</strong> et le <strong>temps de cuisson</strong>. Certains cookies sont reussis (verts), d'autres sont rates (rouges). Charge l'exemple ou place tes propres cookies sur le graphique !",
      hint: "Clique sur le graphique pour ajouter des cookies, ou charge l'exemple tout pret."
    },
    2: {
      icon: "✏️",
      title: "Etape 2 : Separe les classes",
      text: "Essaie de separer les deux classes <strong>a la main</strong> ! Choisis une frontiere : <strong>ligne</strong>, <strong>rectangle</strong> ou <strong>ellipse</strong>, puis ajuste les curseurs pour trouver la meilleure separation possible.",
      hint: "Quelle forme fonctionne le mieux ? Essaie les trois ! On verra ensuite comment l'IA fait dans le Demo 2."
    },
    3: {
      icon: "🧪",
      title: "Etape 3 : Teste ton modele !",
      text: "On va separer tes donnees en <strong>70% entrainement</strong> (ronds transparents) et <strong>30% test</strong> (losanges). La frontiere a ete ajustee sur l'entrainement — est-ce qu'elle marche aussi bien sur les donnees de test ? Compare les deux scores !",
      hint: "En IA, on appelle ca le « surapprentissage » (overfitting) quand le modele marche bien sur les donnees connues mais pas sur les nouvelles ! Clique plusieurs fois pour re-melanger."
    }
  };

  // ── Utility helpers ─────────────────────────────────────────────────

  function gaussRandom() {
    var u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
  }

  function clamp(val, lo, hi) {
    return Math.max(lo, Math.min(hi, val));
  }

  // ── Preset datasets ─────────────────────────────────────────────────

  // ── Cookies ──
  // Easy: 100 pts, good cookies in a clean rectangular sweet spot.
  //   Line nearly works; rect/ellipse perfect. Test error ~5-10%.
  function generateCookies() {
    var pts = [];
    // 50 good: tight rectangular sweet spot 158-202°C, 11-21 min
    for (var i = 0; i < 50; i++) {
      pts.push({
        temp: clamp(180 + gaussRandom() * 11, 158, 202),
        time: clamp(16 + gaussRandom() * 2.5, 11, 21),
        cls: 0
      });
    }
    // 45 bad: clearly outside the sweet spot
    var badZones = [
      { tMin: 210, tMax: 250, mMin: 22, mMax: 33 },
      { tMin: 108, tMax: 152, mMin: 7, mMax: 14 },
      { tMin: 215, tMax: 255, mMin: 6, mMax: 13 },
      { tMin: 108, tMax: 150, mMin: 22, mMax: 33 }
    ];
    for (var z = 0; z < badZones.length; z++) {
      var zone = badZones[z];
      for (var j = 0; j < 11; j++) {
        pts.push({
          temp: zone.tMin + Math.random() * (zone.tMax - zone.tMin),
          time: zone.mMin + Math.random() * (zone.mMax - zone.mMin),
          cls: 1
        });
      }
    }
    // 5-6 noise: bad cookies just inside or good cookies just outside
    for (var k = 0; k < 3; k++) {
      pts.push({ temp: 155 + Math.random() * 5, time: 14 + Math.random() * 4, cls: 1 });
      pts.push({ temp: 203 + Math.random() * 5, time: 14 + Math.random() * 4, cls: 0 });
    }
    return pts;
  }

  // Hard: 500 pts, blurry boundaries, non-linear shape,
  //   line never works, test error ~5-30%.
  function generateCookiesHard() {
    var pts = [];
    // 220 good: wider spread, slightly L-shaped sweet spot
    for (var i = 0; i < 140; i++) {
      pts.push({
        temp: clamp(178 + gaussRandom() * 14, 150, 210),
        time: clamp(16 + gaussRandom() * 3, 10, 22),
        cls: 0
      });
    }
    // secondary good cluster (lower temp, longer time)
    for (var i2 = 0; i2 < 80; i2++) {
      pts.push({
        temp: clamp(155 + gaussRandom() * 8, 140, 172),
        time: clamp(20 + gaussRandom() * 2, 17, 25),
        cls: 0
      });
    }
    // 230 bad: scattered around + significant overlap
    var badZones = [
      { tMin: 215, tMax: 255, mMin: 22, mMax: 34 },
      { tMin: 105, tMax: 148, mMin: 6, mMax: 15 },
      { tMin: 220, tMax: 255, mMin: 6, mMax: 14 },
      { tMin: 105, tMax: 140, mMin: 24, mMax: 34 }
    ];
    for (var z = 0; z < badZones.length; z++) {
      var zone = badZones[z];
      for (var j = 0; j < 40; j++) {
        pts.push({
          temp: zone.tMin + Math.random() * (zone.tMax - zone.tMin),
          time: zone.mMin + Math.random() * (zone.mMax - zone.mMin),
          cls: 1
        });
      }
    }
    // 70 overlap noise
    for (var n1 = 0; n1 < 25; n1++) {
      pts.push({ temp: clamp(150 + gaussRandom() * 15, TEMP_MIN, TEMP_MAX), time: clamp(15 + gaussRandom() * 3, TIME_MIN, TIME_MAX), cls: 1 });
    }
    for (var n2 = 0; n2 < 25; n2++) {
      pts.push({ temp: clamp(200 + gaussRandom() * 12, TEMP_MIN, TEMP_MAX), time: clamp(16 + gaussRandom() * 3, TIME_MIN, TIME_MAX), cls: 1 });
    }
    for (var n3 = 0; n3 < 20; n3++) {
      pts.push({ temp: clamp(210 + gaussRandom() * 10, TEMP_MIN, TEMP_MAX), time: clamp(18 + gaussRandom() * 2, TIME_MIN, TIME_MAX), cls: 0 });
    }
    return pts;
  }

  function shuffleArray(arr) {
    for (var i = arr.length - 1; i > 0; i--) {
      var j = Math.floor(Math.random() * (i + 1));
      var tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
    }
    return arr;
  }

  var allPoints = [];

  function splitTrainTest() {
    var shuffled = shuffleArray(allPoints.slice());
    var splitIdx = Math.round(shuffled.length * 0.7);
    trainPoints = shuffled.slice(0, splitIdx);
    testPoints = shuffled.slice(splitIdx);
  }

  function updateOverfitIndicator(trainAcc, testAcc) {
    if (!overfitDiv) return;
    overfitDiv.style.display = '';
    var diff = Math.abs(trainAcc - testAcc) * 100;
    var fillPct = Math.min(100, diff / 30 * 100);
    overfitFill.style.width = fillPct + '%';

    overfitDiv.className = 'overfit-indicator';
    if (diff <= 5) {
      overfitDiv.classList.add('level-good');
      overfitFill.style.background = '#22c55e';
      overfitIcon.textContent = '✅';
      overfitLabel.textContent = 'Generalisation excellente !';
      overfitHint.textContent = 'L\'ecart train/test est tres faible (' + diff.toFixed(0) + '%). Ton modele fonctionne bien sur de nouvelles donnees.';
    } else if (diff <= 15) {
      overfitDiv.classList.add('level-ok');
      overfitFill.style.background = '#f59e0b';
      overfitIcon.textContent = '⚠️';
      overfitLabel.textContent = 'Ecart acceptable';
      overfitHint.textContent = 'L\'ecart est de ' + diff.toFixed(0) + '%. C\'est normal, mais essaie d\'ameliorer ta frontiere !';
    } else {
      overfitDiv.classList.add('level-bad');
      overfitFill.style.background = '#ef4444';
      overfitIcon.textContent = '🚨';
      overfitLabel.textContent = 'Surapprentissage !';
      overfitHint.textContent = 'Ecart de ' + diff.toFixed(0) + '% ! Ton modele a memorise les donnees au lieu d\'apprendre la regle generale.';
    }
  }

  function runSplit() {
    if (allPoints.length < 4) {
      showMilestone("Pas assez de points pour separer en train/test !", "info");
      return;
    }
    splitTrainTest();
    testVisible = true;

    var trainAcc = computeAccuracy(trainPoints);
    var testAcc = computeAccuracy(testPoints);

    trainAccSpan.textContent = trainAcc >= 0 ? (trainAcc * 100).toFixed(1) + " %" : "—";
    testAccSpan.textContent = testAcc >= 0 ? (testAcc * 100).toFixed(1) + " %" : "—";

    if (testAcc >= 0) {
      if (testAcc >= 0.85) {
        testAccSpan.style.color = "#22c55e";
      } else if (testAcc >= 0.65) {
        testAccSpan.style.color = "#f59e0b";
      } else {
        testAccSpan.style.color = "#ef4444";
      }
    }

    var diff = Math.abs((trainAcc - testAcc) * 100);
    var nTrain = trainPoints.length;
    var nTest = testPoints.length;
    if (diff > 15) {
      showMilestone("70% train (" + nTrain + ") / 30% test (" + nTest + ") — grosse difference ! Surapprentissage ?", "wow");
    } else if (testAcc >= 0.85) {
      showMilestone("70% train (" + nTrain + ") / 30% test (" + nTest + ") — ton modele generalise bien !", "success");
    } else {
      showMilestone("70% train (" + nTrain + ") / 30% test (" + nTest + ") — compare les scores !", "info");
    }

    updateOverfitIndicator(trainAcc, testAcc);
    redraw();
  }

  // ── Moons ──
  function generateMoons() {
    var pts = [];
    var n = 50;
    for (var i = 0; i < n; i++) {
      var angle = Math.PI * i / n;
      pts.push({
        temp: clamp(180 + Math.cos(angle) * 55 + gaussRandom() * 2.5, TEMP_MIN, TEMP_MAX),
        time: clamp(23 + Math.sin(angle) * 8 + gaussRandom() * 0.4, TIME_MIN, TIME_MAX),
        cls: 0
      });
    }
    for (var j = 0; j < n; j++) {
      var angle2 = Math.PI * j / n;
      pts.push({
        temp: clamp(180 - Math.cos(angle2) * 55 + 30 + gaussRandom() * 2.5, TEMP_MIN, TEMP_MAX),
        time: clamp(17 - Math.sin(angle2) * 8 + gaussRandom() * 0.4, TIME_MIN, TIME_MAX),
        cls: 1
      });
    }
    return pts;
  }

  function generateMoonsHard() {
    var pts = [];
    var n = 250;
    for (var i = 0; i < n; i++) {
      var angle = Math.PI * i / n;
      pts.push({
        temp: clamp(180 + Math.cos(angle) * 50 + gaussRandom() * 5, TEMP_MIN, TEMP_MAX),
        time: clamp(21 + Math.sin(angle) * 7 + gaussRandom() * 0.8, TIME_MIN, TIME_MAX),
        cls: 0
      });
    }
    for (var j = 0; j < n; j++) {
      var angle2 = Math.PI * j / n;
      pts.push({
        temp: clamp(180 - Math.cos(angle2) * 50 + 18 + gaussRandom() * 5, TEMP_MIN, TEMP_MAX),
        time: clamp(19 - Math.sin(angle2) * 7 + gaussRandom() * 0.8, TIME_MIN, TIME_MAX),
        cls: 1
      });
    }
    return pts;
  }

  // ── XOR ──
  function generateXOR() {
    var pts = [];
    for (var i = 0; i < 50; i++) {
      pts.push({
        temp: clamp(180 + gaussRandom() * 12, 155, 205),
        time: clamp(20 + gaussRandom() * 2.5, 14, 26),
        cls: 0
      });
    }
    var corners = [
      { temp: 130, time: 10 }, { temp: 230, time: 10 },
      { temp: 130, time: 30 }, { temp: 230, time: 30 }
    ];
    for (var c = 0; c < corners.length; c++) {
      for (var j = 0; j < 12; j++) {
        pts.push({
          temp: clamp(corners[c].temp + gaussRandom() * 6, TEMP_MIN, TEMP_MAX),
          time: clamp(corners[c].time + gaussRandom() * 1.2, TIME_MIN, TIME_MAX),
          cls: 1
        });
      }
    }
    pts.push({ temp: 165 + Math.random() * 5, time: 18 + Math.random() * 2, cls: 1 });
    pts.push({ temp: 200 + Math.random() * 5, time: 18 + Math.random() * 2, cls: 1 });
    return pts;
  }

  function generateXORHard() {
    var pts = [];
    var clusters = [
      { temp: 145, time: 12, cls: 0 },
      { temp: 215, time: 28, cls: 0 },
      { temp: 145, time: 28, cls: 1 },
      { temp: 215, time: 12, cls: 1 }
    ];
    for (var c = 0; c < clusters.length; c++) {
      for (var i = 0; i < 110; i++) {
        pts.push({
          temp: clamp(clusters[c].temp + gaussRandom() * 8, TEMP_MIN, TEMP_MAX),
          time: clamp(clusters[c].time + gaussRandom() * 1.6, TIME_MIN, TIME_MAX),
          cls: clusters[c].cls
        });
      }
    }
    // 60 overlap noise across the center
    for (var n1 = 0; n1 < 30; n1++) {
      pts.push({ temp: clamp(180 + gaussRandom() * 15, TEMP_MIN, TEMP_MAX), time: clamp(20 + gaussRandom() * 3, TIME_MIN, TIME_MAX), cls: n1 % 2 });
    }
    for (var n2 = 0; n2 < 30; n2++) {
      pts.push({ temp: clamp(180 + gaussRandom() * 25, TEMP_MIN, TEMP_MAX), time: clamp(20 + gaussRandom() * 5, TIME_MIN, TIME_MAX), cls: n2 % 2 });
    }
    return pts;
  }

  // ── Circles ──
  function generateCircles() {
    var pts = [];
    for (var i = 0; i < 50; i++) {
      var angle = Math.random() * 2 * Math.PI;
      var r = Math.abs(gaussRandom()) * 13;
      pts.push({
        temp: clamp(180 + Math.cos(angle) * r, TEMP_MIN, TEMP_MAX),
        time: clamp(20 + Math.sin(angle) * r * 0.22, TIME_MIN, TIME_MAX),
        cls: 0
      });
    }
    for (var j = 0; j < 50; j++) {
      var angle2 = Math.random() * 2 * Math.PI;
      var r2 = 42 + gaussRandom() * 3;
      pts.push({
        temp: clamp(180 + Math.cos(angle2) * r2, TEMP_MIN, TEMP_MAX),
        time: clamp(20 + Math.sin(angle2) * r2 * 0.22, TIME_MIN, TIME_MAX),
        cls: 1
      });
    }
    return pts;
  }

  function generateCirclesHard() {
    var pts = [];
    for (var i = 0; i < 250; i++) {
      var angle = Math.random() * 2 * Math.PI;
      var r = Math.abs(gaussRandom()) * 20;
      pts.push({
        temp: clamp(180 + Math.cos(angle) * r, TEMP_MIN, TEMP_MAX),
        time: clamp(20 + Math.sin(angle) * r * 0.22, TIME_MIN, TIME_MAX),
        cls: 0
      });
    }
    for (var j = 0; j < 250; j++) {
      var angle2 = Math.random() * 2 * Math.PI;
      var r2 = 30 + gaussRandom() * 5;
      pts.push({
        temp: clamp(180 + Math.cos(angle2) * r2, TEMP_MIN, TEMP_MAX),
        time: clamp(20 + Math.sin(angle2) * r2 * 0.22, TIME_MIN, TIME_MAX),
        cls: 1
      });
    }
    return pts;
  }

  // ── Spiral ──
  function generateSpiral() {
    var pts = [];
    var n = 50;
    for (var i = 0; i < n; i++) {
      var t = i / n * 1.3 * Math.PI;
      var r = 8 + t * 9;
      pts.push({
        temp: clamp(180 + Math.cos(t) * r + gaussRandom() * 2, TEMP_MIN, TEMP_MAX),
        time: clamp(20 + Math.sin(t) * r * 0.18 + gaussRandom() * 0.3, TIME_MIN, TIME_MAX),
        cls: 0
      });
      pts.push({
        temp: clamp(180 + Math.cos(t + Math.PI) * r + gaussRandom() * 2, TEMP_MIN, TEMP_MAX),
        time: clamp(20 + Math.sin(t + Math.PI) * r * 0.18 + gaussRandom() * 0.3, TIME_MIN, TIME_MAX),
        cls: 1
      });
    }
    return pts;
  }

  function generateSpiralHard() {
    var pts = [];
    var n = 250;
    for (var i = 0; i < n; i++) {
      var t = i / n * 3.5 * Math.PI;
      var r = 6 + t * 5;
      pts.push({
        temp: clamp(180 + Math.cos(t) * r + gaussRandom() * 3, TEMP_MIN, TEMP_MAX),
        time: clamp(20 + Math.sin(t) * r * 0.18 + gaussRandom() * 0.5, TIME_MIN, TIME_MAX),
        cls: 0
      });
      pts.push({
        temp: clamp(180 + Math.cos(t + Math.PI) * r + gaussRandom() * 3, TEMP_MIN, TEMP_MAX),
        time: clamp(20 + Math.sin(t + Math.PI) * r * 0.18 + gaussRandom() * 0.5, TIME_MIN, TIME_MAX),
        cls: 1
      });
    }
    return pts;
  }

  var PRESETS = {
    cookies: generateCookies,
    "cookies-hard": generateCookiesHard,
    moons: generateMoons,
    "moons-hard": generateMoonsHard,
    xor: generateXOR,
    "xor-hard": generateXORHard,
    circles: generateCircles,
    "circles-hard": generateCirclesHard,
    spiral: generateSpiral,
    "spiral-hard": generateSpiralHard
  };

  // ── Classifiers ─────────────────────────────────────────────────────

  function classifyLinear(temp, time) {
    var slope = parseFloat(slopeInput.value);
    var mid = parseFloat(interceptInput.value);
    var lineTime = slope * (temp - 180) + mid;
    return time >= lineTime ? 0 : 1;
  }

  function classifyRect(temp, time) {
    var x1 = parseFloat(rectX1.value);
    var x2 = parseFloat(rectX2.value);
    var y1 = parseFloat(rectY1.value);
    var y2 = parseFloat(rectY2.value);
    if (x1 > x2) { var tmp = x1; x1 = x2; x2 = tmp; }
    if (y1 > y2) { var tmp2 = y1; y1 = y2; y2 = tmp2; }
    return (temp >= x1 && temp <= x2 && time >= y1 && time <= y2) ? 0 : 1;
  }

  function classifyEllipse(temp, time) {
    var cx = parseFloat(ellCx.value);
    var cy = parseFloat(ellCy.value);
    var w = parseFloat(ellW.value) / 2;
    var h = parseFloat(ellH.value) / 2;
    var rot = parseFloat(ellRot.value) * Math.PI / 180;
    if (w < 1) w = 1;
    if (h < 0.5) h = 0.5;
    var cosR = Math.cos(-rot);
    var sinR = Math.sin(-rot);
    var dtRaw = (temp - cx) / (TEMP_MAX - TEMP_MIN);
    var dmRaw = (time - cy) / (TIME_MAX - TIME_MIN);
    var dtRot = dtRaw * cosR - dmRaw * sinR;
    var dmRot = dtRaw * sinR + dmRaw * cosR;
    var normW = w / (TEMP_MAX - TEMP_MIN);
    var normH = h / (TIME_MAX - TIME_MIN);
    var ex = dtRot / normW;
    var ey = dmRot / normH;
    return (ex * ex + ey * ey <= 1) ? 0 : 1;
  }

  function classify(temp, time) {
    if (currentStep === 1) return -1;
    if (boundaryType === "linear") return classifyLinear(temp, time);
    if (boundaryType === "rect") return classifyRect(temp, time);
    if (boundaryType === "ellipse") return classifyEllipse(temp, time);
    return -1;
  }

  // ── Accuracy computation ────────────────────────────────────────────

  function computeAccuracy(pts) {
    if (pts.length === 0) return -1;
    var correct = 0;
    for (var i = 0; i < pts.length; i++) {
      if (classify(pts[i].temp, pts[i].time) === pts[i].cls) correct++;
    }
    return correct / pts.length;
  }

  // ── Rendering ───────────────────────────────────────────────────────

  function drawAxes() {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(MARGIN.left, MARGIN.top, PW, PH);

    // Grid
    ctx.strokeStyle = "#f0f0f0";
    ctx.lineWidth = 1;

    var xStep = 20;
    var xStart = 120;
    for (var t = xStart; t <= TEMP_MAX; t += xStep) {
      var x = tempToX(t);
      ctx.beginPath();
      ctx.moveTo(x, MARGIN.top);
      ctx.lineTo(x, MARGIN.top + PH);
      ctx.stroke();
    }
    var yStep = 5;
    var yStart = 10;
    for (var m = yStart; m <= TIME_MAX; m += yStep) {
      var y = timeToY(m);
      ctx.beginPath();
      ctx.moveTo(MARGIN.left, y);
      ctx.lineTo(MARGIN.left + PW, y);
      ctx.stroke();
    }

    // Axes lines
    ctx.strokeStyle = "#9ca3af";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(MARGIN.left, MARGIN.top + PH);
    ctx.lineTo(MARGIN.left + PW, MARGIN.top + PH);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(MARGIN.left, MARGIN.top);
    ctx.lineTo(MARGIN.left, MARGIN.top + PH);
    ctx.stroke();

    // Ticks
    ctx.fillStyle = "#6b7280";
    ctx.font = "11px sans-serif";
    ctx.textAlign = "center";

    for (var t2 = xStart; t2 <= TEMP_MAX; t2 += xStep) {
      var x2 = tempToX(t2);
      ctx.beginPath();
      ctx.moveTo(x2, MARGIN.top + PH);
      ctx.lineTo(x2, MARGIN.top + PH + 5);
      ctx.strokeStyle = "#9ca3af";
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillText(isCookieTheme ? t2 + "°" : String(t2), x2, MARGIN.top + PH + 18);
    }

    ctx.textAlign = "right";
    for (var m2 = yStart; m2 <= TIME_MAX; m2 += yStep) {
      var y2 = timeToY(m2);
      ctx.beginPath();
      ctx.moveTo(MARGIN.left - 5, y2);
      ctx.lineTo(MARGIN.left, y2);
      ctx.strokeStyle = "#9ca3af";
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillText(isCookieTheme ? m2 + " min" : String(m2), MARGIN.left - 8, y2 + 4);
    }

    // Axis labels
    ctx.fillStyle = "#374151";
    ctx.font = "bold 12px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(isCookieTheme ? "Temperature (°C)" : "X", MARGIN.left + PW / 2, H - 5);

    ctx.save();
    ctx.translate(14, MARGIN.top + PH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(isCookieTheme ? "Temps (min)" : "Y", 0, 0);
    ctx.restore();
  }

  function drawRegions() {
    if (currentStep === 1) return;

    var imgData = ctx.getImageData(MARGIN.left, MARGIN.top, PW, PH);
    var pixels = imgData.data;
    var res = GRID_RES;

    for (var py = 0; py < PH; py += res) {
      for (var px = 0; px < PW; px += res) {
        var temp = xToTemp(MARGIN.left + px + res / 2);
        var time = yToTime(MARGIN.top + py + res / 2);
        var cls = classify(temp, time);
        if (cls < 0) continue;

        var rgba = cls === 0 ? GOOD_REGION : BAD_REGION;
        var r = rgba[0], g = rgba[1], b = rgba[2], a = rgba[3];

        var endX = Math.min(px + res, PW);
        var endY = Math.min(py + res, PH);
        for (var cy = py; cy < endY; cy++) {
          for (var cx = px; cx < endX; cx++) {
            var idx = (cy * PW + cx) * 4;
            pixels[idx]     = Math.round(pixels[idx]     * (1 - a) + r * a * 255);
            pixels[idx + 1] = Math.round(pixels[idx + 1] * (1 - a) + g * a * 255);
            pixels[idx + 2] = Math.round(pixels[idx + 2] * (1 - a) + b * a * 255);
          }
        }
      }
    }

    ctx.putImageData(imgData, MARGIN.left, MARGIN.top);
  }

  function drawBoundaryShape() {
    if (currentStep === 1) return;

    ctx.save();
    ctx.beginPath();
    ctx.rect(MARGIN.left, MARGIN.top, PW, PH);
    ctx.clip();

    ctx.strokeStyle = "#667eea";
    ctx.lineWidth = 3;
    ctx.setLineDash([]);

    if (boundaryType === "linear") {
      var slope = parseFloat(slopeInput.value);
      var mid = parseFloat(interceptInput.value);
      var t1 = TEMP_MIN;
      var t2 = TEMP_MAX;
      var time1 = slope * (t1 - 180) + mid;
      var time2 = slope * (t2 - 180) + mid;
      ctx.beginPath();
      ctx.moveTo(tempToX(t1), timeToY(time1));
      ctx.lineTo(tempToX(t2), timeToY(time2));
      ctx.stroke();
    } else if (boundaryType === "rect") {
      var x1 = Math.min(parseFloat(rectX1.value), parseFloat(rectX2.value));
      var x2 = Math.max(parseFloat(rectX1.value), parseFloat(rectX2.value));
      var y1 = Math.min(parseFloat(rectY1.value), parseFloat(rectY2.value));
      var y2 = Math.max(parseFloat(rectY1.value), parseFloat(rectY2.value));
      var rx = tempToX(x1);
      var ry = timeToY(y2);
      var rw = tempToX(x2) - rx;
      var rh = timeToY(y1) - ry;
      ctx.strokeRect(rx, ry, rw, rh);
    } else if (boundaryType === "ellipse") {
      var cx = tempToX(parseFloat(ellCx.value));
      var cy = timeToY(parseFloat(ellCy.value));
      var rw2 = parseFloat(ellW.value) / 2;
      var rh2 = parseFloat(ellH.value) / 2;
      var rot = parseFloat(ellRot.value) * Math.PI / 180;
      var radiusX = rw2 / (TEMP_MAX - TEMP_MIN) * PW;
      var radiusY = rh2 / (TIME_MAX - TIME_MIN) * PH;
      ctx.beginPath();
      ctx.ellipse(cx, cy, radiusX, radiusY, -rot, 0, 2 * Math.PI);
      ctx.stroke();
    }

    ctx.restore();
  }

  function drawTrainPoints() {
    ctx.save();
    if (testVisible) ctx.globalAlpha = 0.18;
    for (var i = 0; i < trainPoints.length; i++) {
      var p = trainPoints[i];
      var x = tempToX(p.temp);
      var y = timeToY(p.time);
      ctx.beginPath();
      ctx.arc(x, y, testVisible ? 5 : 7, 0, 2 * Math.PI);
      ctx.fillStyle = p.cls === 0 ? GOOD_COLOR : BAD_COLOR;
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#ffffff";
      ctx.stroke();
    }
    ctx.restore();
  }

  function drawTestPoints() {
    if (!testVisible || testPoints.length === 0) return;

    for (var i = 0; i < testPoints.length; i++) {
      var p = testPoints[i];
      var x = tempToX(p.temp);
      var y = timeToY(p.time);
      var predicted = classify(p.temp, p.time);
      var isCorrect = predicted === p.cls;
      var size = 10;

      // Glow behind misclassified points
      if (!isCorrect) {
        ctx.save();
        ctx.shadowColor = "#ef4444";
        ctx.shadowBlur = 10;
        ctx.beginPath();
        ctx.moveTo(x, y - size);
        ctx.lineTo(x + size, y);
        ctx.lineTo(x, y + size);
        ctx.lineTo(x - size, y);
        ctx.closePath();
        ctx.fillStyle = "rgba(239, 68, 68, 0.3)";
        ctx.fill();
        ctx.restore();
      }

      // Draw diamond shape for test points
      ctx.beginPath();
      ctx.moveTo(x, y - size);
      ctx.lineTo(x + size, y);
      ctx.lineTo(x, y + size);
      ctx.lineTo(x - size, y);
      ctx.closePath();
      ctx.fillStyle = p.cls === 0 ? GOOD_COLOR : BAD_COLOR;
      ctx.fill();
      ctx.lineWidth = isCorrect ? 2.5 : 3;
      ctx.strokeStyle = isCorrect ? "#ffffff" : "#000000";
      ctx.stroke();

      // Draw checkmark on correct predictions
      if (isCorrect) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.moveTo(x - 3, y);
        ctx.lineTo(x - 1, y + 3);
        ctx.lineTo(x + 4, y - 3);
        ctx.stroke();
      }

      // Draw bold X on wrong predictions
      if (!isCorrect) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(x - 4, y - 4);
        ctx.lineTo(x + 4, y + 4);
        ctx.moveTo(x + 4, y - 4);
        ctx.lineTo(x - 4, y + 4);
        ctx.stroke();
      }
    }
  }

  function drawLegend() {
    var lx = MARGIN.left + PW - 160;
    var ly = MARGIN.top + 10;

    ctx.fillStyle = "rgba(255,255,255,0.9)";
    ctx.strokeStyle = "#e5e7eb";
    ctx.lineWidth = 1;
    ctx.beginPath();
    var lh = testVisible ? 88 : 55;
    if (ctx.roundRect) { ctx.roundRect(lx, ly, 155, lh, 8); }
    else { ctx.rect(lx, ly, 155, lh); }
    ctx.fill();
    ctx.stroke();

    ctx.font = "11px sans-serif";
    ctx.textAlign = "left";

    if (!testVisible) {
      // Normal legend
      ctx.beginPath();
      ctx.arc(lx + 14, ly + 16, 5, 0, 2 * Math.PI);
      ctx.fillStyle = GOOD_COLOR;
      ctx.fill();
      ctx.fillStyle = "#374151";
      ctx.fillText(isCookieTheme ? "Bon cookie" : "Classe A", lx + 24, ly + 20);

      ctx.beginPath();
      ctx.arc(lx + 14, ly + 36, 5, 0, 2 * Math.PI);
      ctx.fillStyle = BAD_COLOR;
      ctx.fill();
      ctx.fillStyle = "#374151";
      ctx.fillText(isCookieTheme ? "Cookie rate" : "Classe B", lx + 24, ly + 40);
    } else {
      // Train (faded)
      ctx.save();
      ctx.globalAlpha = 0.2;
      ctx.beginPath();
      ctx.arc(lx + 14, ly + 16, 4, 0, 2 * Math.PI);
      ctx.fillStyle = "#9ca3af";
      ctx.fill();
      ctx.restore();
      ctx.fillStyle = "#9ca3af";
      ctx.fillText("Train 70%", lx + 24, ly + 20);

      // Test correct (diamond + checkmark)
      var dx = lx + 14, dy = ly + 38;
      ctx.beginPath();
      ctx.moveTo(dx, dy - 6);
      ctx.lineTo(dx + 6, dy);
      ctx.lineTo(dx, dy + 6);
      ctx.lineTo(dx - 6, dy);
      ctx.closePath();
      ctx.fillStyle = GOOD_COLOR;
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(dx - 2, dy);
      ctx.lineTo(dx, dy + 2);
      ctx.lineTo(dx + 3, dy - 2);
      ctx.stroke();
      ctx.fillStyle = "#374151";
      ctx.fillText("Test correct", lx + 24, ly + 42);

      // Test wrong (diamond + X)
      var dx2 = lx + 14, dy2 = ly + 58;
      ctx.beginPath();
      ctx.moveTo(dx2, dy2 - 6);
      ctx.lineTo(dx2 + 6, dy2);
      ctx.lineTo(dx2, dy2 + 6);
      ctx.lineTo(dx2 - 6, dy2);
      ctx.closePath();
      ctx.fillStyle = BAD_COLOR;
      ctx.fill();
      ctx.strokeStyle = "#000000";
      ctx.lineWidth = 2.5;
      ctx.stroke();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(dx2 - 3, dy2 - 3);
      ctx.lineTo(dx2 + 3, dy2 + 3);
      ctx.moveTo(dx2 + 3, dy2 - 3);
      ctx.lineTo(dx2 - 3, dy2 + 3);
      ctx.stroke();
      ctx.fillStyle = "#374151";
      ctx.fillText("Test erreur", lx + 24, ly + 62);

      // Count summary
      var nCorrect = 0, nWrong = 0;
      for (var ti = 0; ti < testPoints.length; ti++) {
        if (classify(testPoints[ti].temp, testPoints[ti].time) === testPoints[ti].cls) nCorrect++;
        else nWrong++;
      }
      ctx.font = "bold 10px sans-serif";
      ctx.fillStyle = "#22c55e";
      ctx.fillText(nCorrect + " ok", lx + 10, ly + 80);
      ctx.fillStyle = "#ef4444";
      ctx.fillText(nWrong + " err", lx + 60, ly + 80);
      ctx.fillStyle = "#6b7280";
      ctx.font = "10px sans-serif";
      ctx.fillText("/ " + testPoints.length, lx + 108, ly + 80);
    }
  }

  function drawAccuracyBadge() {
    if (currentStep < 2 || trainPoints.length === 0) return;
    var pts = testVisible ? testPoints : trainPoints;
    var label = testVisible ? 'Test' : 'Exactitude';
    var acc = computeAccuracy(pts);
    if (acc < 0) return;
    var pct = (acc * 100).toFixed(0);
    var color = acc >= 0.85 ? '#22c55e' : acc >= 0.65 ? '#f59e0b' : '#ef4444';
    var bx = MARGIN.left + 8, by = MARGIN.top + 8;
    var bw = 100, bh = 44;

    ctx.save();
    ctx.globalAlpha = 0.88;
    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(bx, by, bw, bh, 10);
    else ctx.rect(bx, by, bw, bh);
    ctx.fill();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    ctx.stroke();
    ctx.globalAlpha = 1;

    ctx.fillStyle = color;
    ctx.font = 'bold 22px -apple-system, BlinkMacSystemFont, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(pct + '%', bx + bw / 2, by + 28);
    ctx.font = '10px -apple-system, BlinkMacSystemFont, sans-serif';
    ctx.fillStyle = '#6b7280';
    ctx.fillText(label, bx + bw / 2, by + 41);
    ctx.restore();
  }

  function redraw() {
    ctx.clearRect(0, 0, W, H);
    drawAxes();
    drawRegions();
    drawBoundaryShape();
    drawTrainPoints();
    drawTestPoints();
    drawLegend();
    drawAccuracyBadge();
    updatePerf();
  }

  // ── Performance card ────────────────────────────────────────────────

  function updatePerf() {
    countSpan.textContent = trainPoints.length;
    if (currentStep >= 2 && trainPoints.length > 0) {
      var acc = computeAccuracy(trainPoints);
      accuracySpan.textContent = acc >= 0 ? (acc * 100).toFixed(1) + " %" : "—";
    } else {
      accuracySpan.textContent = "—";
    }
  }

  // ── Milestone display ───────────────────────────────────────────────

  function showMilestone(text, type) {
    if (milestoneTimer) clearTimeout(milestoneTimer);
    milestoneCard.textContent = text;
    milestoneCard.className = "milestone-card " + (type || "info");
    milestoneCard.style.display = "";

    milestoneTimer = setTimeout(function () {
      milestoneCard.style.display = "none";
      milestoneCard.className = "milestone-card";
    }, 3500);
  }

  // ── Explanation card ────────────────────────────────────────────────

  function updateExplanation() {
    var info = STEP_INFO[currentStep];
    var html = '<div class="exp-title"><span class="exp-icon">' + info.icon + '</span> ' + info.title + '</div>';
    html += '<div class="exp-text">' + info.text + '</div>';
    if (info.hint) {
      html += '<div class="exp-hint">' + info.hint + '</div>';
    }
    explanationCard.innerHTML = html;
  }

  // ── Step navigation ─────────────────────────────────────────────────

  function goToStep(step) {
    step = Math.max(1, Math.min(3, step));
    currentStep = step;

    // Update step bar
    var stepButtons = stepsBar.querySelectorAll(".step");
    for (var i = 0; i < stepButtons.length; i++) {
      var btn = stepButtons[i];
      var s = parseInt(btn.getAttribute("data-step"), 10);
      btn.classList.remove("active", "completed");
      if (s === currentStep) btn.classList.add("active");
      else if (s < currentStep) btn.classList.add("completed");
    }

    // Show/hide panels
    panelPlace.style.display = currentStep === 1 ? "" : "none";
    panelBoundary.style.display = currentStep === 2 ? "" : "none";
    panelTest.style.display = currentStep === 3 ? "" : "none";

    // Restore all points as training when going back
    if (currentStep < 3) {
      trainPoints = allPoints.slice();
      testPoints = [];
      testVisible = false;
      trainAccSpan.textContent = "—";
      testAccSpan.textContent = "—";
    }

    if (currentStep === 3) {
      runSplit();
    }

    updateExplanation();

    if (currentStep === 1) {
      checkEnoughPoints();
    }

    redraw();
  }

  // ── Point-count checks ──────────────────────────────────────────────

  function countByClass() {
    var cA = 0, cB = 0;
    for (var i = 0; i < trainPoints.length; i++) {
      if (trainPoints[i].cls === 0) cA++; else cB++;
    }
    return { good: cA, bad: cB };
  }

  function checkEnoughPoints() {
    var counts = countByClass();
    nextDiv.style.display = (counts.good >= 3 && counts.bad >= 3) ? "" : "none";
  }

  function onPointAdded() {
    if (!firstPointShown && trainPoints.length === 1) {
      firstPointShown = true;
      showMilestone("Premier cookie place !", "info");
    }
    var counts = countByClass();
    if (!enoughPointsShown && counts.good >= 3 && counts.bad >= 3) {
      enoughPointsShown = true;
      showMilestone("Super ! Assez de cookies. Passons a la frontiere !", "success");
    }
    checkEnoughPoints();
  }

  // ── Boundary type switching ─────────────────────────────────────────

  function updateBoundaryUI() {
    boundaryType = boundaryTypeSelect.value;
    paramsLinear.style.display = boundaryType === "linear" ? "" : "none";
    paramsRect.style.display = boundaryType === "rect" ? "" : "none";
    paramsEllipse.style.display = boundaryType === "ellipse" ? "" : "none";
    perfectShown = false;
    redraw();
  }

  // ── Slider labels (cookie vs generic) ────────────────────────────────

  function updateSliderLabels() {
    if (isCookieTheme) {
      document.getElementById("draw-lbl-intercept").textContent = "Position (temps a 180°C)";
      document.getElementById("draw-unit-intercept").textContent = " min";
      document.getElementById("draw-lbl-rx1").textContent = "Temp. min";
      document.getElementById("draw-unit-rx1").textContent = "°C";
      document.getElementById("draw-lbl-rx2").textContent = "Temp. max";
      document.getElementById("draw-unit-rx2").textContent = "°C";
      document.getElementById("draw-lbl-ry1").textContent = "Temps min";
      document.getElementById("draw-unit-ry1").textContent = " min";
      document.getElementById("draw-lbl-ry2").textContent = "Temps max";
      document.getElementById("draw-unit-ry2").textContent = " min";
      document.getElementById("draw-lbl-ecx").textContent = "Centre temp.";
      document.getElementById("draw-unit-ecx").textContent = "°C";
      document.getElementById("draw-lbl-ecy").textContent = "Centre temps";
      document.getElementById("draw-unit-ecy").textContent = " min";
      document.getElementById("draw-lbl-ew").textContent = "Largeur";
      document.getElementById("draw-unit-ew").textContent = "°C";
      document.getElementById("draw-lbl-eh").textContent = "Hauteur";
      document.getElementById("draw-unit-eh").textContent = " min";
    } else {
      document.getElementById("draw-lbl-intercept").textContent = "Position Y";
      document.getElementById("draw-unit-intercept").textContent = "";
      document.getElementById("draw-lbl-rx1").textContent = "X min";
      document.getElementById("draw-unit-rx1").textContent = "";
      document.getElementById("draw-lbl-rx2").textContent = "X max";
      document.getElementById("draw-unit-rx2").textContent = "";
      document.getElementById("draw-lbl-ry1").textContent = "Y min";
      document.getElementById("draw-unit-ry1").textContent = "";
      document.getElementById("draw-lbl-ry2").textContent = "Y max";
      document.getElementById("draw-unit-ry2").textContent = "";
      document.getElementById("draw-lbl-ecx").textContent = "Centre X";
      document.getElementById("draw-unit-ecx").textContent = "";
      document.getElementById("draw-lbl-ecy").textContent = "Centre Y";
      document.getElementById("draw-unit-ecy").textContent = "";
      document.getElementById("draw-lbl-ew").textContent = "Largeur";
      document.getElementById("draw-unit-ew").textContent = "";
      document.getElementById("draw-lbl-eh").textContent = "Hauteur";
      document.getElementById("draw-unit-eh").textContent = "";
    }
  }

  // ── Check perfect accuracy ──────────────────────────────────────────

  function checkPerfect() {
    if (currentStep !== 2 || trainPoints.length === 0 || perfectShown) return;
    var acc = computeAccuracy(trainPoints);
    if (acc === 1) {
      perfectShown = true;
      showMilestone("100% ! Separation parfaite !", "wow");
    }
  }

  // ── Event wiring ────────────────────────────────────────────────────

  // Class selector buttons
  btnClassA.addEventListener("click", function () {
    currentClass = 0;
    btnClassA.classList.add("active");
    btnClassB.classList.remove("active");
  });
  btnClassB.addEventListener("click", function () {
    currentClass = 1;
    btnClassB.classList.add("active");
    btnClassA.classList.remove("active");
  });

  // Canvas click — add point (step 1 only)
  canvas.addEventListener("click", function (e) {
    if (currentStep !== 1) return;
    var rect = canvas.getBoundingClientRect();
    var scaleX = W / rect.width;
    var scaleY = H / rect.height;
    var px = (e.clientX - rect.left) * scaleX;
    var py = (e.clientY - rect.top) * scaleY;

    // Only allow clicks inside the plot area
    if (px < MARGIN.left || px > MARGIN.left + PW ||
        py < MARGIN.top || py > MARGIN.top + PH) return;

    var temp = xToTemp(px);
    var time = yToTime(py);
    var pt = { temp: temp, time: time, cls: currentClass };
    allPoints.push(pt);
    trainPoints.push(pt);
    onPointAdded();
    redraw();
  });

  // Preset buttons
  var presetBtns = document.querySelectorAll("#draw .preset-btn[data-preset]");
  for (var pi = 0; pi < presetBtns.length; pi++) {
    presetBtns[pi].addEventListener("click", function () {
      var presetName = this.getAttribute("data-preset");
      if (PRESETS[presetName]) {
        isCookieTheme = (presetName === "cookies" || presetName === "cookies-hard");
        allPoints = PRESETS[presetName]();
        trainPoints = allPoints.slice();
        testPoints = [];
        testVisible = false;
        firstPointShown = true;
        enoughPointsShown = true;
        onPointAdded();
        updateSliderLabels();
        showMilestone("Donnees chargees ! " + trainPoints.length + " points au total.", "success");
        redraw();
      }
    });
  }

  // Clear button
  btnClear.addEventListener("click", function () {
    isCookieTheme = true;
    allPoints = [];
    trainPoints = [];
    testPoints = [];
    testVisible = false;
    firstPointShown = false;
    enoughPointsShown = false;
    perfectShown = false;
    updateSliderLabels();
    checkEnoughPoints();
    redraw();
  });

  // Boundary type selector
  boundaryTypeSelect.addEventListener("change", updateBoundaryUI);

  // Linear sliders
  slopeInput.addEventListener("input", function () {
    slopeVal.textContent = parseFloat(slopeInput.value).toFixed(2);
    redraw();
    checkPerfect();
  });
  interceptInput.addEventListener("input", function () {
    interceptVal.textContent = parseFloat(interceptInput.value).toFixed(1);
    redraw();
    checkPerfect();
  });

  // Rect sliders
  rectX1.addEventListener("input", function () { rectX1Val.textContent = rectX1.value; redraw(); checkPerfect(); });
  rectX2.addEventListener("input", function () { rectX2Val.textContent = rectX2.value; redraw(); checkPerfect(); });
  rectY1.addEventListener("input", function () { rectY1Val.textContent = rectY1.value; redraw(); checkPerfect(); });
  rectY2.addEventListener("input", function () { rectY2Val.textContent = rectY2.value; redraw(); checkPerfect(); });

  // Ellipse sliders
  ellCx.addEventListener("input", function () { ellCxVal.textContent = ellCx.value; redraw(); checkPerfect(); });
  ellCy.addEventListener("input", function () { ellCyVal.textContent = parseFloat(ellCy.value).toFixed(1); redraw(); checkPerfect(); });
  ellW.addEventListener("input", function () { ellWVal.textContent = ellW.value; redraw(); checkPerfect(); });
  ellH.addEventListener("input", function () { ellHVal.textContent = parseFloat(ellH.value).toFixed(1); redraw(); checkPerfect(); });
  ellRot.addEventListener("input", function () { ellRotVal.textContent = ellRot.value; redraw(); checkPerfect(); });

  // Step navigation — data-goto buttons (scoped to draw section)
  var drawSection = document.getElementById("draw");
  var navBtns = drawSection.querySelectorAll("[data-goto]");
  for (var ni = 0; ni < navBtns.length; ni++) {
    navBtns[ni].addEventListener("click", function () {
      if (this.classList.contains("preset-btn")) return;
      var target = parseInt(this.getAttribute("data-goto"), 10);
      if (!isNaN(target)) goToStep(target);
    });
  }

  // Step bar buttons
  var stepBarBtns = stepsBar.querySelectorAll(".step");
  for (var si = 0; si < stepBarBtns.length; si++) {
    stepBarBtns[si].addEventListener("click", function () {
      var target = parseInt(this.getAttribute("data-step"), 10);
      if (!isNaN(target)) goToStep(target);
    });
  }

  // ── Init ────────────────────────────────────────────────────────────
  goToStep(1);

})();
