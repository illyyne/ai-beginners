/**
 * nn-playground.js — AI Algorithms Demo
 * Compares KNN, Decision Tree, and Neural Network on the same datasets.
 * Same dataset shapes as Demo 1 (draw-classify.js), normalized to [-1,1].
 * Pure vanilla JS, no dependencies. All UI text in French; code in English.
 */
(function () {
  "use strict";

  // =========================================================================
  // DOM references
  // =========================================================================
  var canvas = document.getElementById("nn-canvas");
  var ctx = canvas.getContext("2d");
  var CW = canvas.width;   // 600
  var CH = canvas.height;  // 400

  var archCanvas = document.getElementById("nn-arch-canvas");
  var archCtx = archCanvas.getContext("2d");
  var lossCanvas = document.getElementById("nn-loss-canvas");
  var lossCtx = lossCanvas.getContext("2d");
  var ACW = archCanvas.width;
  var ACH = archCanvas.height;
  var LCW = lossCanvas.width;
  var LCH = lossCanvas.height;

  var nnVizContainer = document.getElementById("algo-nn-viz");

  var stepsBar = document.getElementById("algo-steps");
  var explanationCard = document.getElementById("algo-explanation");
  var milestoneCard = document.getElementById("algo-milestone");

  var panelData = document.getElementById("algo-panel-data");
  var panelAlgo = document.getElementById("algo-panel-algo");
  var panelCompare = document.getElementById("algo-panel-compare");

  var algoTypeSelect = document.getElementById("algo-type");
  var algoDescBox = document.getElementById("algo-desc");

  // Linear & Ellipsoid controls (no sliders — just container divs)
  var paramsLinear = document.getElementById("algo-params-linear");
  var paramsEllipsoid = document.getElementById("algo-params-ellipsoid");

  // KNN controls
  var paramsKnn = document.getElementById("algo-params-knn");
  var knnKInput = document.getElementById("algo-knn-k");
  var knnKVal = document.getElementById("algo-knn-k-val");

  // Tree controls
  var paramsTree = document.getElementById("algo-params-tree");
  var treeDepthInput = document.getElementById("algo-tree-depth");
  var treeDepthVal = document.getElementById("algo-tree-depth-val");

  // NN controls
  var paramsNN = document.getElementById("algo-params-nn");
  var nnLayersInput = document.getElementById("algo-nn-layers");
  var nnLayersVal = document.getElementById("algo-nn-layers-val");
  var nnNeuronsInput = document.getElementById("algo-nn-neurons");
  var nnNeuronsVal = document.getElementById("algo-nn-neurons-val");
  var nnActivationSelect = document.getElementById("algo-nn-activation");
  var nnLRInput = document.getElementById("algo-nn-lr");
  var nnLRVal = document.getElementById("algo-nn-lr-val");
  var nnEpochsInput = document.getElementById("algo-nn-epochs");
  var nnEpochsVal = document.getElementById("algo-nn-epochs-val");
  var btnPlay = document.getElementById("algo-nn-play");
  var btnPause = document.getElementById("algo-nn-pause");
  var btnReset = document.getElementById("algo-nn-reset");

  // Performance display
  var countSpan = document.getElementById("algo-count");
  var accuracySpan = document.getElementById("algo-accuracy");
  var epochRow = document.getElementById("algo-epoch-row");
  var epochSpan = document.getElementById("algo-epoch");

  // Compare
  var compareResults = document.getElementById("algo-compare-results");
  var runAllBtn = document.getElementById("algo-run-all");

  // Algo visualization panels
  var clickHint = document.getElementById("algo-click-hint");
  var knnVizPanel = document.getElementById("algo-knn-viz");
  var knnExplanation = document.getElementById("algo-knn-explanation");
  var treeVizPanel = document.getElementById("algo-tree-viz");
  var treeDiagramCanvas = document.getElementById("tree-diagram-canvas");
  var treeCtx = treeDiagramCanvas ? treeDiagramCanvas.getContext("2d") : null;
  var TCW = treeDiagramCanvas ? treeDiagramCanvas.width : 600;
  var TCH = treeDiagramCanvas ? treeDiagramCanvas.height : 280;

  // Insight card
  var insightCard = document.getElementById("algo-insight");

  // Animation controls
  var animTrainBtn = document.getElementById("algo-anim-train");
  var animClassifyBtn = document.getElementById("algo-anim-classify");
  var animStopBtn = document.getElementById("algo-anim-stop");
  var animProgressDiv = document.getElementById("algo-anim-progress");
  var animProgressBar = document.getElementById("algo-anim-progress-bar");
  var animProgressText = document.getElementById("algo-anim-progress-text");

  // =========================================================================
  // State
  // =========================================================================
  var data = [];
  var currentStep = 1;
  var currentDataset = "blobs";
  var currentAlgo = "linear";

  // Linear state
  var linearW = [0, 0];
  var linearB = 0;

  // Ellipsoid state
  var ellipsoidModel = null;
  var ellipsoidAnimScale = 1;

  // KNN state
  var knnK = 5;

  // Tree state
  var treeRoot = null;
  var treeMaxDepth = 4;

  // NN state
  var network = null;
  var lossHistory = [];
  var epoch = 0;
  var training = false;
  var animFrameId = null;

  var STEPS_PER_FRAME = 5;
  var CELL_SIZE = 4;

  // Probe state (click-to-explore)
  var probe = null;
  var probeAnimPhase = 0;
  var probeAnimTimer = null;
  var treeHighlightPath = null;
  var nnForwardResult = null;
  var nnAnimLayer = -1;
  var nnAnimTimer = null;
  var MAX_TREE_DISPLAY_DEPTH = 5;

  // Compare state
  var compareData = null;
  var compareViewAlgo = "linear";

  // Misclassification tooltip
  var misclassTooltip = null;
  var misclassTimer = null;

  // Milestone tracking
  var milestoneTimer = null;

  // Training / classification animation state
  var trainingAnimPhase = "idle";
  var trainingAnimTimer = null;
  var classifyAnimResults = [];
  var classifyAnimIndex = -1;
  var savedFullData = null;

  // Decision surface cache (avoids recomputing every redraw)
  var surfaceCache = null;
  var surfaceCacheKey = "";

  // Colors
  var CLS0_COLOR = "#22c55e";
  var CLS1_COLOR = "#ef4444";
  var CLS0_REGION = [34, 197, 94, 0.15];
  var CLS1_REGION = [239, 68, 68, 0.15];

  // =========================================================================
  // Step explanations (French)
  // =========================================================================
  var STEP_INFO = {
    1: {
      icon: "📊",
      title: "Etape 1 : Choisissez les donnees",
      text: "Choisis un jeu de donnees : <strong>groupes</strong>, lunes, XOR, cercles ou spirales. Du plus simple au plus complexe — voyons comment les <strong>algorithmes d'IA</strong> resolvent chaque probleme !",
      hint: "Choisis le meme jeu de donnees que tu as essaye dans le Demo 1 !"
    },
    2: {
      icon: "🤖",
      title: "Etape 2 : L'IA resout !",
      text: "Du plus simple au plus complexe : <strong>Lineaire</strong> (une droite), <strong>Ellipsoide</strong> (des ellipses), <strong>KNN</strong> (les voisins), <strong>Arbre</strong> (des rectangles), <strong>Reseau de neurones</strong> (frontieres courbes). Essaie-les et compare !",
      hint: "Clique sur la surface pour voir comment l'algorithme decide ! Utilise 'Voir l'entrainement' pour observer l'apprentissage."
    },
    3: {
      icon: "⚖️",
      title: "Etape 3 : Compare les algorithmes !",
      text: "Voici les resultats des <strong>5 algorithmes</strong> sur les memes donnees. Clique sur un algorithme pour voir sa surface de decision. Quel algorithme est le meilleur ? Ca depend des donnees !",
      hint: "La droite echoue sur les cercles et XOR, mais les ellipses s'en sortent mieux ! Seul le reseau de neurones reussit les spirales !"
    }
  };

  // Algorithm descriptions
  var ALGO_DESC = {
    linear: "<strong>Lineaire</strong> : Trace une <strong>seule ligne droite</strong> pour separer les deux classes. Tres rapide mais limite aux problemes simples !",
    ellipsoid: "<strong>Ellipsoide (QDA)</strong> : Dessine des <strong>ellipses</strong> autour de chaque classe en calculant leur centre et leur forme. Bon pour les clusters ronds !",
    knn: "<strong>KNN</strong> : Pour chaque point, on regarde ses <strong>K voisins</strong> les plus proches et on vote. Simple mais efficace !",
    tree: "<strong>Arbre de decision</strong> : L'algorithme decoupe l'espace avec des lignes horizontales et verticales, comme un jeu de questions oui/non.",
    nn: "<strong>Reseau de neurones</strong> : Des neurones connectes apprennent petit a petit en ajustant leurs poids. Peut tracer des frontieres complexes !"
  };

  // =========================================================================
  // Utility
  // =========================================================================
  function randn() {
    var u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
  }

  function clamp(val, lo, hi) {
    return Math.max(lo, Math.min(hi, val));
  }

  // =========================================================================
  // Dataset generators (normalized [-1, 1])
  // =========================================================================

  function generateBlobs() {
    var pts = [];
    for (var i = 0; i < 50; i++) {
      pts.push({ x: clamp(randn() * 0.15, -0.45, 0.45), y: clamp(randn() * 0.18, -0.45, 0.45), cls: 0 });
    }
    var corners = [{ x: 0.6, y: 0.6 }, { x: -0.6, y: -0.6 }, { x: 0.6, y: -0.6 }, { x: -0.6, y: 0.6 }];
    for (var c = 0; c < corners.length; c++) {
      for (var j = 0; j < 11; j++) {
        pts.push({ x: clamp(corners[c].x + randn() * 0.15, -1, 1), y: clamp(corners[c].y + randn() * 0.15, -1, 1), cls: 1 });
      }
    }
    for (var k = 0; k < 3; k++) {
      pts.push({ x: clamp(-0.4 + randn() * 0.05, -1, 1), y: clamp(randn() * 0.1, -1, 1), cls: 1 });
      pts.push({ x: clamp(0.4 + randn() * 0.05, -1, 1), y: clamp(randn() * 0.1, -1, 1), cls: 0 });
    }
    return pts;
  }

  function generateBlobsHard() {
    var pts = [];
    for (var i = 0; i < 140; i++) {
      pts.push({ x: clamp(randn() * 0.18, -0.5, 0.5), y: clamp(-0.1 + randn() * 0.2, -0.5, 0.5), cls: 0 });
    }
    for (var i2 = 0; i2 < 80; i2++) {
      pts.push({ x: clamp(-0.3 + randn() * 0.1, -0.7, 0.1), y: clamp(0.15 + randn() * 0.12, -0.3, 0.6), cls: 0 });
    }
    var badZones = [
      { x: 0.6, y: 0.65 }, { x: -0.6, y: -0.6 }, { x: 0.65, y: -0.55 }, { x: -0.55, y: 0.6 }
    ];
    for (var z = 0; z < badZones.length; z++) {
      for (var j = 0; j < 40; j++) {
        pts.push({ x: clamp(badZones[z].x + randn() * 0.18, -1, 1), y: clamp(badZones[z].y + randn() * 0.18, -1, 1), cls: 1 });
      }
    }
    for (var n1 = 0; n1 < 25; n1++) {
      pts.push({ x: clamp(randn() * 0.2, -1, 1), y: clamp(randn() * 0.2, -1, 1), cls: 1 });
    }
    for (var n2 = 0; n2 < 25; n2++) {
      pts.push({ x: clamp(0.3 + randn() * 0.15, -1, 1), y: clamp(randn() * 0.2, -1, 1), cls: 1 });
    }
    for (var n3 = 0; n3 < 20; n3++) {
      pts.push({ x: clamp(0.4 + randn() * 0.12, -1, 1), y: clamp(randn() * 0.15, -1, 1), cls: 0 });
    }
    return pts;
  }

  function generateMoons() {
    var pts = [];
    var n = 50;
    for (var i = 0; i < n; i++) {
      var angle = Math.PI * i / n;
      pts.push({
        x: clamp(Math.cos(angle) * 0.5 + randn() * 0.04, -1, 1),
        y: clamp(Math.sin(angle) * 0.5 - 0.1 + randn() * 0.04, -1, 1),
        cls: 0
      });
    }
    for (var j = 0; j < n; j++) {
      var a2 = Math.PI * j / n;
      pts.push({
        x: clamp((1 - Math.cos(a2)) * 0.5 - 0.5 + randn() * 0.04, -1, 1),
        y: clamp((1 - Math.sin(a2) - 0.5) * 0.5 - 0.1 + randn() * 0.04, -1, 1),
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
        x: clamp(Math.cos(angle) * 0.5 + randn() * 0.1, -1, 1),
        y: clamp(Math.sin(angle) * 0.5 - 0.1 + randn() * 0.1, -1, 1),
        cls: 0
      });
    }
    for (var j = 0; j < n; j++) {
      var a2 = Math.PI * j / n;
      pts.push({
        x: clamp((1 - Math.cos(a2)) * 0.5 - 0.5 + randn() * 0.1, -1, 1),
        y: clamp((1 - Math.sin(a2) - 0.5) * 0.5 - 0.1 + randn() * 0.1, -1, 1),
        cls: 1
      });
    }
    return pts;
  }

  function generateXOR() {
    var pts = [];
    var clusters = [
      { cx: -0.5, cy: 0.5, cls: 0 }, { cx: 0.5, cy: -0.5, cls: 0 },
      { cx: 0.5, cy: 0.5, cls: 1 }, { cx: -0.5, cy: -0.5, cls: 1 }
    ];
    for (var c = 0; c < clusters.length; c++) {
      for (var i = 0; i < 25; i++) {
        pts.push({
          x: clamp(clusters[c].cx + randn() * 0.15, -1, 1),
          y: clamp(clusters[c].cy + randn() * 0.15, -1, 1),
          cls: clusters[c].cls
        });
      }
    }
    return pts;
  }

  function generateXORHard() {
    var pts = [];
    var clusters = [
      { cx: -0.5, cy: 0.5, cls: 0 }, { cx: 0.5, cy: -0.5, cls: 0 },
      { cx: 0.5, cy: 0.5, cls: 1 }, { cx: -0.5, cy: -0.5, cls: 1 }
    ];
    for (var c = 0; c < clusters.length; c++) {
      for (var i = 0; i < 110; i++) {
        pts.push({
          x: clamp(clusters[c].cx + randn() * 0.2, -1, 1),
          y: clamp(clusters[c].cy + randn() * 0.2, -1, 1),
          cls: clusters[c].cls
        });
      }
    }
    for (var n1 = 0; n1 < 30; n1++) {
      pts.push({ x: clamp(randn() * 0.2, -1, 1), y: clamp(randn() * 0.2, -1, 1), cls: n1 % 2 });
    }
    for (var n2 = 0; n2 < 30; n2++) {
      pts.push({ x: clamp(randn() * 0.35, -1, 1), y: clamp(randn() * 0.35, -1, 1), cls: n2 % 2 });
    }
    return pts;
  }

  function generateCircles() {
    var pts = [];
    for (var i = 0; i < 50; i++) {
      var angle = Math.random() * 2 * Math.PI;
      var r = Math.abs(randn()) * 0.2;
      pts.push({ x: clamp(Math.cos(angle) * r, -1, 1), y: clamp(Math.sin(angle) * r, -1, 1), cls: 0 });
    }
    for (var j = 0; j < 50; j++) {
      var a2 = Math.random() * 2 * Math.PI;
      var r2 = 0.55 + randn() * 0.04;
      pts.push({ x: clamp(Math.cos(a2) * r2, -1, 1), y: clamp(Math.sin(a2) * r2, -1, 1), cls: 1 });
    }
    return pts;
  }

  function generateCirclesHard() {
    var pts = [];
    for (var i = 0; i < 250; i++) {
      var angle = Math.random() * 2 * Math.PI;
      var r = Math.abs(randn()) * 0.3;
      pts.push({ x: clamp(Math.cos(angle) * r, -1, 1), y: clamp(Math.sin(angle) * r, -1, 1), cls: 0 });
    }
    for (var j = 0; j < 250; j++) {
      var a2 = Math.random() * 2 * Math.PI;
      var r2 = 0.45 + randn() * 0.08;
      pts.push({ x: clamp(Math.cos(a2) * r2, -1, 1), y: clamp(Math.sin(a2) * r2, -1, 1), cls: 1 });
    }
    return pts;
  }

  function generateSpiral() {
    var pts = [];
    var n = 50;
    for (var i = 0; i < n; i++) {
      var t = i / n * 1.5 * Math.PI;
      var r = 0.1 + (i / n) * 0.6;
      pts.push({
        x: clamp(Math.cos(t) * r + randn() * 0.03, -1, 1),
        y: clamp(Math.sin(t) * r + randn() * 0.03, -1, 1),
        cls: 0
      });
      pts.push({
        x: clamp(Math.cos(t + Math.PI) * r + randn() * 0.03, -1, 1),
        y: clamp(Math.sin(t + Math.PI) * r + randn() * 0.03, -1, 1),
        cls: 1
      });
    }
    return pts;
  }

  function generateSpiralHard() {
    var pts = [];
    var n = 250;
    for (var i = 0; i < n; i++) {
      var t = i / n * 3 * Math.PI;
      var r = 0.08 + (i / n) * 0.7;
      pts.push({
        x: clamp(Math.cos(t) * r + randn() * 0.06, -1, 1),
        y: clamp(Math.sin(t) * r + randn() * 0.06, -1, 1),
        cls: 0
      });
      pts.push({
        x: clamp(Math.cos(t + Math.PI) * r + randn() * 0.06, -1, 1),
        y: clamp(Math.sin(t + Math.PI) * r + randn() * 0.06, -1, 1),
        cls: 1
      });
    }
    return pts;
  }

  // ── Cookies (mapped from Demo 1 temp/time space to [-1,1]) ──

  function generateCookies() {
    var pts = [];
    function mapTemp(t) { return (t - 180) / 80; }
    function mapTime(m) { return (m - 20) / 15; }
    for (var i = 0; i < 50; i++) {
      pts.push({
        x: clamp(mapTemp(180 + randn() * 11), -1, 1),
        y: clamp(mapTime(16 + randn() * 2.5), -1, 1),
        cls: 0
      });
    }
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
          x: clamp(mapTemp(zone.tMin + Math.random() * (zone.tMax - zone.tMin)), -1, 1),
          y: clamp(mapTime(zone.mMin + Math.random() * (zone.mMax - zone.mMin)), -1, 1),
          cls: 1
        });
      }
    }
    for (var k = 0; k < 3; k++) {
      pts.push({ x: clamp(mapTemp(155 + Math.random() * 5), -1, 1), y: clamp(mapTime(14 + Math.random() * 4), -1, 1), cls: 1 });
      pts.push({ x: clamp(mapTemp(203 + Math.random() * 5), -1, 1), y: clamp(mapTime(14 + Math.random() * 4), -1, 1), cls: 0 });
    }
    return pts;
  }

  function generateCookiesHard() {
    var pts = [];
    function mapTemp(t) { return (t - 180) / 80; }
    function mapTime(m) { return (m - 20) / 15; }
    for (var i = 0; i < 140; i++) {
      pts.push({
        x: clamp(mapTemp(178 + randn() * 14), -1, 1),
        y: clamp(mapTime(16 + randn() * 3), -1, 1),
        cls: 0
      });
    }
    for (var i2 = 0; i2 < 80; i2++) {
      pts.push({
        x: clamp(mapTemp(155 + randn() * 8), -1, 1),
        y: clamp(mapTime(20 + randn() * 2), -1, 1),
        cls: 0
      });
    }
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
          x: clamp(mapTemp(zone.tMin + Math.random() * (zone.tMax - zone.tMin)), -1, 1),
          y: clamp(mapTime(zone.mMin + Math.random() * (zone.mMax - zone.mMin)), -1, 1),
          cls: 1
        });
      }
    }
    for (var n1 = 0; n1 < 25; n1++) {
      pts.push({ x: clamp(mapTemp(150 + randn() * 15), -1, 1), y: clamp(mapTime(15 + randn() * 3), -1, 1), cls: 1 });
    }
    for (var n2 = 0; n2 < 25; n2++) {
      pts.push({ x: clamp(mapTemp(200 + randn() * 12), -1, 1), y: clamp(mapTime(16 + randn() * 3), -1, 1), cls: 1 });
    }
    for (var n3 = 0; n3 < 20; n3++) {
      pts.push({ x: clamp(mapTemp(210 + randn() * 10), -1, 1), y: clamp(mapTime(18 + randn() * 2), -1, 1), cls: 0 });
    }
    return pts;
  }

  var PRESETS = {
    cookies: generateCookies,
    "cookies-hard": generateCookiesHard,
    blobs: generateBlobs,
    "blobs-hard": generateBlobsHard,
    moons: generateMoons,
    "moons-hard": generateMoonsHard,
    xor: generateXOR,
    "xor-hard": generateXORHard,
    circles: generateCircles,
    "circles-hard": generateCirclesHard,
    spiral: generateSpiral,
    "spiral-hard": generateSpiralHard
  };

  // =========================================================================
  // Coordinate mapping (data [-1,1] ↔ canvas pixels)
  // =========================================================================
  function dataToX(d) { return (d + 1) / 2 * CW; }
  function dataToY(d) { return (1 - (d + 1) / 2) * CH; }
  function xToData(px) { return (px / CW) * 2 - 1; }
  function yToData(py) { return 1 - (py / CH) * 2; }

  // =========================================================================
  // KNN classifier
  // =========================================================================

  function classifyKNN(x, y) {
    if (data.length === 0) return -1;
    var k = knnK;
    if (k > data.length) k = data.length;
    var dists = [];
    for (var i = 0; i < data.length; i++) {
      var dx = data[i].x - x;
      var dy = data[i].y - y;
      dists.push({ d: dx * dx + dy * dy, cls: data[i].cls });
    }
    dists.sort(function (a, b) { return a.d - b.d; });
    var votes = [0, 0];
    for (var j = 0; j < k; j++) {
      votes[dists[j].cls]++;
    }
    return votes[0] >= votes[1] ? 0 : 1;
  }

  // =========================================================================
  // Linear classifier (logistic regression)
  // =========================================================================

  function fitLinear() {
    if (data.length < 2) return;
    linearW = [randn() * 0.1, randn() * 0.1];
    linearB = 0;
    var lr = 1.0;
    for (var ep = 0; ep < 300; ep++) {
      var gw0 = 0, gw1 = 0, gb = 0;
      for (var i = 0; i < data.length; i++) {
        var z = linearW[0] * data[i].x + linearW[1] * data[i].y + linearB;
        var p = 1 / (1 + Math.exp(-clamp(z, -500, 500)));
        var err = p - data[i].cls;
        gw0 += err * data[i].x;
        gw1 += err * data[i].y;
        gb += err;
      }
      linearW[0] -= lr * gw0 / data.length;
      linearW[1] -= lr * gw1 / data.length;
      linearB -= lr * gb / data.length;
    }
  }

  function classifyLinear(x, y) {
    if (data.length === 0) return -1;
    var z = linearW[0] * x + linearW[1] * y + linearB;
    return z >= 0 ? 1 : 0;
  }

  function drawLinearBoundary(w, b) {
    w = w || linearW;
    b = (b !== undefined) ? b : linearB;
    if (w[0] === 0 && w[1] === 0) return;
    ctx.save();
    ctx.strokeStyle = "#667eea";
    ctx.lineWidth = 3;
    ctx.setLineDash([8, 4]);
    var px1, py1, px2, py2;
    if (Math.abs(w[1]) > 1e-8) {
      var y1 = -(w[0] * (-1) + b) / w[1];
      var y2 = -(w[0] * 1 + b) / w[1];
      px1 = dataToX(-1); py1 = dataToY(y1);
      px2 = dataToX(1);  py2 = dataToY(y2);
    } else {
      var xb = -b / w[0];
      px1 = dataToX(xb); py1 = 0;
      px2 = dataToX(xb); py2 = CH;
    }
    ctx.beginPath();
    ctx.moveTo(px1, py1);
    ctx.lineTo(px2, py2);
    ctx.stroke();
    ctx.setLineDash([]);

    if (currentStep === 2 && (trainingAnimPhase === "linear-training" || (trainingAnimPhase === "idle" && currentAlgo === "linear"))) {
      var mx = (px1 + px2) / 2;
      var my = (py1 + py2) / 2;
      var angle = Math.atan2(py2 - py1, px2 - px1);
      ctx.font = "bold 11px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillStyle = "rgba(255,255,255,0.85)";
      ctx.strokeStyle = "#667eea";
      ctx.lineWidth = 1;
      var tw = ctx.measureText("Frontiere").width + 12;
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(mx - tw / 2, my - 10, tw, 20, 4);
      else ctx.rect(mx - tw / 2, my - 10, tw, 20);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#4338ca";
      ctx.fillText("Frontiere", mx, my);
      var norm = Math.sqrt(w[0] * w[0] + w[1] * w[1]);
      if (norm > 1e-6) {
        var nx = w[0] / norm * 22;
        var ny = -w[1] / norm * 22;
        ctx.font = "bold 12px sans-serif";
        ctx.fillStyle = CLS1_COLOR;
        ctx.fillText("B", mx + nx, my + ny);
        ctx.fillStyle = CLS0_COLOR;
        ctx.fillText("A", mx - nx, my - ny);
      }
    }
    ctx.restore();
  }

  // =========================================================================
  // Ellipsoid classifier (QDA — Quadratic Discriminant Analysis)
  // =========================================================================

  function mahalanobisScore(x, y, model) {
    var dx = x - model.mean[0];
    var dy = y - model.mean[1];
    var a = model.cov[0][0], b = model.cov[0][1], c = model.cov[1][1];
    var det = a * c - b * b;
    if (det < 1e-10) det = 1e-10;
    var invA = c / det, invB = -b / det, invC = a / det;
    var mahala = dx * dx * invA + 2 * dx * dy * invB + dy * dy * invC;
    return -0.5 * mahala - 0.5 * Math.log(det) + Math.log(model.prior + 1e-10);
  }

  function fitEllipsoid() {
    var pts0 = [], pts1 = [];
    for (var i = 0; i < data.length; i++) {
      if (data[i].cls === 0) pts0.push(data[i]); else pts1.push(data[i]);
    }
    function fitClass(pts) {
      var n = pts.length;
      if (n < 3) return null;
      var mx = 0, my = 0;
      for (var i = 0; i < n; i++) { mx += pts[i].x; my += pts[i].y; }
      mx /= n; my /= n;
      var cxx = 0, cxy = 0, cyy = 0;
      for (var i = 0; i < n; i++) {
        var dx = pts[i].x - mx, dy = pts[i].y - my;
        cxx += dx * dx; cxy += dx * dy; cyy += dy * dy;
      }
      cxx = cxx / n + 1e-4;
      cxy = cxy / n;
      cyy = cyy / n + 1e-4;
      return { mean: [mx, my], cov: [[cxx, cxy], [cxy, cyy]], prior: n / data.length };
    }
    var c0 = fitClass(pts0);
    var c1 = fitClass(pts1);
    if (!c0 || !c1) { ellipsoidModel = null; return; }
    ellipsoidModel = { cls0: c0, cls1: c1 };
  }

  function classifyEllipsoid(x, y) {
    if (!ellipsoidModel || data.length === 0) return -1;
    var s0 = mahalanobisScore(x, y, ellipsoidModel.cls0);
    var s1 = mahalanobisScore(x, y, ellipsoidModel.cls1);
    return s0 >= s1 ? 0 : 1;
  }

  function drawEllipsoidBoundaries(model, scale) {
    model = model || ellipsoidModel;
    if (!model) return;
    scale = (scale !== undefined) ? scale : ellipsoidAnimScale;

    function drawEllipse(cls, color) {
      var mx = dataToX(cls.mean[0]);
      var my = dataToY(cls.mean[1]);
      var a = cls.cov[0][0], b = cls.cov[0][1], c = cls.cov[1][1];
      var trace = a + c;
      var det = a * c - b * b;
      var disc = Math.sqrt(Math.max(0, trace * trace / 4 - det));
      var lambda1 = Math.max(1e-6, trace / 2 + disc);
      var lambda2 = Math.max(1e-6, trace / 2 - disc);
      var angle = Math.abs(b) < 1e-8 ? (a >= c ? 0 : Math.PI / 2) : Math.atan2(lambda1 - a, b);
      for (var sigma = 1; sigma <= 2; sigma++) {
        var rx = Math.sqrt(lambda1) * sigma * (CW / 2) * scale;
        var ry = Math.sqrt(lambda2) * sigma * (CH / 2) * scale;
        if (rx < 1 || ry < 1) continue;
        ctx.beginPath();
        ctx.ellipse(mx, my, rx, ry, -angle, 0, 2 * Math.PI);
        ctx.strokeStyle = color;
        ctx.lineWidth = sigma === 1 ? 2.5 : 1.5;
        ctx.setLineDash(sigma === 1 ? [] : [6, 4]);
        ctx.globalAlpha = sigma === 1 ? 0.7 : 0.35;
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.globalAlpha = 1;
      }
      ctx.beginPath();
      ctx.arc(mx, my, 5 * scale, 0, 2 * Math.PI);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.strokeStyle = "white";
      ctx.lineWidth = 2;
      ctx.stroke();
      return { cx: mx, cy: my };
    }
    var pos0 = drawEllipse(model.cls0, CLS0_COLOR);
    var pos1 = drawEllipse(model.cls1, CLS1_COLOR);
    if (scale > 0.3 && currentStep === 2 && (trainingAnimPhase === "ellipsoid-fitting" || currentAlgo === "ellipsoid")) {
      ctx.font = "bold 12px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      var labels = [
        { pos: pos0, text: "Classe A", color: CLS0_COLOR },
        { pos: pos1, text: "Classe B", color: CLS1_COLOR }
      ];
      for (var li = 0; li < labels.length; li++) {
        var lbl = labels[li];
        if (!lbl.pos) continue;
        var lx = lbl.pos.cx;
        var ly = lbl.pos.cy - 10 * scale;
        var tw = ctx.measureText(lbl.text).width + 10;
        ctx.fillStyle = "rgba(255,255,255,0.85)";
        ctx.strokeStyle = lbl.color;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        if (ctx.roundRect) ctx.roundRect(lx - tw / 2, ly - 15, tw, 18, 4);
        else ctx.rect(lx - tw / 2, ly - 15, tw, 18);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = lbl.color;
        ctx.fillText(lbl.text, lx, ly);
      }
    }
  }

  // =========================================================================
  // Probe system (click-to-explore)
  // =========================================================================

  function clearProbe() {
    probe = null;
    probeAnimPhase = 0;
    treeHighlightPath = null;
    nnForwardResult = null;
    nnAnimLayer = -1;
    misclassTooltip = null;
    if (probeAnimTimer) { clearTimeout(probeAnimTimer); probeAnimTimer = null; }
    if (nnAnimTimer) { clearTimeout(nnAnimTimer); nnAnimTimer = null; }
    if (misclassTimer) { clearTimeout(misclassTimer); misclassTimer = null; }
  }

  // --- KNN Probe ---

  function probeKNN(dataX, dataY) {
    if (data.length === 0) return;
    var k = Math.min(knnK, data.length);
    var dists = [];
    for (var i = 0; i < data.length; i++) {
      var dx = data[i].x - dataX;
      var dy = data[i].y - dataY;
      dists.push({ x: data[i].x, y: data[i].y, cls: data[i].cls, dist: Math.sqrt(dx * dx + dy * dy) });
    }
    dists.sort(function (a, b) { return a.dist - b.dist; });
    var nearest = dists.slice(0, k);
    var votes = [0, 0];
    for (var j = 0; j < nearest.length; j++) votes[nearest[j].cls]++;

    probe = {
      x: dataX,
      y: dataY,
      nearest: nearest,
      maxDist: nearest[nearest.length - 1].dist,
      votes: votes,
      prediction: votes[0] >= votes[1] ? 0 : 1
    };
  }

  function startKNNAnimation(dataX, dataY) {
    clearProbe();
    probeKNN(dataX, dataY);
    if (!probe) return;
    probeAnimPhase = 0;
    redraw();
    updateKNNPanel();

    function advance() {
      probeAnimPhase++;
      redraw();
      updateKNNPanel();
      if (probeAnimPhase < 3) probeAnimTimer = setTimeout(advance, 350);
    }
    probeAnimTimer = setTimeout(advance, 200);
  }

  function drawKNNProbe() {
    if (!probe) return;
    var px = dataToX(probe.x);
    var py = dataToY(probe.y);
    var scaleX = CW / 2;
    var scaleY = CH / 2;

    // Phase 1+: search radius ellipse
    if (probeAnimPhase >= 1) {
      var rx = probe.maxDist * scaleX;
      var ry = probe.maxDist * scaleY;
      ctx.save();
      ctx.beginPath();
      ctx.ellipse(px, py, rx, ry, 0, 0, 2 * Math.PI);
      ctx.strokeStyle = "rgba(139, 92, 246, 0.35)";
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "rgba(139, 92, 246, 0.04)";
      ctx.fill();
      ctx.restore();
    }

    // Phase 1+: lines to K nearest neighbors
    if (probeAnimPhase >= 1) {
      for (var i = 0; i < probe.nearest.length; i++) {
        var n = probe.nearest[i];
        var nx = dataToX(n.x);
        var ny = dataToY(n.y);
        ctx.beginPath();
        ctx.moveTo(px, py);
        ctx.lineTo(nx, ny);
        ctx.strokeStyle = n.cls === 0 ? "rgba(34, 197, 94, 0.5)" : "rgba(239, 68, 68, 0.5)";
        ctx.lineWidth = 2;
        ctx.stroke();

        // Highlight ring on neighbor
        ctx.beginPath();
        ctx.arc(nx, ny, 10, 0, 2 * Math.PI);
        ctx.strokeStyle = n.cls === 0 ? CLS0_COLOR : CLS1_COLOR;
        ctx.lineWidth = 3;
        ctx.stroke();

        // Rank number
        ctx.fillStyle = "white";
        ctx.beginPath();
        ctx.arc(nx + 10, ny - 10, 8, 0, 2 * Math.PI);
        ctx.fill();
        ctx.fillStyle = "#374151";
        ctx.font = "bold 9px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(i + 1), nx + 10, ny - 10);
      }
    }

    // Phase 0+: query point
    ctx.beginPath();
    ctx.arc(px, py, 12, 0, 2 * Math.PI);
    ctx.fillStyle = "#8b5cf6";
    ctx.fill();
    ctx.strokeStyle = "white";
    ctx.lineWidth = 3;
    ctx.stroke();
    ctx.fillStyle = "white";
    ctx.font = "bold 14px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("?", px, py);

    // Phase 2+: vote tally box
    if (probeAnimPhase >= 2) {
      var bx = px + 18;
      var by = py - 32;
      var txt = probe.votes[0] + " vs " + probe.votes[1];
      var predLabel = probe.prediction === 0 ? "A" : "B";
      var predColor = probe.prediction === 0 ? CLS0_COLOR : CLS1_COLOR;

      ctx.fillStyle = "rgba(255,255,255,0.95)";
      ctx.strokeStyle = predColor;
      ctx.lineWidth = 2;
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(bx, by - 14, 100, 46, 8);
      else ctx.rect(bx, by - 14, 100, 46);
      ctx.fill();
      ctx.stroke();

      ctx.font = "bold 11px sans-serif";
      ctx.textAlign = "left";
      ctx.fillStyle = "#374151";
      ctx.fillText(txt, bx + 8, by + 2);

      ctx.font = "bold 13px sans-serif";
      ctx.fillStyle = predColor;
      ctx.fillText("→ Classe " + predLabel, bx + 8, by + 22);
    }
  }

  function updateKNNPanel() {
    if (!knnExplanation) return;
    if (!probe) {
      knnExplanation.innerHTML = '<div class="knn-empty">Clique sur la surface pour tester un point !</div>';
      return;
    }

    var showNeighbors = probeAnimPhase >= 1;
    var showVerdict = probeAnimPhase >= 2;

    var html = '<div class="knn-result">';
    html += '<div class="knn-query">❓ Point mystere (' + probe.x.toFixed(2) + ', ' + probe.y.toFixed(2) + ')</div>';

    if (showNeighbors) {
      html += '<div class="knn-neighbors">';
      for (var i = 0; i < probe.nearest.length; i++) {
        var n = probe.nearest[i];
        var color = n.cls === 0 ? CLS0_COLOR : CLS1_COLOR;
        var clsName = n.cls === 0 ? "A" : "B";
        html += '<div class="knn-neighbor">';
        html += '<span class="knn-rank">' + (i + 1) + '</span>';
        html += '<span class="knn-dot" style="background:' + color + '"></span>';
        html += '<span class="knn-class">Classe ' + clsName + '</span>';
        html += '<span class="knn-dist">d = ' + n.dist.toFixed(3) + '</span>';
        html += '</div>';
      }
      html += '</div>';
    }

    if (showVerdict) {
      var predColor = probe.prediction === 0 ? CLS0_COLOR : CLS1_COLOR;
      var predClass = probe.prediction === 0 ? "A" : "B";
      html += '<div class="knn-verdict">';
      html += '<div class="knn-votes">';
      html += '<span style="color:' + CLS0_COLOR + ';font-weight:bold">' + probe.votes[0] + ' Classe A</span>';
      html += ' contre ';
      html += '<span style="color:' + CLS1_COLOR + ';font-weight:bold">' + probe.votes[1] + ' Classe B</span>';
      html += '</div>';
      html += '<div class="knn-decision">➡️ Prediction : <strong style="color:' + predColor + '">Classe ' + predClass + '</strong> !</div>';
      html += '</div>';
    }

    html += '</div>';
    knnExplanation.innerHTML = html;
  }

  // =========================================================================
  // Decision Tree classifier
  // =========================================================================

  function buildTree(pts, depth, maxDepth) {
    if (pts.length === 0) return { cls: 0 };
    var c0 = 0, c1 = 0;
    for (var i = 0; i < pts.length; i++) {
      if (pts[i].cls === 0) c0++; else c1++;
    }
    if (c0 === pts.length) return { cls: 0 };
    if (c1 === pts.length) return { cls: 1 };
    if (depth >= maxDepth) return { cls: c0 >= c1 ? 0 : 1 };

    var bestGini = Infinity;
    var bestFeature = "x";
    var bestThreshold = 0;
    var features = ["x", "y"];

    for (var f = 0; f < features.length; f++) {
      var feat = features[f];
      var vals = [];
      for (var j = 0; j < pts.length; j++) vals.push(pts[j][feat]);
      vals.sort(function (a, b) { return a - b; });

      var step = Math.max(1, Math.floor(vals.length / 20));
      for (var v = step; v < vals.length; v += step) {
        var thresh = (vals[v - 1] + vals[v]) / 2;
        var l0 = 0, l1 = 0, r0 = 0, r1 = 0;
        for (var p = 0; p < pts.length; p++) {
          if (pts[p][feat] <= thresh) {
            if (pts[p].cls === 0) l0++; else l1++;
          } else {
            if (pts[p].cls === 0) r0++; else r1++;
          }
        }
        var lTotal = l0 + l1;
        var rTotal = r0 + r1;
        if (lTotal === 0 || rTotal === 0) continue;
        var giniL = 1 - (l0 / lTotal) * (l0 / lTotal) - (l1 / lTotal) * (l1 / lTotal);
        var giniR = 1 - (r0 / rTotal) * (r0 / rTotal) - (r1 / rTotal) * (r1 / rTotal);
        var gini = (lTotal * giniL + rTotal * giniR) / pts.length;
        if (gini < bestGini) {
          bestGini = gini;
          bestFeature = feat;
          bestThreshold = thresh;
        }
      }
    }

    if (bestGini === Infinity) return { cls: c0 >= c1 ? 0 : 1 };

    var leftPts = [], rightPts = [];
    for (var k = 0; k < pts.length; k++) {
      if (pts[k][bestFeature] <= bestThreshold) leftPts.push(pts[k]);
      else rightPts.push(pts[k]);
    }
    if (leftPts.length === 0 || rightPts.length === 0) return { cls: c0 >= c1 ? 0 : 1 };

    return {
      feature: bestFeature,
      threshold: bestThreshold,
      left: buildTree(leftPts, depth + 1, maxDepth),
      right: buildTree(rightPts, depth + 1, maxDepth)
    };
  }

  function treePredict(node, x, y) {
    if (node.feature === undefined) return node.cls;
    var val = node.feature === "x" ? x : y;
    return val <= node.threshold ? treePredict(node.left, x, y) : treePredict(node.right, x, y);
  }

  function rebuildTree() {
    treeRoot = buildTree(data, 0, treeMaxDepth);
  }

  function classifyTree(x, y) {
    if (!treeRoot || data.length === 0) return -1;
    return treePredict(treeRoot, x, y);
  }

  // =========================================================================
  // Tree diagram visualization
  // =========================================================================

  function countTreeLeaves(node, depth) {
    if (!node) return 1;
    if (node.feature === undefined || depth >= MAX_TREE_DISPLAY_DEPTH) return 1;
    return countTreeLeaves(node.left, depth + 1) + countTreeLeaves(node.right, depth + 1);
  }

  function getTreeDepth(node, depth) {
    if (!node || node.feature === undefined) return depth;
    return Math.max(getTreeDepth(node.left, depth + 1), getTreeDepth(node.right, depth + 1));
  }

  function layoutTreeNodes(node, depth, xMin, xMax) {
    if (!node) return;
    var x = (xMin + xMax) / 2;
    node._x = x;
    node._depth = depth;
    node._truncated = false;

    if (node.feature !== undefined && depth < MAX_TREE_DISPLAY_DEPTH) {
      var leftLeaves = countTreeLeaves(node.left, depth + 1);
      var rightLeaves = countTreeLeaves(node.right, depth + 1);
      var total = leftLeaves + rightLeaves;
      var splitX = xMin + (xMax - xMin) * leftLeaves / total;
      layoutTreeNodes(node.left, depth + 1, xMin, splitX);
      layoutTreeNodes(node.right, depth + 1, splitX, xMax);
    } else if (node.feature !== undefined) {
      node._truncated = true;
    }
  }

  function traceTreePath(node, x, y) {
    var path = [];
    var current = node;
    while (current && current.feature !== undefined) {
      path.push(current);
      var val = current.feature === "x" ? x : y;
      current = val <= current.threshold ? current.left : current.right;
    }
    if (current) path.push(current);
    return path;
  }

  function startTreeAnimation(dataX, dataY) {
    clearProbe();
    if (!treeRoot) return;
    probe = { x: dataX, y: dataY };
    var fullPath = traceTreePath(treeRoot, dataX, dataY);
    treeHighlightPath = [];
    probeAnimPhase = 0;
    redraw();
    drawTreeDiagram();

    var step = 0;
    function advance() {
      if (step < fullPath.length) {
        treeHighlightPath.push(fullPath[step]);
        probeAnimPhase = step + 1;
        step++;
        redraw();
        drawTreeDiagram();
        probeAnimTimer = setTimeout(advance, 450);
      }
    }
    probeAnimTimer = setTimeout(advance, 300);
  }

  function drawTreeDiagram() {
    if (!treeCtx || !treeRoot) return;
    treeCtx.clearRect(0, 0, TCW, TCH);

    var actualDepth = Math.min(getTreeDepth(treeRoot, 0), MAX_TREE_DISPLAY_DEPTH);
    var padX = 30;
    var padTop = 30;
    var padBot = 20;
    var levelH = Math.min(50, (TCH - padTop - padBot) / Math.max(actualDepth, 1));

    layoutTreeNodes(treeRoot, 0, padX, TCW - padX);

    var highlightSet = new Set();
    if (treeHighlightPath) {
      for (var h = 0; h < treeHighlightPath.length; h++) highlightSet.add(treeHighlightPath[h]);
    }

    function getY(depth) { return padTop + depth * levelH; }

    // Draw edges first (recursive)
    function drawEdges(node) {
      if (!node || node.feature === undefined || node._depth >= MAX_TREE_DISPLAY_DEPTH) return;
      var px = node._x;
      var py = getY(node._depth);
      var children = [node.left, node.right];
      var labels = ["Oui", "Non"];

      for (var c = 0; c < 2; c++) {
        var child = children[c];
        if (!child) continue;
        var cx = child._x;
        var cy = getY(child._depth || node._depth + 1);

        var bothHighlighted = highlightSet.has(node) && highlightSet.has(child);
        treeCtx.beginPath();
        treeCtx.moveTo(px, py + 16);
        treeCtx.lineTo(cx, cy - 16);
        treeCtx.strokeStyle = bothHighlighted ? "#f59e0b" : "#cbd5e1";
        treeCtx.lineWidth = bothHighlighted ? 3 : 1.5;
        treeCtx.stroke();

        // Edge label
        var mx = (px + cx) / 2;
        var my = (py + 16 + cy - 16) / 2;
        treeCtx.font = "bold 9px sans-serif";
        treeCtx.textAlign = "center";
        treeCtx.textBaseline = "middle";
        treeCtx.fillStyle = bothHighlighted ? "#d97706" : "#9ca3af";
        treeCtx.fillText(labels[c], mx + (c === 0 ? -10 : 10), my);

        drawEdges(child);
      }
    }
    drawEdges(treeRoot);

    // Draw nodes (recursive)
    function drawNode(node) {
      if (!node) return;
      var x = node._x;
      var y = getY(node._depth);
      var isHighlighted = highlightSet.has(node);
      var isLastHighlighted = treeHighlightPath && treeHighlightPath[treeHighlightPath.length - 1] === node;

      if (node.feature === undefined || node._truncated) {
        // Leaf node or truncated — colored circle
        var cls = node.cls !== undefined ? node.cls : 0;
        var r = isHighlighted ? 18 : 14;
        treeCtx.beginPath();
        treeCtx.arc(x, y, r, 0, 2 * Math.PI);
        if (node._truncated) {
          treeCtx.fillStyle = "#d1d5db";
        } else {
          treeCtx.fillStyle = cls === 0 ? CLS0_COLOR : CLS1_COLOR;
        }
        treeCtx.fill();
        if (isLastHighlighted) {
          treeCtx.strokeStyle = "#f59e0b";
          treeCtx.lineWidth = 4;
          treeCtx.stroke();
          // Glow
          treeCtx.beginPath();
          treeCtx.arc(x, y, r + 4, 0, 2 * Math.PI);
          treeCtx.strokeStyle = "rgba(245, 158, 11, 0.3)";
          treeCtx.lineWidth = 4;
          treeCtx.stroke();
        } else if (isHighlighted) {
          treeCtx.strokeStyle = "#f59e0b";
          treeCtx.lineWidth = 3;
          treeCtx.stroke();
        } else {
          treeCtx.strokeStyle = "white";
          treeCtx.lineWidth = 2;
          treeCtx.stroke();
        }
        treeCtx.fillStyle = "white";
        treeCtx.font = "bold 11px sans-serif";
        treeCtx.textAlign = "center";
        treeCtx.textBaseline = "middle";
        if (node._truncated) {
          treeCtx.fillText("...", x, y);
        } else {
          treeCtx.fillText(cls === 0 ? "A" : "B", x, y);
        }
        return;
      }

      // Internal node — rounded rectangle
      var w = 76;
      var h = 30;
      treeCtx.beginPath();
      if (treeCtx.roundRect) treeCtx.roundRect(x - w / 2, y - h / 2, w, h, 8);
      else treeCtx.rect(x - w / 2, y - h / 2, w, h);
      treeCtx.fillStyle = isHighlighted ? "#fef3c7" : "white";
      treeCtx.fill();
      treeCtx.strokeStyle = isHighlighted ? "#f59e0b" : "#667eea";
      treeCtx.lineWidth = isHighlighted ? 3 : 2;
      treeCtx.stroke();

      // Split text
      var featureLabel = node.feature === "x" ? "x" : "y";
      var text = featureLabel + " ≤ " + node.threshold.toFixed(2);
      treeCtx.fillStyle = isHighlighted ? "#92400e" : "#374151";
      treeCtx.font = "bold 10px sans-serif";
      treeCtx.textAlign = "center";
      treeCtx.textBaseline = "middle";
      treeCtx.fillText(text, x, y);

      // If highlighted, show the value being tested
      if (isHighlighted && probe) {
        var testVal = node.feature === "x" ? probe.x : probe.y;
        var passed = testVal <= node.threshold;
        var valText = featureLabel + "=" + testVal.toFixed(2) + (passed ? " ✓" : " ✗");
        treeCtx.fillStyle = passed ? "#16a34a" : "#dc2626";
        treeCtx.font = "bold 9px sans-serif";
        treeCtx.fillText(valText, x, y + h / 2 + 10);
      }

      // Recurse to children
      if (node._depth < MAX_TREE_DISPLAY_DEPTH) {
        drawNode(node.left);
        drawNode(node.right);
      }
    }
    drawNode(treeRoot);

    // Title
    treeCtx.fillStyle = "#6b7280";
    treeCtx.font = "11px sans-serif";
    treeCtx.textAlign = "left";
    treeCtx.textBaseline = "top";
    treeCtx.fillText("Profondeur: " + actualDepth + " | Clique sur la surface pour tracer le chemin", 10, 6);
  }

  // =========================================================================
  // Neural Network
  // =========================================================================

  var activations = {
    relu: {
      fn: function (x) { return x > 0 ? x : 0; },
      dfn: function (x) { return x > 0 ? 1 : 0; }
    },
    tanh: {
      fn: function (x) { return Math.tanh(x); },
      dfn: function (x) { var t = Math.tanh(x); return 1 - t * t; }
    },
    sigmoid: {
      fn: function (x) { var s = 1 / (1 + Math.exp(-x)); return s; },
      dfn: function (x) { var s = 1 / (1 + Math.exp(-x)); return s * (1 - s); }
    }
  };

  function outputSigmoid(x) {
    return 1 / (1 + Math.exp(-clamp(x, -500, 500)));
  }

  function createNetwork(numHiddenLayers, neuronsPerLayer, activationName) {
    var layers = [];
    var sizes = [2];
    for (var i = 0; i < numHiddenLayers; i++) sizes.push(neuronsPerLayer);
    sizes.push(1);

    for (var l = 0; l < sizes.length - 1; l++) {
      var fanIn = sizes[l];
      var fanOut = sizes[l + 1];
      var scale = Math.sqrt(2.0 / fanIn);
      var weights = [];
      for (var i = 0; i < fanIn; i++) {
        var row = [];
        for (var j = 0; j < fanOut; j++) row.push(randn() * scale);
        weights.push(row);
      }
      layers.push({ weights: weights, biases: new Array(fanOut).fill(0), fanIn: fanIn, fanOut: fanOut });
    }
    return { layers: layers, activationName: activationName, sizes: sizes };
  }

  function forward(net, input) {
    var act = activations[net.activationName];
    var preActivations = [];
    var postActivations = [];
    var current = input.slice();
    postActivations.push(current);

    for (var l = 0; l < net.layers.length; l++) {
      var layer = net.layers[l];
      var z = new Array(layer.fanOut);
      for (var j = 0; j < layer.fanOut; j++) {
        var sum = layer.biases[j];
        for (var i = 0; i < layer.fanIn; i++) sum += current[i] * layer.weights[i][j];
        z[j] = sum;
      }
      preActivations.push(z);

      var a = new Array(layer.fanOut);
      if (l < net.layers.length - 1) {
        for (var j = 0; j < layer.fanOut; j++) a[j] = act.fn(z[j]);
      } else {
        for (var j = 0; j < layer.fanOut; j++) a[j] = outputSigmoid(z[j]);
      }
      postActivations.push(a);
      current = a;
    }
    return { output: current[0], preActivations: preActivations, postActivations: postActivations };
  }

  function nnPredict(net, x, y) {
    var act = activations[net.activationName];
    var current = [x, y];
    for (var l = 0; l < net.layers.length; l++) {
      var layer = net.layers[l];
      var next = new Array(layer.fanOut);
      for (var j = 0; j < layer.fanOut; j++) {
        var sum = layer.biases[j];
        for (var i = 0; i < layer.fanIn; i++) sum += current[i] * layer.weights[i][j];
        next[j] = (l < net.layers.length - 1) ? act.fn(sum) : outputSigmoid(sum);
      }
      current = next;
    }
    return current[0];
  }

  // =========================================================================
  // NN forward pass probe
  // =========================================================================

  function probeNeuralNet(dataX, dataY) {
    if (!network) return;
    var fwd = forward(network, [dataX, dataY]);
    nnForwardResult = {
      input: [dataX, dataY],
      postActivations: fwd.postActivations,
      output: fwd.output,
      prediction: fwd.output >= 0.5 ? 1 : 0
    };
  }

  function startNNAnimation(dataX, dataY) {
    clearProbe();
    if (!network || data.length === 0 || training) return;
    probe = { x: dataX, y: dataY };
    probeNeuralNet(dataX, dataY);
    if (!nnForwardResult) return;

    nnAnimLayer = -1;
    redraw();

    var totalLayers = network.sizes.length;
    var step = -1;
    function advance() {
      step++;
      nnAnimLayer = step;
      drawArchitecture();
      if (step < totalLayers - 1) nnAnimTimer = setTimeout(advance, 350);
    }
    nnAnimTimer = setTimeout(advance, 200);
  }

  function drawNNProbe() {
    if (!probe || !nnForwardResult) return;
    var px = dataToX(probe.x);
    var py = dataToY(probe.y);

    // Query point on the main canvas
    ctx.beginPath();
    ctx.arc(px, py, 12, 0, 2 * Math.PI);
    ctx.fillStyle = "#8b5cf6";
    ctx.fill();
    ctx.strokeStyle = "white";
    ctx.lineWidth = 3;
    ctx.stroke();
    ctx.fillStyle = "white";
    ctx.font = "bold 14px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("?", px, py);

    // Result box
    if (nnAnimLayer >= network.sizes.length - 1) {
      var predColor = nnForwardResult.prediction === 0 ? CLS0_COLOR : CLS1_COLOR;
      var predLabel = nnForwardResult.prediction === 0 ? "A" : "B";
      var conf = (nnForwardResult.output >= 0.5 ? nnForwardResult.output : 1 - nnForwardResult.output) * 100;
      var bx = px + 18;
      var by = py - 32;

      ctx.fillStyle = "rgba(255,255,255,0.95)";
      ctx.strokeStyle = predColor;
      ctx.lineWidth = 2;
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(bx, by - 14, 120, 46, 8);
      else ctx.rect(bx, by - 14, 120, 46);
      ctx.fill();
      ctx.stroke();

      ctx.font = "bold 11px sans-serif";
      ctx.textAlign = "left";
      ctx.fillStyle = "#374151";
      ctx.fillText("Sortie: " + nnForwardResult.output.toFixed(3), bx + 6, by + 2);
      ctx.font = "bold 13px sans-serif";
      ctx.fillStyle = predColor;
      ctx.fillText("→ Classe " + predLabel + " (" + conf.toFixed(0) + "%)", bx + 6, by + 22);
    }
  }

  // --- Linear & Ellipsoid probe ---

  function startLinearProbe(dataX, dataY) {
    clearProbe();
    if (data.length === 0) return;
    probe = { x: dataX, y: dataY };
    var z = linearW[0] * dataX + linearW[1] * dataY + linearB;
    probe.prediction = z >= 0 ? 1 : 0;
    probe.linearZ = z;
    probeAnimPhase = 2;
    redraw();
  }

  function startEllipsoidProbe(dataX, dataY) {
    clearProbe();
    if (data.length === 0 || !ellipsoidModel) return;
    probe = { x: dataX, y: dataY };
    var s0 = mahalanobisScore(dataX, dataY, ellipsoidModel.cls0);
    var s1 = mahalanobisScore(dataX, dataY, ellipsoidModel.cls1);
    probe.prediction = s0 >= s1 ? 0 : 1;
    probeAnimPhase = 2;
    redraw();
  }

  function drawSimpleProbe() {
    if (!probe || probe.prediction === undefined) return;
    var px = dataToX(probe.x);
    var py = dataToY(probe.y);

    ctx.beginPath();
    ctx.arc(px, py, 12, 0, 2 * Math.PI);
    ctx.fillStyle = "#8b5cf6";
    ctx.fill();
    ctx.strokeStyle = "white";
    ctx.lineWidth = 3;
    ctx.stroke();
    ctx.fillStyle = "white";
    ctx.font = "bold 14px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("?", px, py);

    if (probeAnimPhase >= 2) {
      var predColor = probe.prediction === 0 ? CLS0_COLOR : CLS1_COLOR;
      var predLabel = probe.prediction === 0 ? "A" : "B";
      var bx = px + 18;
      var by = py - 24;
      ctx.fillStyle = "rgba(255,255,255,0.95)";
      ctx.strokeStyle = predColor;
      ctx.lineWidth = 2;
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(bx, by - 10, 100, 30, 8);
      else ctx.rect(bx, by - 10, 100, 30);
      ctx.fill();
      ctx.stroke();
      ctx.font = "bold 13px sans-serif";
      ctx.fillStyle = predColor;
      ctx.textAlign = "left";
      ctx.fillText("→ Classe " + predLabel, bx + 8, by + 8);
    }

    if (currentAlgo === "linear" && probe.linearZ !== undefined) {
      var norm = Math.sqrt(linearW[0] * linearW[0] + linearW[1] * linearW[1]);
      if (norm > 1e-6) {
        var dist = probe.linearZ / norm;
        var footX = probe.x - dist * linearW[0] / norm;
        var footY = probe.y - dist * linearW[1] / norm;
        ctx.beginPath();
        ctx.moveTo(px, py);
        ctx.lineTo(dataToX(footX), dataToY(footY));
        ctx.strokeStyle = "rgba(139, 92, 246, 0.5)";
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 4]);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }

    if (currentAlgo === "ellipsoid" && ellipsoidModel) {
      var centers = [ellipsoidModel.cls0, ellipsoidModel.cls1];
      var colors = [CLS0_COLOR, CLS1_COLOR];
      for (var ci = 0; ci < 2; ci++) {
        ctx.beginPath();
        ctx.moveTo(px, py);
        ctx.lineTo(dataToX(centers[ci].mean[0]), dataToY(centers[ci].mean[1]));
        ctx.strokeStyle = colors[ci];
        ctx.lineWidth = 2;
        ctx.globalAlpha = 0.4;
        ctx.stroke();
        ctx.globalAlpha = 1;
      }
    }
  }

  function trainEpoch(net, trainData, lr) {
    var act = activations[net.activationName];
    var n = trainData.length;
    var numLayers = net.layers.length;

    var weightGrads = [];
    var biasGrads = [];
    for (var l = 0; l < numLayers; l++) {
      var layer = net.layers[l];
      var wg = [];
      for (var i = 0; i < layer.fanIn; i++) wg.push(new Array(layer.fanOut).fill(0));
      weightGrads.push(wg);
      biasGrads.push(new Array(layer.fanOut).fill(0));
    }

    var totalLoss = 0;
    for (var s = 0; s < n; s++) {
      var sample = trainData[s];
      var target = sample.cls;
      var fwd = forward(net, [sample.x, sample.y]);
      var output = fwd.output;
      var preActs = fwd.preActivations;
      var postActs = fwd.postActivations;

      var eps = 1e-7;
      var co = clamp(output, eps, 1 - eps);
      totalLoss += -(target * Math.log(co) + (1 - target) * Math.log(1 - co));

      var deltas = new Array(numLayers);
      deltas[numLayers - 1] = [output - target];

      for (var l = numLayers - 2; l >= 0; l--) {
        var nextLayer = net.layers[l + 1];
        var nextDelta = deltas[l + 1];
        var delta = new Array(net.layers[l].fanOut);
        for (var j = 0; j < net.layers[l].fanOut; j++) {
          var sum = 0;
          for (var k = 0; k < nextLayer.fanOut; k++) sum += nextDelta[k] * nextLayer.weights[j][k];
          delta[j] = sum * act.dfn(preActs[l + 1][j]);
        }
        deltas[l] = delta;
      }

      for (var l = 0; l < numLayers; l++) {
        var aIn = postActs[l];
        var delta = deltas[l];
        for (var j = 0; j < net.layers[l].fanOut; j++) {
          biasGrads[l][j] += delta[j];
          for (var i = 0; i < net.layers[l].fanIn; i++) weightGrads[l][i][j] += aIn[i] * delta[j];
        }
      }
    }

    var scale = lr / n;
    for (var l = 0; l < numLayers; l++) {
      var layer = net.layers[l];
      for (var j = 0; j < layer.fanOut; j++) {
        layer.biases[j] -= scale * biasGrads[l][j];
        for (var i = 0; i < layer.fanIn; i++) layer.weights[i][j] -= scale * weightGrads[l][i][j];
      }
    }
    return totalLoss / n;
  }

  // =========================================================================
  // Generic classify + accuracy
  // =========================================================================

  function classify(x, y) {
    if (currentAlgo === "linear") return classifyLinear(x, y);
    if (currentAlgo === "ellipsoid") return classifyEllipsoid(x, y);
    if (currentAlgo === "knn") return classifyKNN(x, y);
    if (currentAlgo === "tree") return classifyTree(x, y);
    if (currentAlgo === "nn") {
      if (!network) return -1;
      return nnPredict(network, x, y) >= 0.5 ? 1 : 0;
    }
    return -1;
  }

  function computeAccuracy(pts, classifyFn) {
    if (pts.length === 0) return -1;
    var correct = 0;
    for (var i = 0; i < pts.length; i++) {
      if (classifyFn(pts[i].x, pts[i].y) === pts[i].cls) correct++;
    }
    return correct / pts.length;
  }

  // =========================================================================
  // Drawing — decision surface
  // =========================================================================

  function buildSurfaceCacheKey(algo) {
    var key = algo + "|" + data.length;
    if (algo === "knn") key += "|k=" + knnK;
    else if (algo === "tree") key += "|d=" + treeMaxDepth;
    else if (algo === "nn") key += "|e=" + epoch;
    else if (algo === "linear") key += "|w=" + linearW[0].toFixed(6) + "," + linearW[1].toFixed(6) + "," + linearB.toFixed(6);
    else if (algo === "ellipsoid") key += "|m=" + (ellipsoidModel ? "1" : "0");
    for (var i = 0; i < Math.min(data.length, 3); i++) {
      key += "|" + data[i].x.toFixed(4) + "," + data[i].y.toFixed(4);
    }
    return key;
  }

  function invalidateSurfaceCache() {
    surfaceCache = null;
    surfaceCacheKey = "";
  }

  function drawDecisionSurface(classifyFn) {
    var algoForCache = currentStep === 3 ? compareViewAlgo : currentAlgo;
    var cacheKey = buildSurfaceCacheKey(algoForCache);
    if (surfaceCache && surfaceCacheKey === cacheKey) {
      ctx.putImageData(surfaceCache, 0, 0);
      return;
    }

    var imgData = ctx.createImageData(CW, CH);
    var pixels = imgData.data;
    var res = CELL_SIZE;
    if (algoForCache === "knn" && data.length > 100) res = 6;

    for (var py = 0; py < CH; py += res) {
      for (var px = 0; px < CW; px += res) {
        var dx = xToData(px + res / 2);
        var dy = yToData(py + res / 2);
        var cls = classifyFn(dx, dy);

        var endX = Math.min(px + res, CW);
        var endY = Math.min(py + res, CH);

        if (cls < 0) {
          for (var cy = py; cy < endY; cy++) {
            for (var cx = px; cx < endX; cx++) {
              var idx = (cy * CW + cx) * 4;
              pixels[idx] = 255; pixels[idx + 1] = 255; pixels[idx + 2] = 255; pixels[idx + 3] = 255;
            }
          }
          continue;
        }

        var rgba = cls === 0 ? CLS0_REGION : CLS1_REGION;
        var r = rgba[0], g = rgba[1], b = rgba[2], a = rgba[3];
        for (var cy = py; cy < endY; cy++) {
          for (var cx = px; cx < endX; cx++) {
            var idx = (cy * CW + cx) * 4;
            pixels[idx]     = Math.round(255 * (1 - a) + r * a);
            pixels[idx + 1] = Math.round(255 * (1 - a) + g * a);
            pixels[idx + 2] = Math.round(255 * (1 - a) + b * a);
            pixels[idx + 3] = 255;
          }
        }
      }
    }
    ctx.putImageData(imgData, 0, 0);

    surfaceCache = imgData;
    surfaceCacheKey = cacheKey;
  }

  function drawDataPoints(pts) {
    for (var i = 0; i < pts.length; i++) {
      var p = pts[i];
      var px = dataToX(p.x);
      var py = dataToY(p.y);
      ctx.beginPath();
      ctx.arc(px, py, 5, 0, 2 * Math.PI);
      ctx.fillStyle = p.cls === 0 ? CLS0_COLOR : CLS1_COLOR;
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }

  function drawTreeSplits(node, xMin, xMax, yMin, yMax) {
    if (!node || node.feature === undefined) return;
    ctx.beginPath();
    ctx.strokeStyle = "#667eea";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 4]);
    if (node.feature === "x") {
      var px = dataToX(node.threshold);
      ctx.moveTo(px, dataToY(yMax));
      ctx.lineTo(px, dataToY(yMin));
    } else {
      var py = dataToY(node.threshold);
      ctx.moveTo(dataToX(xMin), py);
      ctx.lineTo(dataToX(xMax), py);
    }
    ctx.stroke();
    ctx.setLineDash([]);

    if (node.feature === "x") {
      drawTreeSplits(node.left, xMin, node.threshold, yMin, yMax);
      drawTreeSplits(node.right, node.threshold, xMax, yMin, yMax);
    } else {
      drawTreeSplits(node.left, xMin, xMax, yMin, node.threshold);
      drawTreeSplits(node.right, xMin, xMax, node.threshold, yMax);
    }
  }

  function drawLegend() {
    var lx = CW - 140;
    var ly = 10;
    ctx.fillStyle = "rgba(255,255,255,0.9)";
    ctx.strokeStyle = "#e5e7eb";
    ctx.lineWidth = 1;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(lx, ly, 128, 50, 8);
    else ctx.rect(lx, ly, 128, 50);
    ctx.fill();
    ctx.stroke();

    ctx.font = "11px sans-serif";
    ctx.textAlign = "left";

    ctx.beginPath();
    ctx.arc(lx + 14, ly + 16, 5, 0, 2 * Math.PI);
    ctx.fillStyle = CLS0_COLOR;
    ctx.fill();
    ctx.fillStyle = "#374151";
    ctx.fillText("Classe A", lx + 24, ly + 20);

    ctx.beginPath();
    ctx.arc(lx + 14, ly + 36, 5, 0, 2 * Math.PI);
    ctx.fillStyle = CLS1_COLOR;
    ctx.fill();
    ctx.fillStyle = "#374151";
    ctx.fillText("Classe B", lx + 24, ly + 40);
  }

  function redraw() {
    ctx.clearRect(0, 0, CW, CH);

    if (currentStep === 3 && compareData) {
      drawDecisionSurface(compareData[compareViewAlgo].classifyFn);
      drawDataPoints(data);
      if (compareViewAlgo === "tree" && compareData.tree.root) {
        drawTreeSplits(compareData.tree.root, -1, 1, -1, 1);
      }
      if (compareViewAlgo === "linear" && compareData.linear) {
        drawLinearBoundary(compareData.linear.w, compareData.linear.b);
      }
      if (compareViewAlgo === "ellipsoid" && compareData.ellipsoid && compareData.ellipsoid.model) {
        drawEllipsoidBoundaries(compareData.ellipsoid.model, 1);
      }
    } else if (currentStep >= 2) {
      if (trainingAnimPhase === "knn-adding" || trainingAnimPhase === "ellipsoid-fitting") {
        ctx.fillStyle = "#f8fafc";
        ctx.fillRect(0, 0, CW, CH);
        drawDataPoints(data);
        if (trainingAnimPhase === "ellipsoid-fitting" && ellipsoidModel) {
          drawEllipsoidBoundaries(ellipsoidModel, ellipsoidAnimScale);
        }
      } else {
        drawDecisionSurface(classify);
        drawDataPoints(data);
        if (currentAlgo === "tree" && treeRoot) {
          drawTreeSplits(treeRoot, -1, 1, -1, 1);
        }
        if (currentAlgo === "linear") {
          drawLinearBoundary();
        }
        if (currentAlgo === "ellipsoid" && ellipsoidModel) {
          drawEllipsoidBoundaries();
        }
      }
    } else {
      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(0, 0, CW, CH);
      drawDataPoints(data);
    }

    // Draw probe overlays
    if (probe && (currentAlgo === "linear" || currentAlgo === "ellipsoid") && currentStep === 2) {
      drawSimpleProbe();
    }
    if (probe && currentAlgo === "knn" && currentStep === 2) {
      drawKNNProbe();
    }
    if (probe && currentAlgo === "nn" && currentStep === 2) {
      drawNNProbe();
    }
    if (probe && currentAlgo === "tree" && currentStep === 2) {
      // Draw query point on main canvas
      var tpx = dataToX(probe.x);
      var tpy = dataToY(probe.y);
      ctx.beginPath();
      ctx.arc(tpx, tpy, 12, 0, 2 * Math.PI);
      ctx.fillStyle = "#8b5cf6";
      ctx.fill();
      ctx.strokeStyle = "white";
      ctx.lineWidth = 3;
      ctx.stroke();
      ctx.fillStyle = "white";
      ctx.font = "bold 14px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("?", tpx, tpy);
    }

    if (classifyAnimResults.length > 0) {
      drawClassificationResults();
    }

    drawLegend();
    drawMisclassTooltip();

    if (currentStep >= 2) {
      updatePerf();
    } else {
      if (insightCard) insightCard.style.display = "none";
    }

    if (currentAlgo === "nn" && currentStep === 2) {
      drawArchitecture();
      drawLossCurve();
    }
  }

  function getMisclassReason(algo) {
    var reasons = {
      linear:    "Ce point est du mauvais cote de la ligne !",
      ellipsoid: "Ce point est plus proche du mauvais nuage.",
      knn:       "Ses voisins les plus proches sont majoritairement de l'autre classe.",
      tree:      "L'arbre le place dans la mauvaise zone rectangulaire.",
      nn:        "Le reseau de neurones n'a pas encore appris cette zone."
    };
    return reasons[algo] || "L'algorithme se trompe ici.";
  }

  function drawMisclassTooltip() {
    if (!misclassTooltip) return;
    var pt = misclassTooltip;
    var px = dataToX(pt.x);
    var py = dataToY(pt.y);

    // Pulsing ring around misclassified point
    ctx.save();
    ctx.beginPath();
    ctx.arc(px, py, 12, 0, 2 * Math.PI);
    ctx.strokeStyle = '#ef4444';
    ctx.lineWidth = 3;
    ctx.stroke();

    // Tooltip box
    var text = getMisclassReason(currentStep === 3 ? compareViewAlgo : currentAlgo);
    ctx.font = '12px -apple-system, BlinkMacSystemFont, sans-serif';
    var tw = ctx.measureText(text).width + 20;
    var th = 32;
    var tx = Math.min(px + 15, CW - tw - 5);
    var ty = Math.max(py - th - 10, 5);

    ctx.fillStyle = 'rgba(0,0,0,0.85)';
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(tx, ty, tw, th, 6);
    else ctx.rect(tx, ty, tw, th);
    ctx.fill();

    ctx.fillStyle = '#ffffff';
    ctx.font = '12px -apple-system, BlinkMacSystemFont, sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText('❌ ' + text, tx + 8, ty + th / 2);
    ctx.restore();
  }

  // =========================================================================
  // NN visualization — architecture + loss curve
  // =========================================================================

  function activationToColor(val, actName) {
    // Map activation value to a color: blue(cold) → white(zero) → red(hot)
    var t;
    if (actName === "tanh") {
      t = (val + 1) / 2; // tanh range [-1,1] → [0,1]
    } else {
      t = Math.min(1, Math.max(0, val)); // relu/sigmoid range [0,∞) clamped to [0,1]
    }
    if (t < 0.5) {
      var s = t * 2;
      return "rgb(" + Math.round(59 + (255 - 59) * s) + "," + Math.round(130 + (255 - 130) * s) + ",246)";
    } else {
      var s = (t - 0.5) * 2;
      return "rgb(255," + Math.round(255 - (255 - 68) * s) + "," + Math.round(255 - (255 - 68) * s) + ")";
    }
  }

  function drawArchitecture() {
    archCtx.clearRect(0, 0, ACW, ACH);
    if (!network) return;

    var sizes = network.sizes;
    var numLayers = sizes.length;
    var pad = 30;
    var usableW = ACW - pad * 2;
    var usableH = ACH - pad * 2;
    var layerSpacing = usableW / (numLayers - 1);

    var maxRadius = 14;
    var minRadius = 6;

    var layerLabels = ["Entree"];
    for (var h = 0; h < numLayers - 2; h++) layerLabels.push("Cachee " + (h + 1));
    layerLabels.push("Sortie");

    var hasForward = nnForwardResult && nnForwardResult.postActivations && nnAnimLayer >= 0;

    var layerPositions = [];
    for (var l = 0; l < numLayers; l++) {
      var n = sizes[l];
      var displayN = Math.min(n, 12);
      var truncated = n > 12;
      var radius = Math.max(minRadius, Math.min(maxRadius, usableH / (displayN * 3)));
      var totalH = displayN * radius * 2 + (displayN - 1) * Math.max(4, radius * 0.5);
      var startY = pad + (usableH - totalH) / 2;
      var x = pad + l * layerSpacing;
      var neurons = [];
      for (var i = 0; i < displayN; i++) {
        var gap = Math.max(4, radius * 0.5);
        neurons.push({ x: x, y: startY + i * (radius * 2 + gap) + radius });
      }
      layerPositions.push({ neurons: neurons, radius: radius, size: n, truncated: truncated, label: layerLabels[l] });
    }

    // Draw connections
    for (var l = 0; l < numLayers - 1; l++) {
      var fromLayer = layerPositions[l];
      var toLayer = layerPositions[l + 1];
      var layerLit = hasForward && l <= nnAnimLayer;

      for (var i = 0; i < fromLayer.neurons.length; i++) {
        for (var j = 0; j < toLayer.neurons.length; j++) {
          archCtx.beginPath();
          archCtx.moveTo(fromLayer.neurons[i].x + fromLayer.radius, fromLayer.neurons[i].y);
          archCtx.lineTo(toLayer.neurons[j].x - toLayer.radius, toLayer.neurons[j].y);

          if (layerLit && i < network.layers[l].fanIn && j < network.layers[l].fanOut) {
            var w = Math.abs(network.layers[l].weights[i][j]);
            var alpha = Math.min(0.8, w * 0.4 + 0.05);
            var lw = Math.min(4, w * 1.5 + 0.5);
            var isPositive = network.layers[l].weights[i][j] > 0;
            archCtx.strokeStyle = isPositive
              ? "rgba(34, 197, 94, " + alpha + ")"
              : "rgba(239, 68, 68, " + alpha + ")";
            archCtx.lineWidth = lw;
          } else {
            archCtx.strokeStyle = "rgba(102, 126, 234, 0.12)";
            archCtx.lineWidth = 1;
          }
          archCtx.stroke();
        }
      }
    }

    // Draw neurons
    var defaultColors = ["#3b82f6", "#8b5cf6", "#a855f7", "#c084fc", "#d946ef", "#ef4444"];
    for (var l = 0; l < numLayers; l++) {
      var lp = layerPositions[l];
      var defaultColor = l === 0 ? defaultColors[0] : l === numLayers - 1 ? defaultColors[5] : defaultColors[1 + ((l - 1) % 4)];
      var layerActive = hasForward && l <= nnAnimLayer;
      var actValues = layerActive ? nnForwardResult.postActivations[l] : null;

      for (var i = 0; i < lp.neurons.length; i++) {
        var nx = lp.neurons[i].x;
        var ny = lp.neurons[i].y;
        var r = lp.radius;
        var neuronColor = defaultColor;

        if (layerActive && actValues && i < actValues.length) {
          neuronColor = activationToColor(actValues[i], network.activationName);
          // Glow for active layer
          if (l === nnAnimLayer) {
            archCtx.beginPath();
            archCtx.arc(nx, ny, r + 4, 0, 2 * Math.PI);
            archCtx.strokeStyle = "rgba(245, 158, 11, 0.5)";
            archCtx.lineWidth = 3;
            archCtx.stroke();
          }
        } else if (!layerActive && hasForward) {
          neuronColor = "#d1d5db";
        }

        archCtx.beginPath();
        archCtx.arc(nx, ny, r, 0, 2 * Math.PI);
        archCtx.fillStyle = neuronColor;
        archCtx.fill();
        archCtx.strokeStyle = (layerActive && l === nnAnimLayer) ? "#f59e0b" : "white";
        archCtx.lineWidth = 2;
        archCtx.stroke();

        // Show activation value inside neuron
        if (layerActive && actValues && i < actValues.length && r >= 10) {
          var val = actValues[i];
          archCtx.fillStyle = "white";
          archCtx.font = "bold " + Math.max(7, r - 4) + "px sans-serif";
          archCtx.textAlign = "center";
          archCtx.textBaseline = "middle";
          archCtx.fillText(val.toFixed(1), nx, ny);
        }
      }

      if (lp.truncated) {
        var lastN = lp.neurons[lp.neurons.length - 1];
        archCtx.fillStyle = "#6b7280";
        archCtx.font = "bold 14px sans-serif";
        archCtx.textAlign = "center";
        archCtx.fillText("...", lastN.x, lastN.y + lp.radius + 14);
      }
      archCtx.fillStyle = "#6b7280";
      archCtx.font = "10px sans-serif";
      archCtx.textAlign = "center";
      archCtx.fillText(lp.label + " (" + lp.size + ")", lp.neurons[0].x, ACH - 4);
    }

    // Forward pass info bar
    if (hasForward && nnAnimLayer >= numLayers - 1) {
      var output = nnForwardResult.output;
      var predColor = output >= 0.5 ? CLS1_COLOR : CLS0_COLOR;
      var predLabel = output >= 0.5 ? "B" : "A";
      archCtx.fillStyle = "rgba(255,255,255,0.9)";
      archCtx.strokeStyle = predColor;
      archCtx.lineWidth = 2;
      archCtx.beginPath();
      if (archCtx.roundRect) archCtx.roundRect(ACW / 2 - 90, 2, 180, 22, 6);
      else archCtx.rect(ACW / 2 - 90, 2, 180, 22);
      archCtx.fill();
      archCtx.stroke();
      archCtx.fillStyle = predColor;
      archCtx.font = "bold 11px sans-serif";
      archCtx.textAlign = "center";
      archCtx.textBaseline = "middle";
      archCtx.fillText("Sortie: " + output.toFixed(3) + " → Classe " + predLabel, ACW / 2, 13);
    }
  }

  function drawLossCurve() {
    lossCtx.clearRect(0, 0, LCW, LCH);
    if (lossHistory.length < 2) return;

    var maxLoss = 0;
    for (var i = 0; i < lossHistory.length; i++) {
      if (lossHistory[i] > maxLoss) maxLoss = lossHistory[i];
    }
    maxLoss = Math.max(maxLoss, 0.01);

    var pad = { top: 8, bottom: 8, left: 2, right: 2 };
    var plotW = LCW - pad.left - pad.right;
    var plotH = LCH - pad.top - pad.bottom;

    lossCtx.beginPath();
    lossCtx.strokeStyle = "#667eea";
    lossCtx.lineWidth = 2;
    lossCtx.lineJoin = "round";

    for (var i = 0; i < lossHistory.length; i++) {
      var x = pad.left + (i / (lossHistory.length - 1)) * plotW;
      var y = pad.top + (1 - lossHistory[i] / maxLoss) * plotH;
      if (i === 0) lossCtx.moveTo(x, y); else lossCtx.lineTo(x, y);
    }
    lossCtx.stroke();

    lossCtx.lineTo(pad.left + plotW, pad.top + plotH);
    lossCtx.lineTo(pad.left, pad.top + plotH);
    lossCtx.closePath();
    var gradient = lossCtx.createLinearGradient(0, pad.top, 0, pad.top + plotH);
    gradient.addColorStop(0, "rgba(102, 126, 234, 0.25)");
    gradient.addColorStop(1, "rgba(102, 126, 234, 0.02)");
    lossCtx.fillStyle = gradient;
    lossCtx.fill();

    lossCtx.fillStyle = "#9ca3af";
    lossCtx.font = "10px sans-serif";
    lossCtx.textAlign = "left";
    lossCtx.fillText(maxLoss.toFixed(2), pad.left + 4, pad.top + 10);
    lossCtx.fillText("0", pad.left + 4, pad.top + plotH - 2);
  }

  // =========================================================================
  // Performance display
  // =========================================================================

  function updatePerf() {
    countSpan.textContent = data.length;

    if (currentStep === 3 && compareData) {
      var acc = compareData[compareViewAlgo].accuracy;
      accuracySpan.textContent = acc >= 0 ? (acc * 100).toFixed(1) + " %" : "—";
      return;
    }

    var acc = -1;
    if (currentAlgo === "linear") {
      acc = computeAccuracy(data, classifyLinear);
    } else if (currentAlgo === "ellipsoid") {
      acc = computeAccuracy(data, classifyEllipsoid);
    } else if (currentAlgo === "knn") {
      acc = computeAccuracy(data, classifyKNN);
    } else if (currentAlgo === "tree") {
      acc = computeAccuracy(data, classifyTree);
    } else if (currentAlgo === "nn" && network) {
      acc = computeAccuracy(data, function (x, y) {
        return nnPredict(network, x, y) >= 0.5 ? 1 : 0;
      });
      epochSpan.textContent = epoch;
    }
    accuracySpan.textContent = acc >= 0 ? (acc * 100).toFixed(1) + " %" : "—";

    if (currentStep === 2 && acc >= 0) {
      updateInsight(currentAlgo, acc);
    } else {
      if (insightCard) insightCard.style.display = "none";
    }
  }

  function updateInsight(algo, acc) {
    if (!insightCard) return;
    var pct = Math.round(acc * 100);
    var ds = currentDataset;
    var msg = "";

    if (algo === "linear") {
      if (pct >= 90) {
        msg = "La droite suffit ! Les donnees sont <strong>separables par une ligne</strong>, pas besoin d'algorithme complexe.";
      } else if (pct >= 65) {
        msg = "La droite s'en sort, mais pas parfaitement. Les donnees ne sont pas tout a fait alignees sur une ligne.";
        if (ds === "cookies" || ds === "cookies-hard") msg = "La droite coupe l'espace en deux, mais les bons cookies forment un <strong>rectangle</strong> — pas un demi-plan !";
      } else {
        msg = "Une seule droite ne suffit pas ici ! Les classes ont une forme trop complexe pour une simple ligne.";
        if (ds === "cookies" || ds === "cookies-hard") msg = "Les bons cookies occupent une zone au centre — une droite ne peut pas entourer cette zone !";
        else if (ds === "xor" || ds === "xor-hard") msg = "Impossible de separer un XOR avec une droite — il faudrait au moins une courbe !";
        else if (ds === "circles" || ds === "circles-hard") msg = "Un cercle ne peut pas etre coupe par une droite — il faut des frontieres courbes !";
        else if (ds === "spiral" || ds === "spiral-hard") msg = "Les spirales sont le cauchemar de la droite — seuls les algorithmes complexes s'en sortent !";
      }
    } else if (algo === "ellipsoid") {
      if (pct >= 90) {
        msg = "Les ellipses epousent bien la forme des groupes ! Chaque classe a une forme de <strong>nuage gaussien</strong>.";
      } else if (pct >= 65) {
        msg = "Les ellipses captent la direction des groupes, mais les donnees ne sont pas de simples nuages ronds.";
      } else {
        msg = "Les ellipses ne suffisent pas — les classes n'ont pas une forme de nuage simple.";
        if (ds === "circles" || ds === "circles-hard") msg = "Un cercle a l'interieur d'un autre : les ellipses ne peuvent pas separer ca !";
        else if (ds === "spiral" || ds === "spiral-hard") msg = "Les spirales sont trop entrelacees pour des ellipses — il faut un reseau de neurones !";
      }
    } else if (algo === "knn") {
      if (pct >= 90) {
        msg = "Les voisins s'en sortent bien ! Avec K=" + knnK + ", la majorite des voisins donne la bonne reponse.";
      } else if (pct >= 65) {
        msg = "Pas mal, mais essaie d'ajuster K. Trop grand = trop lisse, trop petit = trop sensible au bruit.";
      } else {
        msg = "KNN a du mal. Essaie de changer K — parfois un K plus petit aide sur des donnees complexes.";
      }
    } else if (algo === "tree") {
      if (pct >= 90) {
        msg = "L'arbre decoupe bien l'espace ! Profondeur " + treeMaxDepth + " suffit pour ces donnees.";
      } else if (pct >= 65) {
        msg = "L'arbre s'en sort avec des decoupes horizontales et verticales. Augmente la profondeur pour plus d'exactitude.";
      } else {
        msg = "Les decoupes rectangulaires de l'arbre ne conviennent pas ici. Essaie une profondeur plus grande.";
        if (ds === "spiral" || ds === "spiral-hard") msg = "Les spirales sont tres dures pour un arbre — les decoupes rectangulaires ne suivent pas les courbes !";
      }
    } else if (algo === "nn") {
      if (pct >= 90) {
        msg = "Le reseau de neurones trace des frontieres complexes grace a ses couches cachees. Puissant !";
      } else if (pct >= 65) {
        msg = "Le reseau apprend, mais pourrait faire mieux. Essaie plus d'epochs, plus de neurones, ou un autre taux.";
      } else {
        msg = "Le reseau n'a pas encore assez appris. Lance l'entrainement plus longtemps ou ajoute des neurones !";
      }
    }

    if (msg) {
      insightCard.innerHTML = '<span class="insight-icon">💡</span> ' + msg;
      insightCard.style.display = "";
    } else {
      insightCard.style.display = "none";
    }
  }

  // =========================================================================
  // NN training loop
  // =========================================================================

  function trainingFrame() {
    if (!training) return;
    var lr = Math.pow(10, parseFloat(nnLRInput.value));
    for (var i = 0; i < STEPS_PER_FRAME; i++) {
      var loss = trainEpoch(network, data, lr);
      epoch++;
      lossHistory.push(loss);
    }
    redraw();
    animFrameId = requestAnimationFrame(trainingFrame);
  }

  function startTraining() {
    if (training) return;
    clearProbe();
    training = true;
    btnPlay.style.display = "none";
    btnPause.style.display = "";
    showMilestone("Le reseau apprend...", "info");
    animFrameId = requestAnimationFrame(trainingFrame);
  }

  function pauseTraining() {
    training = false;
    btnPlay.style.display = "";
    btnPause.style.display = "none";
    if (animFrameId) {
      cancelAnimationFrame(animFrameId);
      animFrameId = null;
    }
  }

  function resetNN() {
    pauseTraining();
    var numLayers = parseInt(nnLayersInput.value, 10);
    var neuronsPerLayer = parseInt(nnNeuronsInput.value, 10);
    var activationName = nnActivationSelect.value;
    network = createNetwork(numLayers, neuronsPerLayer, activationName);
    lossHistory = [];
    epoch = 0;
    epochSpan.textContent = "0";
  }

  // =========================================================================
  // Training & classification animation
  // =========================================================================

  function updateAnimButtons(state) {
    if (!animTrainBtn) return;
    if (state === "idle") {
      animTrainBtn.style.display = "";
      animClassifyBtn.style.display = "none";
      animStopBtn.style.display = "none";
      animProgressDiv.style.display = "none";
    } else if (state === "done") {
      animTrainBtn.style.display = "none";
      animClassifyBtn.style.display = "";
      animStopBtn.style.display = "none";
      animProgressDiv.style.display = "none";
    } else {
      animTrainBtn.style.display = "none";
      animClassifyBtn.style.display = "none";
      animStopBtn.style.display = "";
      animProgressDiv.style.display = "";
    }
  }

  function stopAllAnimations() {
    if (trainingAnimTimer) { clearTimeout(trainingAnimTimer); trainingAnimTimer = null; }
    if (savedFullData) { data = savedFullData; savedFullData = null; }
    trainingAnimPhase = "idle";
    classifyAnimResults = [];
    classifyAnimIndex = -1;
    ellipsoidAnimScale = 1;
    invalidateSurfaceCache();
    updateAnimButtons("idle");
  }

  function updateAnimProgress(current, total, label) {
    var pct = Math.round(current / total * 100);
    animProgressBar.style.width = pct + "%";
    animProgressText.textContent = label || (current + " / " + total);
  }

  function autoChainClassify() {
    trainingAnimTimer = setTimeout(function () {
      startClassificationAnim();
    }, 1200);
  }

  // --- Linear Training Animation ---

  function animateLinearTraining() {
    if (data.length === 0) return;
    stopAllAnimations();
    clearProbe();
    if (training) pauseTraining();

    trainingAnimPhase = "linear-training";
    linearW = [randn() * 0.5, randn() * 0.5];
    linearB = randn() * 0.1;
    updateAnimButtons("training");

    var totalSteps = 30;
    var step = 0;
    var lr = 1.0;

    showMilestone("Recherche de la meilleure ligne...", "info");

    function trainStep() {
      if (trainingAnimPhase !== "linear-training") return;
      for (var ep = 0; ep < 10; ep++) {
        var gw0 = 0, gw1 = 0, gb = 0;
        for (var i = 0; i < data.length; i++) {
          var z = linearW[0] * data[i].x + linearW[1] * data[i].y + linearB;
          var p = 1 / (1 + Math.exp(-clamp(z, -500, 500)));
          var err = p - data[i].cls;
          gw0 += err * data[i].x;
          gw1 += err * data[i].y;
          gb += err;
        }
        linearW[0] -= lr * gw0 / data.length;
        linearW[1] -= lr * gw1 / data.length;
        linearB -= lr * gb / data.length;
      }
      step++;
      updateAnimProgress(step, totalSteps, "Etape " + step + " / " + totalSteps);
      redraw();

      if (step < totalSteps) {
        trainingAnimTimer = setTimeout(trainStep, 100);
      } else {
        trainingAnimPhase = "idle";
        var acc = computeAccuracy(data, classifyLinear);
        showMilestone("Ligne trouvee ! " + (acc * 100).toFixed(1) + "% exactitude", "success");
        redraw();
        autoChainClassify();
      }
    }

    trainingAnimTimer = setTimeout(trainStep, 300);
  }

  // --- Ellipsoid Training Animation ---

  function animateEllipsoidTraining() {
    if (data.length === 0) return;
    stopAllAnimations();
    clearProbe();
    if (training) pauseTraining();

    trainingAnimPhase = "ellipsoid-fitting";
    ellipsoidModel = null;
    ellipsoidAnimScale = 0;
    updateAnimButtons("training");

    fitEllipsoid();
    if (!ellipsoidModel) {
      trainingAnimPhase = "idle";
      showMilestone("Pas assez de donnees pour les ellipses !", "info");
      updateAnimButtons("idle");
      return;
    }

    showMilestone("Formation des ellipses...", "info");

    var step = 0;
    var totalSteps = 20;

    function grow() {
      if (trainingAnimPhase !== "ellipsoid-fitting") return;
      step++;
      ellipsoidAnimScale = step / totalSteps;
      updateAnimProgress(step, totalSteps);
      redraw();

      if (step < totalSteps) {
        trainingAnimTimer = setTimeout(grow, 70);
      } else {
        ellipsoidAnimScale = 1;
        trainingAnimPhase = "idle";
        var acc = computeAccuracy(data, classifyEllipsoid);
        showMilestone("Ellipses pretes ! " + (acc * 100).toFixed(1) + "% exactitude", "success");
        redraw();
        autoChainClassify();
      }
    }

    trainingAnimTimer = setTimeout(grow, 300);
  }

  // --- KNN Training Animation ---

  function animateKNNTraining() {
    if (data.length === 0) return;
    stopAllAnimations();
    clearProbe();
    if (training) pauseTraining();

    trainingAnimPhase = "knn-adding";
    savedFullData = data.slice();
    data = [];
    updateAnimButtons("training");

    var allData = savedFullData;
    var step = 0;
    var batchSize = Math.max(1, Math.floor(allData.length / 25));

    showMilestone("KNN memorise les donnees...", "info");

    function addBatch() {
      if (trainingAnimPhase !== "knn-adding") return;
      var end = Math.min(step + batchSize, allData.length);
      for (var i = step; i < end; i++) {
        data.push(allData[i]);
      }
      step = end;
      updateAnimProgress(step, allData.length, step + " / " + allData.length + " points");
      countSpan.textContent = data.length;
      redraw();

      if (step < allData.length) {
        trainingAnimTimer = setTimeout(addBatch, 80);
      } else {
        savedFullData = null;
        trainingAnimPhase = "idle";
        showMilestone("KNN pret ! " + data.length + " points memorises.", "success");
        redraw();
        autoChainClassify();
      }
    }

    trainingAnimTimer = setTimeout(addBatch, 300);
  }

  // --- Tree Training Animation ---

  function animateTreeTraining() {
    if (data.length === 0) return;
    stopAllAnimations();
    clearProbe();
    if (training) pauseTraining();

    trainingAnimPhase = "tree-building";
    var maxD = treeMaxDepth;
    var currentDepth = 0;
    treeRoot = null;
    updateAnimButtons("training");

    showMilestone("Construction de l'arbre...", "info");
    redraw();
    if (treeCtx) drawTreeDiagram();

    function buildNextLevel() {
      if (trainingAnimPhase !== "tree-building") return;
      currentDepth++;
      treeRoot = buildTree(data, 0, currentDepth);
      updateAnimProgress(currentDepth, maxD, "Profondeur " + currentDepth + " / " + maxD);
      redraw();
      drawTreeDiagram();

      if (currentDepth < maxD) {
        trainingAnimTimer = setTimeout(buildNextLevel, 600);
      } else {
        trainingAnimPhase = "idle";
        showMilestone("Arbre construit ! Profondeur " + maxD, "success");
        autoChainClassify();
      }
    }

    trainingAnimTimer = setTimeout(buildNextLevel, 400);
  }

  // --- NN Training Animation ---

  function animateNNTraining() {
    if (data.length === 0) return;
    stopAllAnimations();
    clearProbe();
    if (training) pauseTraining();
    resetNN();

    trainingAnimPhase = "nn-training";
    var targetEpochs = parseInt(nnEpochsInput.value, 10);
    var epochsPerFrame = 5;
    var animEpoch = 0;
    updateAnimButtons("training");

    showMilestone("Le reseau apprend...", "info");

    function trainStep() {
      if (trainingAnimPhase !== "nn-training") return;
      var lr = Math.pow(10, parseFloat(nnLRInput.value));
      for (var i = 0; i < epochsPerFrame; i++) {
        var loss = trainEpoch(network, data, lr);
        epoch++;
        lossHistory.push(loss);
      }
      animEpoch += epochsPerFrame;
      updateAnimProgress(animEpoch, targetEpochs, "Epoch " + epoch);
      epochSpan.textContent = epoch;
      redraw();

      if (animEpoch < targetEpochs) {
        trainingAnimTimer = setTimeout(trainStep, 60);
      } else {
        trainingAnimPhase = "idle";
        var acc = computeAccuracy(data, function (x, y) {
          return nnPredict(network, x, y) >= 0.5 ? 1 : 0;
        });
        showMilestone("Reseau entraine ! " + epoch + " epochs, " + (acc * 100).toFixed(1) + "%", "success");
        autoChainClassify();
      }
    }

    trainingAnimTimer = setTimeout(trainStep, 300);
  }

  // --- Classification Animation ---

  function startClassificationAnim() {
    if (data.length === 0) return;
    if (trainingAnimTimer) { clearTimeout(trainingAnimTimer); trainingAnimTimer = null; }
    clearProbe();

    trainingAnimPhase = "classifying";
    classifyAnimResults = [];
    classifyAnimIndex = 0;
    updateAnimButtons("training");
    animProgressDiv.style.display = "";

    if (currentAlgo === "linear") fitLinear();
    if (currentAlgo === "ellipsoid" && !ellipsoidModel) fitEllipsoid();
    if (currentAlgo === "tree" && !treeRoot) rebuildTree();
    if (currentAlgo === "nn" && (!network || epoch === 0)) {
      resetNN();
      var lr = Math.pow(10, parseFloat(nnLRInput.value));
      var te = parseInt(nnEpochsInput.value, 10);
      for (var i = 0; i < te; i++) {
        var loss = trainEpoch(network, data, lr);
        epoch++;
        lossHistory.push(loss);
      }
    }

    showMilestone("Classification en cours...", "info");

    function classifyNext() {
      if (trainingAnimPhase !== "classifying") return;
      if (classifyAnimIndex >= data.length) {
        trainingAnimPhase = "done";
        var correct = 0;
        for (var i = 0; i < classifyAnimResults.length; i++) {
          if (classifyAnimResults[i].correct) correct++;
        }
        var total = classifyAnimResults.length;
        var pct = (correct / total * 100).toFixed(1);
        showMilestone("Exactitude : " + correct + "/" + total + " (" + pct + "%)", parseFloat(pct) >= 80 ? "success" : "info");
        updateAnimButtons("idle");
        redraw();
        return;
      }

      var pt = data[classifyAnimIndex];
      var predicted = classify(pt.x, pt.y);
      var isCorrect = predicted === pt.cls;
      classifyAnimResults.push({
        x: pt.x, y: pt.y, cls: pt.cls, predicted: predicted, correct: isCorrect
      });
      classifyAnimIndex++;

      updateAnimProgress(classifyAnimIndex, data.length);
      redraw();

      var delay = classifyAnimIndex <= 5 ? 250 : (data.length > 100 ? 15 : 40);
      trainingAnimTimer = setTimeout(classifyNext, delay);
    }

    classifyNext();
  }

  // --- Draw classification results overlay ---

  function drawClassificationResults() {
    if (classifyAnimResults.length === 0) return;

    for (var i = 0; i < classifyAnimResults.length; i++) {
      var r = classifyAnimResults[i];
      var px = dataToX(r.x);
      var py = dataToY(r.y);

      ctx.beginPath();
      ctx.arc(px, py, 9, 0, 2 * Math.PI);
      ctx.strokeStyle = r.correct ? "#22c55e" : "#ef4444";
      ctx.lineWidth = 2.5;
      ctx.stroke();

      if (!r.correct) {
        ctx.font = "bold 12px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillStyle = "#ef4444";
        ctx.fillText("✗", px + 11, py - 9);
      }
    }

    if (trainingAnimPhase === "classifying" && classifyAnimIndex < data.length) {
      var current = data[classifyAnimIndex];
      var cpx = dataToX(current.x);
      var cpy = dataToY(current.y);
      ctx.beginPath();
      ctx.arc(cpx, cpy, 13, 0, 2 * Math.PI);
      ctx.strokeStyle = "#8b5cf6";
      ctx.lineWidth = 3;
      ctx.setLineDash([4, 3]);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  // =========================================================================
  // Compare mode
  // =========================================================================

  function runCompare() {
    pauseTraining();

    // Linear
    fitLinear();
    var linearAcc = computeAccuracy(data, classifyLinear);
    var savedLinearW = linearW.slice();
    var savedLinearB = linearB;

    // Ellipsoid
    fitEllipsoid();
    ellipsoidAnimScale = 1;
    var ellipsoidAcc = ellipsoidModel ? computeAccuracy(data, classifyEllipsoid) : -1;
    var savedEllipsoidModel = ellipsoidModel;

    // KNN
    var knnAcc = computeAccuracy(data, classifyKNN);

    // Tree
    rebuildTree();
    var savedTreeRoot = treeRoot;
    var treeAcc = computeAccuracy(data, classifyTree);

    // NN — if not trained yet, auto-train
    if (!network || epoch === 0) {
      resetNN();
      var lr = Math.pow(10, parseFloat(nnLRInput.value));
      var te = parseInt(nnEpochsInput.value, 10);
      for (var i = 0; i < te; i++) {
        trainEpoch(network, data, lr);
        epoch++;
      }
    }
    var nnAcc = computeAccuracy(data, function (x, y) {
      return nnPredict(network, x, y) >= 0.5 ? 1 : 0;
    });

    var savedNetwork = network;
    var savedK = knnK;
    var savedDepth = treeMaxDepth;

    compareData = {
      linear: {
        accuracy: linearAcc,
        w: savedLinearW,
        b: savedLinearB,
        classifyFn: function (x, y) {
          if (data.length === 0) return -1;
          return (savedLinearW[0] * x + savedLinearW[1] * y + savedLinearB) >= 0 ? 1 : 0;
        }
      },
      ellipsoid: {
        accuracy: ellipsoidAcc,
        model: savedEllipsoidModel,
        classifyFn: function (x, y) {
          if (!savedEllipsoidModel || data.length === 0) return -1;
          var s0 = mahalanobisScore(x, y, savedEllipsoidModel.cls0);
          var s1 = mahalanobisScore(x, y, savedEllipsoidModel.cls1);
          return s0 >= s1 ? 0 : 1;
        }
      },
      knn: {
        accuracy: knnAcc,
        k: savedK,
        classifyFn: function (x, y) {
          if (data.length === 0) return -1;
          var k = savedK;
          if (k > data.length) k = data.length;
          var dists = [];
          for (var i = 0; i < data.length; i++) {
            var dx2 = data[i].x - x;
            var dy2 = data[i].y - y;
            dists.push({ d: dx2 * dx2 + dy2 * dy2, cls: data[i].cls });
          }
          dists.sort(function (a, b) { return a.d - b.d; });
          var votes = [0, 0];
          for (var j = 0; j < k; j++) votes[dists[j].cls]++;
          return votes[0] >= votes[1] ? 0 : 1;
        }
      },
      tree: {
        accuracy: treeAcc,
        depth: savedDepth,
        root: savedTreeRoot,
        classifyFn: function (x, y) {
          if (!savedTreeRoot) return -1;
          return treePredict(savedTreeRoot, x, y);
        }
      },
      nn: {
        accuracy: nnAcc,
        epochs: epoch,
        classifyFn: function (x, y) {
          return nnPredict(savedNetwork, x, y) >= 0.5 ? 1 : 0;
        }
      }
    };

    renderCompareResults();
  }

  function renderCompareResults() {
    if (!compareData) return;

    var entries = [
      { key: "linear", icon: "📏", name: "Lineaire", acc: compareData.linear.accuracy },
      { key: "ellipsoid", icon: "⭕", name: "Ellipsoide", acc: compareData.ellipsoid.accuracy },
      { key: "knn", icon: "🔍", name: "KNN (K=" + compareData.knn.k + ")", acc: compareData.knn.accuracy },
      { key: "tree", icon: "🌳", name: "Arbre (prof. " + compareData.tree.depth + ")", acc: compareData.tree.accuracy },
      { key: "nn", icon: "🧠", name: "Reseau (" + compareData.nn.epochs + " epochs)", acc: compareData.nn.accuracy }
    ];

    var html = "";
    for (var i = 0; i < entries.length; i++) {
      var e = entries[i];
      var active = e.key === compareViewAlgo ? " active" : "";
      var accText = e.acc >= 0 ? (e.acc * 100).toFixed(1) + "%" : "—";
      var accColor = e.acc >= 0.85 ? "#22c55e" : e.acc >= 0.65 ? "#f59e0b" : "#ef4444";
      html += '<div class="compare-card' + active + '" data-view="' + e.key + '">';
      html += '<span class="compare-algo">' + e.icon + " " + e.name + '</span>';
      html += '<span class="compare-acc" style="color:' + accColor + '">' + accText + '</span>';
      html += '</div>';
    }
    compareResults.innerHTML = html;

    var cards = compareResults.querySelectorAll(".compare-card");
    for (var i = 0; i < cards.length; i++) {
      cards[i].addEventListener("click", function () {
        snapshotSurface();
        compareViewAlgo = this.getAttribute("data-view");
        surfaceCache = null;
        renderCompareResults();
        redraw();
        fadeTransition();
      });
    }

    renderMiniSurfaces();
  }

  function renderMiniSurfaces() {
    var surfDiv = document.getElementById("algo-compare-surfaces");
    if (!surfDiv || !compareData) return;
    surfDiv.innerHTML = "";
    var algos = ["linear", "ellipsoid", "knn", "tree", "nn"];
    var labels = ["Lineaire", "Ellipsoide", "KNN", "Arbre", "Reseau"];
    var MW = 120, MH = 80;
    var res = 6;

    for (var ai = 0; ai < algos.length; ai++) {
      var algo = algos[ai];
      var cData = compareData[algo];
      if (!cData) continue;

      var wrap = document.createElement("div");
      wrap.className = "compare-mini-wrap" + (algo === compareViewAlgo ? " active" : "");
      wrap.setAttribute("data-view", algo);

      var miniC = document.createElement("canvas");
      miniC.width = MW; miniC.height = MH;
      var mCtx = miniC.getContext("2d");

      // Render mini decision surface
      var imgData = mCtx.createImageData(MW, MH);
      var pixels = imgData.data;
      for (var py = 0; py < MH; py += res) {
        for (var px = 0; px < MW; px += res) {
          var mdx = (px / MW) * 2 - 1;
          var mdy = 1 - (py / MH) * 2;
          var cls = cData.classifyFn(mdx, mdy);
          var rgba = cls === 0 ? CLS0_REGION : (cls === 1 ? CLS1_REGION : [255, 255, 255, 1]);
          var r = rgba[0], g = rgba[1], b = rgba[2], a = rgba[3];
          var endX = Math.min(px + res, MW);
          var endY = Math.min(py + res, MH);
          for (var cy = py; cy < endY; cy++) {
            for (var cx = px; cx < endX; cx++) {
              var idx = (cy * MW + cx) * 4;
              pixels[idx]     = Math.round(255 * (1 - a) + r * a);
              pixels[idx + 1] = Math.round(255 * (1 - a) + g * a);
              pixels[idx + 2] = Math.round(255 * (1 - a) + b * a);
              pixels[idx + 3] = 255;
            }
          }
        }
      }
      mCtx.putImageData(imgData, 0, 0);

      // Draw mini data points
      for (var di = 0; di < data.length; di++) {
        var p = data[di];
        var dpx = (p.x + 1) / 2 * MW;
        var dpy = (1 - (p.y + 1) / 2) * MH;
        mCtx.beginPath();
        mCtx.arc(dpx, dpy, 2, 0, 2 * Math.PI);
        mCtx.fillStyle = p.cls === 0 ? CLS0_COLOR : CLS1_COLOR;
        mCtx.fill();
      }

      wrap.appendChild(miniC);
      var lbl = document.createElement("div");
      lbl.className = "compare-mini-label";
      lbl.textContent = labels[ai];
      wrap.appendChild(lbl);
      surfDiv.appendChild(wrap);

      wrap.addEventListener("click", (function (algoKey) {
        return function () {
          snapshotSurface();
          compareViewAlgo = algoKey;
          surfaceCache = null;
          renderCompareResults();
          redraw();
          fadeTransition();
        };
      })(algo));
    }
  }

  // =========================================================================
  // Milestone display
  // =========================================================================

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

  // =========================================================================
  // Explanation card
  // =========================================================================

  function updateExplanation() {
    var info = STEP_INFO[currentStep];
    var html = '<div class="exp-title"><span class="exp-icon">' + info.icon + '</span> ' + info.title + '</div>';
    html += '<div class="exp-text">' + info.text + '</div>';
    if (info.hint) html += '<div class="exp-hint">' + info.hint + '</div>';
    explanationCard.innerHTML = html;
  }

  // =========================================================================
  // Algorithm UI switching
  // =========================================================================

  // Surface transition: crossfade from old to new
  var transitionCanvas = null;
  var transitionAlpha = 0;
  var transitionTimer = null;

  function snapshotSurface() {
    transitionCanvas = document.createElement('canvas');
    transitionCanvas.width = CW;
    transitionCanvas.height = CH;
    transitionCanvas.getContext('2d').drawImage(canvas, 0, 0);
    transitionAlpha = 1.0;
  }

  function fadeTransition() {
    if (!transitionCanvas || transitionAlpha <= 0) return;
    if (transitionTimer) cancelAnimationFrame(transitionTimer);
    function step() {
      transitionAlpha -= 0.06;
      if (transitionAlpha <= 0) {
        transitionCanvas = null;
        transitionAlpha = 0;
        return;
      }
      redraw();
      ctx.save();
      ctx.globalAlpha = transitionAlpha;
      ctx.drawImage(transitionCanvas, 0, 0);
      ctx.restore();
      transitionTimer = requestAnimationFrame(step);
    }
    transitionTimer = requestAnimationFrame(step);
  }

  function updateAlgoUI() {
    var hadSurface = currentStep >= 2 && data.length > 0;
    if (hadSurface) snapshotSurface();

    currentAlgo = algoTypeSelect.value;
    stopAllAnimations();
    clearProbe();

    if (paramsLinear) paramsLinear.style.display = currentAlgo === "linear" ? "" : "none";
    if (paramsEllipsoid) paramsEllipsoid.style.display = currentAlgo === "ellipsoid" ? "" : "none";
    paramsKnn.style.display = currentAlgo === "knn" ? "" : "none";
    paramsTree.style.display = currentAlgo === "tree" ? "" : "none";
    paramsNN.style.display = currentAlgo === "nn" ? "" : "none";
    nnVizContainer.style.display = currentAlgo === "nn" ? "" : "none";
    epochRow.style.display = currentAlgo === "nn" ? "" : "none";

    // Show/hide algorithm-specific viz panels
    if (knnVizPanel) knnVizPanel.style.display = currentAlgo === "knn" ? "" : "none";
    if (treeVizPanel) treeVizPanel.style.display = currentAlgo === "tree" ? "" : "none";

    algoDescBox.innerHTML = ALGO_DESC[currentAlgo] || "";

    if (currentAlgo === "linear") {
      fitLinear();
    } else if (currentAlgo === "ellipsoid") {
      fitEllipsoid();
      ellipsoidAnimScale = 1;
    } else if (currentAlgo === "knn") {
      knnK = parseInt(knnKInput.value, 10);
      updateKNNPanel();
    } else if (currentAlgo === "tree") {
      treeMaxDepth = parseInt(treeDepthInput.value, 10);
      rebuildTree();
      drawTreeDiagram();
    } else if (currentAlgo === "nn") {
      if (!network) resetNN();
      drawArchitecture();
      drawLossCurve();
    }

    redraw();
    if (hadSurface) fadeTransition();
  }

  // =========================================================================
  // Step navigation
  // =========================================================================

  function goToStep(step) {
    step = Math.max(1, Math.min(3, step));
    if (training) pauseTraining();
    stopAllAnimations();
    clearProbe();
    currentStep = step;

    var stepButtons = stepsBar.querySelectorAll(".step");
    for (var i = 0; i < stepButtons.length; i++) {
      var btn = stepButtons[i];
      var s = parseInt(btn.getAttribute("data-step"), 10);
      btn.classList.remove("active", "completed");
      if (s === currentStep) btn.classList.add("active");
      else if (s < currentStep) btn.classList.add("completed");
    }

    panelData.style.display = currentStep === 1 ? "" : "none";
    panelAlgo.style.display = currentStep === 2 ? "" : "none";
    panelCompare.style.display = currentStep === 3 ? "" : "none";

    // Show click hint in step 2
    if (clickHint) clickHint.style.display = currentStep === 2 ? "" : "none";

    if (currentStep === 2) {
      updateAlgoUI();
    }

    if (currentStep === 3) {
      nnVizContainer.style.display = "none";
      if (knnVizPanel) knnVizPanel.style.display = "none";
      if (treeVizPanel) treeVizPanel.style.display = "none";
      runCompare();
    }

    if (currentStep !== 2 || currentAlgo !== "nn") {
      nnVizContainer.style.display = "none";
    }
    if (currentStep !== 2 || currentAlgo !== "knn") {
      if (knnVizPanel) knnVizPanel.style.display = "none";
    }
    if (currentStep !== 2 || currentAlgo !== "tree") {
      if (treeVizPanel) treeVizPanel.style.display = "none";
    }

    updateExplanation();
    redraw();
  }

  // =========================================================================
  // Event wiring — Step navigation
  // =========================================================================

  var stepBarBtns = stepsBar.querySelectorAll(".step");
  for (var si = 0; si < stepBarBtns.length; si++) {
    stepBarBtns[si].addEventListener("click", function () {
      var target = parseInt(this.getAttribute("data-step"), 10);
      if (!isNaN(target)) goToStep(target);
    });
  }

  var nnSection = document.getElementById("nn");
  var navBtns = nnSection.querySelectorAll("[data-goto]");
  for (var ni = 0; ni < navBtns.length; ni++) {
    navBtns[ni].addEventListener("click", function () {
      if (this.classList.contains("algo-preset")) return;
      var target = parseInt(this.getAttribute("data-goto"), 10);
      if (!isNaN(target)) goToStep(target);
    });
  }

  // =========================================================================
  // Event wiring — Canvas click-to-explore
  // =========================================================================

  canvas.addEventListener("click", function (e) {
    if (data.length === 0) return;
    var rect = canvas.getBoundingClientRect();
    var scaleX = CW / rect.width;
    var scaleY = CH / rect.height;
    var px = (e.clientX - rect.left) * scaleX;
    var py = (e.clientY - rect.top) * scaleY;
    var dx = xToData(px);
    var dy = yToData(py);

    // Check if click is near a misclassified data point
    var nearestPt = null, nearestDist = Infinity;
    for (var i = 0; i < data.length; i++) {
      var dd = Math.hypot(dataToX(data[i].x) - px, dataToY(data[i].y) - py);
      if (dd < nearestDist) { nearestDist = dd; nearestPt = data[i]; }
    }

    var activeAlgo = currentStep === 3 ? compareViewAlgo : currentAlgo;
    var classifyFn = (currentStep === 3 && compareData) ? compareData[activeAlgo].classifyFn : classify;
    if (nearestPt && nearestDist < 15 && classifyFn(nearestPt.x, nearestPt.y) !== nearestPt.cls) {
      misclassTooltip = nearestPt;
      if (misclassTimer) clearTimeout(misclassTimer);
      misclassTimer = setTimeout(function () { misclassTooltip = null; redraw(); }, 4000);
      redraw();
      return;
    }

    misclassTooltip = null;
    if (currentStep !== 2) return;

    if (currentAlgo === "linear") {
      startLinearProbe(dx, dy);
    } else if (currentAlgo === "ellipsoid") {
      startEllipsoidProbe(dx, dy);
    } else if (currentAlgo === "knn") {
      startKNNAnimation(dx, dy);
    } else if (currentAlgo === "tree") {
      startTreeAnimation(dx, dy);
    } else if (currentAlgo === "nn") {
      startNNAnimation(dx, dy);
    }
  });

  // =========================================================================
  // Event wiring — Dataset presets
  // =========================================================================

  var presetBtns = document.querySelectorAll(".algo-preset[data-preset]");
  for (var pi = 0; pi < presetBtns.length; pi++) {
    presetBtns[pi].addEventListener("click", function () {
      var presetName = this.getAttribute("data-preset");
      if (!PRESETS[presetName]) return;

      for (var j = 0; j < presetBtns.length; j++) presetBtns[j].classList.remove("active");
      this.classList.add("active");

      currentDataset = presetName;
      data = PRESETS[presetName]();
      treeRoot = null;
      ellipsoidModel = null;
      if (network) resetNN();
      compareData = null;
      stopAllAnimations();
      clearProbe();

      showMilestone("Donnees chargees ! " + data.length + " points.", "success");
      redraw();
    });
  }

  // =========================================================================
  // Event wiring — Algorithm selector
  // =========================================================================

  algoTypeSelect.addEventListener("change", updateAlgoUI);

  // KNN slider
  knnKInput.addEventListener("input", function () {
    knnK = parseInt(knnKInput.value, 10);
    knnKVal.textContent = knnK;
    clearProbe();
    if (knnVizPanel) updateKNNPanel();
    redraw();
  });

  // Tree slider
  treeDepthInput.addEventListener("input", function () {
    treeMaxDepth = parseInt(treeDepthInput.value, 10);
    treeDepthVal.textContent = treeMaxDepth;
    clearProbe();
    rebuildTree();
    drawTreeDiagram();
    redraw();
  });

  // NN sliders
  nnLayersInput.addEventListener("input", function () {
    nnLayersVal.textContent = nnLayersInput.value;
    clearProbe();
    resetNN();
    redraw();
  });
  nnNeuronsInput.addEventListener("input", function () {
    nnNeuronsVal.textContent = nnNeuronsInput.value;
    clearProbe();
    resetNN();
    redraw();
  });
  nnActivationSelect.addEventListener("change", function () {
    clearProbe();
    resetNN();
    redraw();
  });
  nnLRInput.addEventListener("input", function () {
    var lr = Math.pow(10, parseFloat(nnLRInput.value));
    nnLRVal.textContent = lr.toFixed(4);
  });

  nnEpochsInput.addEventListener("input", function () {
    nnEpochsVal.textContent = nnEpochsInput.value;
  });

  btnPlay.addEventListener("click", startTraining);
  btnPause.addEventListener("click", pauseTraining);
  btnReset.addEventListener("click", function () {
    resetNN();
    redraw();
  });

  // =========================================================================
  // Event wiring — Compare
  // =========================================================================

  runAllBtn.addEventListener("click", function () {
    resetNN();
    runCompare();
    redraw();
  });

  // =========================================================================
  // Event wiring — Training & classification animation
  // =========================================================================

  animTrainBtn.addEventListener("click", function () {
    if (data.length === 0) {
      showMilestone("Choisis d'abord un jeu de donnees !", "info");
      return;
    }
    if (currentAlgo === "linear") animateLinearTraining();
    else if (currentAlgo === "ellipsoid") animateEllipsoidTraining();
    else if (currentAlgo === "knn") animateKNNTraining();
    else if (currentAlgo === "tree") animateTreeTraining();
    else if (currentAlgo === "nn") animateNNTraining();
  });

  animClassifyBtn.addEventListener("click", function () {
    startClassificationAnim();
  });

  animStopBtn.addEventListener("click", function () {
    stopAllAnimations();
    redraw();
  });

  // =========================================================================
  // Initialization
  // =========================================================================

  data = generateCookies();
  currentDataset = "cookies";
  goToStep(1);

})();
