/**
 * cnn-explorer.js
 * Step-by-step guided CNN explorer for kids.
 * Pre-computed data loaded from manifest.json.
 * Animation rendered in-browser (no precomputed frames).
 * All UI text in French; code in English.
 */
(function () {
  'use strict';

  var DATA_ROOT = 'data/';
  var MANIFEST_URL = DATA_ROOT + 'manifest.json';

  // =========================================================================
  // Animation config
  // =========================================================================
  var ANIM_PHASES = [
    { key: 'input', desc: "L'image brute : 224x224 pixels. Chaque pixel = 3 nombres (R, G, B)." },
    { key: 'rgb', desc: "Le CNN decompose l'image en 3 canaux de couleur." },
    { key: 'conv', desc: "Un filtre 3x3 glisse sur l'image pour detecter des motifs." },
    { key: 'pool', desc: "On reduit la taille en gardant le maximum de chaque zone 2x2." },
    { key: 'features', desc: "Apres plusieurs couches, le CNN voit des concepts abstraits." },
    { key: 'predict', desc: "Toutes les features sont combinees pour la prediction finale." }
  ];

  var KERNELS = [
    { name: 'Sobel V',  color: '#ec4899', data: [[1,0,-1],[2,0,-2],[1,0,-1]] },
    { name: 'Sobel H',  color: '#f59e0b', data: [[1,2,1],[0,0,0],[-1,-2,-1]] },
    { name: 'Diagonal', color: '#8b5cf6', data: [[2,1,0],[1,0,-1],[0,-1,-2]] },
    { name: 'Coins',    color: '#06b6d4', data: [[0,-1,0],[-1,2,-1],[0,-1,0]] },
    { name: 'Formes',   color: '#10b981', data: [[-1,-1,-1],[-1,2,-1],[-1,-1,-1]] },
    { name: 'Patterns', color: '#f43f5e', data: [[-2,-1,0],[-1,1,1],[0,1,2]] },
  ];

  var LAYER_NAMES = ['layer2', 'layer3', 'layer4'];

  // =========================================================================
  // Step explanations
  // =========================================================================
  var STEP_INFO = {
    1: {
      icon: "👽",
      title: "Etape 1 : Choisissez un alien",
      text: "Voici des images d'aliens fictifs de 4 especes differentes. Un reseau de neurones convolutif (CNN) a appris a les reconnaitre. Cliquez sur une image pour voir si l'IA devine correctement son espece !",
      hint: "Bordures vertes = correctement classees, rouges = erreurs de l'IA."
    },
    2: {
      icon: "🔮",
      title: "Etape 2 : La prediction de l'IA",
      text: "L'IA attribue une probabilite a chaque espece. La barre la plus haute est son choix final. Est-ce que l'IA a raison ?",
      hint: "Filtrez par 'Erreurs' pour trouver les images ou l'IA se trompe !"
    },
    3: {
      icon: "🔥",
      title: "Etape 3 : Ou regarde l'IA ?",
      text: "Grace a <strong>Grad-CAM</strong>, on visualise ce que chaque couche regarde. En bas, comparez : <strong>l'IA regarde des zones differentes selon l'espece qu'elle cherche !</strong>",
      hint: "Comparez les 4 especes : les zones chaudes sont-elles aux memes endroits ?"
    },
    4: {
      icon: "🧠",
      title: "Etape 4 : Dans le cerveau du CNN",
      text: "Explorez comment un CNN traite l'image <strong>couche par couche</strong>. Cliquez sur les phases pour voir chaque etape : de l'image brute jusqu'a la prediction !",
      hint: "Phase Convolution : appuyez sur ▶ pour voir le filtre glisser sur l'image en temps reel !"
    }
  };

  // =========================================================================
  // State
  // =========================================================================
  var manifest = null;
  var currentFilter = 'all';
  var selectedImage = null;
  var currentStep = 1;

  var originalImageData = null;
  var grayscaleData = null;
  var classLayerHeatmaps = {};
  var selectedSpecies = null;
  var heatmapCache = {};

  var milestoneTimer = null;
  var firstSelectShown = false;
  var errorFoundShown = false;
  var gradcamExploredShown = false;

  // =========================================================================
  // DOM references
  // =========================================================================
  function $(id) { return document.getElementById(id); }

  var stepsBar        = $('cnn-steps');
  var explanationCard = $('cnn-explanation');
  var milestoneCard   = $('cnn-milestone');

  var gallery        = $('cnn-gallery');
  var statsCard      = $('cnn-stats');
  var totalEl        = $('cnn-total');
  var accEl          = $('cnn-acc');

  var sidebarGradcam = $('cnn-sidebar-gradcam');
  var navNext        = $('cnn-nav-next');
  var nextBtn        = $('cnn-next-btn');

  var step1Panel     = $('cnn-step1-panel');
  var step2Panel     = $('cnn-step2-panel');
  var step3Panel     = $('cnn-step3-panel');
  var step4Panel     = $('cnn-step4-panel');

  var originalImg    = $('cnn-original');
  var predictionDiv  = $('cnn-prediction');

  var originalImgS3    = $('cnn-original-step3');
  var predictionDivS3  = $('cnn-prediction-step3');

  var originalCanvas   = $('cnn-original-canvas');
  var layer2Canvas     = $('cnn-layer2-canvas');
  var layer3Canvas     = $('cnn-layer3-canvas');
  var layer4Canvas     = $('cnn-layer4-canvas');

  var strengthSlider   = $('cnn-overlay-strength');
  var strengthVal      = $('cnn-overlay-val');

  var animCanvas       = $('cnn-anim-canvas');

  // Per-species canvases
  var clsCanvases = {
    Krythik:   $('cnn-cls-krythik'),
    Abyssal:   $('cnn-cls-abyssal'),
    Anthroide: $('cnn-cls-anthroide'),
    Fluffony:  $('cnn-cls-fluffony')
  };

  // =========================================================================
  // Jet colormap
  // =========================================================================
  function jet(t) {
    var r, g, b;
    if (t < 0.125) {
      r = 0; g = 0; b = 0.5 + t * 4;
    } else if (t < 0.375) {
      r = 0; g = (t - 0.125) * 4; b = 1;
    } else if (t < 0.625) {
      r = (t - 0.375) * 4; g = 1; b = 1 - (t - 0.375) * 4;
    } else if (t < 0.875) {
      r = 1; g = 1 - (t - 0.625) * 4; b = 0;
    } else {
      r = 1 - (t - 0.875) * 4; g = 0; b = 0;
    }
    return [
      Math.min(255, Math.max(0, Math.round(r * 255))),
      Math.min(255, Math.max(0, Math.round(g * 255))),
      Math.min(255, Math.max(0, Math.round(b * 255)))
    ];
  }

  // =========================================================================
  // Helpers
  // =========================================================================
  function loadImage(src) {
    return new Promise(function (resolve, reject) {
      var img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = function () { resolve(img); };
      img.onerror = function () { reject(new Error('Failed to load ' + src)); };
      img.src = src;
    });
  }

  function getImageData224(img) {
    var c = document.createElement('canvas');
    c.width = 224; c.height = 224;
    var ctx = c.getContext('2d');
    ctx.drawImage(img, 0, 0, 224, 224);
    return ctx.getImageData(0, 0, 224, 224);
  }

  function grayscaleToFloat(img) {
    var c = document.createElement('canvas');
    c.width = 224; c.height = 224;
    var ctx = c.getContext('2d');
    ctx.drawImage(img, 0, 0, 224, 224);
    var data = ctx.getImageData(0, 0, 224, 224).data;
    var arr = new Float32Array(224 * 224);
    for (var i = 0; i < arr.length; i++) {
      arr[i] = data[i * 4] / 255;
    }
    return arr;
  }

  function computeGrayscale(imageData) {
    var d = imageData.data;
    var len = d.length / 4;
    var gray = new Float32Array(len);
    for (var i = 0; i < len; i++) {
      gray[i] = (0.299 * d[i*4] + 0.587 * d[i*4+1] + 0.114 * d[i*4+2]) / 255;
    }
    return gray;
  }

  function applyKernel3x3(gray, w, h, kernel) {
    var out = new Float32Array(w * h);
    for (var y = 1; y < h - 1; y++) {
      for (var x = 1; x < w - 1; x++) {
        var sum = 0;
        for (var ky = -1; ky <= 1; ky++) {
          for (var kx = -1; kx <= 1; kx++) {
            sum += gray[(y + ky) * w + (x + kx)] * kernel[ky + 1][kx + 1];
          }
        }
        out[y * w + x] = sum;
      }
    }
    return out;
  }

  // =========================================================================
  // Milestone display
  // =========================================================================
  function showMilestone(text, type) {
    if (milestoneTimer) clearTimeout(milestoneTimer);
    milestoneCard.textContent = text;
    milestoneCard.className = 'milestone-card ' + (type || 'info');
    milestoneCard.style.display = '';
    milestoneTimer = setTimeout(function () {
      milestoneCard.style.display = 'none';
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
  // Step navigation
  // =========================================================================
  function goToStep(step) {
    step = Math.max(1, Math.min(4, step));
    currentStep = step;
    cancelAnim();

    var stepButtons = stepsBar.querySelectorAll('.step');
    for (var i = 0; i < stepButtons.length; i++) {
      var btn = stepButtons[i];
      var s = parseInt(btn.getAttribute('data-step'), 10);
      btn.classList.remove('active', 'completed');
      if (s === currentStep) btn.classList.add('active');
      else if (s < currentStep) btn.classList.add('completed');
    }

    step1Panel.style.display = currentStep === 1 ? '' : 'none';
    step2Panel.style.display = currentStep === 2 ? '' : 'none';
    step3Panel.style.display = currentStep === 3 ? '' : 'none';
    step4Panel.style.display = currentStep === 4 ? '' : 'none';
    sidebarGradcam.style.display = currentStep === 3 ? '' : 'none';

    navNext.style.display = (currentStep < 4 && selectedImage) ? '' : 'none';

    updateExplanation();

    if (currentStep === 3 && selectedImage) renderCanvases();
    if (currentStep === 4 && selectedImage) {
      enterPhase(0);
    }
  }

  // =========================================================================
  // Gallery
  // =========================================================================
  function buildGallery() {
    if (!manifest) return;
    gallery.innerHTML = '';
    var images = manifest.images;
    var correct = 0, total = images.length;

    images.forEach(function (img) {
      if (img.is_correct) correct++;
      if (currentFilter === 'correct' && !img.is_correct) return;
      if (currentFilter === 'wrong' && img.is_correct) return;

      var thumb = document.createElement('img');
      thumb.className = 'cnn-thumb' + (img.is_correct ? ' correct' : ' wrong');
      thumb.src = DATA_ROOT + 'aliens/' + img.filename;
      thumb.alt = img.true_label;
      thumb.title = img.predicted + ' (' + (img.confidence * 100).toFixed(0) + '%)';
      thumb.dataset.id = img.id;
      if (selectedImage && selectedImage.id === img.id) thumb.classList.add('selected');
      thumb.addEventListener('click', function () { selectImage(img); });
      gallery.appendChild(thumb);
    });

    statsCard.style.display = '';
    totalEl.textContent = total;
    var accPct = (correct / total * 100).toFixed(1);
    accEl.textContent = accPct + '%';
    accEl.style.color = correct / total >= 0.85 ? '#22c55e' : correct / total >= 0.65 ? '#f59e0b' : '#ef4444';
  }

  document.querySelectorAll('.cnn-filter').forEach(function (btn) {
    btn.addEventListener('click', function () {
      document.querySelectorAll('.cnn-filter').forEach(function (b) {
        b.classList.remove('active', 'btn-primary');
        b.classList.add('btn-outline');
      });
      btn.classList.add('active', 'btn-primary');
      btn.classList.remove('btn-outline');
      currentFilter = btn.dataset.filter;
      buildGallery();
    });
  });

  // =========================================================================
  // Image selection
  // =========================================================================
  function selectImage(imgData) {
    selectedImage = imgData;

    gallery.querySelectorAll('.cnn-thumb').forEach(function (t) {
      t.classList.toggle('selected', Number(t.dataset.id) === imgData.id);
    });

    if (!firstSelectShown) {
      firstSelectShown = true;
      var info = manifest.species_info[imgData.predicted] || {};
      showMilestone((info.emoji || '') + ' Alien selectionne ! Voyons ce que l\'IA en pense...', 'info');
    }
    if (!errorFoundShown && !imgData.is_correct) {
      errorFoundShown = true;
      showMilestone('L\'IA s\'est trompee ! Explorez les etapes pour comprendre pourquoi.', 'wow');
    }

    originalImg.src = DATA_ROOT + 'aliens/' + imgData.filename;
    buildPrediction(imgData, predictionDiv);
    originalImgS3.src = DATA_ROOT + 'aliens/' + imgData.filename;
    buildPrediction(imgData, predictionDivS3);

    // Load original + all (class × layer) heatmaps (with cache)
    var cacheKey = imgData.id;
    if (heatmapCache[cacheKey]) {
      var cached = heatmapCache[cacheKey];
      originalImageData = cached.originalImageData;
      grayscaleData = cached.grayscaleData;
      classLayerHeatmaps = cached.classLayerHeatmaps;
      selectedSpecies = imgData.predicted;
      activateSpeciesButton(selectedSpecies);
      renderCanvases();
      if (currentStep === 4) enterPhase(animPhase);
    } else {
      var cl = imgData.class_layers || {};
      var promises = [loadImage(DATA_ROOT + 'aliens/' + imgData.filename)];
      var loadOrder = [];

      manifest.classes.forEach(function (cls) {
        LAYER_NAMES.forEach(function (layer) {
          var path = (cl[cls] && cl[cls][layer]) ? cl[cls][layer] : imgData.heatmap;
          promises.push(loadImage(DATA_ROOT + path));
          loadOrder.push({ cls: cls, layer: layer });
        });
      });

      Promise.all(promises).then(function (imgs) {
        originalImageData = getImageData224(imgs[0]);
        grayscaleData = computeGrayscale(originalImageData);

        classLayerHeatmaps = {};
        for (var i = 0; i < loadOrder.length; i++) {
          var entry = loadOrder[i];
          if (!classLayerHeatmaps[entry.cls]) classLayerHeatmaps[entry.cls] = {};
          classLayerHeatmaps[entry.cls][entry.layer] = grayscaleToFloat(imgs[1 + i]);
        }

        heatmapCache[cacheKey] = {
          originalImageData: originalImageData,
          grayscaleData: grayscaleData,
          classLayerHeatmaps: classLayerHeatmaps
        };

        selectedSpecies = imgData.predicted;
        activateSpeciesButton(selectedSpecies);
        renderCanvases();
        if (currentStep === 4) enterPhase(animPhase);
      });
    }

    if (currentStep === 1) {
      goToStep(2);
    } else {
      if (currentStep < 4) navNext.style.display = '';
      if (currentStep === 3) renderCanvases();
      if (currentStep === 4) {
        enterPhase(0);
      }
    }
  }

  // =========================================================================
  // Prediction panel
  // =========================================================================
  function buildPrediction(imgData, container) {
    var info = manifest.species_info;
    var trueInfo = info[imgData.true_label] || {};
    var predInfo = info[imgData.predicted] || {};
    var isCorrect = imgData.is_correct;
    var html = '';

    html += '<div class="cnn-pred-header ' + (isCorrect ? 'cnn-pred-correct' : 'cnn-pred-wrong') + '">';
    html += '<span class="cnn-pred-status">' + (isCorrect ? '&#x2705; Correct !' : '&#x274C; Erreur') + '</span>';
    html += '<div><strong>Vrai :</strong> ' + (trueInfo.emoji || '') + ' ' + imgData.true_label + '</div>';
    html += '<div><strong>Predit :</strong> ' + (predInfo.emoji || '') + ' ' + imgData.predicted;
    html += ' <em>(' + (imgData.confidence * 100).toFixed(1) + '%)</em></div>';
    html += '</div>';

    html += '<div class="cnn-prob-bars">';
    manifest.classes.forEach(function (cls) {
      var prob = imgData.probabilities[cls] || 0;
      var specInfo = info[cls] || {};
      var color = specInfo.color || '#6b7280';
      var pct = (prob * 100).toFixed(1);
      html += '<div class="cnn-prob-row' + (cls === imgData.predicted ? ' predicted' : '') + '">';
      html += '<span class="cnn-prob-label">' + (specInfo.emoji || '') + ' ' + cls + '</span>';
      html += '<div class="cnn-prob-track"><div class="cnn-prob-fill" style="width:0%;background:' + color + '" data-target-width="' + pct + '%"></div></div>';
      html += '<span class="cnn-prob-pct">' + pct + '%</span>';
      html += '</div>';
    });
    html += '</div>';
    container.innerHTML = html;

    requestAnimationFrame(function () {
      var fills = container.querySelectorAll('.cnn-prob-fill');
      for (var i = 0; i < fills.length; i++) fills[i].style.width = fills[i].getAttribute('data-target-width');
    });
  }

  // =========================================================================
  // Canvas rendering — Grad-CAM overlays
  // =========================================================================
  function renderOverlay(canvas, heatmap, origPx, strength) {
    if (!canvas || !heatmap) return;
    var W = 224, H = 224, len = W * H;
    var ctx = canvas.getContext('2d');
    var imgData = ctx.createImageData(W, H);
    var d = imgData.data;
    for (var i = 0; i < len; i++) {
      var px = i * 4;
      var jc = jet(heatmap[i]);
      d[px]     = Math.round(origPx[px]     * (1 - strength) + jc[0] * strength);
      d[px + 1] = Math.round(origPx[px + 1] * (1 - strength) + jc[1] * strength);
      d[px + 2] = Math.round(origPx[px + 2] * (1 - strength) + jc[2] * strength);
      d[px + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
  }

  function renderCanvases() {
    if (!originalImageData || !selectedSpecies || !classLayerHeatmaps[selectedSpecies]) return;
    var strength = parseFloat(strengthSlider.value);
    var origPx = originalImageData.data;
    var speciesData = classLayerHeatmaps[selectedSpecies];

    if (originalCanvas) originalCanvas.getContext('2d').putImageData(originalImageData, 0, 0);
    renderOverlay(layer2Canvas, speciesData.layer2, origPx, strength);
    renderOverlay(layer3Canvas, speciesData.layer3, origPx, strength);
    renderOverlay(layer4Canvas, speciesData.layer4, origPx, strength);

    // Per-species comparison: show layer4 of each class
    manifest.classes.forEach(function (cls) {
      if (classLayerHeatmaps[cls] && classLayerHeatmaps[cls].layer4 && clsCanvases[cls]) {
        renderOverlay(clsCanvases[cls], classLayerHeatmaps[cls].layer4, origPx, strength);
      }
    });
  }

  strengthSlider.addEventListener('input', function () {
    strengthVal.textContent = parseFloat(this.value).toFixed(2);
    renderCanvases();
    if (!gradcamExploredShown) {
      gradcamExploredShown = true;
      showMilestone('Augmentez pour mieux voir les differences entre couches et especes !', 'success');
    }
  });

  function activateSpeciesButton(species) {
    document.querySelectorAll('.cnn-species-btn').forEach(function (b) {
      b.classList.toggle('active', b.getAttribute('data-species') === species);
    });
  }

  // Crossfade transition for layer canvases
  var fadeAnimId = null;
  function crossfadeToSpecies(newSpecies) {
    if (!classLayerHeatmaps[newSpecies] || !originalImageData) return;
    var oldSpecies = selectedSpecies;
    selectedSpecies = newSpecies;
    if (!oldSpecies || !classLayerHeatmaps[oldSpecies]) { renderCanvases(); return; }

    var strength = parseFloat(strengthSlider.value);
    var origPx = originalImageData.data;
    var oldData = classLayerHeatmaps[oldSpecies];
    var newData = classLayerHeatmaps[newSpecies];
    var duration = 400;
    var start = null;
    if (fadeAnimId) cancelAnimationFrame(fadeAnimId);

    function blendOverlay(canvas, hmOld, hmNew, t) {
      if (!canvas || !hmOld || !hmNew) return;
      var W = 224, H = 224, len = W * H;
      var ctx = canvas.getContext('2d');
      var imgData = ctx.createImageData(W, H);
      var d = imgData.data;
      for (var i = 0; i < len; i++) {
        var px = i * 4;
        var val = hmOld[i] * (1 - t) + hmNew[i] * t;
        var jc = jet(val);
        d[px]     = Math.round(origPx[px]     * (1 - strength) + jc[0] * strength);
        d[px + 1] = Math.round(origPx[px + 1] * (1 - strength) + jc[1] * strength);
        d[px + 2] = Math.round(origPx[px + 2] * (1 - strength) + jc[2] * strength);
        d[px + 3] = 255;
      }
      ctx.putImageData(imgData, 0, 0);
    }

    function step(ts) {
      if (!start) start = ts;
      var t = Math.min(1, (ts - start) / duration);
      var ease = t * t * (3 - 2 * t);
      blendOverlay(layer2Canvas, oldData.layer2, newData.layer2, ease);
      blendOverlay(layer3Canvas, oldData.layer3, newData.layer3, ease);
      blendOverlay(layer4Canvas, oldData.layer4, newData.layer4, ease);
      if (t < 1) { fadeAnimId = requestAnimationFrame(step); }
      else { fadeAnimId = null; renderCanvases(); }
    }
    fadeAnimId = requestAnimationFrame(step);
  }

  // Species buttons: switch which species the layer flow canvases display
  document.querySelectorAll('.cnn-species-btn').forEach(function (btn) {
    btn.addEventListener('click', function () {
      var species = btn.getAttribute('data-species');
      if (!species || !classLayerHeatmaps[species] || species === selectedSpecies) return;
      activateSpeciesButton(species);
      crossfadeToSpecies(species);
    });
  });


  // =========================================================================
  // Step 4: Animated CNN Explorer
  // =========================================================================
  var phaseBar = $('cnn-phase-bar');
  var phaseDesc = $('cnn-phase-desc');
  var convControls = $('cnn-conv-controls');
  var convPlayBtn = $('cnn-conv-play');
  var convSpeedInput = $('cnn-conv-speed');

  var kernelEditor = $('cnn-kernel-editor');
  var kernelGrid = $('cnn-kernel-grid');
  var kernelResetBtn = $('cnn-kernel-reset');
  var customKernel = null;
  var currentFilterIdx = 0;
  var KERNEL_VALUES = [-2, -1, 0, 1, 2];

  var animPhase = 0;
  var animRafId = null;
  var animT = 0;
  var animStartTime = 0;

  var CONV_GRID = 10;
  var CONV_STEP = Math.floor(224 / CONV_GRID);
  var CONV_TOTAL = CONV_GRID * CONV_GRID;
  var CONV_SPEEDS = [40, 20, 10, 5, 0];

  var convDone = 0;
  var convRunning = false;
  var convLastTime = 0;
  var convAccum = 0;
  var convOutputCells = null;

  var ARCH = [
    { label: 'Image', color: '#3b82f6', phases: [0, 1] },
    { label: 'Conv1', color: '#8b5cf6', phases: [2] },
    { label: 'Pool', color: '#06b6d4', phases: [3] },
    { label: 'Conv2', color: '#8b5cf6', phases: [2] },
    { label: 'Pool', color: '#06b6d4', phases: [3] },
    { label: 'Conv3', color: '#ec4899', phases: [2, 4] },
    { label: 'Pool', color: '#06b6d4', phases: [3] },
    { label: 'Dense', color: '#f59e0b', phases: [5] },
    { label: 'Sortie', color: '#22c55e', phases: [5] }
  ];

  function drawArchBar(ctx, W, barY, activePhase) {
    ctx.fillStyle = '#f9fafb';
    ctx.fillRect(0, barY, W, 55);
    ctx.strokeStyle = '#e5e7eb';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, barY);
    ctx.lineTo(W, barY);
    ctx.stroke();

    var n = ARCH.length;
    var bw = 58, gap = 10;
    var totalW = n * bw + (n - 1) * gap;
    var sx = (W - totalW) / 2;

    for (var i = 0; i < n; i++) {
      var a = ARCH[i];
      var x = sx + i * (bw + gap);
      var active = a.phases.indexOf(activePhase) >= 0;
      var past = false;
      for (var p = 0; p < a.phases.length; p++) {
        if (a.phases[p] < activePhase) past = true;
      }

      ctx.fillStyle = (active || past) ? a.color + '25' : '#f3f4f6';
      ctx.strokeStyle = active ? a.color : (past ? a.color + '80' : '#d1d5db');
      ctx.lineWidth = active ? 2.5 : 1;
      ctx.fillRect(x, barY + 10, bw, 24);
      ctx.strokeRect(x, barY + 10, bw, 24);

      ctx.fillStyle = active ? a.color : (past ? a.color : '#9ca3af');
      ctx.font = (active ? 'bold ' : '') + '10px sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(a.label, x + bw / 2, barY + 26);

      if (i < n - 1) {
        ctx.fillStyle = (past || active) ? '#9ca3af' : '#d1d5db';
        ctx.font = '14px sans-serif';
        ctx.fillText('→', x + bw + gap / 2, barY + 26);
      }
    }
  }

  function drawImageOnCanvas(ctx, x, y, size) {
    var c = document.createElement('canvas');
    c.width = 224; c.height = 224;
    c.getContext('2d').putImageData(originalImageData, 0, 0);
    ctx.drawImage(c, x, y, size, size);
  }

  function drawLabel(ctx, text, x, y, color, fontSize) {
    ctx.fillStyle = color || '#374151';
    ctx.font = (fontSize || 13) + 'px -apple-system, BlinkMacSystemFont, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(text, x, y);
  }

  function cancelAnim() {
    if (animRafId) { cancelAnimationFrame(animRafId); animRafId = null; }
    convRunning = false;
  }

  function enterPhase(phase) {
    cancelAnim();
    animPhase = phase;
    animT = 0;
    animStartTime = 0;
    convDone = 0;
    convRunning = false;
    convOutputCells = [];

    if (phaseBar) {
      var btns = phaseBar.querySelectorAll('.cnn-phase-btn');
      for (var i = 0; i < btns.length; i++) {
        if (i === phase) {
          btns[i].classList.add('btn-primary');
          btns[i].classList.remove('btn-outline');
        } else {
          btns[i].classList.remove('btn-primary');
          btns[i].classList.add('btn-outline');
        }
      }
    }

    if (convControls) convControls.style.display = phase === 2 ? '' : 'none';
    if (kernelEditor) kernelEditor.style.display = phase === 2 ? '' : 'none';
    if (convPlayBtn) convPlayBtn.textContent = '▶';

    if (phaseDesc) phaseDesc.textContent = ANIM_PHASES[phase].desc;

    if (phase === 2) {
      buildKernelGrid(currentFilterIdx);
      computeAllConvCells();
      drawConvFrame();
    } else {
      startPhaseAnim();
    }
  }

  function startPhaseAnim() {
    animStartTime = performance.now();
    var durations = [2500, 3000, 0, 2500, 2000, 2500];
    var dur = durations[animPhase] || 2000;

    function tick(ts) {
      if (animStartTime === 0) animStartTime = ts;
      animT = Math.min(1, (ts - animStartTime) / dur);
      drawPhase();
      if (animT < 1) animRafId = requestAnimationFrame(tick);
    }
    animRafId = requestAnimationFrame(tick);
  }

  function drawPhase() {
    if (!selectedImage || !originalImageData) return;
    var ctx = animCanvas.getContext('2d');
    var W = animCanvas.width, H = animCanvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, W, H);

    var cH = H - 60;
    drawArchBar(ctx, W, cH + 5, animPhase);

    switch (animPhase) {
      case 0: drawPhase_Input(ctx, W, cH); break;
      case 1: drawPhase_RGB(ctx, W, cH); break;
      case 3: drawPhase_Pool(ctx, W, cH); break;
      case 4: drawPhase_Features(ctx, W, cH); break;
      case 5: drawPhase_Predict(ctx, W, cH); break;
    }
  }

  // ---- Phase 0: Input ----
  function drawPhase_Input(ctx, W, H) {
    var size = Math.min(H - 60, 240);
    var imgX = 25;
    drawImageOnCanvas(ctx, imgX, 25, size);
    ctx.strokeStyle = '#667eea';
    ctx.lineWidth = 3;
    ctx.strokeRect(imgX - 2, 23, size + 4, size + 4);
    drawLabel(ctx, '224 × 224 pixels', imgX + size / 2, size + 45, '#667eea', 14);

    var zoomX = imgX + size + 50;
    var zoomY = 25;
    var patchN = 6;
    var cellSz = Math.min(36, (W - zoomX - 20) / patchN);
    var patchStart = 109;
    var origPx = originalImageData.data;

    var pxPerCell = size / 224;
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 2;
    ctx.setLineDash([4, 3]);
    ctx.strokeRect(imgX + patchStart * pxPerCell, 25 + patchStart * pxPerCell, patchN * pxPerCell, patchN * pxPerCell);
    ctx.setLineDash([]);

    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(imgX + (patchStart + patchN) * pxPerCell, 25 + patchStart * pxPerCell);
    ctx.lineTo(zoomX, zoomY);
    ctx.stroke();

    var fadeIn = Math.min(1, animT * 3);
    ctx.globalAlpha = fadeIn;
    drawLabel(ctx, 'Zoom : chaque case = 1 pixel', zoomX + patchN * cellSz / 2, zoomY - 10, '#f59e0b', 13);

    for (var r = 0; r < patchN; r++) {
      for (var c = 0; c < patchN; c++) {
        var px = ((patchStart + r) * 224 + (patchStart + c)) * 4;
        var red = origPx[px], green = origPx[px + 1], blue = origPx[px + 2];
        var cx = zoomX + c * cellSz, cy = zoomY + r * cellSz;

        ctx.fillStyle = 'rgb(' + red + ',' + green + ',' + blue + ')';
        ctx.fillRect(cx, cy, cellSz - 1, cellSz - 1);
        ctx.strokeStyle = '#d1d5db';
        ctx.lineWidth = 1;
        ctx.strokeRect(cx, cy, cellSz - 1, cellSz - 1);

        var bright = red * 0.299 + green * 0.587 + blue * 0.114;
        ctx.fillStyle = bright > 128 ? '#000' : '#fff';
        ctx.font = '8px monospace';
        ctx.textAlign = 'center';
        ctx.fillText(red + ',' + green, cx + cellSz / 2, cy + cellSz / 2 - 2);
        ctx.fillText(String(blue), cx + cellSz / 2, cy + cellSz / 2 + 8);
      }
    }
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 2;
    ctx.strokeRect(zoomX - 1, zoomY - 1, patchN * cellSz + 1, patchN * cellSz + 1);
    ctx.globalAlpha = 1;

    var bottomY = Math.max(zoomY + patchN * cellSz + 25, size + 65);
    drawLabel(ctx, "Pour l'IA, une image = une grille de nombres (0-255)", W / 2, bottomY, '#374151', 14);
    drawLabel(ctx, '= ' + (224 * 224 * 3).toLocaleString() + ' valeurs au total (R, G, B par pixel)', W / 2, bottomY + 20, '#6b7280', 12);
  }

  // ---- Phase 1: RGB Split (animated) ----
  function drawPhase_RGB(ctx, W, H) {
    var cSize = Math.min(140, (W - 100) / 3);
    var gap = 20;
    var totalW = cSize * 3 + gap * 2;
    var centerX = W / 2;
    var y = 25;
    var origPx = originalImageData.data;

    var t = animT < 0.3 ? 0 : Math.min(1, (animT - 0.3) / 0.5);
    t = t * t * (3 - 2 * t);

    var channels = [
      { label: 'Rouge (R)', color: '#ef4444' },
      { label: 'Vert (G)', color: '#22c55e' },
      { label: 'Bleu (B)', color: '#3b82f6' }
    ];

    for (var ch = 0; ch < 3; ch++) {
      var targetX = centerX - totalW / 2 + ch * (cSize + gap);
      var startX = centerX - cSize / 2;
      var cx = startX + (targetX - startX) * t;

      var cCanvas = document.createElement('canvas');
      cCanvas.width = 224; cCanvas.height = 224;
      var cCtx = cCanvas.getContext('2d');
      var chData = cCtx.createImageData(224, 224);
      var d = chData.data;
      for (var i = 0; i < 224 * 224; i++) {
        var px = i * 4;
        d[px] = ch === 0 ? origPx[px] : 0;
        d[px + 1] = ch === 1 ? origPx[px + 1] : 0;
        d[px + 2] = ch === 2 ? origPx[px + 2] : 0;
        d[px + 3] = 255;
      }
      cCtx.putImageData(chData, 0, 0);

      ctx.globalAlpha = 0.3 + 0.7 * t;
      ctx.drawImage(cCanvas, cx, y, cSize, cSize);
      ctx.globalAlpha = 1;
      ctx.strokeStyle = channels[ch].color;
      ctx.lineWidth = 3;
      ctx.strokeRect(cx - 1, y - 1, cSize + 2, cSize + 2);

      if (t > 0.5) {
        ctx.globalAlpha = (t - 0.5) * 2;
        drawLabel(ctx, channels[ch].label, cx + cSize / 2, y + cSize + 18, channels[ch].color, 13);
        ctx.globalAlpha = 1;
      }
    }

    if (t > 0) {
      ctx.globalAlpha = t;
      var smallSize = 65;
      drawImageOnCanvas(ctx, 10, H - smallSize - 20, smallSize);
      drawLabel(ctx, 'Original', 10 + smallSize / 2, H - 12, '#6b7280', 11);
      ctx.fillStyle = '#6b7280';
      ctx.font = '22px sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('→', 10 + smallSize + 18, H - smallSize / 2 - 5);
      ctx.globalAlpha = 1;
    }

    var descY = y + cSize + 50;
    drawLabel(ctx, 'Chaque canal capture un aspect de la couleur', W / 2, descY, '#6b7280', 13);
  }

  // ---- Phase 2: Convolution (animated kernel sliding) ----

  function getActiveKernel() {
    if (customKernel && currentFilterIdx >= 0) return customKernel;
    return KERNELS[currentFilterIdx].data;
  }

  function prepareConvOutput() {
    convDone = 0;
    convOutputCells = [];
    convAccum = 0;
    convLastTime = 0;
  }

  function computeConvCellRGB(row, col) {
    if (!originalImageData) return [0, 0, 0];
    var kernel = getActiveKernel();
    var iy = row * CONV_STEP + 1;
    var ix = col * CONV_STEP + 1;
    if (iy <= 0 || ix <= 0 || iy >= 223 || ix >= 223) return [0, 0, 0];
    var origPx = originalImageData.data;
    var rgb = [0, 0, 0];
    for (var ch = 0; ch < 3; ch++) {
      var sum = 0;
      for (var kr = -1; kr <= 1; kr++) {
        for (var kc = -1; kc <= 1; kc++) {
          sum += origPx[((iy + kr) * 224 + (ix + kc)) * 4 + ch] * kernel[kr + 1][kc + 1];
        }
      }
      rgb[ch] = sum;
    }
    return rgb;
  }

  function computeAllConvCells() {
    convOutputCells = [];
    for (var i = 0; i < CONV_TOTAL; i++) {
      var row = Math.floor(i / CONV_GRID);
      var col = i % CONV_GRID;
      convOutputCells.push({ row: row, col: col, rgb: computeConvCellRGB(row, col) });
    }
    convDone = CONV_TOTAL;
  }

  function startConvAnim() {
    if (convRunning) {
      convRunning = false;
      if (convPlayBtn) convPlayBtn.textContent = '▶';
      return;
    }
    prepareConvOutput();
    convRunning = true;
    convLastTime = 0;
    convAccum = 0;
    if (convPlayBtn) convPlayBtn.textContent = '⏸';
    animRafId = requestAnimationFrame(convAnimTick);
  }

  function convAnimTick(ts) {
    if (!convRunning) return;
    var speed = convSpeedInput ? parseInt(convSpeedInput.value, 10) : 2;
    var msPerStep = CONV_SPEEDS[speed - 1];

    if (msPerStep === 0) {
      while (convDone < CONV_TOTAL) advanceConvStep();
      convRunning = false;
      if (convPlayBtn) convPlayBtn.textContent = '↻';
      drawConvFrame();
      return;
    }

    if (convLastTime === 0) convLastTime = ts;
    var dt = ts - convLastTime;
    convLastTime = ts;
    convAccum += dt;

    var advanced = false;
    while (convAccum >= msPerStep && convDone < CONV_TOTAL) {
      convAccum -= msPerStep;
      advanceConvStep();
      advanced = true;
    }

    if (advanced) drawConvFrame();

    if (convDone < CONV_TOTAL) {
      animRafId = requestAnimationFrame(convAnimTick);
    } else {
      convRunning = false;
      if (convPlayBtn) convPlayBtn.textContent = '↻';
      drawConvFrame();
    }
  }

  function advanceConvStep() {
    var row = Math.floor(convDone / CONV_GRID);
    var col = convDone % CONV_GRID;
    convOutputCells.push({ row: row, col: col, rgb: computeConvCellRGB(row, col) });
    convDone++;
  }

  function drawConvFrame() {
    if (!selectedImage || !originalImageData) return;
    var ctx = animCanvas.getContext('2d');
    var W = animCanvas.width, H = animCanvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, W, H);

    var cH = H - 60;
    drawArchBar(ctx, W, cH + 5, 2);

    var kernel = KERNELS[currentFilterIdx];
    var activeK = getActiveKernel();
    var imgSize = Math.min(170, cH - 70);
    var imgX = 15, imgY = 20;

    // Input image with scanning box
    drawImageOnCanvas(ctx, imgX, imgY, imgSize);
    ctx.strokeStyle = kernel.color;
    ctx.lineWidth = 2;
    ctx.strokeRect(imgX - 1, imgY - 1, imgSize + 2, imgSize + 2);
    drawLabel(ctx, 'Entree', imgX + imgSize / 2, imgY + imgSize + 16, '#6b7280', 12);

    if (convDone > 0 && convDone < CONV_TOTAL) {
      var curRow = Math.floor((convDone - 1) / CONV_GRID);
      var curCol = (convDone - 1) % CONV_GRID;
      var scale = imgSize / 224;
      var bx = imgX + curCol * CONV_STEP * scale;
      var by = imgY + curRow * CONV_STEP * scale;
      var bSize = CONV_STEP * scale;

      ctx.save();
      ctx.shadowColor = '#f59e0b';
      ctx.shadowBlur = 10;
      ctx.strokeStyle = '#f59e0b';
      ctx.lineWidth = 3;
      ctx.strokeRect(bx, by, bSize, bSize);
      ctx.restore();

      ctx.fillStyle = 'rgba(245, 158, 11, 0.12)';
      ctx.fillRect(imgX, by, imgSize, bSize);
    }

    // Center: Kernel grid
    var kCellSize = 28;
    var kx = imgX + imgSize + 25;
    var ky = imgY + (imgSize - kCellSize * 3) / 2 - 10;

    drawLabel(ctx, kernel.name, kx + kCellSize * 1.5, ky - 8, kernel.color, 14);
    drawKernelGrid(ctx, activeK, kx, ky + 5, kCellSize, kernel.color);

    var arrowX = kx + kCellSize * 3 + 12;
    ctx.fillStyle = '#6b7280';
    ctx.font = '22px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('⊗ →', arrowX + 15, ky + kCellSize * 1.5 + 5);

    // Right: Output grid
    var outX = arrowX + 50;
    var outSize = imgSize;
    var outCellSize = outSize / CONV_GRID;
    var outY = imgY;

    ctx.fillStyle = '#f9fafb';
    ctx.fillRect(outX, outY, outSize, outSize);
    ctx.strokeStyle = '#e5e7eb';
    ctx.lineWidth = 0.5;
    for (var r = 0; r <= CONV_GRID; r++) {
      ctx.beginPath();
      ctx.moveTo(outX, outY + r * outCellSize);
      ctx.lineTo(outX + outSize, outY + r * outCellSize);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(outX + r * outCellSize, outY);
      ctx.lineTo(outX + r * outCellSize, outY + outSize);
      ctx.stroke();
    }

    if (convOutputCells && convOutputCells.length > 0) {
      var mins = [Infinity, Infinity, Infinity];
      var maxs = [-Infinity, -Infinity, -Infinity];
      for (var i = 0; i < convOutputCells.length; i++) {
        for (var ch = 0; ch < 3; ch++) {
          if (convOutputCells[i].rgb[ch] < mins[ch]) mins[ch] = convOutputCells[i].rgb[ch];
          if (convOutputCells[i].rgb[ch] > maxs[ch]) maxs[ch] = convOutputCells[i].rgb[ch];
        }
      }
      var ranges = [maxs[0] - mins[0] || 1, maxs[1] - mins[1] || 1, maxs[2] - mins[2] || 1];

      for (var i = 0; i < convOutputCells.length; i++) {
        var cell = convOutputCells[i];
        var cr = Math.round(((cell.rgb[0] - mins[0]) / ranges[0]) * 255);
        var cg = Math.round(((cell.rgb[1] - mins[1]) / ranges[1]) * 255);
        var cb = Math.round(((cell.rgb[2] - mins[2]) / ranges[2]) * 255);
        var ox = outX + cell.col * outCellSize;
        var oy = outY + cell.row * outCellSize;
        ctx.fillStyle = 'rgb(' + cr + ',' + cg + ',' + cb + ')';
        ctx.fillRect(ox + 0.5, oy + 0.5, outCellSize - 1, outCellSize - 1);

        if (i === convOutputCells.length - 1 && convDone < CONV_TOTAL) {
          ctx.strokeStyle = '#f59e0b';
          ctx.lineWidth = 2;
          ctx.strokeRect(ox, oy, outCellSize, outCellSize);
        }
      }
    }

    ctx.strokeStyle = kernel.color;
    ctx.lineWidth = 2;
    ctx.strokeRect(outX - 1, outY - 1, outSize + 2, outSize + 2);
    drawLabel(ctx, 'Feature Map', outX + outSize / 2, outY + outSize + 16, kernel.color, 12);

    // Full-resolution preview when done
    if (convDone >= CONV_TOTAL) {
      var prevX = outX + outSize + 15;
      var prevSize = Math.min(130, W - prevX - 10);
      if (prevSize > 60) {
        var fullResult = renderFilterResultRGB(originalImageData, activeK, 224, 224);
        ctx.drawImage(fullResult, prevX, outY + 10, prevSize, prevSize);
        ctx.strokeStyle = kernel.color;
        ctx.lineWidth = 2;
        ctx.strokeRect(prevX - 1, outY + 9, prevSize + 2, prevSize + 2);
        drawLabel(ctx, 'Resultat 224x224', prevX + prevSize / 2, outY + prevSize + 28, kernel.color, 11);
      }

      var msgY = imgY + imgSize + 35;
      ctx.fillStyle = '#059669';
      ctx.font = 'bold 13px sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('✅ Ce filtre detecte : ' + kernel.name.toLowerCase(), W / 2, msgY);
    }

    // Progress counter
    if (convDone > 0 && convDone < CONV_TOTAL) {
      drawLabel(ctx, convDone + ' / ' + CONV_TOTAL + ' positions', outX + outSize / 2, outY + outSize + 32, '#9ca3af', 11);
    }

    // Math detail: show R channel computation as example
    if (convDone > 0 && convDone <= CONV_TOTAL) {
      var last = convOutputCells[convOutputCells.length - 1];
      var iy = last.row * CONV_STEP + 1;
      var ix = last.col * CONV_STEP + 1;
      if (iy > 0 && ix > 0 && iy < 223 && ix < 223) {
        var mathY = imgY + imgSize + 50;
        var origPx = originalImageData.data;
        var chLabels = ['R', 'G', 'B'];
        var chColors = ['#ef4444', '#22c55e', '#3b82f6'];
        for (var mch = 0; mch < 3; mch++) {
          var terms = [];
          var sum = 0;
          for (var kr = 0; kr < 3; kr++) {
            for (var kc = 0; kc < 3; kc++) {
              var pv = origPx[((iy + kr - 1) * 224 + (ix + kc - 1)) * 4 + mch];
              var kv = activeK[kr][kc];
              if (kr === 0 && kc < 2) terms.push(pv + '×' + kv);
              sum += pv * kv;
            }
          }
          ctx.font = '10px monospace';
          ctx.textAlign = 'left';
          ctx.fillStyle = chColors[mch];
          ctx.fillText(chLabels[mch] + ': ' + terms.join('+') + '+... = ' + Math.round(sum), 15, mathY + mch * 14);
        }
      }
    }
  }

  function drawKernelGrid(ctx, kernel, x, y, cellSize, color) {
    for (var r = 0; r < 3; r++) {
      for (var c = 0; c < 3; c++) {
        var val = kernel[r][c];
        var cx = x + c * cellSize, cy = y + r * cellSize;
        var norm = (val + 2) / 4;
        var red = Math.round(norm * 255);
        var blue = Math.round((1 - norm) * 255);
        ctx.fillStyle = 'rgb(' + red + ',100,' + blue + ')';
        ctx.fillRect(cx, cy, cellSize - 1, cellSize - 1);
        ctx.fillStyle = norm > 0.6 ? '#000' : '#fff';
        ctx.font = 'bold 14px monospace';
        ctx.textAlign = 'center';
        ctx.fillText(val.toString(), cx + cellSize / 2, cy + cellSize / 2 + 5);
      }
    }
    ctx.strokeStyle = color || '#f59e0b';
    ctx.lineWidth = 2;
    ctx.strokeRect(x - 1, y - 1, cellSize * 3 + 2, cellSize * 3 + 2);
  }

  function renderFilterResultRGB(imageData, kernel, w, h) {
    var origPx = imageData.data;
    var channels = [];
    for (var ch = 0; ch < 3; ch++) {
      var arr = new Float32Array(w * h);
      for (var y = 1; y < h - 1; y++) {
        for (var x = 1; x < w - 1; x++) {
          var sum = 0;
          for (var ky = -1; ky <= 1; ky++) {
            for (var kx = -1; kx <= 1; kx++) {
              sum += origPx[((y + ky) * w + (x + kx)) * 4 + ch] * kernel[ky + 1][kx + 1];
            }
          }
          arr[y * w + x] = sum;
        }
      }
      channels.push(arr);
    }

    var c = document.createElement('canvas');
    c.width = w; c.height = h;
    var cCtx = c.getContext('2d');
    var out = cCtx.createImageData(w, h);
    var d = out.data;
    for (var ch = 0; ch < 3; ch++) {
      var min = Infinity, max = -Infinity;
      for (var i = 0; i < w * h; i++) {
        if (channels[ch][i] < min) min = channels[ch][i];
        if (channels[ch][i] > max) max = channels[ch][i];
      }
      var range = max - min || 1;
      for (var i = 0; i < w * h; i++) {
        d[i * 4 + ch] = Math.round(((channels[ch][i] - min) / range) * 255);
      }
    }
    for (var i = 0; i < w * h; i++) d[i * 4 + 3] = 255;
    cCtx.putImageData(out, 0, 0);
    return c;
  }

  function buildKernelGrid(filterIdx) {
    if (!kernelGrid) return;
    var kernel = KERNELS[filterIdx];
    customKernel = kernel.data.map(function (row) { return row.slice(); });
    kernelGrid.innerHTML = '';
    for (var r = 0; r < 3; r++) {
      for (var c = 0; c < 3; c++) {
        var cell = document.createElement('button');
        cell.className = 'kernel-cell';
        cell.dataset.r = r;
        cell.dataset.c = c;
        updateCellStyle(cell, customKernel[r][c], kernel.color);
        cell.addEventListener('click', (function (row, col) {
          return function () {
            var val = customKernel[row][col];
            var nextIdx = (KERNEL_VALUES.indexOf(val) + 1) % KERNEL_VALUES.length;
            customKernel[row][col] = KERNEL_VALUES[nextIdx];
            updateCellStyle(this, customKernel[row][col], kernel.color);
            computeAllConvCells();
            drawConvFrame();
          };
        })(r, c));
        kernelGrid.appendChild(cell);
      }
    }
  }

  function updateCellStyle(cell, val, accentColor) {
    cell.textContent = val;
    var norm = (val + 2) / 4;
    var red = Math.round(norm * 220);
    var blue = Math.round((1 - norm) * 220);
    cell.style.background = 'rgb(' + red + ',100,' + blue + ')';
    cell.style.color = norm > 0.5 ? '#000' : '#fff';
    cell.style.borderColor = accentColor || '#667eea';
  }

  if (kernelResetBtn) {
    kernelResetBtn.addEventListener('click', function () {
      if (currentFilterIdx >= 0 && currentFilterIdx < KERNELS.length) {
        buildKernelGrid(currentFilterIdx);
        computeAllConvCells();
        drawConvFrame();
      }
    });
  }

  // ---- Phase 3: Pooling ----
  function drawPhase_Pool(ctx, W, H) {
    drawLabel(ctx, 'Max Pooling : on garde le maximum de chaque zone 2×2', W / 2, 22, '#374151', 15);

    var origPx = originalImageData.data;
    var sampleVals = [];
    for (var r = 0; r < 4; r++) {
      var row = [];
      for (var c = 0; c < 4; c++) {
        var idx = ((100 + r * 10) * 224 + (100 + c * 10)) * 4;
        row.push(Math.round(0.299 * origPx[idx] + 0.587 * origPx[idx + 1] + 0.114 * origPx[idx + 2]));
      }
      sampleVals.push(row);
    }

    var cellSize = 55;
    var inputX = 80;
    var inputY = 50;
    var poolColors = ['#dbeafe', '#fef3c7', '#dcfce7', '#fce7f3'];

    var t1 = Math.min(1, animT * 3);
    var t2 = Math.min(1, Math.max(0, animT - 0.3) * 3);
    var t3 = Math.min(1, Math.max(0, animT - 0.6) * 3);

    ctx.globalAlpha = t1;
    drawLabel(ctx, 'Avant (4×4)', inputX + cellSize * 2, inputY - 8, '#3b82f6', 13);
    for (var r = 0; r < 4; r++) {
      for (var c = 0; c < 4; c++) {
        var cx = inputX + c * cellSize, cy = inputY + r * cellSize;
        var bi = Math.floor(r / 2) * 2 + Math.floor(c / 2);
        ctx.fillStyle = poolColors[bi];
        ctx.fillRect(cx, cy, cellSize - 2, cellSize - 2);
        ctx.strokeStyle = '#9ca3af';
        ctx.lineWidth = 1;
        ctx.strokeRect(cx, cy, cellSize - 2, cellSize - 2);
        ctx.fillStyle = '#374151';
        ctx.font = 'bold 16px monospace';
        ctx.textAlign = 'center';
        ctx.fillText(String(sampleVals[r][c]), cx + cellSize / 2, cy + cellSize / 2 + 6);
      }
    }
    for (var br = 0; br < 2; br++) {
      for (var bc = 0; bc < 2; bc++) {
        ctx.strokeStyle = '#667eea';
        ctx.lineWidth = 3;
        ctx.strokeRect(inputX + bc * cellSize * 2, inputY + br * cellSize * 2, cellSize * 2 - 2, cellSize * 2 - 2);
      }
    }
    ctx.globalAlpha = 1;

    var arrowCX = inputX + cellSize * 4 + 35;
    ctx.globalAlpha = t2;
    ctx.fillStyle = '#6b7280';
    ctx.font = '28px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('→', arrowCX, inputY + cellSize * 2);
    drawLabel(ctx, 'max()', arrowCX, inputY + cellSize * 2 + 22, '#667eea', 13);
    ctx.globalAlpha = 1;

    var outputX = arrowCX + 45;
    var outCell = 75;
    ctx.globalAlpha = t3;
    drawLabel(ctx, 'Apres (2×2)', outputX + outCell, inputY - 8, '#ec4899', 13);
    for (var br = 0; br < 2; br++) {
      for (var bc = 0; bc < 2; bc++) {
        var maxVal = Math.max(
          sampleVals[br * 2][bc * 2], sampleVals[br * 2][bc * 2 + 1],
          sampleVals[br * 2 + 1][bc * 2], sampleVals[br * 2 + 1][bc * 2 + 1]
        );
        var cx = outputX + bc * outCell;
        var cy = inputY + 25 + br * outCell;
        var bi = br * 2 + bc;
        ctx.fillStyle = poolColors[bi];
        ctx.fillRect(cx, cy, outCell - 2, outCell - 2);
        ctx.strokeStyle = '#667eea';
        ctx.lineWidth = 3;
        ctx.strokeRect(cx, cy, outCell - 2, outCell - 2);
        ctx.fillStyle = '#374151';
        ctx.font = 'bold 22px monospace';
        ctx.textAlign = 'center';
        ctx.fillText(String(maxVal), cx + outCell / 2, cy + outCell / 2 + 8);
      }
    }
    ctx.globalAlpha = 1;

    var bottomY = inputY + cellSize * 4 + 25;
    drawLabel(ctx, '224×224  →  112×112  →  56×56  →  28×28  →  14×14  →  7×7', W / 2, bottomY, '#667eea', 14);
    drawLabel(ctx, "A chaque couche, l'image retrecit mais les patterns deviennent plus clairs", W / 2, bottomY + 20, '#6b7280', 12);
  }

  // ---- Phase 4: Features ----
  function drawPhase_Features(ctx, W, H) {
    var sp = selectedSpecies || (selectedImage && selectedImage.predicted);
    var spData = (sp && classLayerHeatmaps[sp]) || {};
    var layers = [
      { name: 'Couche 2 (28×28)', hm: spData.layer2, color: '#3b82f6' },
      { name: 'Couche 3 (14×14)', hm: spData.layer3, color: '#8b5cf6' },
      { name: 'Couche 4 (7×7)',   hm: spData.layer4, color: '#ec4899' }
    ];
    var cSize = Math.min(160, (W - 100) / 3);
    var gap = 20;
    var totalW = cSize * 3 + gap * 2;
    var startX = (W - totalW) / 2;

    for (var i = 0; i < 3; i++) {
      var t = Math.min(1, Math.max(0, animT - i * 0.25) * 3);
      ctx.globalAlpha = t;
      var lx = startX + i * (cSize + gap);
      var hm = layers[i].hm;
      if (hm) {
        var c = document.createElement('canvas');
        c.width = 224; c.height = 224;
        var cCtx = c.getContext('2d');
        var imgData = cCtx.createImageData(224, 224);
        var d = imgData.data;
        for (var j = 0; j < 224 * 224; j++) {
          var jc = jet(hm[j]);
          d[j * 4] = jc[0]; d[j * 4 + 1] = jc[1]; d[j * 4 + 2] = jc[2]; d[j * 4 + 3] = 255;
        }
        cCtx.putImageData(imgData, 0, 0);
        ctx.drawImage(c, lx, 25, cSize, cSize);
      }
      ctx.strokeStyle = layers[i].color;
      ctx.lineWidth = 3;
      ctx.strokeRect(lx - 1, 24, cSize + 2, cSize + 2);
      drawLabel(ctx, layers[i].name, lx + cSize / 2, cSize + 45, layers[i].color, 13);

      if (i < 2) {
        ctx.fillStyle = '#6b7280';
        ctx.font = '20px sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText('→', lx + cSize + gap / 2, 25 + cSize / 2);
      }
      ctx.globalAlpha = 1;
    }

    drawLabel(ctx, 'Plus la couche est profonde, plus les features sont abstraites', W / 2, cSize + 72, '#6b7280', 13);
  }

  // ---- Phase 5: Prediction ----
  function drawPhase_Predict(ctx, W, H) {
    if (!selectedImage || !manifest) return;
    var info = manifest.species_info;
    var classes = manifest.classes;
    var barH = 34, gap = 12;
    var totalBarsH = classes.length * (barH + gap);
    var startY = Math.max(15, (H - totalBarsH - 50) / 2);
    var labelW = 110, barMaxW = W - labelW - 130;

    drawLabel(ctx, 'Prediction finale du CNN', W / 2, startY - 2, '#374151', 16);

    classes.forEach(function (cls, i) {
      var prob = selectedImage.probabilities[cls] || 0;
      var specInfo = info[cls] || {};
      var color = specInfo.color || '#6b7280';
      var y = startY + 18 + i * (barH + gap);
      var isPredicted = cls === selectedImage.predicted;

      var t = Math.min(1, Math.max(0, animT - i * 0.1) * 3);

      ctx.fillStyle = '#374151';
      ctx.font = (isPredicted ? 'bold ' : '') + '13px sans-serif';
      ctx.textAlign = 'right';
      ctx.fillText((specInfo.emoji || '') + ' ' + cls, labelW, y + barH / 2 + 5);

      ctx.fillStyle = '#f3f4f6';
      ctx.fillRect(labelW + 10, y, barMaxW, barH);

      ctx.fillStyle = color;
      ctx.fillRect(labelW + 10, y, barMaxW * prob * t, barH);

      if (isPredicted && t > 0.8) {
        ctx.strokeStyle = '#fbbf24';
        ctx.lineWidth = 3;
        ctx.strokeRect(labelW + 9, y - 1, barMaxW + 2, barH + 2);
      }

      ctx.fillStyle = '#374151';
      ctx.font = 'bold 13px sans-serif';
      ctx.textAlign = 'left';
      ctx.fillText((prob * 100 * t).toFixed(1) + '%', labelW + barMaxW + 16, y + barH / 2 + 5);
    });

    if (animT > 0.8) {
      var resY = startY + 18 + classes.length * (barH + gap) + 10;
      var predInfo = info[selectedImage.predicted] || {};
      ctx.fillStyle = selectedImage.is_correct ? '#059669' : '#dc2626';
      ctx.font = 'bold 15px sans-serif';
      ctx.textAlign = 'center';
      var icon = selectedImage.is_correct ? '✅' : '❌';
      ctx.fillText(icon + ' ' + (predInfo.emoji || '') + ' ' + selectedImage.predicted.toUpperCase() + '  (' + (selectedImage.confidence * 100).toFixed(1) + '%)', W / 2, resY + 10);
    }
  }

  // ---- Event wiring for phases ----
  if (phaseBar) {
    var phaseBtns = phaseBar.querySelectorAll('.cnn-phase-btn');
    for (var pi = 0; pi < phaseBtns.length; pi++) {
      phaseBtns[pi].addEventListener('click', function () {
        var p = parseInt(this.dataset.phase, 10);
        if (!isNaN(p) && selectedImage) enterPhase(p);
      });
    }
  }

  if (convPlayBtn) {
    convPlayBtn.addEventListener('click', function () {
      if (selectedImage && originalImageData) startConvAnim();
    });
  }

  var kernelBtns = document.querySelectorAll('.cnn-kernel-btn');
  for (var ki = 0; ki < kernelBtns.length; ki++) {
    kernelBtns[ki].addEventListener('click', function () {
      var idx = parseInt(this.dataset.kidx, 10);
      if (isNaN(idx)) return;
      currentFilterIdx = idx;
      for (var j = 0; j < kernelBtns.length; j++) {
        if (j === idx) {
          kernelBtns[j].classList.add('btn-primary');
          kernelBtns[j].classList.remove('btn-outline');
        } else {
          kernelBtns[j].classList.remove('btn-primary');
          kernelBtns[j].classList.add('btn-outline');
        }
      }
      cancelAnim();
      buildKernelGrid(idx);
      computeAllConvCells();
      drawConvFrame();
    });
  }

  function stopAutoplay() { cancelAnim(); }


  // =========================================================================
  // Step navigation wiring
  // =========================================================================
  var stepBarBtns = stepsBar.querySelectorAll('.step');
  for (var si = 0; si < stepBarBtns.length; si++) {
    stepBarBtns[si].addEventListener('click', function () {
      var target = parseInt(this.getAttribute('data-step'), 10);
      if (!isNaN(target)) {
        if (target > 1 && !selectedImage) {
          showMilestone('Choisissez d\'abord une image dans la galerie !', 'info');
          return;
        }
        goToStep(target);
      }
    });
  }

  nextBtn.addEventListener('click', function () {
    if (currentStep < 4) goToStep(currentStep + 1);
  });

  // =========================================================================
  // Legend bar
  // =========================================================================
  function renderLegendBar() {
    var legendCanvas = $('cnn-legend-bar');
    if (!legendCanvas) return;
    var ctx = legendCanvas.getContext('2d');
    var w = legendCanvas.width, h = legendCanvas.height;
    for (var x = 0; x < w; x++) {
      var t = x / (w - 1);
      var c = jet(t);
      ctx.fillStyle = 'rgb(' + c[0] + ',' + c[1] + ',' + c[2] + ')';
      ctx.fillRect(x, 0, 1, h);
    }
  }

  // =========================================================================
  // Init
  // =========================================================================
  function init() {
    updateExplanation();
    renderLegendBar();
    fetch(MANIFEST_URL)
      .then(function (res) {
        if (!res.ok) throw new Error('HTTP ' + res.status);
        return res.json();
      })
      .then(function (data) {
        manifest = data;
        buildGallery();
      })
      .catch(function (err) {
        gallery.innerHTML = '<p style="color:#ef4444;padding:1rem;">Erreur : ' + err.message + '</p>';
        console.error('[cnn-explorer]', err);
      });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }

})();
