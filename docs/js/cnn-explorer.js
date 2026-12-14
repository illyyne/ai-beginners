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
  var FRAME_NAMES = [
    "Image d'entree",
    "Separation RGB",
    "Filtre: Bords Verticaux",
    "Filtre: Bords Horizontaux",
    "Filtre: Textures",
    "Filtre: Coins",
    "Filtre: Formes",
    "Filtre: Patterns",
    "Features profondes",
    "Prediction Finale"
  ];

  var FRAME_DESCRIPTIONS = [
    "L'image brute telle que l'IA la recoit : 224x224 pixels, 3 canaux (RGB).",
    "Le CNN decompose l'image en 3 canaux de couleur : Rouge, Vert, Bleu.",
    "Un filtre 3x3 glisse sur l'image pour detecter les bords verticaux.",
    "Un autre filtre detecte les bords horizontaux — lignes couchees.",
    "Ce filtre repere les textures et motifs diagonaux.",
    "Detection des coins et des angles dans l'image.",
    "Les formes plus complexes emergent en combinant les filtres precedents.",
    "Le CNN combine tout pour trouver des patterns specifiques a chaque espece.",
    "Apres des dizaines de couches, le CNN a extrait des features tres abstraites.",
    "Toutes les features sont combinees pour donner la prediction finale."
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
      text: "Un CNN traite l'image <strong>couche par couche</strong>. D'abord des lignes simples, puis des textures, des formes, et enfin des concepts complexes. Appuyez sur ▶ !",
      hint: "Comparez l'etape 1 (image brute) et l'etape 10 (prediction). C'est le chemin que le CNN 'pense' !"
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

  var autoplayInterval = null;
  var autoplayActive = false;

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
  var frameSlider      = $('cnn-frame-slider');
  var frameLabel       = $('cnn-frame-label');
  var frameName        = $('cnn-frame-name');
  var autoplayBtn      = $('cnn-autoplay');
  var progressFill     = $('cnn-frame-progress-fill');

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

  function viridis(t) {
    var r = Math.round(255 * Math.min(1, Math.max(0, 0.267 + 0.004 * t * 255 + (t > 0.5 ? (t - 0.5) * 1.5 : 0))));
    var g = Math.round(255 * Math.min(1, Math.max(0, t)));
    var b = Math.round(255 * Math.min(1, Math.max(0, 0.33 + 0.33 * Math.sin(t * Math.PI))));
    return [r, g, b];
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
    stopAutoplay();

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
      frameSlider.value = 0;
      renderAnimFrame(0);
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

    // Load original + all (class × layer) heatmaps from class_layers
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

      selectedSpecies = imgData.predicted;
      activateSpeciesButton(selectedSpecies);
      renderCanvases();
      if (currentStep === 4) renderAnimFrame(parseInt(frameSlider.value, 10));
    });

    if (currentStep === 1) {
      goToStep(2);
    } else {
      if (currentStep < 4) navNext.style.display = '';
      if (currentStep === 3) renderCanvases();
      if (currentStep === 4) {
        frameSlider.value = 0;
        renderAnimFrame(0);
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
  // Step 4: Browser-rendered animation + Interactive kernel editor
  // =========================================================================
  var kernelEditor = $('cnn-kernel-editor');
  var kernelGrid = $('cnn-kernel-grid');
  var kernelResetBtn = $('cnn-kernel-reset');
  var customKernel = null;
  var currentFilterIdx = -1;
  var KERNEL_VALUES = [-2, -1, 0, 1, 2];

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
            renderAnimFrame(currentFilterIdx + 2);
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
        renderAnimFrame(currentFilterIdx + 2);
      }
    });
  }

  function renderAnimFrame(idx) {
    if (!selectedImage || !originalImageData) return;
    var ctx = animCanvas.getContext('2d');
    var W = animCanvas.width, H = animCanvas.height;

    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, W, H);

    frameLabel.textContent = (idx + 1) + ' / 10';
    if (progressFill) progressFill.style.width = ((idx + 1) / 10 * 100) + '%';
    frameName.innerHTML = '<strong>' + FRAME_NAMES[idx] + '</strong><br><span style="font-weight:400;color:#6b7280;font-size:0.85em;">' + FRAME_DESCRIPTIONS[idx] + '</span>';

    var isFilter = idx >= 2 && idx <= 7;
    if (kernelEditor) kernelEditor.style.display = isFilter ? '' : 'none';

    if (idx === 0) renderFrame_Input(ctx, W, H);
    else if (idx === 1) renderFrame_RGB(ctx, W, H);
    else if (isFilter) {
      var fi = idx - 2;
      if (fi !== currentFilterIdx) { currentFilterIdx = fi; buildKernelGrid(fi); }
      renderFrame_Filter(ctx, W, H, fi);
    }
    else if (idx === 8) renderFrame_Features(ctx, W, H);
    else if (idx === 9) renderFrame_Prediction(ctx, W, H);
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

  function renderFilterResult(gray, kernel, w, h) {
    var filtered = applyKernel3x3(gray, w, h, kernel);
    var min = Infinity, max = -Infinity;
    for (var i = 0; i < filtered.length; i++) {
      if (filtered[i] < min) min = filtered[i];
      if (filtered[i] > max) max = filtered[i];
    }
    var range = max - min || 1;
    var c = document.createElement('canvas');
    c.width = w; c.height = h;
    var ctx = c.getContext('2d');
    var imgData = ctx.createImageData(w, h);
    var d = imgData.data;
    for (var i = 0; i < filtered.length; i++) {
      var v = Math.round(((filtered[i] - min) / range) * 255);
      d[i * 4] = v; d[i * 4 + 1] = v; d[i * 4 + 2] = v; d[i * 4 + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
    return c;
  }

  // Frame 0: Input image
  function renderFrame_Input(ctx, W, H) {
    var size = Math.min(H - 80, 300);
    var imgX = (W - size) / 2;
    drawImageOnCanvas(ctx, imgX, 30, size);
    ctx.strokeStyle = '#667eea';
    ctx.lineWidth = 3;
    ctx.strokeRect(imgX - 2, 28, size + 4, size + 4);
    drawLabel(ctx, '224 x 224 pixels  —  3 canaux (R, G, B)', W / 2, size + 60, '#667eea', 15);

    ctx.fillStyle = '#f3f4f6';
    ctx.fillRect(imgX, size + 75, size, 30);
    ctx.strokeStyle = '#667eea';
    ctx.strokeRect(imgX, size + 75, size, 30);
    drawLabel(ctx, '= ' + (224*224*3).toLocaleString() + ' valeurs numeriques', W / 2, size + 95, '#374151', 13);
  }

  // Frame 1: RGB split
  function renderFrame_RGB(ctx, W, H) {
    var cSize = Math.min(130, (W - 80) / 3);
    var gap = 15;
    var totalW = cSize * 3 + gap * 2;
    var startX = (W - totalW) / 2;
    var y = 30;

    var origPx = originalImageData.data;
    var channels = [
      { label: 'Rouge (R)', color: '#ef4444' },
      { label: 'Vert (G)', color: '#22c55e' },
      { label: 'Bleu (B)', color: '#3b82f6' }
    ];

    for (var ch = 0; ch < 3; ch++) {
      var cx = startX + ch * (cSize + gap);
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

      ctx.drawImage(cCanvas, cx, y, cSize, cSize);
      ctx.strokeStyle = channels[ch].color;
      ctx.lineWidth = 3;
      ctx.strokeRect(cx - 1, y - 1, cSize + 2, cSize + 2);
      drawLabel(ctx, channels[ch].label, cx + cSize / 2, y + cSize + 18, channels[ch].color, 13);
    }

    // Small original on the side
    var smallSize = 70;
    drawImageOnCanvas(ctx, 10, H - smallSize - 50, smallSize);
    drawLabel(ctx, 'Original', 10 + smallSize / 2, H - 42, '#6b7280', 11);

    // Arrow
    ctx.fillStyle = '#6b7280';
    ctx.font = '24px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('→', 10 + smallSize + 20, H - smallSize / 2 - 35);

    drawLabel(ctx, 'Chaque canal capture un aspect de la couleur', W / 2, y + cSize + 50, '#6b7280', 13);
  }

  // Frames 2-7: Convolution filters
  function renderFrame_Filter(ctx, W, H, filterIdx) {
    var kernel = KERNELS[filterIdx];
    var imgSize = Math.min(180, H - 100);
    var resultSize = imgSize;

    // Left: original + kernel overlay
    var lx = 30;
    drawImageOnCanvas(ctx, lx, 30, imgSize);
    ctx.strokeStyle = kernel.color;
    ctx.lineWidth = 2;
    ctx.strokeRect(lx - 1, 29, imgSize + 2, imgSize + 2);
    drawLabel(ctx, 'Entree', lx + imgSize / 2, imgSize + 50, '#6b7280', 12);

    // Kernel scanning indicator
    var scanY = 30 + (filterIdx % 3) * 40;
    var scanX = lx + (filterIdx % 2) * 40;
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 3;
    ctx.setLineDash([4, 4]);
    ctx.strokeRect(scanX + 20, scanY + 10, 50, 50);
    ctx.setLineDash([]);

    // Center: kernel grid
    var kx = lx + imgSize + 40;
    var cellSize = 36;
    var ky = 30 + (imgSize - cellSize * 3) / 2;
    var activeKernel = (customKernel && filterIdx === currentFilterIdx) ? customKernel : kernel.data;
    drawLabel(ctx, customKernel ? 'Ton filtre 3x3' : 'Filtre 3x3', kx + cellSize * 1.5, ky - 10, kernel.color, 14);
    drawKernelGrid(ctx, activeKernel, kx, ky, cellSize, kernel.color);

    // Legend below kernel
    drawLabel(ctx, 'Rouge = renforce', kx + cellSize * 1.5, ky + cellSize * 3 + 20, '#ef4444', 11);
    drawLabel(ctx, 'Bleu = diminue', kx + cellSize * 1.5, ky + cellSize * 3 + 36, '#3b82f6', 11);

    // Convolution symbol
    var arrowX = kx + cellSize * 3 + 25;
    ctx.fillStyle = '#6b7280';
    ctx.font = '28px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('⊗ →', arrowX, 30 + imgSize / 2);

    // Right: result (use custom kernel if edited)
    var rx = arrowX + 50;
    if (grayscaleData) {
      var resultCanvas = renderFilterResult(grayscaleData, activeKernel, 224, 224);
      ctx.drawImage(resultCanvas, rx, 30, resultSize, resultSize);
    }
    ctx.strokeStyle = kernel.color;
    ctx.lineWidth = 2;
    ctx.strokeRect(rx - 1, 29, resultSize + 2, resultSize + 2);
    drawLabel(ctx, 'Feature Map', rx + resultSize / 2, resultSize + 50, kernel.color, 12);
  }

  // Frame 8: Deep features (show layer heatmaps for predicted species)
  function renderFrame_Features(ctx, W, H) {
    var sp = selectedSpecies || (selectedImage && selectedImage.predicted);
    var spData = (sp && classLayerHeatmaps[sp]) || {};
    var layers = [
      { name: 'Couche 2 (28x28)', hm: spData.layer2, color: '#3b82f6' },
      { name: 'Couche 3 (14x14)', hm: spData.layer3, color: '#8b5cf6' },
      { name: 'Couche 4 (7x7)',   hm: spData.layer4, color: '#ec4899' }
    ];
    var cSize = Math.min(170, (W - 100) / 3);
    var gap = 20;
    var totalW = cSize * 3 + gap * 2;
    var startX = (W - totalW) / 2;

    for (var i = 0; i < 3; i++) {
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
          d[j*4] = jc[0]; d[j*4+1] = jc[1]; d[j*4+2] = jc[2]; d[j*4+3] = 255;
        }
        cCtx.putImageData(imgData, 0, 0);
        ctx.drawImage(c, lx, 30, cSize, cSize);
      }
      ctx.strokeStyle = layers[i].color;
      ctx.lineWidth = 3;
      ctx.strokeRect(lx - 1, 29, cSize + 2, cSize + 2);
      drawLabel(ctx, layers[i].name, lx + cSize / 2, cSize + 50, layers[i].color, 13);

      if (i < 2) {
        ctx.fillStyle = '#6b7280';
        ctx.font = '22px sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText('→', lx + cSize + gap / 2, 30 + cSize / 2);
      }
    }

    drawLabel(ctx, 'Plus la couche est profonde, plus les features sont abstraites', W / 2, cSize + 80, '#6b7280', 13);
    drawLabel(ctx, '512 features x 7x7 = 25 088 valeurs au total', W / 2, cSize + 100, '#8b5cf6', 12);
  }

  // Frame 9: Final prediction
  function renderFrame_Prediction(ctx, W, H) {
    if (!selectedImage || !manifest) return;
    var info = manifest.species_info;
    var classes = manifest.classes;
    var barH = 36, gap = 14;
    var totalBarsH = classes.length * (barH + gap);
    var startY = Math.max(20, (H - totalBarsH - 60) / 2);
    var labelW = 120, barMaxW = W - labelW - 130;

    drawLabel(ctx, 'Prediction finale du CNN', W / 2, startY - 2, '#374151', 16);

    classes.forEach(function (cls, i) {
      var prob = selectedImage.probabilities[cls] || 0;
      var specInfo = info[cls] || {};
      var color = specInfo.color || '#6b7280';
      var y = startY + 20 + i * (barH + gap);
      var isPredicted = cls === selectedImage.predicted;

      ctx.fillStyle = '#374151';
      ctx.font = (isPredicted ? 'bold ' : '') + '13px sans-serif';
      ctx.textAlign = 'right';
      ctx.fillText((specInfo.emoji || '') + ' ' + cls, labelW, y + barH / 2 + 5);

      // Bar background
      ctx.fillStyle = '#f3f4f6';
      ctx.fillRect(labelW + 10, y, barMaxW, barH);

      // Bar fill
      ctx.fillStyle = color;
      ctx.fillRect(labelW + 10, y, barMaxW * prob, barH);

      if (isPredicted) {
        ctx.strokeStyle = '#fbbf24';
        ctx.lineWidth = 3;
        ctx.strokeRect(labelW + 9, y - 1, barMaxW + 2, barH + 2);
      }

      ctx.fillStyle = '#374151';
      ctx.font = 'bold 13px sans-serif';
      ctx.textAlign = 'left';
      ctx.fillText((prob * 100).toFixed(1) + '%', labelW + barMaxW + 16, y + barH / 2 + 5);
    });

    // Result
    var resY = startY + 20 + classes.length * (barH + gap) + 10;
    var predInfo = info[selectedImage.predicted] || {};
    ctx.fillStyle = selectedImage.is_correct ? '#059669' : '#dc2626';
    ctx.font = 'bold 15px sans-serif';
    ctx.textAlign = 'center';
    var icon = selectedImage.is_correct ? '✅' : '❌';
    ctx.fillText(icon + ' ' + (predInfo.emoji || '') + ' ' + selectedImage.predicted.toUpperCase() + '  (' + (selectedImage.confidence * 100).toFixed(1) + '%)', W / 2, resY + 10);
  }

  // =========================================================================
  // Autoplay
  // =========================================================================
  function startAutoplay() {
    if (autoplayActive) return;
    autoplayActive = true;
    autoplayBtn.innerHTML = '&#10074;&#10074;';
    autoplayInterval = setInterval(function () {
      if (!selectedImage) { stopAutoplay(); return; }
      var idx = parseInt(frameSlider.value, 10);
      idx = (idx + 1) % 10;
      frameSlider.value = idx;
      renderAnimFrame(idx);
      if (idx === 0) stopAutoplay();
    }, 1500);
  }

  function stopAutoplay() {
    autoplayActive = false;
    if (autoplayBtn) autoplayBtn.innerHTML = '&#9654;';
    if (autoplayInterval) { clearInterval(autoplayInterval); autoplayInterval = null; }
  }

  frameSlider.addEventListener('input', function () {
    stopAutoplay();
    if (selectedImage) renderAnimFrame(parseInt(this.value, 10));
  });

  if (autoplayBtn) {
    autoplayBtn.addEventListener('click', function () {
      if (autoplayActive) {
        stopAutoplay();
      } else {
        if (parseInt(frameSlider.value, 10) === 9) {
          frameSlider.value = 0;
          renderAnimFrame(0);
        }
        startAutoplay();
      }
    });
  }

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
