/**
 * digit-recognizer.js
 * Demo 4: Draw a digit, see a CNN recognize it with 3D network visualization.
 * Pure JS CNN forward pass + Three.js 3D viz.
 * All UI text in French; code in English.
 */
(function () {
  'use strict';

  var DATA_ROOT = 'data/mnist-model/';

  // =========================================================================
  // State
  // =========================================================================
  var weights = null;
  var drawing = false;
  var lastPos = null;
  var activations = null;
  var prediction = -1;
  var confidence = 0;
  var scene, camera, renderer, controls;
  var layerMeshes = {};
  var connectionLines = [];
  var initialized3D = false;

  // =========================================================================
  // DOM refs
  // =========================================================================
  function $(id) { return document.getElementById(id); }
  var drawCanvas = $('digit-draw-canvas');
  var drawCtx = drawCanvas.getContext('2d');
  var clearBtn = $('digit-clear-btn');
  var predictionEl = $('digit-prediction');
  var confidenceEl = $('digit-confidence');
  var barsContainer = $('digit-bars');
  var previewCanvas = $('digit-preview');
  var previewCtx = previewCanvas.getContext('2d');
  var vizContainer = $('digit-3d-container');
  var loadingEl = $('digit-loading');
  var sampleBtns = document.querySelectorAll('.digit-sample-btn');

  // =========================================================================
  // Drawing canvas
  // =========================================================================
  function initDrawCanvas() {
    drawCtx.fillStyle = '#000000';
    drawCtx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
    drawCtx.lineCap = 'round';
    drawCtx.lineJoin = 'round';
    drawCtx.lineWidth = 22;
    drawCtx.strokeStyle = '#ffffff';
  }

  function getPos(e) {
    var rect = drawCanvas.getBoundingClientRect();
    var touch = e.touches ? e.touches[0] : e;
    return {
      x: (touch.clientX - rect.left) * (drawCanvas.width / rect.width),
      y: (touch.clientY - rect.top) * (drawCanvas.height / rect.height)
    };
  }

  function startDraw(e) {
    e.preventDefault();
    drawing = true;
    lastPos = getPos(e);
  }

  function moveDraw(e) {
    if (!drawing) return;
    e.preventDefault();
    var pos = getPos(e);
    drawCtx.beginPath();
    drawCtx.moveTo(lastPos.x, lastPos.y);
    drawCtx.lineTo(pos.x, pos.y);
    drawCtx.stroke();
    lastPos = pos;
  }

  function endDraw(e) {
    if (!drawing) return;
    drawing = false;
    lastPos = null;
    runInference();
  }

  drawCanvas.addEventListener('mousedown', startDraw);
  drawCanvas.addEventListener('mousemove', moveDraw);
  drawCanvas.addEventListener('mouseup', endDraw);
  drawCanvas.addEventListener('mouseleave', endDraw);
  drawCanvas.addEventListener('touchstart', startDraw, { passive: false });
  drawCanvas.addEventListener('touchmove', moveDraw, { passive: false });
  drawCanvas.addEventListener('touchend', endDraw);

  clearBtn.addEventListener('click', function () {
    initDrawCanvas();
    predictionEl.textContent = '?';
    confidenceEl.textContent = '';
    barsContainer.innerHTML = '';
    previewCtx.clearRect(0, 0, 28, 28);
    activations = null;
    prediction = -1;
    update3DViz();
  });

  // Sample digits
  var SAMPLE_DIGITS = [
    // 0
    [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,51,159,253,159,50,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,48,238,252,252,252,237,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,54,227,253,252,239,233,252,57,6,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,10,60,224,252,253,252,202,84,252,253,122,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,163,252,252,252,253,252,252,96,189,253,167,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,51,238,253,253,190,114,253,228,47,79,255,168,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,48,238,252,252,179,12,75,121,21,0,0,253,243,50,0,0,0,0,0,0,0,0,0,0,0,0,0,38,165,253,233,208,84,0,0,0,0,0,0,253,252,165,0,0,0,0,0,0,0,0,0,0,0,0,7,178,252,240,71,19,28,0,0,0,0,0,0,253,252,195,0,0,0,0,0,0,0,0,0,0,0,0,57,252,252,63,0,0,0,0,0,0,0,0,0,253,252,195,0,0,0,0,0,0,0,0,0,0,0,0,198,253,190,0,0,0,0,0,0,0,0,0,0,255,253,196,0,0,0,0,0,0,0,0,0,0,0,76,246,252,112,0,0,0,0,0,0,0,0,0,0,253,252,148,0,0,0,0,0,0,0,0,0,0,0,85,252,230,25,0,0,0,0,0,0,0,0,7,135,253,186,12,0,0,0,0,0,0,0,0,0,0,0,85,252,223,0,0,0,0,0,0,0,0,7,131,252,225,71,0,0,0,0,0,0,0,0,0,0,0,0,85,252,145,0,0,0,0,0,0,0,48,165,252,173,0,0,0,0,0,0,0,0,0,0,0,0,0,0,86,253,225,0,0,0,0,0,0,114,238,253,162,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,85,252,249,146,48,29,85,178,225,253,223,167,56,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,85,252,252,252,229,215,252,252,252,196,130,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,28,199,252,252,253,252,252,233,145,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,25,128,252,253,252,141,37,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    // 1
    [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,18,219,253,253,195,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,86,252,252,252,252,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,86,252,252,252,189,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,86,252,252,252,189,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,86,252,252,252,189,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,150,253,253,232,74,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,30,226,252,252,172,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,89,252,252,252,172,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,89,252,252,252,172,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,89,252,252,252,172,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,89,252,252,252,172,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,89,252,252,252,172,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,86,252,252,252,189,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,86,252,252,252,189,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,86,252,252,252,189,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,170,253,253,253,189,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,86,252,252,252,189,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,86,252,252,252,189,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    // 2
    [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,67,232,39,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,62,81,252,252,253,118,12,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,18,219,253,253,253,253,195,80,9,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,55,235,253,253,253,253,253,253,150,27,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,148,252,252,252,252,252,252,252,172,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,7,86,243,252,252,233,100,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,143,252,252,252,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,143,252,252,252,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,32,252,252,252,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,110,230,253,250,117,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,56,235,252,252,160,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,10,197,252,252,195,15,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,10,172,252,252,214,24,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,7,146,252,252,235,43,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,69,252,252,245,70,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,56,235,252,219,43,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,21,219,253,252,220,97,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,153,252,253,252,252,210,153,113,56,56,56,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,153,252,253,252,252,252,252,252,252,230,207,113,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,30,91,183,219,253,252,252,252,252,166,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
  ];

  sampleBtns.forEach(function (btn) {
    btn.addEventListener('click', function () {
      var digit = parseInt(this.dataset.digit, 10);
      if (digit >= 0 && digit < SAMPLE_DIGITS.length) {
        loadSampleDigit(digit);
      }
    });
  });

  function loadSampleDigit(digit) {
    var pixels = SAMPLE_DIGITS[digit];
    initDrawCanvas();
    // Draw the sample onto the draw canvas
    var imgData = drawCtx.createImageData(28, 28);
    for (var i = 0; i < 784; i++) {
      var v = pixels[i];
      imgData.data[i * 4] = v;
      imgData.data[i * 4 + 1] = v;
      imgData.data[i * 4 + 2] = v;
      imgData.data[i * 4 + 3] = 255;
    }
    // Scale 28x28 to canvas
    var tmpC = document.createElement('canvas');
    tmpC.width = 28; tmpC.height = 28;
    tmpC.getContext('2d').putImageData(imgData, 0, 0);
    drawCtx.fillStyle = '#000000';
    drawCtx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
    drawCtx.imageSmoothingEnabled = true;
    drawCtx.drawImage(tmpC, 0, 0, drawCanvas.width, drawCanvas.height);
    runInference();
  }

  // =========================================================================
  // Preprocessing: canvas → 28x28 normalized
  // =========================================================================
  function getInput28x28() {
    var tmpC = document.createElement('canvas');
    tmpC.width = 28; tmpC.height = 28;
    var tmpCtx = tmpC.getContext('2d');
    tmpCtx.drawImage(drawCanvas, 0, 0, 28, 28);
    var imgData = tmpCtx.getImageData(0, 0, 28, 28);
    var pixels = new Float32Array(28 * 28);
    var hasContent = false;
    for (var i = 0; i < 784; i++) {
      var gray = imgData.data[i * 4];
      if (gray > 10) hasContent = true;
      pixels[i] = (gray / 255 - 0.1307) / 0.3081;
    }
    // Update preview
    previewCtx.putImageData(imgData, 0, 0);
    return hasContent ? pixels : null;
  }

  // =========================================================================
  // Pure JS CNN forward pass
  // =========================================================================
  function conv2d(input, inC, inH, inW, weight, bias, outC, kH, kW, pad) {
    var outH = inH, outW = inW;
    var output = new Float32Array(outC * outH * outW);
    for (var oc = 0; oc < outC; oc++) {
      for (var oh = 0; oh < outH; oh++) {
        for (var ow = 0; ow < outW; ow++) {
          var sum = bias[oc];
          for (var ic = 0; ic < inC; ic++) {
            for (var kh = 0; kh < kH; kh++) {
              for (var kw = 0; kw < kW; kw++) {
                var ih = oh - pad + kh;
                var iw = ow - pad + kw;
                if (ih >= 0 && ih < inH && iw >= 0 && iw < inW) {
                  sum += input[ic * inH * inW + ih * inW + iw] *
                         weight[oc * inC * kH * kW + ic * kH * kW + kh * kW + kw];
                }
              }
            }
          }
          output[oc * outH * outW + oh * outW + ow] = sum;
        }
      }
    }
    return output;
  }

  function relu(arr) {
    var out = new Float32Array(arr.length);
    for (var i = 0; i < arr.length; i++) out[i] = arr[i] > 0 ? arr[i] : 0;
    return out;
  }

  function maxpool2d(input, channels, inH, inW, poolSize) {
    var outH = Math.floor(inH / poolSize);
    var outW = Math.floor(inW / poolSize);
    var output = new Float32Array(channels * outH * outW);
    for (var c = 0; c < channels; c++) {
      for (var oh = 0; oh < outH; oh++) {
        for (var ow = 0; ow < outW; ow++) {
          var maxVal = -Infinity;
          for (var ph = 0; ph < poolSize; ph++) {
            for (var pw = 0; pw < poolSize; pw++) {
              var idx = c * inH * inW + (oh * poolSize + ph) * inW + (ow * poolSize + pw);
              if (input[idx] > maxVal) maxVal = input[idx];
            }
          }
          output[c * outH * outW + oh * outW + ow] = maxVal;
        }
      }
    }
    return output;
  }

  function dense(input, weight, bias, outSize) {
    var inSize = input.length;
    var output = new Float32Array(outSize);
    for (var o = 0; o < outSize; o++) {
      var sum = bias[o];
      for (var i = 0; i < inSize; i++) {
        sum += input[i] * weight[o * inSize + i];
      }
      output[o] = sum;
    }
    return output;
  }

  function softmax(arr) {
    var max = -Infinity;
    for (var i = 0; i < arr.length; i++) if (arr[i] > max) max = arr[i];
    var sum = 0;
    var out = new Float32Array(arr.length);
    for (var i = 0; i < arr.length; i++) {
      out[i] = Math.exp(arr[i] - max);
      sum += out[i];
    }
    for (var i = 0; i < arr.length; i++) out[i] /= sum;
    return out;
  }

  function forwardPass(input) {
    var w = weights;
    // Conv1: 1→8, 5x5, pad=2, input 28x28
    var conv1_out = conv2d(input, 1, 28, 28,
      w['conv1.weight'].data, w['conv1.bias'].data, 8, 5, 5, 2);
    var relu1_out = relu(conv1_out);
    var pool1_out = maxpool2d(relu1_out, 8, 28, 28, 2); // 14x14x8

    // Conv2: 8→16, 5x5, pad=2, input 14x14
    var conv2_out = conv2d(pool1_out, 8, 14, 14,
      w['conv2.weight'].data, w['conv2.bias'].data, 16, 5, 5, 2);
    var relu2_out = relu(conv2_out);
    var pool2_out = maxpool2d(relu2_out, 16, 14, 14, 2); // 7x7x16

    // FC1: 784→128
    var fc1_out = dense(pool2_out, w['fc1.weight'].data, w['fc1.bias'].data, 128);
    var relu3_out = relu(fc1_out);

    // FC2: 128→10
    var fc2_out = dense(relu3_out, w['fc2.weight'].data, w['fc2.bias'].data, 10);
    var probs = softmax(fc2_out);

    return {
      input: input,
      conv1: relu1_out,
      pool1: pool1_out,
      conv2: relu2_out,
      pool2: pool2_out,
      fc1: relu3_out,
      fc2: probs,
      probs: probs
    };
  }

  // =========================================================================
  // Inference
  // =========================================================================
  function runInference() {
    if (!weights) return;
    var input = getInput28x28();
    if (!input) return;

    activations = forwardPass(input);
    var probs = activations.probs;

    var maxIdx = 0, maxP = 0;
    for (var i = 0; i < 10; i++) {
      if (probs[i] > maxP) { maxP = probs[i]; maxIdx = i; }
    }
    prediction = maxIdx;
    confidence = maxP;

    predictionEl.textContent = maxIdx;
    predictionEl.style.color = maxP > 0.8 ? '#22c55e' : maxP > 0.5 ? '#f59e0b' : '#ef4444';
    confidenceEl.textContent = (maxP * 100).toFixed(1) + '%';

    renderBars(probs);
    update3DViz();
  }

  function renderBars(probs) {
    var html = '';
    for (var i = 0; i < 10; i++) {
      var pct = (probs[i] * 100).toFixed(1);
      var active = i === prediction ? ' digit-bar-active' : '';
      var color = i === prediction ? '#667eea' : '#d1d5db';
      html += '<div class="digit-bar-row' + active + '">';
      html += '<span class="digit-bar-label">' + i + '</span>';
      html += '<div class="digit-bar-track"><div class="digit-bar-fill" style="width:' + pct + '%;background:' + color + '"></div></div>';
      html += '<span class="digit-bar-pct">' + pct + '%</span>';
      html += '</div>';
    }
    barsContainer.innerHTML = html;
  }

  // =========================================================================
  // 3D Visualization (Three.js)
  // =========================================================================
  function init3D() {
    if (!window.THREE) {
      vizContainer.innerHTML = '<p style="color:#6b7280;text-align:center;padding:2rem;">Chargement de la visualisation 3D...</p>';
      return;
    }
    if (initialized3D) return;
    initialized3D = true;

    scene = new THREE.Scene();
    scene.background = new THREE.Color(0xf8fafc);

    var aspect = vizContainer.clientWidth / vizContainer.clientHeight;
    camera = new THREE.PerspectiveCamera(45, aspect, 0.1, 1000);
    camera.position.set(0, 5, 25);
    camera.lookAt(0, 0, 0);

    renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(vizContainer.clientWidth, vizContainer.clientHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    vizContainer.innerHTML = '';
    vizContainer.appendChild(renderer.domElement);

    controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.minDistance = 10;
    controls.maxDistance = 60;

    // Lighting
    scene.add(new THREE.AmbientLight(0xffffff, 0.7));
    var dirLight = new THREE.DirectionalLight(0xffffff, 0.5);
    dirLight.position.set(5, 10, 5);
    scene.add(dirLight);

    buildNetworkGeometry();

    function animate() {
      requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    }
    animate();

    window.addEventListener('resize', function () {
      if (!vizContainer.clientWidth) return;
      var w = vizContainer.clientWidth;
      var h = vizContainer.clientHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
  }

  function buildNetworkGeometry() {
    // Layer positions along Z axis
    var LAYERS = [
      { name: 'input',  z: -12, maps: 1,  size: 28, label: 'Entree\n28x28' },
      { name: 'conv1',  z: -8,  maps: 8,  size: 28, label: 'Conv1\n28x28x8' },
      { name: 'pool1',  z: -5,  maps: 8,  size: 14, label: 'Pool1\n14x14x8' },
      { name: 'conv2',  z: -1,  maps: 16, size: 14, label: 'Conv2\n14x14x16' },
      { name: 'pool2',  z: 2,   maps: 16, size: 7,  label: 'Pool2\n7x7x16' },
      { name: 'fc1',    z: 6,   neurons: 128, label: 'FC1\n128' },
      { name: 'fc2',    z: 10,  neurons: 10,  label: 'Sortie\n10 chiffres' }
    ];

    LAYERS.forEach(function (layer) {
      var group = new THREE.Group();
      group.position.z = layer.z;

      if (layer.maps) {
        // Feature map layers: show as small colored planes
        var cols = Math.ceil(Math.sqrt(layer.maps));
        var rows = Math.ceil(layer.maps / cols);
        var planeSize = Math.min(1.5, 6 / Math.max(cols, rows));
        var gap = planeSize * 1.15;
        var meshes = [];

        for (var m = 0; m < layer.maps; m++) {
          var col = m % cols;
          var row = Math.floor(m / cols);
          var geom = new THREE.PlaneGeometry(planeSize, planeSize);
          var mat = new THREE.MeshBasicMaterial({
            color: 0x374151,
            side: THREE.DoubleSide,
            transparent: true,
            opacity: 0.3
          });
          var mesh = new THREE.Mesh(geom, mat);
          mesh.position.x = (col - (cols - 1) / 2) * gap;
          mesh.position.y = -(row - (rows - 1) / 2) * gap;
          group.add(mesh);
          meshes.push(mesh);
        }
        layerMeshes[layer.name] = meshes;
      } else if (layer.neurons) {
        // FC layers: show as spheres
        var n = layer.neurons;
        var maxShow = Math.min(n, 32);
        var cols = Math.min(maxShow, 10);
        var rows = Math.ceil(maxShow / cols);
        var gap = 0.5;
        var meshes = [];

        for (var i = 0; i < maxShow; i++) {
          var col = i % cols;
          var row = Math.floor(i / cols);
          var geom = new THREE.SphereGeometry(0.15, 12, 12);
          var mat = new THREE.MeshPhongMaterial({
            color: 0x667eea,
            transparent: true,
            opacity: 0.3
          });
          var mesh = new THREE.Mesh(geom, mat);
          mesh.position.x = (col - (cols - 1) / 2) * gap;
          mesh.position.y = -(row - (rows - 1) / 2) * gap;
          group.add(mesh);
          meshes.push(mesh);
        }
        layerMeshes[layer.name] = meshes;

        // Add digit labels for output layer
        if (layer.name === 'fc2') {
          for (var i = 0; i < 10; i++) {
            var labelCanvas = document.createElement('canvas');
            labelCanvas.width = 64; labelCanvas.height = 64;
            var lCtx = labelCanvas.getContext('2d');
            lCtx.fillStyle = '#374151';
            lCtx.font = 'bold 48px sans-serif';
            lCtx.textAlign = 'center';
            lCtx.textBaseline = 'middle';
            lCtx.fillText(i.toString(), 32, 32);

            var tex = new THREE.CanvasTexture(labelCanvas);
            var spriteMat = new THREE.SpriteMaterial({ map: tex, transparent: true });
            var sprite = new THREE.Sprite(spriteMat);
            sprite.scale.set(0.4, 0.4, 1);
            var col = i % cols;
            var row = Math.floor(i / cols);
            sprite.position.x = (col - (cols - 1) / 2) * gap;
            sprite.position.y = -(row - (rows - 1) / 2) * gap - 0.35;
            group.add(sprite);
          }
        }
      }

      // Layer label as sprite
      var labelC = document.createElement('canvas');
      labelC.width = 256; labelC.height = 64;
      var lCtx = labelC.getContext('2d');
      lCtx.fillStyle = '#6b7280';
      lCtx.font = 'bold 20px sans-serif';
      lCtx.textAlign = 'center';
      lCtx.textBaseline = 'middle';
      var lines = layer.label.split('\n');
      for (var li = 0; li < lines.length; li++) {
        lCtx.fillText(lines[li], 128, 20 + li * 24);
      }
      var labelTex = new THREE.CanvasTexture(labelC);
      var labelMat = new THREE.SpriteMaterial({ map: labelTex, transparent: true });
      var labelSprite = new THREE.Sprite(labelMat);
      labelSprite.scale.set(3, 0.8, 1);
      labelSprite.position.y = -4.5;
      group.add(labelSprite);

      scene.add(group);
    });
  }

  function update3DViz() {
    if (!initialized3D || !layerMeshes.input) return;

    if (!activations) {
      // Reset all to gray
      Object.keys(layerMeshes).forEach(function (key) {
        layerMeshes[key].forEach(function (mesh) {
          if (mesh.material.color) mesh.material.color.setHex(0x374151);
          mesh.material.opacity = 0.3;
        });
      });
      return;
    }

    // Update input layer
    updateFeatureMaps('input', activations.input, 1, 28, 28);
    updateFeatureMaps('conv1', activations.conv1, 8, 28, 28);
    updateFeatureMaps('pool1', activations.pool1, 8, 14, 14);
    updateFeatureMaps('conv2', activations.conv2, 16, 14, 14);
    updateFeatureMaps('pool2', activations.pool2, 16, 7, 7);

    // FC layers: show activation intensity
    updateNeurons('fc1', activations.fc1, 128);
    updateNeurons('fc2', activations.probs, 10);
  }

  function updateFeatureMaps(layerName, data, channels, h, w) {
    var meshes = layerMeshes[layerName];
    if (!meshes) return;

    for (var c = 0; c < Math.min(channels, meshes.length); c++) {
      var mapData = new Float32Array(h * w);
      var min = Infinity, max = -Infinity;
      for (var i = 0; i < h * w; i++) {
        var val = data[c * h * w + i];
        mapData[i] = val;
        if (val < min) min = val;
        if (val > max) max = val;
      }
      var range = max - min || 1;

      // Create texture from feature map
      var texCanvas = document.createElement('canvas');
      texCanvas.width = w; texCanvas.height = h;
      var texCtx = texCanvas.getContext('2d');
      var imgData = texCtx.createImageData(w, h);
      for (var i = 0; i < h * w; i++) {
        var norm = (mapData[i] - min) / range;
        var rgb = viridis(norm);
        imgData.data[i * 4] = rgb[0];
        imgData.data[i * 4 + 1] = rgb[1];
        imgData.data[i * 4 + 2] = rgb[2];
        imgData.data[i * 4 + 3] = 255;
      }
      texCtx.putImageData(imgData, 0, 0);

      var tex = new THREE.CanvasTexture(texCanvas);
      tex.magFilter = THREE.NearestFilter;
      meshes[c].material.map = tex;
      meshes[c].material.color.setHex(0xffffff);
      meshes[c].material.opacity = 1;
      meshes[c].material.needsUpdate = true;
    }
  }

  function updateNeurons(layerName, data, count) {
    var meshes = layerMeshes[layerName];
    if (!meshes) return;
    var maxShow = meshes.length;

    var max = -Infinity;
    for (var i = 0; i < Math.min(count, maxShow); i++) {
      if (data[i] > max) max = data[i];
    }
    max = max || 1;

    for (var i = 0; i < maxShow; i++) {
      var val = i < count ? data[i] / max : 0;
      var r = Math.round(102 + val * 153);
      var g = Math.round(126 - val * 60);
      var b = Math.round(234 - val * 100);
      meshes[i].material.color.setRGB(r / 255, g / 255, b / 255);
      meshes[i].material.opacity = 0.3 + val * 0.7;

      // Scale neurons based on activation
      var s = 0.8 + val * 1.5;
      meshes[i].scale.set(s, s, s);
    }
  }

  function viridis(t) {
    var r = Math.round(255 * Math.min(1, Math.max(0, 0.267 + t * 0.73)));
    var g = Math.round(255 * Math.min(1, Math.max(0, t * 0.95)));
    var b = Math.round(255 * Math.min(1, Math.max(0, 0.33 + 0.5 * Math.sin(t * Math.PI))));
    return [r, g, b];
  }

  // =========================================================================
  // Init
  // =========================================================================
  function init() {
    initDrawCanvas();

    if (loadingEl) loadingEl.style.display = '';
    fetch(DATA_ROOT + 'weights.json')
      .then(function (res) {
        if (!res.ok) throw new Error('HTTP ' + res.status);
        return res.json();
      })
      .then(function (data) {
        weights = data;
        if (loadingEl) loadingEl.style.display = 'none';

        // Expose lazy 3D init for tab activation
        window.initDigit3D = function () { init3D(); };
      })
      .catch(function (err) {
        if (loadingEl) loadingEl.innerHTML = '<span style="color:#ef4444;">Erreur: ' + err.message + '</span>';
        console.error('[digit-recognizer]', err);
      });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }

})();
