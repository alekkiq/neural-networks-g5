# TEAM TODO (delete this cell before the final HTML export)

Checked against the brief (Loppuprojekti 4). Grading weights: **technical 50%**, **analysis 30%**, **presentation and docs 20%**.
Items tagged **(no training)** only need the saved models in `models/` and run locally, no Colab.
The brief says the documentation must be written without AI, so use this list as a checklist and write the text yourselves.

---

## 1. Fix first (contradictions a grader will spot)

- [] **Data Preparation text is wrong.** It says "The pictures are scaled and not cropped", but `image_dataset_from_directory(crop_to_aspect_ratio=True)` and `load_img(keep_aspect_ratio=True)` both **center crop**. Rewrite it (cropping keeps proportions but can cut off the edges of the object).
- [ ] Business understanding mentions **VGG16**, which is never used. Replace with EfficientNetB3.
- [ ] Pipeline markdown says **A100 GPU**. Check which GPU Colab actually gave (L4?) and fix it.
- [ ] The `google.colab` Drive cell **crashes outside Colab** and breaks the local run and HTML export. Wrap it in `try/except ImportError` or put it behind a flag.
- [ ] The notebook calls EfficientNetB3 "lightweight" but `app.py` calls it **"heaviest"**. EfficientNetB3 has 10.8M params and ResNet50 has 23.6M, so fix `app.py`.
- [ ] `app.py` Dropdown default `"ResNet50 (fine-tuned)"` is **not one of the choices**, so the demo starts with no model. Use `list(MODEL_FILES)[1]`. Also a space is missing after `"e-waste,"` in the description.
- [ ] Model name `efficientnetb3_frozen` stays the same after fine-tuning. Rename it or mention it.
- [ ] Typos: downlaoded, leightweight, enviroment, necesseraly, "they a good fallback", "its okay".

## 2. Technical implementation (50%)

- [ ] **Make the notebook run top to bottom** (you need it for the .html). Execution counts are out of order because Colab and local runs are mixed. Add a `TRAIN = False` flag: on Colab it trains, locally it loads `models/*.keras` and `models/*.csv`.
- [ ] Reproducibility: `keras.utils.set_random_seed(42)` at the top, seed the `random.sample` in the sample pictures cell, print Python / Keras / TensorFlow versions and the GPU.
- [ ] Add `requirements.txt` (keras, tensorflow, kagglehub, scikit-learn, pandas, matplotlib, pillow, gradio).
- [ ] Data quality check: unreadable files, width/height histogram, **duplicate or near-duplicate images** (perceptual hash, e.g. `imagehash`) and whether duplicates end up in both train and test (that would be leakage).
- [ ] Show class counts **per split** (train / val / test), since the split is not stratified.
- [ ] State that val and test do not overlap: with `subset="both"` Keras does not shuffle the validation set, so `take` / `skip` is deterministic (checked in the Keras 3 source).
- [ ] Visualize augmentation: one image plus 8 augmented versions. Explain that the random layers only run in training and are off at inference.
- [ ] **Hyperparameter table** for every model: optimizer, LR, weight decay, batch size, dropout, label smoothing, max epochs, EarlyStopping patience, ReduceLROnPlateau, unfrozen layers, trainable params. Give a reason for each choice.
- [ ] Document the **unequal training setups** as a limitation (or retrain to match):
  - ResNet50: CE + label smoothing 0.1, AdamW, dropout 0.5, fine-tune LR 1e-5, only `conv5_` unfrozen
  - EfficientNetB3: plain CE, Adam, dropout 0.3, fine-tune LR 1e-4, last 100 layers unfrozen
  - ReduceLROnPlateau only on the own CNN
- [ ] ResNet fine-tuning had its **best epoch at 30 of 30**, so it was still improving when the epoch limit stopped it. Mention it (or train longer).
- [ ] Explain why **train accuracy is below val accuracy** in the frozen phase (augmentation and dropout are only active during training).
- [ ] Mention train/serve consistency: `app.py` uses `ImageOps.fit` (center crop, same as training) and `exif_transpose` for phone photos.
- [ ] Clean up the code: duplicate imports (pandas, matplotlib, keras imported again in several cells), one shared plotting function, consistent paths (training writes to the working dir, evaluation reads `models/`).
- [ ] Optional, needs a GPU: own CNN **without** augmentation (augmentation ablation), MobileNetV3 as a real edge model, longer ResNet fine-tuning.

## 3. Analysis and evaluation (30%)

- [ ] **(no training)** Classification report: precision, recall, F1 per class and **macro F1** for every model.
- [ ] **(no training)** Confusion matrix **normalized per row** (percent). Data Understanding predicted glass/plastic and paper/cardboard confusion, so check whether that actually happened.
- [ ] **(no training)** **Frozen vs fine-tuned ablation**: also evaluate `resnet50.keras` and `efficientnetb3.keras` on the test set. That makes five models in the comparison.
- [ ] **(no training)** **Big comparison table**: params, file size MB, CPU ms per image, seconds per epoch (own 35, ResNet 14 then 18, EffNet 17 then 21), epochs trained, test accuracy, macro F1.
- [ ] **(no training)** Scatter plot of **accuracy vs inference time** (bubble size = params). This ties to the edge / smart bin goal.
- [ ] **(no training)** 95% confidence intervals for test accuracy (n = 1274): ResNet 88.9 to 92.1, EffNet 88.1 to 91.4, own CNN 66.0 to 71.1.
- [ ] **(no training)** **McNemar test** ResNet vs EfficientNet. Most likely result: the 0.8 point gap is not statistically significant.
- [ ] **(no training)** **Ensemble**: average the ResNet and EfficientNet softmax outputs.
- [ ] **(no training)** Test time augmentation: average the prediction on the original and on a horizontal flip.
- [ ] **(no training)** Gallery of the **most confident wrong predictions** (true label, predicted label, confidence). Look for label noise.
- [ ] **(no training)** **Grad-CAM** heatmaps for correct and wrong predictions. Does the model look at the object or at the background?
- [ ] **(no training)** Calibration: **reliability diagram + ECE**.
- [ ] **(no training)** **Reject option**: accuracy vs coverage curve for a confidence threshold τ (the smart bin asks a human when it is unsure).
- [ ] **(no training)** **Error cost matrix**: e-waste predicted as trash is dangerous, paper vs cardboard is mild. Compute a weighted cost per model.
- [ ] **(no training)** **t-SNE** of the GlobalAveragePooling embeddings, colored by class.
- [ ] **(no training)** Real-world test with your **own phone photos** (domain shift). Compare accuracy on them to test set accuracy.
- [ ] **(no training)** One figure with all learning curves, frozen and fine-tuned joined, with a vertical line where fine-tuning starts.
- [ ] Check results against the goals in Business understanding: own CNN 60 to 70% (got 68.5%, met), fine-tuned over 80% (got 90.5%, met).
- [ ] Critical reflection: strengths, weaknesses, which classes fail and why, dataset bias (studio vs real photos), how the 9 classes map to real Finnish sorting bins.

## 4. Formulas to add (put each one next to the model or metric it explains)

**Label smoothing and the loss floor** (explains why ResNet loss stays near 0.62 while EfficientNet goes to 0.04, since EfficientNet had no smoothing, so the losses are not comparable)

$$y^{LS}_k=(1-\varepsilon)\,y_k+\frac{\varepsilon}{K},\qquad \varepsilon=0.1,\ K=9 \Rightarrow 0.911 \text{ and } 0.011$$
$$\mathcal{L}_{\min}=H(y^{LS})=-\sum_k y^{LS}_k\ln y^{LS}_k\approx 0.485 \qquad \text{(random guessing } \ln 9\approx 2.197\text{)}$$

**Cross entropy and softmax**
$$p_k=\frac{e^{z_k}}{\sum_j e^{z_j}},\qquad \mathcal{L}=-\sum_k y_k\ln p_k$$

**Conv output size** (own CNN: 224 → 220 → 110 → 55 → 28 → 14 → 7×7×512 → GAP → 512)
$$O=\left\lfloor\frac{W-K+2P}{S}\right\rfloor+1$$

**Standard vs separable conv parameters** (why the own CNN has only 728k params; for 256 → 512 it is 1,179,648 vs 133,376, about 8.8× fewer)
$$P_{std}=K^2C_{in}C_{out},\qquad P_{sep}=K^2C_{in}+C_{in}C_{out},\qquad \frac{P_{sep}}{P_{std}}=\frac{1}{C_{out}}+\frac{1}{K^2}$$

**Dense head parameter check** (matches the model summaries)
$$512\cdot9+9=4{,}617\qquad 2048\cdot9+9=18{,}441\qquad 1536\cdot9+9=13{,}833$$

**Residual connection** (the skip path keeps the gradient from vanishing)
$$y=F(x)+W_s x,\qquad \frac{\partial\mathcal{L}}{\partial x}=\frac{\partial\mathcal{L}}{\partial y}\left(\frac{\partial F}{\partial x}+W_s\right)$$

**Batch normalization and ReLU**
$$\hat{x}=\frac{x-\mu_B}{\sqrt{\sigma_B^2+\epsilon}},\qquad y=\gamma\hat{x}+\beta,\qquad \text{ReLU}(x)=\max(0,x)$$

**Global average pooling and dropout**
$$g_c=\frac{1}{HW}\sum_{i,j}A_{ijc},\qquad \tilde{h}=\frac{m\odot h}{1-p},\ m_i\sim\text{Bernoulli}(1-p)$$

**AdamW** (decoupled weight decay, λ = 1e-4)
$$\theta_{t+1}=\theta_t-\eta\left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}+\lambda\theta_t\right)$$

**EfficientNet compound scaling**
$$d=\alpha^\phi,\quad w=\beta^\phi,\quad r=\gamma^\phi,\qquad \alpha\cdot\beta^2\cdot\gamma^2\approx2$$

**Precision, recall, F1, macro F1**
$$P=\frac{TP}{TP+FP},\quad R=\frac{TP}{TP+FN},\quad F_1=\frac{2PR}{P+R},\quad F_1^{macro}=\frac{1}{K}\sum_{k=1}^{K}F_{1,k}$$

**Confidence interval for accuracy** (n = 1274)
$$\hat{p}\pm1.96\sqrt{\frac{\hat{p}(1-\hat{p})}{n}}$$

**McNemar test** (b = only ResNet right, c = only EfficientNet right)
$$\chi^2=\frac{(|b-c|-1)^2}{b+c}$$

**Expected calibration error**
$$\text{ECE}=\sum_{m=1}^{M}\frac{|B_m|}{n}\left|\text{acc}(B_m)-\text{conf}(B_m)\right|$$

**Grad-CAM**
$$\alpha_k^c=\frac{1}{Z}\sum_{i,j}\frac{\partial y^c}{\partial A^k_{ij}},\qquad L^c=\text{ReLU}\left(\sum_k\alpha_k^c A^k\right)$$

**Ensemble and prediction entropy** (entropy drives the reject option)
$$\bar{p}=\tfrac{1}{2}\left(p_{\text{ResNet}}+p_{\text{EffNet}}\right),\qquad H(p)=-\sum_k p_k\ln p_k$$

## 5. Documentation (20%), the sections the brief requires

- [ ] Goal and motivation (exists, polish it)
- [ ] Data description and preprocessing (add the split table and fix the crop text)
- [ ] Architecture and the reason for each model (own CNN reasoning exists; add why ResNet50, why EfficientNetB3, why separable convs)
- [ ] Training process and hyperparameters (the table from section 2)
- [ ] Results analysis and visualizations (section 3)
- [ ] **Challenges and solutions**: Colab sessions and runtimes, saving to Drive, models too big for git, crop vs resize, mismatched training setups, local vs Colab paths
- [ ] **Failures and lessons learned** (the brief asks you to document failures too)
- [ ] **Conclusions and future work**: MobileNet / TFLite quantization for edge, more real photos, own dataset, object detection for several items in one photo
- [ ] **AI usage documentation**: where and how you used AI, and for which code. Required.
- [ ] **Team collaboration and work division**: who did what
- [ ] **Deployment section** (last CRISP-DM phase): describe the Gradio app `app.py`, how to run it, add a screenshot
- [ ] Mention Project 2 (`mini-projects/image-classification`) as the starting point; the brief recommends building on it
- [ ] Mention that you extended the brief's 5 classes to 9
- [ ] Style pass on **all** markdown: active voice, address the reader as "you", no colons, semicolons or dashes of any kind (write "fine tuned", not "fine-tuned"), no "As we can see", no "Let's"

## 6. Deliverables

- [ ] `project.ipynb` fully run from top to bottom, plus a `project.html` export
- [ ] Dataset link (done)
- [ ] Trained models: the `.keras` files are gitignored (about 470 MB). Share a Drive link **or** write retraining instructions (Colab, GPU type, cell order, time per model)
- [ ] `requirements.txt` and a short README in `main-project/` (how to run the notebook and the app)
- [ ] Decide: 3 to 5 page report **or** full documentation inside the notebook

## 7. Presentation (10 to 15 min, everyone talks)

- [ ] Outline: problem → data → models → results → demo → limitations → future work
- [ ] Split the speaking parts so every member presents
- [ ] Live Gradio demo with real phone photos, plus backup screenshots or a video in case it fails
- [ ] Key slides: comparison table, accuracy vs speed plot, confusion matrix, Grad-CAM, reject option curve
- [ ] Rehearse the timing