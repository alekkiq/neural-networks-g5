# TEAM TODO

Checked against the brief (Loppuprojekti 4). Grading weights: **technical 50%**, **analysis 30%**, **presentation and docs 20%**.
The brief says the documentation must be written without AI. So the code and the analysis cells are done, and every open item below is writing for you.

---

## 0. What changed on Dec 2 (read this first)

- **Models.** `models/` now holds the Dec 2 Colab run. The browser had added `-2` to some file names, and those got renamed back to the names the notebook saves (`own_cnn_best.keras`, `efficientnetb3.keras` and so on). The old ResNet v1 files are gone, and ResNet now means **v2 with MixUp** everywhere.
- **`TRAIN` flag.** The first code cell has `TRAIN = False`. The notebook skips every `fit()`, loads `models/` and shows the saved epoch log instead. Set it to `True` on Colab to train again.
- **The notebook runs top to bottom locally** (about 3 minutes on a Mac CPU, execution counts 1 to 38, no errors). The outputs in the file come from that run.
- **New cells.** Data quality check, hyperparameter table, and the whole analysis part of section 3 (14 new `###` headings, no prose under them).
- **Code comments** follow the style rules in `.claude/tehtavananto.md` (no colons, no dashes, active voice, "you").
- **`real_photos/`.** 11 of the Nov 30 phone photos, sorted into class folders, turned upright, EXIF and GPS removed. IMG_8345 (a selfie) is left out. **Check the labels** (the class folder is the label).
- **Main model is EfficientNetB3 fine tuned** (`MAIN_MODEL` in the first Evaluation cell). It has less than half the parameters of ResNet50, runs faster on a CPU and is only 1 point less accurate (not significant). The deeper analysis (classification report, mistakes gallery, GradCAM, TSNE, phone photos) uses it. ResNet50 and the own CNN still show up in the comparison tables. The ensemble was removed. **Write the reason for this choice in the markdown.**
- **`app.py`** fixed. EfficientNetB3 is the default model, it uses the ResNet v2 file, the labels are right and the missing space is back.
- **`README.md`** with run and retrain instructions. **`requirements.txt`** has scipy now.
- The new code cells, `app.py` changes, README, analysis code and the photo sorting were done with Claude (AI). **Put that in the AI usage section.**

## 1. Fix first (contradictions a grader will spot)

- [ ] **Data Preparation text is wrong.** It says "The pictures are scaled and not cropped", but `crop_to_aspect_ratio=True` and `keep_aspect_ratio=True` both **center crop**. Rewrite it (cropping keeps proportions but can cut off the edges). The code comment in that cell already says this.
- [x] Business understanding mentions **VGG16**. Replaced with EfficientNetB3.
- [ ] Pipeline markdown says **A100 GPU**. The Colab metadata says **L4**. Fix the text.
- [x] The `google.colab` Drive cell is removed, so the local run works.
- [x] `app.py` called EfficientNetB3 "heaviest". Fixed (ResNet50 23.6M params, EfficientNetB3 10.8M, own CNN 0.7M).
- [x] `app.py` Dropdown default was not one of the choices. Fixed, plus the missing space after "e-waste,".
- [x] Model name `efficientnetb3_frozen` renamed to `efficientnetb3` in the code. The saved `.keras` files still carry the old name inside, which changes nothing.
- [ ] Typos in markdown: downlaoded (code comment fixed), leightweight, enviroment, necesseraly, "they a good fallback", "its okay".
- [ ] The "Fine-Tuning the Base Model" markdown says "(e.g., `1e-5` instead of `1e-3`)" and the EfficientNet heading says "with Strong Augmentation". EfficientNet uses the same augmentation as the others, so fix that heading.

## 2. Technical implementation (50%)

- [x] Notebook runs top to bottom with the `TRAIN` flag.
- [x] Reproducibility: seed, versions, GPU print.
- [x] `requirements.txt`.
- [x] Data quality check: 0 unreadable files, size histograms, exact and near duplicates, leakage between splits.
- [x] Class counts per split.
- [x] Val and test do not overlap (asserted in code).
- [x] Augmentation visualized.
- [x] **Hyperparameter table** (cell "Training setup of every model"). **Open for you:** write one reason for each choice.
- [ ] Document the **unequal training setups** as a limitation. The table shows it. ResNet has label smoothing + MixUp + AdamW + ReduceLROnPlateau, EfficientNet has plain CE + Adam + no LR schedule.
- [x] ResNet fine tuning now runs 80 epochs with ReduceLROnPlateau. **Note** the best epoch is still 79 of 80, so it was still slowly improving.
- [ ] Explain why **train accuracy is below val accuracy** in the frozen phase and for ResNet the whole time (augmentation, dropout and MixUp only run in training).
- [ ] Mention train/serve consistency: `app.py` uses `ImageOps.fit` (center crop, same as training) and `exif_transpose`.
- [x] Code cleanup: all imports in the first cell, one plotting helper, `model_file()` for paths.
- [ ] Optional, needs a GPU: own CNN without augmentation, MobileNetV3, matching training setups.

## 3. Analysis and evaluation (30%)

All code is done and has run. **For each item, write what you see under its heading in the notebook.**

- [x] Classification report, per class F1, macro F1
- [x] Confusion matrix normalized per row
- [x] Frozen vs fine tuned ablation (five models)
- [x] Big comparison table (params, MB, CPU ms, epochs, training minutes, accuracy, macro F1)
- [x] Accuracy vs inference time scatter
- [x] 95% confidence intervals
- [x] McNemar tests
- [x] Test time augmentation (ensemble removed on purpose)
- [x] Most confident wrong predictions
- [x] GradCAM (EfficientNetB3 and own CNN on the same 8 pictures)
- [x] Reliability diagram + ECE
- [x] Reject option (accuracy vs coverage)
- [x] Error cost matrix (the weights are our own guess, change them if you want)
- [x] TSNE of the embeddings (own CNN vs EfficientNetB3)
- [x] Real world phone photo test
- [x] Learning curves (own CNN added)
- [x] Goals check
- [ ] Critical reflection: strengths, weaknesses, which classes fail and why, dataset bias, how the 9 classes map to Finnish bins.

## 3b. Facts from the Dec 2 run (for your writing)

These are numbers and observations only. Write the text yourselves.

**Test accuracy** (1274 pictures, 95% CI in brackets)

| Model | Accuracy | Macro F1 | CPU ms/img | Params | Training |
| --- | --- | --- | --- | --- | --- |
| Own CNN | 71.4% (68.9 to 73.9) | 0.717 | 5.0 | 0.73M | 41 epochs, ~24 min |
| ResNet50 frozen | 84.9% (83.0 to 86.9) | 0.849 | 13.9 | 23.6M | 29 epochs, ~7 min |
| ResNet50 fine tuned | **91.0%** (89.4 to 92.5) | 0.908 | 14.0 | 23.6M | 29 + 80 epochs, ~34 min |
| EfficientNetB3 frozen | 86.3% (84.4 to 88.2) | 0.861 | 9.2 | 10.8M | 24 epochs, ~7 min |
| EfficientNetB3 fine tuned (**main model**) | 90.0% (88.3 to 91.6) | 0.899 | 9.3 | 10.8M | 24 + 11 epochs, ~11 min |

- **Why EfficientNetB3 is the main model.** 10.8M params vs 23.6M (46%), 9.3 vs 14.0 ms per image on CPU, 107 vs 215 MB file, ~11 vs ~34 min training. Accuracy is 90.0 vs 91.0%, and McNemar says that gap is not significant. It also misses the fewest e-waste pictures (10 of 150, ResNet 12).
- Own CNN is 71.43% locally vs 71.66% on Colab (3 pictures). That comes from CPU vs GPU float differences. The other models match exactly.
- CPU times are from a MacBook CPU. Fine tuned `.keras` files are about 2x bigger than frozen ones because they also store the Adam/AdamW optimizer state.
- **Goals met.** Own CNN 71.4% (goal 60 to 70%), fine tuned models 90.0% and 91.0% (goal over 80%).
- **McNemar.** ResNet vs EfficientNet p = 0.22, **not significant** (55 vs 42 pictures only one of them got right). Fine tuning vs frozen is significant for both models (p < 0.0001).
- **TTA** does nothing for EfficientNet (90.0 → 90.0%), helps ResNet a little (91.0 → 91.4%) and the own CNN a bit (71.4 → 72.5%).
- **Hardest classes** (F1, EfficientNet): trash 0.82, plastic 0.85, metal 0.88. Easiest are e-waste 0.96, organic 0.96, textile 0.95.
- **Most common mistakes.** EfficientNet has paper → cardboard 7.1%, e-waste → trash 6.0%, metal → plastic 5.8%. Own CNN has trash → metal 15.8%, plastic → metal 14.8%, glass → plastic 11.5%. So the paper/cardboard guess from Data Understanding happened. Glass/plastic happened mostly for the own CNN.
- **Most confident mistakes (EfficientNet).** Three **batteries** labeled e-waste are predicted trash with 100% confidence. That is the dangerous case from the error cost section. Some mistakes look like dataset noise or unclear labels (a battery pack labeled trash, an ad flyer labeled paper, crushed glass predicted organic).
- **Data quality.** 35% of pictures are smaller than 224 on one side (they get upscaled). 3 groups of exact copies, 94 groups of near copies (252 pictures), 44 of those groups cross a split. **23 test pictures have a near copy in train.** Without them the accuracy barely changes (EfficientNet 90.0 → 89.9, own CNN 71.4 → 71.1), so the leakage does not inflate the results.
- **Calibration ECE.** EfficientNet 0.036 (best), own CNN 0.047, ResNet 0.061. ResNet is **underconfident** (its curve sits above the diagonal) because label smoothing and MixUp push its outputs down. EfficientNet (plain cross entropy) sits closest to the diagonal on the test set, but see the phone photos below.
- **Reject option.** If the bin sorts only its 80% most confident items, EfficientNet reaches 96.4%. At 70% it reaches 97.7%.
- **Error cost** (e-waste missed = 5, wrong into organic = 2, paper/cardboard = 0.5). ResNet 0.132 per picture, EfficientNet 0.133, own CNN 0.478. E-waste pictures missed out of 150: EfficientNet 10, ResNet 12, own CNN 58.
- **GradCAM (EfficientNet).** Looks at the object in most pictures. The broken glass pieces predicted cardboard get heat on the orange shards, so the color likely drives that mistake.
- **TSNE.** Compare the own CNN and EfficientNet plots. Clear clusters mean easy classes, overlapping clusters match the confusion matrix.
- **Phone photos (domain shift), 11 photos.** EfficientNet 64% (7 of 11), ResNet 64%, own CNN 9% (1 of 11). Compare that with 90% on the test set. EfficientNet gets both glass items, the keyboard, the deodorant, the banana, the paper and the pillow. It fails the calculator (plastic 43%), the metal can (plastic 44%), the plastic spray bottle (**glass 93%**, a confident mistake) and the plastic shaker (paper 51%). Only 11 photos, so the number is rough.
- **Loss values are not comparable between models.** ResNet uses label smoothing + MixUp, so its loss stays high (val 0.77, train 0.89). EfficientNet without smoothing goes to val 0.38, train 0.06.

## 4. Formulas to add (put each one next to the model or metric it explains)

**Label smoothing and the loss floor** (explains why ResNet loss stays near 0.8 while EfficientNet train loss goes to 0.06. ResNet also uses MixUp, which raises the floor even more)

$$y^{LS}_k=(1-\varepsilon)\,y_k+\frac{\varepsilon}{K},\qquad \varepsilon=0.1,\ K=9 \Rightarrow 0.911 \text{ and } 0.011$$
$$\mathcal{L}_{\min}=H(y^{LS})=-\sum_k y^{LS}_k\ln y^{LS}_k\approx 0.485 \qquad \text{(random guessing } \ln 9\approx 2.197\text{)}$$

**MixUp**
$$\tilde{x}=\lambda x_i+(1-\lambda)x_j,\qquad \tilde{y}=\lambda y_i+(1-\lambda)y_j,\qquad \lambda\sim\text{Beta}(0.2,0.2)$$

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

**Confidence interval for accuracy** (n = 1274, ResNet 89.4 to 92.5, EfficientNet 88.3 to 91.6, own CNN 68.9 to 73.9)
$$\hat{p}\pm1.96\sqrt{\frac{\hat{p}(1-\hat{p})}{n}}$$

**McNemar test** (b = only ResNet right = 55, c = only EfficientNet right = 42, χ² = 1.48, p = 0.22)
$$\chi^2=\frac{(|b-c|-1)^2}{b+c}$$

**Expected calibration error**
$$\text{ECE}=\sum_{m=1}^{M}\frac{|B_m|}{n}\left|\text{acc}(B_m)-\text{conf}(B_m)\right|$$

**GradCAM** (the code uses the class score before softmax)
$$\alpha_k^c=\frac{1}{Z}\sum_{i,j}\frac{\partial y^c}{\partial A^k_{ij}},\qquad L^c=\text{ReLU}\left(\sum_k\alpha_k^c A^k\right)$$

**Test time augmentation and the reject option** (the code uses the top probability as confidence)
$$p^{TTA}=\tfrac{1}{2}\left(p(x)+p(\text{flip}(x))\right),\qquad \text{confidence}=\max_k p_k$$

## 5. Documentation (20%), the sections the brief requires

- [ ] Goal and motivation (exists, polish it)
- [ ] Data description and preprocessing (split table exists, fix the crop text, write about the data quality findings)
- [ ] Architecture and the reason for each model (why ResNet50, why EfficientNetB3, why separable convs, why MixUp, **why EfficientNetB3 became the main model**)
- [ ] Training process and hyperparameters (table exists, add the reasons)
- [ ] Results analysis (one short text under each new heading in Evaluation, use section 3b)
- [ ] **Challenges and solutions**: Colab sessions, saving to Drive, models too big for git, crop vs resize, ResNet v1 overfit → MixUp v2, mismatched training setups, local vs Colab paths, the `-2` file names from the browser download
- [ ] **Failures and lessons learned** (the brief asks for failures too: ResNet v1 overfit, phone photo results)
- [ ] **Conclusions and future work**: MobileNet / TFLite quantization for edge, more real photos, own dataset, object detection for several items in one photo
- [ ] **AI usage documentation**: where and how you used AI. Include the Dec 2 work listed in section 0. Required.
- [ ] **Team collaboration and work division**: who did what
- [ ] **Deployment section** (last CRISP DM phase): describe `app.py`, how to run it, add a screenshot
- [ ] Mention Project 2 (`mini-projects/image-classification`) as the starting point
- [ ] Mention that you extended the brief's 5 classes to 9
- [ ] Style pass on **all** markdown: active voice, address the reader as "you", no colons, semicolons or dashes of any kind (write "fine tuned", not "fine-tuned"), no "As we can see", no "Let's"

## 6. Deliverables

- [x] `project.ipynb` runs from top to bottom
- [ ] `project.html` export **after** you write the markdown. Run all cells, then `jupyter nbconvert --to html project.ipynb`
- [x] Dataset link
- [ ] Trained models: upload `models/*.keras` to a shared Drive folder and put the link in the README and the notebook. Retraining instructions are in the README.
- [x] `requirements.txt` and `README.md`
- [ ] Decide: 3 to 5 page report **or** full documentation inside the notebook

## 7. Presentation (10 to 15 min, everyone talks)

- [ ] Outline: problem → data → models → results → demo → limitations → future work
- [ ] Split the speaking parts so every member presents
- [ ] Live Gradio demo with real phone photos, plus backup screenshots or a video in case it fails
- [ ] Key slides: comparison table, accuracy vs speed plot, confusion matrix, GradCAM, reject option curve, phone photo grid
- [ ] Rehearse the timing
