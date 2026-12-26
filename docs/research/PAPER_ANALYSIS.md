# Evidence extraction

Nine core journal articles were examined in open full text with targeted methods, results and limitation checks. Each heading links to the article. The first two paragraphs of each entry report the paper. The audit separates interpretation and proposed use. Unlisted hyperparameters, CIs, demographics, code or tests were not verified. No missing values are inferred. Years use electronic publication where available.

## [NT01 · Using AI to measure Parkinson’s disease severity at home](https://pmc.ncbi.nlm.nih.gov/articles/PMC10444879/)

Islam, Md Saiful / Rahman, Wasifur / Abdelkader, Abdelrahman / Lee, Sangwu / Yang, Phillip T / Purks, Jennifer Lynn / Adams, Jamie Lynn / Schneider, Ruth B / Dorsey, Earl Ray / Hoque, Ehsan. NPJ Digital Medicine (2023). Peer-reviewed journal article. [DOI 10.1038/s41746-023-00905-9](https://doi.org/10.1038/s41746-023-00905-9).

**Webcam severity** — Three neurologists, hand rating 0–4, majority else rounded mean. People — 250, 172 PD / 78 control, age 18–86. Observations — 500 hands, 489 retained.

ParkTest webcam, ten openings. MediaPipe 0/4/8 wrist angle arccos(u·v/(|u||v|)), missing below .90, majority-supported polynomial interpolation within ±5 neighbors, longest valid segment, peaks 2 through penultimate. Speed |Δangle|/Δt, entropy, period slope, interruptions, decrement. 65→53 via correlation, BoostRFE top 22 and StandardScaler. LightGBM regression, depth 3, 611 estimators, learning rate .01313, subsample .8, seed 42, no SMOTE. Leave one person out. Table 3 MAE .5802, accuracy 50.92%. Expert ICC .88 [.86,.90]. Supplement Tables 4–5 show settings and confidence loss with heavy blur (paired p=.009).

**Audit and application** — Remote rating is feasible. No independent test here. Broad search and screening may inflate reuse of folds. Public features and code, private video. Refit transforms per fold. Browser distance cannot substitute for angle.

## [NT02 · Video analysis reveals early signs of Bradykinesia in REM sleep behavior disorder and Parkinson’s disease](https://pmc.ncbi.nlm.nih.gov/articles/PMC12311115/)

Guarín, Diego L. / Acevedo, Gabriela / Calonge, Carolina / Wong, Joshua K. / McFarland, Nikolaus R. / Ramirez-Zamora, Adolfo / Vaillancourt, David E.. NPJ Parkinson's Disease (2025). Peer-reviewed journal article. [DOI 10.1038/s41531-025-01082-0](https://doi.org/10.1038/s41531-025-01082-0).

**Subclinical kinematics** — Group membership despite item score zero. People — 66, 32 controls / 16 iRBD / 18 PD, mean ages 61.8 / 60.0 / 63.0. Observations — 87 hand videos.

Study cohort, 1080p 30 Hz, ten taps. VisionMD tracks 21 landmarks, normalizes tip separation by hand size, low-pass 10 Hz. Height above valley chord A, speed A/cycle time, decrement mean first third / last third. Five learners including forest, train-fold selection and SMOTE, leave one person out, ten seeds. Tables 2–3 HC vs PD forest balanced accuracy 81.5 ± .1% across seeds. Amplitude ANCOVA p=.009, speed p=.005.

**Audit and application** — Selected asymptomatic hands, small groups. Seed dispersion is not a population interval. No external test identified. VisionMD available, exact forest settings unverified. Preserve both hands in one fold and never equate zero with control.

## [NT03 · Reliability and validity of the Roche PD Mobile Application for remote monitoring of early Parkinson’s disease](https://pmc.ncbi.nlm.nih.gov/articles/PMC9287320/)

Lipsmeier, Florian / Taylor, Kirsten I / Postuma, Ronald B / Volkova-Volkmar, Ekaterina / Kilchenmann, Timothy / Mollenhauer, Brit / Bamdadian, Atieh / Popp, Werner L / Cheng, Wei-Yi / Zhang, Yan-Ping / Wolf, Detlef / Schjodt-Eriksen, Jens / Boulay, Anne / Svoboda, Hanno / Zago, Wagner / Pagano, Gennaro / Lindemann, Michael. Scientific Reports (2022). Peer-reviewed journal article. [DOI 10.1038/s41598-022-15874-4](https://doi.org/10.1038/s41598-022-15874-4).

**Repeatability** — Clinical item correlation and repeatability. People — 316 recently diagnosed untreated PD, stages I–II, mean age 59.9. Observations — Repeated remote tests, total trials not extracted.

Roche v2 baseline. Galaxy S7, alternate touchscreen targets 20 s per hand and trace six shapes. SD of intervals and spiral accuracy divided by completion time per supplement. Medians for adjacent two-week windows with ≥3 observations per window. ICC and Spearman, no learned classifier. Table 1 more affected side tapping ICC .88 [.84,.91], rs .37 p<.0001 vs 3.4. Spiral ICC .92 [.89,.94], rs −.12 p=.0334 vs 3.5.

**Audit and application** — Repeated measures establish stability on supplied devices, not progression. No external browser test. Data by request. Retain side, device and visit windows. Avoid treating repeated windows as independent.

## [NT04 · Smartphone-Based Multimodal Digital Biomarker Integration for Parkinson’s Disease Screening and Diagnostic Support](https://pmc.ncbi.nlm.nih.gov/articles/PMC13615278/)

Lee, Kyungsung / Kim, Han-Joon / Shin, Jung Hwan / Lee, Seungmin / Ha, Su Hyeon / Jeong, Chanhee / Woo, Kyung Ah / Lee, Dasom / Lee, Myungjun / Jo, Joonsang / Rieu, ZunHyan / Noh, Yoohun. Neurology and Therapy (2026). Peer-reviewed journal article. [DOI 10.1007/s40120-026-01023-w](https://doi.org/10.1007/s40120-026-01023-w).

**Paired smartphone study** — Specialist PD vs control. People — 368 development, 296 distinct final (204 PD / 92 controls), mean ages 70.3 / 67.1 final. Observations — 98 final test people (66 PD), trial count unverified.

Seoul clinic, treated participants assessed ON. One index finger alternates targets 20 s, continuous spiral and vertical wave. Training-only ANOVA top 15 per task when needed, early concatenation with demographics. RF with training class weighting and XGBoost, stratified participant split and internal CV. Table 5 RF AUROC touch .7789 [.6764,.8722], spiral .5689 [.4508,.6913], wave .5781 [.4564,.6963]. Touch + spiral + survey .9053 [.8390,.9541].

**Audit and application** — Different age distributions and subset search complicate interpretation. Same center. Restricted data by request. The best subset includes a survey. It cannot establish two-task benefit or webcam validity.

## [NT05 · Screening of Parkinson’s Disease Using Geometric Features Extracted from Spiral Drawings](https://pmc.ncbi.nlm.nih.gov/articles/PMC8533717/)

Chandra, Jay / Muthupalaniappan, Siva / Shang, Zisheng / Deng, Richard / Lin, Raymond / Tolkova, Irina / Butts, Dignity / Sul, Daniel / Marzouk, Sammer / Bose, Soham / Chen, Alexander / Bhaskar, Anushka / Mantena, Sreekar / Press, Daniel Z. Brain Sciences (2021). Peer-reviewed journal article. [DOI 10.3390/brainsci11101297](https://doi.org/10.3390/brainsci11101297).

**Geometry** — PD vs control per task. People — 77 recruited, 62 PD / 15 controls. Observations — 76 steady and 72 blinking-template spirals reported.

ParkinsonHW, Wacom Cintiq 12WX. Supplement §§1–4 and Table S1. Quartic spline, polar smoothing 1000 and 1000 samples. Fit r=a+bθ, use R² and squared residual sum. Pressure maxima per time on unsmoothed signal. 79 candidates, Mann–Whitney p≤1e−5 or AUC≥.9. One or two inputs, sklearn 0.24.2 RF 100 trees, 50 random half splits per task. Table 2 steady AUC .910 for R², .887 for squared residuals, .999 for residuals plus pressure inversions. Corresponding blinking values .906, .956 and .975.

**Audit and application** — Feature screening before repeated splits risks optimism. No external validation. Public UCI data. Prespecify individual models and report reconstruction choices. Static here still includes times and pressure.

## [NT06 · Comparison of CNN-Learned vs. Handcrafted Features for Detection of Parkinson's Disease Dysgraphia in a Multilingual Dataset](https://pmc.ncbi.nlm.nih.gov/articles/PMC9198652/)

Galaz, Zoltan / Drotar, Peter / Mekyska, Jiri / Gazda, Matej / Mucha, Jan / Zvoncak, Vojtech / Smekal, Zdenek / Faundez-Zanuy, Marcos / Castrillon, Reinel / Orozco-Arroyave, Juan Rafael / Rapcsak, Steven / Kincses, Tamas / Brabenec, Lubos / Rektorova, Irena. Frontiers in Neuroinformatics (2022). Peer-reviewed journal article. [DOI 10.3389/fninf.2022.877139](https://doi.org/10.3389/fninf.2022.877139).

**Domain transfer** — PD vs control. People — 294 total, 143 PD / 151 controls, mean age 66.32 / 64.79. Observations — Task-specific availability in Table 2, no pooled trial count assumed.

PaHaW, CoBeN and HWUDEA across four language settings. Spiral and sentence. Time, pen lifts, on/air velocity and acceleration, pressure, tightness and smoothness with XGBoost. Alternative renders x,y nearest-neighbor 224², ImageNet VGG16 last convolution + L2 logistic, C from 10^-3 to 10^3 by decades. 500 random search trials, fivefold ×5, pooled and leave-language-out. Tables 5–6 pooled spiral balanced accuracy .60 ± .06 engineered and .60 ± .01 CNN. Held-out US spiral CNN .38, HU .71.

**Audit and application** — Language holdout also changes recruitment and devices. External cohorts within analysis, no independent browser validation. Nesting not established here. Data by request. Use a locked device holdout.

## [NT07 · Automatic Spiral Analysis for Objective Assessment of Motor Symptoms in Parkinson’s Disease](https://pmc.ncbi.nlm.nih.gov/articles/PMC4610483/)

Memedi, Mevludin / Sadikov, Aleksander / Groznik, Vida / Žabkar, Jure / Možina, Martin / Bergquist, Filip / Johansson, Anders / Haubenberger, Dietrich / Nyholm, Dag. Sensors (Basel, Switzerland) (2015). Peer-reviewed journal article. [DOI 10.3390/s150923727](https://doi.org/10.3390/s150923727).

**Dynamic spiral rating** — Animated spiral judged bradykinesia vs dyskinesia. People — 65 advanced PD across nine Swedish clinics, 10 healthy elderly comparators, mean ages 65 / 61. Observations — 358 rated cases, 109 in classification matrix.

Home telemetry, stylus 10 Hz three outward traces per occasion, target 10 s. Speed norm(Δposition)/Δt, angular extrema, asymmetry and polar least squares errors. Correlation PCA 28→4. Restrict impairment ≥5/10. Weka defaults except RF 100, five learners including MLP, stratified tenfold. Tables 4–5 MLP accuracy 84%, AUC .86, weighted κ .65, reported sensitivity 75.7% [58.8,88.2]. PC1 repeatability .75.

**Audit and application** — Raters observe replay rather than simultaneous examination. Repeated-person isolation and fold-local PCA unclear. No external test or public raw release established. Use timing and record lifts, never translate this target to PD status.

## [NT08 · Biometric handwriting analysis to support Parkinson’s Disease assessment and grading](https://pmc.ncbi.nlm.nih.gov/articles/PMC6907099/)

Cascarano, Giacomo Donato / Loconsole, Claudio / Brunetti, Antonio / Lattarulo, Antonio / Buongiorno, Domenico / Losavio, Giacomo / Sciascio, Eugenio Di / Bevilacqua, Vitoantonio. BMC Medical Informatics and Decision Making (2019). Peer-reviewed journal article. [DOI 10.1186/s12911-019-0989-3](https://doi.org/10.1186/s12911-019-0989-3).

**Handwriting instrumentation** — PD vs control and separate mild vs moderate task. People — 32, 21 PD (12 mild, 9 moderate), 11 controls, mean age 71.4. Observations — Three retained trials per person per pattern after practice, 288 planned retained trials by multiplication.

Wacom Cintiq + armband study. Five-turn spiral and two writing patterns. RMS=sqrt(mean(x²)), trajectory derivatives through jerk, pressure and pen orientation. Tree-based selection. Genetic search over 1–3 hidden layers. Spiral case 1 uses 41 features, 186/15/2 sigmoid hidden layers and softmax output. 250 training repetitions. Tables 2 and 9 report spiral case 1 diagnostic accuracy .9076 (SD .0764), selected case 4 .9378 (.0566).

**Audit and application** — Small single study. Independence across participants and selection nesting not established. No independent validation or public training set verified. Hardware channels are unavailable to browser users. Do not port reported scores.

## [NT09 · A Deep Learning Framework for Early Parkinson’s Disease Detection: Leveraging Spiral and Wave Handwriting Tasks with EfficientNetV2-S](https://pmc.ncbi.nlm.nih.gov/articles/PMC12608853/)

Razaq, Ayesha / Ramzan, Shabana / Jabbar, Sohail / Iqbal, Muhammad Munwar / Habib, Muhammad Asif / Raza, Umar. Diagnostics (2025). Peer-reviewed journal article. [DOI 10.3390/diagnostics15212795](https://doi.org/10.3390/diagnostics15212795).

**Spiral and wave images** — Image class PD vs healthy. People — Unique individuals not verified. Observations — 510 per task, 255 per class per task.

Augmented Kaggle archive. Grayscale, equalized and Canny channels, 224², rotation ±15°, shift, shear, zoom, flip. ImageNet EfficientNetV2-S, global average pooling, dense 512 ReLU, two-way softmax. Table 2 dropout .5, Adam .001, batch 16, up to ten epochs with plateau reduction and early stop. Per task 356/76/78, random fivefold also reported. Tables 3–5 PD recall 1.00 spiral and .97 wave. Fold accuracy .9628–.9947. Section 4.7 presents examples on a second augmented archive.

**Audit and application** — No verified original-person split. Augmented siblings may cross partitions. Examples cannot establish a quantitative external estimate. Table 2 split wording differs from counts. Use only as an image benchmark warning.
