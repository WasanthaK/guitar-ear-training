# Dataset, model and platform licence review (S4-02)

Review date: 2026-12-01. Scope: what data and models the guitar-transcription project may use for
(1) training only / internal, (2) model weights shipped inside the free public Chrome extension,
(3) a commercial / paid tier or paid cloud API.

This is a research summary from primary sources, not legal advice. Every claim is tagged with a source id
`[U#]`; the list of URLs actually opened is in section 11. Anything not confirmed from a primary page is marked
**UNVERIFIED**. Where a point is legally unsettled it is marked **LAWYER**.

## 0. Method and caveats

- Licence terms were read from the dataset's own page (Zenodo record, project page, GitHub README) or the paper's data statement. Where a primary page was blocked by the fetch allowlist (slakh.com, slakh-utils, github.com/AirLabUR/SynthTab, npmjs), a mirror or secondary source was used and is flagged.
- "Allowed" in the tables means "the licence text as read does not prohibit it, subject to the listed conditions". It is not a clearance of underlying copyright in the music, and it does not answer whether a trained model is a derivative (see 1.3).
- Risk levels: LOW = permissive licence, attribution only. MEDIUM = permissive licence but unclear upstream rights, or an unsettled legal point. HIGH = NC/ND/research-only/ToS-restricted or copyrighted songs. BLOCKED = do not use.

## 1. Common licence mechanics

### 1.1 CC BY 4.0 (GuitarSet, NSynth, Slakh2100, BabySlakh, Lakh MIDI, Guitar-TECHS)

- Attribution conditions when sharing (Sec. 3(a)(1)): keep creator identification, a copyright notice if supplied, a notice referring to the licence, a notice referring to the warranty disclaimer, a URI/link to the material where reasonably practicable, and indicate if you modified it [U42].
- "Adapted Material" is material "derived from or based upon the Licensed Material" and modified in a way that needs permission under copyright [U42]. Whether a trained network is Adapted Material is not answered by the licence text. **LAWYER**.
- CC's own AI primer says "the CC license conditions have limited application to machine reuse" and "AI training is often permitted by copyright"; it does not address derivatives or attribution when training [U41].
- Warranty disclaimer: material is offered "as-is" and with no representations [U42]. CC BY cannot clear rights the licensor does not hold (see Slakh/Lakh/NSynth below).

### 1.2 CC BY-NC / BY-NC-SA / BY-NC-ND 4.0 (SynthTab, GAPS annotations, MAESTRO, MoisesDB, IDMT-SMT-Guitar)

- NonCommercial means "not primarily intended for or directed towards commercial advantage or monetary compensation" [U43][U44]. A free extension by an individual is arguably NC today but the owner plans a possible paid tier, so NC data would have to be removed and the model retrained before monetising. **LAWYER** (whether a free-but-monetisable project is "NonCommercial").
- BY-NC-SA: Adapter's licence must be a CC licence with the same elements; you may not add terms that restrict it [U43]. If weights are "Adapted Material" the weights would need BY-NC-SA. **LAWYER**.
- BY-NC-ND: you may "produce and reproduce, but not Share, Adapted Material for NonCommercial purposes only" [U44]. A model trained on it and shipped publicly would be at best a grey area; treat as unusable.

### 1.3 "Are trained weights derivatives?"

No licence read here says either way. The question is legally unsettled and depends on jurisdiction (EU/UK TDM exceptions vs US fair use). Conservative engineering stance used in this document: for permissive licences ship attribution anyway; for NC / research-only / ND data do not train any model that is shipped or monetised. **LAWYER**.

## 2. Summary table

Columns (1) training/internal, (2) weights in the free public extension, (3) paid tier / paid cloud API. Y = allowed with the listed conditions, G = grey (legally unsettled or unverified), N = not allowed / do not use.

| Item | Licence (version) | (1) | (2) | (3) | Attribution | Risk |
|---|---|---|---|---|---|---|
| GuitarSet v1.1.0 | CC BY 4.0 [U1] | Y | Y | Y | Yes, cite ISMIR 2018 paper + CC BY notice | LOW |
| NSynth (valid/test) | CC BY 4.0 [U4] | Y | Y | Y | Yes, cite WaveNet-autoencoder paper | MEDIUM (sample-library terms not stated [U4]) |
| BabySlakh v1 (Zenodo 4603844) | CC BY 4.0 [U7] | Y | Y | Y | Yes, cite Manilow et al. 2019 | MEDIUM (Lakh MIDI compositions, unnamed sample libraries) |
| Slakh2100 (redux) | CC BY 4.0 [U2] | Y | Y | Y | Yes | MEDIUM (same) |
| Lakh MIDI v0.1 (inside Slakh) | CC BY 4.0 [U10] | Y | Y | Y | Yes, reference page + thesis | MEDIUM (scraped MIDI of copyrighted songs) |
| Guitar-TECHS | CC BY 4.0 [U21][U22] | Y | Y | Y | Yes | LOW-MEDIUM (composition rights of "musical excerpts" UNVERIFIED) |
| DadaGP | No licence in dataset; access "on application by request", "for research purposes" [U5][U8] | G (research only) | N | N | n/a | HIGH |
| SynthTab | CC BY-NC 4.0 (via GitHub README mirror) [U12][U13]; derived from DadaGP, rendered with Ample Sound plugins [U11] | G (NC) | N | N | Yes | HIGH |
| EGDB | No licence or terms stated [U16][U17] | N until clarified | N | N | n/a | HIGH (UNVERIFIED rights) |
| IDMT-SMT-Guitar V2 | CC BY-NC-ND 4.0, "provided for evaluation purpose" [U14][U15] | eval only | N | N | Yes | HIGH |
| GAPS | Zenodo annotations CC BY-NC-SA 4.0 [U20]; project page: "non-commercial research purposes" only, "contains copyright material" [U19] | N (not for product training) | N | N | Yes | HIGH |
| Francois Leduc dataset | Zenodo: files restricted, "by request only, for use in research projects", no licence named [U23]; HF copy shows metadata `License: mit` but dataset card not seen [U24] | N until permission | N | N | n/a | HIGH (UNVERIFIED) |
| UG / Songsterr / mySongBook tabs | Site ToS prohibit scraping, TDM and AI training (UG) [U39]; Songsterr content is property of Guitartabs LLC, no commercial copying [U40]; mySongBook UNVERIFIED | N | N | N | n/a | BLOCKED |
| MAESTRO | CC BY-NC-SA 4.0 [U36] | N | N | N | n/a | HIGH (piano, irrelevant) |
| MusicNet | UNVERIFIED (not opened); classical, irrelevant | n/a | n/a | n/a | n/a | n/a |
| MUSDB18 / -HQ | Zenodo "Other (Non-Commercial)", educational only [U33]; "academic purposes" [U34] | N | N | N | n/a | HIGH |
| MoisesDB | CC BY-NC-SA 4.0 [U35] | N | N | N | n/a | HIGH |
| Spotify Basic Pitch (code) | Apache-2.0 [U25][U26][U27] | Y | Y | Y | Copyright notice + licence copy | LOW |
| Basic Pitch weights | No separate licence stated; repo tagged apache-2.0 [U25][U27]; paper says trained on GuitarSet, MAESTRO, Slakh, iKala, MedleyDB [U28] | Y | G | G | As code | MEDIUM (upstream NC-SA training data, see 4.1) |
| @tensorflow/tfjs | Apache-2.0 [U47] (v1.7.4 page; version used by basic-pitch 1.0.1 UNVERIFIED) | Y | Y | Y | Licence copy | LOW |
| onnxruntime-web 1.29.0 | MIT-style (Expat), Microsoft [U48] (Debian copyright file for 1.21.0; 1.29.0 upstream LICENSE not opened, UNVERIFIED) | Y | Y | Y | Licence copy | LOW |
| fft.js 4.0.x | MIT, Fedor Indutny [U46] | Y | Y | Y | Licence copy | LOW |
| Qwen3.8-27B (`qwen3.8:27b`, teacher) | Apache License 2.0 [U30][U29][U31] | Y | Y | Y | n/a unless redistributing weights | LOW-MEDIUM |
| Demucs | MIT code, repo archived; weights licence not stated [U32] | Y | G | G | Licence copy if used | MEDIUM (not used anywhere in either repo) |
| YouTube audio (user-captured) | YouTube ToS [U37], API policies [U38] | N (no storage/training) | G (client-side only) | N for server-side | n/a | HIGH |

## 3. Datasets already used

### 3.1 GuitarSet
- Licence: Creative Commons Attribution 4.0 International; record 3371780 is Version 1.1.0, 2019-08-20; academic users are asked to cite Xi, Bittner, Pauwels, Ye, Bello, ISMIR 2018; two known annotation errors are listed [U1].
- Used in code: `download_guitarset.py` fetches the Zenodo API record 3371780, annotations + mono-mic audio; `prepare_guitarset.py` stamps `license: CC-BY-4.0`. EVALUATION.md builds eval clips from player 05 and 04.
- (1)(2)(3): all allowed with attribution. Weights: see 1.3.
- Terms beyond licence: none stated on the record [U1]. Underlying compositions are the players' own short pieces in the paper; not independently verified. UNVERIFIED.
- Attribution text: section 6.

### 3.2 NSynth
- Licence: "made available by Google Inc. under a Creative Commons Attribution 4.0 International (CC BY 4.0) license" [U4]. Citation: Engel et al. 2017, "Neural Audio Synthesis of Musical Notes with WaveNet Autoencoders" [U4].
- The page states the data are 4-second snippets of "1,006 instruments from commercial sample libraries" and states no terms for those libraries [U4]. Whether the libraries' EULAs allowed CC BY redistribution is UNVERIFIED. **LAWYER** (low priority: Google published it).
- Used in code: `download_nsynth.py` downloads valid and test archives over plain `http://download.magenta.tensorflow.org` (no checksum; security, not licence). Guitar-family excluded from negatives.
- (1)(2)(3): allowed with attribution.

### 3.3 BabySlakh, Slakh2100, Lakh MIDI, rendering libraries
- BabySlakh Zenodo record 4603844 (Version v1, 2019-10-20, file `babyslakh_16k.zip`, md5 ea1797fc..., first 20 tracks of Slakh2100, 16 kHz WAV, CC BY 4.0) is exactly what `download_babyslakh.py` fetches (RECORD_ID 4603844, same md5) [U7]. A different record 4603870 ("v2") ships `babyslakh_16k.tar.gz`; the code does not use it [U6]. Record 4603844 notes a newer version exists [U7].
- Slakh2100 (redux): CC BY 4.0; 2,100 tracks, MIDI "synthesized from the Lakh MIDI Dataset v0.1" using sample-based virtual instruments [U2].
- Slakh paper: built from Lakh MIDI "scraped from the web"; rendered with "professional-grade sample-based virtual instruments" that the paper does not name; the paper contains no licence statement [U3]. The Interactive Audio Lab page likewise does not name the libraries or state terms [U49]. Sample-library identities and EULAs: **UNVERIFIED** (slakh.com was not reachable through the fetch allowlist).
- Lakh MIDI: "distributed with a CC-BY 4.0 license"; files "scraped from publicly-available sources on the internet"; the author "did not transcribe any of the MIDI files"; copyright meta-event attribution is not feasible; users should reference the page and the author's thesis [U10]. The MIDI are transcriptions of copyrighted songs; the CC BY grant by the dataset author cannot clear composition rights he does not hold. **LAWYER**.
- Used in code: `prepare_phase2d_babyslakh.py` (guitar + backing mixes, backing-only negatives), `build_eval_sets.py` (backing from BabySlakh test tracks 18-20).
- (1)(2)(3): allowed with attribution; MEDIUM risk because of the two unverified upstream layers. Slakh audio is also the only legally reasonable backing-stem pool for training (see 5).

### 3.4 Any other dataset downloaded by code
`grep` of `guitar_ear/download_*.py` and `prepare_*.py` finds only GuitarSet, NSynth and BabySlakh. `prepare_phase2b_manifest.py` uses NSynth/GuitarSet only (no Slakh). No MUSDB, MedleyDB, soundfont, FluidSynth or Demucs references in the repo.

## 4. Models and code

### 4.1 Spotify Basic Pitch
- Code: "licensed under the Apache License, Version 2.0", Copyright 2022 Spotify AB [U25]; basic-pitch-ts (npm `@spotify/basic-pitch`) also Apache-2.0 [U26]; HF model page lists `License: apache-2.0` [U27].
- Weights: no separate licence statement on the GitHub or HF pages [U25][U27]; the extension bundles the model files from `node_modules/@spotify/basic-pitch/model` (`copy-basic-pitch-model.mjs`). Covered by the package licence in practice; separate weight terms UNVERIFIED.
- Training data: the paper says trained on GuitarSet, MAESTRO, Slakh, iKala, MedleyDB and states no licences [U28]. MAESTRO is CC BY-NC-SA 4.0 [U36] and the MUSDB page lists MedleyDB tracks as BY-NC-SA 4.0 [U34]. Spotify distributes the weights under Apache-2.0 regardless; the risk is theirs but is inherited by anyone redistributing, and is the same type of question as 1.3. **LAWYER**.
- Obligations: keep copyright notice and licence text with redistributed copies (Apache-2.0 conditions; licence text itself not opened here, UNVERIFIED). Python backend pins `basic-pitch==0.4.0` (PyPI not opened).
- Academic citation is "consider citing" only [U25].

### 4.2 onnxruntime-web, TF.js, fft.js
- onnxruntime-web 1.29.0 (extension/package.json): upstream ONNX Runtime is Expat/MIT, Microsoft Corporation (Debian copyright file for 1.21.0) [U48]; the npm page did not display the licence and the upstream LICENSE for 1.29.0 was not opened. UNVERIFIED for 1.29.0.
- TF.js: `@tensorflow/tfjs` is Apache-2.0 with dependencies MIT / Apache-2.0 (page for v1.7.4) [U47]. The extension gets TF.js transitively through `@spotify/basic-pitch` 1.0.1; the exact bundled version is UNVERIFIED (no lockfile or node_modules in the product checkout).
- fft.js 4.0.x: MIT, (c) Fedor Indutny 2017 [U46].
- All three permit (1)(2)(3). Redistribution in a built extension needs their notices; the product repo currently has no NOTICE/THIRD_PARTY file and no LICENSE file for itself (checked: none found).

### 4.3 Qwen teacher (Phase 4)
- Tag actually used: `qwen3.8:27b` (default `--model` in `phase4/teacher_smoke_v2.py` and `teacher_smoke.py`, and `phase4/run_teacher_local.ps1` per docs/PHASE4_TEACHERS.md). `guitar_ear/qwen_teacher.py` instead auto-picks any Ollama model containing "qwen" (preferring "27b"), so it could pick a different Qwen family with a different licence; those were not reviewed.
- Licence: the Ollama library page for `qwen3.8:27b` shows "Apache License Version 2.0, January 2004" (27.3B parameters, Q4_K_M quantisation) [U30]. News coverage says the 27B weights are Apache-2.0, while only the 2.4T "Max" model carries a custom licence with a $50M-revenue MaaS clause and a branding condition [U29][U31]. The Hugging Face model card for Qwen/Qwen3.8-27B was not opened. UNVERIFIED (primary).
- Teacher outputs training a commercial model: the Apache-2.0 text on the Ollama page is the only licence displayed [U30], and the articles say the 27B carries no equivalent revenue or output condition [U31]; no output-use or "do not train other models" restriction was found, but the 27B model card/terms were not read. Treat as Y for (1)(2)(3) pending reading the HF card. Note that teacher judgments are only labels about guitar notes (no third-party music); the fixtures must not contain YouTube-derived audio.
- Note: the Ollama build is a quantised repackaging; the licence shown is the Ollama blob, not the Qwen repo. UNVERIFIED against upstream.

### 4.4 Demucs
- Not referenced anywhere in either repo (grepped). If added: code is "released under the MIT license"; repo archived 2025-01-01; the README gives no licence for pretrained weights; htdemucs is trained on MUSDB HQ plus an extra 800 songs whose terms are not given [U32]. Using it to split YouTube audio at runtime also hits the YouTube restrictions in section 7. Not recommended for training-data creation (separated stems of copyrighted songs).

## 5. Candidate datasets for options A-C

### 5.1 DadaGP
- Content: 26,181 GuitarPro songs in 739 genres [U5]; the paper says "we allow researchers to access DadaGP from a Zenodo repository, on application by request"; distributed as token format plus encoder/decoder; paper does not name the source of the GuitarPro files, mentions Ultimate Guitar only as an example of sites with user-submitted files, and poses the question "Is it wrong to train machine learning models on copyrighted music?" without answering [U8].
- GitHub README: access is by contacting Dadabots or Pedro Sarmento "for research purposes"; shows a link labelled MIT but no text applying it to the dataset [U5]. The Zenodo record 5624597 shows CC BY 4.0 but its only file is the paper PDF, so that licence covers the paper, not the data [U9].
- Copyright: the underlying tabs are third-party transcriptions of commercial songs. No grant of rights to them was found. Tokens can be decoded back to GuitarPro.
- Verdict: no licence granting commercial or product use was found; "research purposes" covers neither a shipped model nor a paid tier. Option A/B/C use of DadaGP, including audio rendered from it (SynthTab is exactly that), needs written permission from Dadabots/QMUL. **LAWYER**.

### 5.2 SynthTab
- Derived from DadaGP (6-string guitar tracks), rendered with DawDreamer and Ample Sound plugins (acoustic L, T, M, SJ; electric SH, LP, TC, VC, PF, SC, E) [U11]; the paper states no licence and says data is at synthtab.dev [U11].
- Licence "CC BY-NC 4.0" per the GitHub README (read through a mirror and a fork, not github.com directly) [U12][U13]. Total size under 2 TB; JAMS in a separate zip [U13].
- Layers of rights: NC licence + DadaGP song rights + Ample Sound EULA. The Ample Sound EULA permits use "only in the context of musical arrangements, recordings of arrangements and live performances", bars extracting sounds for distribution, and does not mention AI/ML training [U45]. It is silent on whether rendered audio may train a commercial model. **LAWYER**.
- Verdict: N for (2) and (3). (1) only if you accept NC as covering personal research and never ship or monetise that model.
- Lesson for option A: rendering your own synthetic audio with a commercial plug-in carries the same EULA question. A permissively licensed renderer (soundfont licence terms) was not researched in this task; UNVERIFIED.

### 5.3 GuitarSet-derived sets
GuitarSet itself (3.1) is the only CC BY audio+string/fret set. Derived resources (re-annotations, "GuitarSet-based" tab sets from papers) inherit CC BY 4.0 only if their own page says so; none other than SynthTab-like sets were opened. UNVERIFIED.

### 5.4 EGDB (electric guitar DB)
- Paper: DI recordings of a Stratocaster-type guitar with hexaphonic pickup, five amp renderings in Guitar Rig 5, 240 unique tabs, 118 min, performed by a post-rock guitarist author; "We make the dataset publicly available"; no licence or terms and no data statement [U16]. The project page gives only a Google Drive link and no licence text [U17].
- No licence means all rights reserved by default. The tabs are of existing songs (source of the tabs not stated). Guitar Rig is a commercial tool whose amp-rendered audio terms are not stated. Verdict: N for (2)(3); (1) only after asking the authors in writing. UNVERIFIED rights.

### 5.5 IDMT-SMT-Guitar (V2)
- Zenodo 7544110: "Creative Commons Attribution Non Commercial No Derivatives 4.0 International", `IDMT-SMT-GUITAR_V2.zip` 1.3 GB [U14]. Fraunhofer: "provided for evaluation purpose under the Creative Commons licence CC BY-NC-ND 4.0" [U15].
- ND plus NC and the "evaluation purpose" wording: do not train on it. Internal evaluation numbers are acceptable for (1); publishing results alongside a paid product is NC-grey. Verdict: eval-only, never train.

### 5.6 GAPS (classical guitar)
- Project page: "contains copyright material", "may be used only for non-commercial research purposes", signatory and research group only, not transferable, no redistribution [U19]. Zenodo release (MIDI, scores, downbeats; audio only as YouTube links) is CC BY-NC-SA 4.0 [U20]. The paper says audio and video come from YouTube, scores from ClassClef (with the site owner's permission), and justifies use via "fair use or fair dealing exemptions defined for research" [U18]. Not usable for product training (and classical guitar is off-domain). N.

### 5.7 Guitar-TECHS
- "All data is licensed under a Creative Commons Attribution 4.0 License (CC BY 4.0)" [U21]; Zenodo record 14963133 confirms CC BY 4.0, open access, ~4.1 GB, three players, DI + mics, per-string MIDI from a Fishman Triple Play, and warns signals "may be misaligned by up to 100 ms" [U22].
- Best clean candidate for options B/C and for A's rendered-from-MIDI source. Open items: composition status of the "musical excerpts" category (UNVERIFIED, paper not opened); string labels come from a pickup MIDI, not verified TAB.
- Verdict: Y for (1)(2)(3) with attribution. Small (around 5 h).

### 5.8 Francois Leduc dataset
- Zenodo 10984521 "The François Leduc Dataset": 78 solo guitar audio-MIDI pairs; "The record is publicly accessible, but files are restricted"; "made available by request only, for use in research projects"; no licence named; a newer version is on Hugging Face [U23]. The HF commit page shows `License: mit` metadata with no dataset card text visible [U24]; whether the MIT label covers the recordings' composition and performance rights is UNVERIFIED. Verdict: N until the HF dataset card and the musician's permission are checked.

### 5.9 Scraped tab sites (Ultimate Guitar, Songsterr, mySongBook)
- Ultimate Guitar ToS: no "robot, spider, scraper"; automated access only as robots.txt allows; "We expressly reserve all rights in the Service and its Content against text and data mining"; content for "personal, non-commercial use only"; a clause forbidding use "to develop, train, test or improve any artificial intelligence or machine learning model" [U39].
- Songsterr terms: content is "the property of Guitartabs LLC or used with permission"; "You may not distribute, modify, transmit, reuse, download, repost, copy, or use said Content" for commercial purposes without written permission; automated tools / browser extensions restricted [U40].
- mySongBook: no primary terms page was found by search. UNVERIFIED; it is a licensed commercial transcription product, so assume the same restrictions.
- Verdict: BLOCKED for all tiers; also the tabs are transcriptions of copyrighted songs, so even a permissive-looking aggregator copy (e.g. DadaGP) inherits the problem.

### 5.10 MAESTRO and MusicNet
- MAESTRO: "Creative Commons Attribution Non-Commercial Share-Alike 4.0 (CC BY-NC-SA 4.0)" [U36]. Piano only; not relevant, do not use.
- MusicNet: not opened; classical chamber music; not relevant. UNVERIFIED.

### 5.11 Backing stem sources
- Slakh/BabySlakh: CC BY 4.0 (3.3). The only recommended backing pool.
- MUSDB18-HQ: Zenodo "Other (Non-Commercial)"; "provided for educational purposes only" and "should not be used for any commercial purpose"; track sources under BY-NC-SA 3.0/4.0 and DSD100 terms deferred to the original resource [U33]. SigSep page: "the tracks can only be used for academic purposes" [U34]. N.
- MoisesDB: "distributed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License" [U35]. N.

## 6. Required attribution block (paste into extension About and README)

```
Third-party data and software used to build and run Guitar Ear and the transcription engine

Guitar Ear model training data (all CC BY 4.0, https://creativecommons.org/licenses/by/4.0/):
- GuitarSet: Q. Xi, R. M. Bittner, J. Pauwels, X. Ye and J. P. Bello, "GuitarSet: A Dataset for
  Guitar Transcription", 19th International Society for Music Information Retrieval Conference
  (ISMIR), Paris, 2018. https://zenodo.org/record/3371780. Licensed under CC BY 4.0. Changes: audio
  converted to 16 kHz mono and cropped; annotations converted to frame labels.
- NSynth: J. Engel, C. Resnick, A. Roberts, S. Dieleman, D. Eck, K. Simonyan and M. Norouzi, "Neural
  Audio Synthesis of Musical Notes with WaveNet Autoencoders", 2017.
  https://magenta.tensorflow.org/datasets/nsynth. Made available by Google Inc. under CC BY 4.0.
  Changes: used as non-guitar training examples, mixed and cropped.
- BabySlakh / Slakh2100: E. Manilow, G. Wichern, P. Seetharaman and J. Le Roux, "Cutting Music Source
  Separation Some Slakh: A Dataset to Study the Impact of Training Data Quality and Quantity", WASPAA
  2019. https://zenodo.org/records/4603844. Licensed under CC BY 4.0. Audio is synthesized from the
  Lakh MIDI Dataset v0.1 (C. Raffel, https://colinraffel.com/projects/lmd/, CC BY 4.0). Changes:
  stems mixed, resampled and cropped.

Software:
- Basic Pitch, Copyright 2022 Spotify AB, Apache License 2.0. https://github.com/spotify/basic-pitch
- TensorFlow.js, Apache License 2.0.
- ONNX Runtime Web, Copyright Microsoft Corporation, MIT License.
- fft.js, Copyright Fedor Indutny, MIT License.

The datasets above are licensed by their creators; no endorsement by them is implied. Guitar Ear was
trained on these data and is a separate work of its author.
```

Notes: the Slakh paper venue (WASPAA 2019) and title are from the arXiv PDF title [U3]; venue is UNVERIFIED. The GuitarSet sentence is copied from docs/EVALUATION.md section 6 with the licence link, which is the wording this project already uses. Include copies of the Apache-2.0 and MIT texts in the built extension (a `THIRD_PARTY_LICENSES` file); the product repo currently has none. If Guitar Ear weights are redistributed elsewhere, repeat this block with the model.

## 7. YouTube audio and the cloud question

- YouTube Terms of Service (GB text): users may not "access, reproduce, download, distribute, transmit, broadcast, display, sell, license, alter, modify" any Content except with YouTube's written permission or as applicable law permits (clause 1); not access the Service "using any automated means (such as robots, botnets or scrapers)" (3); and not view or listen to Content "other than for personal, non-commercial use" (9). The ToS section read does not mention machine-learning training [U37].
- YouTube API Services developer policies (apply to API clients, not clearly to a tab-capture extension): forbid "separate, isolate, or modify the audio or video components of any YouTube audiovisual content" (III.I.7), downloading/caching/storing audiovisual content without approval (III.E.1.a), and scraping (III.E.6); the policies do not address ML training [U38]. Whether the extension is within these is unsettled. **LAWYER**.
- Current design (product README): the extension records tab audio for up to 90 s and "All analysis runs in Chrome. The audio is not uploaded" (README.md in product repo). That is the lowest-risk posture: transient local processing for a user's personal use.
- Project rule (docs/EVALUATION.md, section on rules): "No YouTube audio, and no audio derived from it, in any repo, ever." Implications: (a) never train on captured YouTube audio, including hard-negative mining from user clips; (b) the diagnostics upload already sends video ID/URL, title and the full detected note list (README, "Share diagnostics"); notes extracted from a copyrighted recording are derived data, so keep it opt-in and do not use it as training data without a separate review; (c) the two real-song benchmark recordings (`75hjfkb6QkY`, `FFdQVbCbW7g`, per product backend/GUITAR_EAR.md) are YouTube audio held locally for evaluation; storing them is itself in tension with ToS clause 1 and the benchmark note should say so.
- A paid cloud API changes the picture: the service would receive and process user-supplied copyrighted audio server-side (reproduction/transmission by the operator rather than transient local use), and any paid tier selling the transcription is "commercial" under ToS clause 9 reasoning. The existing Python backend (`backend/app.py`, FastAPI) already accepts audio; a hosted version would need rights review, retention policy (no storage), and likely accepting uploads of user-owned audio only rather than YouTube capture. Chrome Web Store policies were not reviewed. UNVERIFIED. **LAWYER**.

## 8. Decision matrix: option x usable data

Data tags: **CC BY pool** = GuitarSet, Guitar-TECHS, Slakh/BabySlakh (backing and Lakh MIDI), NSynth. **Blocked** = DadaGP, SynthTab, EGDB, GAPS, IDMT (train), Leduc, scraped tabs, MUSDB18, MoisesDB, MAESTRO, YouTube audio.

| Option | Free public extension (2) | Paid tier / cloud (3) | Notes |
|---|---|---|---|
| A. Audio model trained on synthetic audio rendered from TAB, mixed under backing stems | Tab source must be CC BY pool (GuitarSet JAMS, Guitar-TECHS MIDI) or self-authored / permission-cleared tabs. Backing: Slakh/BabySlakh only. Renderer must be one whose licence allows rendering for ML (Ample Sound EULA silent [U45]; soundfont not researched). | Same; NC-derived renders (SynthTab) are out, and any DadaGP-sourced render requires written permission. | Clean tab pool is tiny, so A realistically needs self-authored or permission-cleared tabs. High legal cost per unit of data. |
| B. Symbolic notes-to-TAB model trained on TAB data | Y only with CC BY pool: GuitarSet JAMS (string/fret), Guitar-TECHS per-string MIDI, plus own tabs. DadaGP is the natural corpus but is research-only/request-only: N without permission. | Same as (2); DadaGP and SynthTab JAMS (NC) excluded. | Lowest data volume of the three if DadaGP is unavailable; model is tiny and trains from nothing third-party-audio. Symbolic corpora of commercial songs are the biggest copyright question here. **LAWYER**. |
| C. Single audio-to-TAB network | Y only with real labelled guitar audio under CC BY: GuitarSet, Guitar-TECHS. EGDB/IDMT/GAPS/Leduc/SynthTab not usable. | Same. | Most data-hungry option and least legal data. |
| D. Nothing new | Existing Guitar Ear (GuitarSet, NSynth, BabySlakh, all CC BY 4.0) stays shippable if attribution is added (section 6). | Same, MEDIUM risk from Slakh/NSynth upstream layers. | Zero new legal work except the attribution and missing LICENSE/NOTICE files. |

Reading for S4-03: legally, the choice between A, B and C does not change tiers (2) and (3) much, because the blocked list is the same; what changes is how much clean data exists. All three need either permission from DadaGP/SynthTab holders or self-authored/permission-cleared TAB; without that, option D is the only fully clean choice.

## 9. Questions for a lawyer (max 6)

1. Are weights trained on CC BY 4.0 data "Adapted Material" or otherwise subject to the attribution (and, for BY-NC-SA data, share-alike) terms, and does an About-page attribution suffice, under EU/UK/US law as applicable?
2. If a free extension may later add a paid tier or cloud API, can any NC / research-only data be used for the free build, or must it be excluded from day one and the model retrained before monetising?
3. Slakh/Lakh MIDI/NSynth are CC BY datasets built from scraped MIDI and commercial sample libraries; does the dataset author's CC BY grant protect us against claims from the composition or library rights holders?
4. DadaGP and tab-derived data: can the dataset's "research purposes" access terms be extended to a commercial project by asking Dadabots/QMUL, and is audio rendered from copyrighted-song tabs (SynthTab-style) a derivative of those songs or only of the tab transcriptions?
5. YouTube: is client-side tab capture for transient personal transcription within the YouTube ToS and API policies, what changes if a paid cloud service receives the audio, and does the Chrome Web Store add constraints?
6. Upstream and teacher models: does redistributing Basic Pitch weights that were trained on NC-SA data (MAESTRO, MedleyDB) carry risk for us, and can labels from an Apache-2.0 Qwen teacher be used to train a commercial model without restriction?

## 10. Mismatches with THIRD_PARTY_DATA.md (file not edited; proposed changes)

1. BabySlakh is in use but not listed. THIRD_PARTY_DATA.md says Slakh2100 is "planned Phase 2b" and "not downloaded by the current Phase 2 preparation workflow", but `download_babyslakh.py` (Zenodo 4603844, CC BY 4.0) is used by `prepare_phase2d_babyslakh.py` for training mixes and by `build_eval_sets.py` for eval backing. Propose a BabySlakh section (record 4603844 v1, 20 tracks, 16 kHz, md5 ea1797fc57689a0e33c759c17a2292f5) and reword the Slakh2100 entry.
2. Upstream layers undocumented: Lakh MIDI v0.1 (CC BY 4.0, scraped MIDI) and Slakh's unnamed sample libraries are not mentioned for BabySlakh/Slakh; NSynth's "commercial sample libraries" note is also missing.
3. No version pins: add GuitarSet v1.1.0 (record 3371780), BabySlakh v1 (record 4603844; a newer version exists [U7]), NSynth archive names and download date.
4. The NSynth line "Attribution/citation requirements must be carried into any product" is not yet satisfied: the product repo has no attribution text in README, extension About, or a NOTICE file, and no LICENSE for itself; only backend/GUITAR_EAR.md says "keep dataset attribution". Add the section 6 block.
5. Models and teachers not covered: Basic Pitch, ONNX Runtime Web, TF.js, fft.js, Qwen (`qwen3.8:27b`, Apache-2.0 on the Ollama page [U30]). Propose a "Software and models" section.
6. Dataset policy says only "datasets carrying non-commercial restrictions" are excluded. Propose an explicit denylist (SynthTab, IDMT-SMT-Guitar, GAPS, MAESTRO, MUSDB18, MoisesDB, MedleyDB), "DadaGP and Leduc only with written permission", and "no scraped tabs (Ultimate Guitar, Songsterr, mySongBook)".
7. The "Product benchmark recordings may be used for evaluation only" rule: the benchmark clips are YouTube audio (`75hjfkb6QkY`, `FFdQVbCbW7g`); add a note that even evaluation storage is subject to YouTube ToS, and that nothing derived from them may enter any repo.
8. Product backend/GUITAR_EAR.md lists "BabySlakh / Slakh" as used and claims "only open data used under CC BY 4.0": consistent with the code, inconsistent with THIRD_PARTY_DATA.md (item 1).
9. Housekeeping: the manifest `training_repo_commit` for guitar-ear-v0.2d is `null`, so the exact data/code behind shipped weights cannot be traced from the shipped artefact; record dataset versions in the manifest.

## 11. URLs opened (source ids)

U1 https://zenodo.org/record/3371780 (GuitarSet)
U2 https://zenodo.org/record/4599666 (Slakh2100-redux)
U3 https://arxiv.org/pdf/1909.08494 (Slakh paper)
U4 https://magenta.tensorflow.org/datasets/nsynth
U5 https://github.com/dada-bots/dadaGP
U6 https://zenodo.org/records/4603870 (BabySlakh v2, tar.gz)
U7 https://zenodo.org/records/4603844 (BabySlakh v1, zip; used by code)
U8 https://ar5iv.labs.arxiv.org/html/2107.14653 (DadaGP paper)
U9 https://zenodo.org/records/5624597 (DadaGP Zenodo)
U10 https://colinraffel.com/projects/lmd/
U11 https://arxiv.org/html/2309.09085v4 (SynthTab paper)
U12 https://gh.r-mj.com/AirLabUR/SynthTab (mirror of GitHub README)
U13 https://github.kxpsado.workers.dev/yongyizang/SynthTab (fork/mirror of README)
U14 https://zenodo.org/records/7544110 (IDMT-SMT-Guitar)
U15 https://www.idmt.fraunhofer.de/en/publications/datasets/guitar.html
U16 https://arxiv.org/pdf/2202.09907.pdf (EGDB paper)
U17 https://ss12f32v.github.io/Guitar-Transcription (EGDB page)
U18 https://arxiv.org/html/2408.08653v2 (GAPS paper)
U19 https://aim-qmul.github.io/GAPS
U20 https://zenodo.org/records/17152440 (GAPS Zenodo)
U21 https://guitar-techs.github.io
U22 https://zenodo.org/records/14963133 (Guitar-TECHS Zenodo)
U23 https://zenodo.org/records/10984521 (Francois Leduc)
U24 https://huggingface.co/datasets/xavriley/FrancoisLeducGuitarDataset/commit/d65f3f0cfa334a6955c4e856bb3e2e537a5c94f2
U25 https://github.com/spotify/basic-pitch
U26 https://github.com/spotify/basic-pitch-ts
U27 https://huggingface.co/spotify/basic-pitch
U28 https://ar5iv.labs.arxiv.org/html/2203.09893 (Basic Pitch paper)
U29 https://www.eweek.com/news/alibaba-qwen3-8-27b-license-apac-china/
U30 https://ollama.com/library/qwen3.8:27b
U31 https://sqmagazine.co.uk/qwen3-8-open-weights-two-licenses/
U32 https://github.com/facebookresearch/demucs
U33 https://zenodo.org/record/3338372 (MUSDB18-HQ)
U34 https://sigsep.github.io/datasets/musdb.html
U35 https://raw.githubusercontent.com/moises-ai/moises-db/main/README.md
U36 https://magenta.tensorflow.org/datasets/maestro
U37 https://www.youtube.com/static?gl=GB&template=terms
U38 https://developers.google.com/youtube/terms/developer-policies
U39 https://www.ultimate-guitar.com/about/tos.htm
U40 https://songsterr.com/terms
U41 https://creativecommons.org/2025/05/15/understanding-cc-licenses-and-ai-training-a-legal-primer/
U42 https://creativecommons.org/licenses/by/4.0/legalcode
U43 https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode
U44 https://creativecommons.org/licenses/by-nc-nd/4.0/legalcode
U45 https://amplesound.net/en/EULA-Ample.pdf
U46 https://socket.dev/npm/package/fft.js/overview/4.0.0
U47 https://licenses.dev/npm/%40tensorflow%2Ftfjs/1.7.4
U48 https://tracker.debian.org/media/packages/o/onnxruntime/copyright-1.21.0dfsg-1
U49 https://interactiveaudiolab.github.io/resources/datasets/slakh.html

Not reachable (fetch allowlist) and therefore UNVERIFIED from primary: slakh.com, github.com/ethman/slakh-utils, github.com/AirLabUR/SynthTab (mirrors used), npmjs.com/onnxruntime-web (page showed no licence), sources.debian.org (ONNX Runtime README), HF model card for Qwen/Qwen3.8-27B, mySongBook terms, MusicNet and MedleyDB and iKala terms, Apache-2.0 and MIT licence texts, Chrome Web Store policies.
