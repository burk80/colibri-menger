# CHECKLIST-MENGER — Colibri-patch för Menger-governor + Qwen30-bitplanes

Levande dokument. Arbetsregel (Marcus 2026-12-22): ett steg i taget.
Bruce kollar/bygger ett delsteg → vi kontrollerar delen → felsökning vid
rött → tester → felsökning igen → vidare först när steget är grönt med
bevis. Ingen konvertering tillbaka till fast Colibri-container. Ingen push
utan Marcus ja. Preload är explicit del av designen.

Statusnyckel: [x] klart med bevis · [~] pågår · [ ] ej påbörjat ·
[!] rött/blockerat · [?] beslutspunkt för Marcus

Genomgående krav i varje steg:
- Inga hårdkodade resursgränser: trådar = available_parallelism (1–max),
  cachebudget ur MemAvailable minus explicit reserv; env bara som medveten
  reservation. CPU låses inte på max i idle (condvar-vila).
- Hermes-reservation: VM102 max 20 vCPU av 24, VM103/Hermes cpuunits
  4096 mot VM102 256; tung körning får aldrig svälta Hermes/HA/host.
- Resursregel online (Marcus 2026-12-22): små tester hemma på VM102;
  större träning/referens/BF16-stickprov körs online på Modal inom
  **30 USD total ram**. Ingen onödig upprepning av mätningar vi redan
  har — onlinekapacitet används bara till nästa verkliga steg. Före
  större onlinekörning: uppskatta kostnad, sätt timeout/kostnadstak i
  skriptet, bara öppen modell/data/kod utan hemligheter, separat
  tokenhantering, radera instans/volymdata som inte behövs efteråt.
  Rapportera faktisk kostnad efter körning. Modal-token på VM103 ska
  roteras efter Qwen30-nedladdningen (passerade mailen); använd inte
  gamla token för nya stora körningar om rotation kan göras först.
- Befintligt Colibri-beteende bit-identiskt när Menger-läge är av.
- Varje delsteg: mål, filer, exakt test/bevis, felsökningsväg, stoppvillkor.

## Läge i korthet (2026-12-22)

- **Gjort:** Steg A (bitplane-nivå i OLMoE), A2 (Q30P-läsare), preload-
  planerare som ren logik, B1.1 (explicit meta/config) och B1.2
  (expert-källa mot A2-läsaren) — alla med syntetiska tester gröna.
  Testarens gula grindpunkter 1–5 på B1.1/B1.2 fixade och bevisade
  2026-12-22 (se B1.1/B1.2 nedan); ingen push, ingen onlinekörning.
  Varför: bevisa format, prefix-IO och motorinkoppling i små delar
  innan riktiga Qwen30-filer används, så fel isoleras per del.
- **Pågår/väntar:** B1.3 cache-identitet och B1.4 kontextgräns kan
  byggas syntetiskt; B1.5 referens-forward väntar SHA-gröna
  Qwen30-filer på VM102. Varför vänta: forward på overifierade filer
  ger siffror man inte kan lita på.
- **Nästa i ordning:** B1.3 → B1.4 → B1.5 → B2 → B3 → B4 → C
  (upstream-patch). Varje steg grindas: rött test = stanna, debugga,
  testa igen; aldrig hoppa vidare på rött.

## Steg A — bitplane-nivå i OLMoE (KLART)

- [x] A.1 `COLI_MENGER_BITS={0,2,4,6,8}` i olmoe.c expertladdning,
  default 8 = identitet. Filer: `c/menger_bitplane.h` (45 rader),
  `c/tests/test_menger_bitplane.c`. Bevis: tester gröna 2026-12-22,
  153 rader i 4 filer. Felsökning vid rött: jämför mot transformers-
  referens per nivå. Stopp: om default-vägen ändrar logits.

## Steg A2 — Q30P-läsare (KLART)

- [x] A2.1 Header-validering: magic/version/grupp power-of-2/dims +
  uint64-overflowcheck/exakt filstorlek/lager/expert-match.
  Fil: `c/menger_q30p.h` (258 rader).
- [x] A2.2 Prefixläsning per nivå q0/q2/q4/q6/q8 via pread av skalor +
  plansegment (3 segment gate/up/down); q0 läser 0 byte; uppgradering
  läser bara delta-plan. NaN/negativ skala avvisas. Paketnamn byggs av
  heltal (path traversal omöjlig); manifestnamn exakt validerat.
  Bevis: `c/tests/test_menger_q30p.c` grönt -Wall -Wextra -Werror +
  ASan/UBSan; exakt byteantal per nivå; q2→q6 == direkt q6;
  korrupt/trunkerad/överlång/enorma dims avvisas.
  Felsökning vid rött: syntetiskt paket i testet isolerar formatfel
  från motorfel. Stopp: om prefixbyte ≠ teoretiskt byteantal.

## Preload-gränssnitt, ren logik (KLART)

- [x] P.1 Planerare: sannolikhetsrankade kandidater → plan med q2 varm
  standby, q4/q6 zoom-preload för troliga topp, verkliga prefix-byte
  per item, byte-budget OCH deadline-budget (bandbredd × fönster ×
  io_share), generations-token för avbrytning, statistik träffkvot/
  bortkastade byte/dold latens, PID-budget preload-andel clampad
  0–50 % → 0 vid minnespress. Filer: `c/menger_preload.h` (171 rader),
  `c/tests/test_menger_preload.c`. Bevis: grönt + ASan 2026-12-22.
  Felsökning: planeraren är ren funktion, testas utan IO.
  Stopp: om planen överskrider byte- eller deadline-budget.

## B1 — BF16-nonexpert + config-driven Qwen3-MoE-forward, fast nivå

Mål: qwen36-motorn kör Qwen30-bitplanes på fast nivå (env) med
referenslogits mot q8. Uppskattning 250–400 rader, 0,5–1,5 dagar.

- [x] B1.1 Meta/config explicit för Qwen3-30B-A3B (syntetiskt bevis
  2026-12-22, grindfixar samma dag). `c/tools/make_qwen30_meta.py`
  genererar `qwen36_meta.json` ur config.json+manifest med VARJE fält
  explicit (expert_gs=128, 48 lager alla full_attention, 128 experter,
  topk 8, inter 768, shared_inter 0, attn_output_gate=false,
  zero_centered_norms=false, partial_rotary=1.0, norm_topk=true,
  dn_*=0, marker menger_q30p) — metadata, ingen viktkonvertering.
  Generatorn typ-/intervallkontrollerar per fält (heltal, eps/theta>0
  ändliga, hidden>0 och %128, q/kv>0, vocab>0; bool är inte heltal)
  och varnar högt `STALE` om en gammal meta finns kvar vid vägran
  (lämnas orörd, aldrig tyst uppdaterad). Motorn vaktar själv:
  detektering + COLI_MENGER exakt "0"/"1" (annars startfel) sker i
  load_cfg FÖRE numeriska cast, config-numerik intervallkontrolleras
  där; i load_meta kör pre-guard (`menger_meta_pre_guard`,
  c/qwen36.c:2958) på rå JSON före G-makrots cast: allowlist av
  meta-nycklar (scoring_func/lfm3/attn_sinks/sliding_window/
  dense_inter/vision/no_rope_layers/mlp_only_layers/okänt fält
  vägras vid namn, även scoring_func=softmax; dubbletter vägras),
  heltal+intervall per numeriskt fält utan trunkering (expert_gs
  128.9 vägras), eps/theta/partial ändliga >0, q_heads*head_dim i
  int64 mot o_in (100000×100000 och 1000×1000 vägras rent, ingen
  UBSan). Därefter närvaro OCH värde per fält (sammanfallande
  defaults som norm_topk=1 smiter inte), aldrig tyst DeltaNet-default;
  attention-dims korskontrolleras (hidden/eps/theta mot config,
  o_in/rope mot head-geometri, int64 även i guard).
  Bevis: `c/tests/test_menger_q30_meta.py` 9/9 (inkl. typ/intervall
  15 fall + stale-varning) + `c/tests/test_menger_q30_engine.py`
  12/12 (saknad/inexplicit meta, 10 dialektfält, 12 numerikfall,
  config-numerik, COLI_MENGER 2/yes/""/01/-1 vägras, =1 kör).
  Riktiga filer/config/tensorformer prövas i B1.5, inte här.
- [x] B1.2 Expert-källa i `load_expert_merged` (syntetiskt bevis
  2026-12-22, grindfixar samma dag). Adapter `c/menger_q30_slot.h`:
  detektering kräver manifest.json OCH nonexpert.safetensors
  (container med bara manifest orörd), fast nivå
  COLI_MENGER_BITS={0,2,4,6,8} default 8, ogiltig nivå = startfel.
  Paket öppnas per miss (open/pread/close, trådlokal scratch;
  fd-cache medvetet ej — delad fd kräver refcount mot
  eviction/fd-återanvändning, page-cache gör jobbet), dims/group
  kontrolleras mot slotgeometri före viktläsning; adaptern själv
  vägrar group>65535 (65664 trunkerar till 128 i uint16-jämförelsen)
  och group ej power-of-2, även q0. q0 nollställer slot utan IO.
  Guards i Menger-läge: xf av explicit, CUDA-experttier av (qt_init
  -1 = trunk only, tier_offer_slot no-op), Vulkan av helt,
  QWEN36_QPACK-konflikt vägras, COLI_MENGER=0 tvingar av. Hybrid:
  main-proben (c/qwen36.c:13346) tvingar expert_mixed=0 och vägrar
  om merged_weight-tensor finns i nonexpert (mixed-storlek i
  fixturen), så Q30P-down-skalor aldrig läses i mixed-layout.
  `g_expert_gs` sätts i model_init_range (c/qwen36.c:5171), inte
  bara main: Segment-open på Menger-katalog ger gs=128 och kör lager
  0 ändligt; Edge-open vägrar Menger-katalog med error-return (ingen
  Q30P-källa inkopplad där), och fel COLI_MENGER/COLI_MENGER_BITS
  vägras rent i båda öppningarna utan exit(1) mot hosten
  (`menger_adapter_refusal`, c/qwen36.c:3049). menger_dir frigörs i
  segment/edge-destroy (LSan-läcka fixad).
  Bevis: `c/tests/test_menger_q30_slot.c` slot == A2-uppackning
  q2/q4/q6/q8, byte == 40+prefixteori (82984/156712/230440/304168),
  fel geometri/group/lager/trunkering + group 65664/96 vägras;
  engine-test q2/q4/q8 forward, av-switch, hybrid-vägran, segment/
  edge via `c/tests/test_menger_q30_segment.c` (QWEN36_SEGMENT_BIN);
  container tiny-logits bit-identiska mot pre-fix-golden sha256
  c9220f66… (DUMP, 2 rader à 256, OMP=1) i samma engine-test.
  Alla Menger-tester körda -Wall -Wextra -Werror (engine/segment med
  projektets -Wno-unused-*) och ASan/UBSan
  (-fno-sanitize-recover=all): bitplane/preload/q30p/slot gröna även
  med leak-detektor; engine/segment gröna med detect_leaks=0 — med
  detektor kvarstår pre-existing LSan-läckor i json-träd/modell som
  motorn aldrig frigör vid exit (ingen menger-allokering kvar).
  Engine/meta-tester städar tempkataloger (addCleanup rmtree);
  q30p/slot-tester respekterar TMPDIR och faller rent i stället för
  segfault på full /tmp. Riktiga paket/nonexpert prövas i B1.5.
- [ ] B1.3 Cache-identitet: manifest repo+revision+formatversion i
  slot-nyckel; hash på nonexpert.safetensors/config/tokenizer
  (manifestet hashar bara experter); safetensors-header-validering.
  Bevis: byt revision i syntetiskt manifest → cache-miss, aldrig träff
  på gammal modell; korrupt nonexpert-header avvisas.
  Felsökning: nyckel-logging. Stopp: gammal cache svarar för ny modell.
- [ ] B1.4 Kontextgräns ≤1 024 i första piloten; KV-budget explicit
  (192 KiB/token) mot MemAvailable; fallibel trådpool-start eller
  explicit trådreservation (ingen pool-panic vid spawn-fel).
  Bevis: kontext 1 025 avvisas rent; spawn-fel ger fel, inte krasch.
  Stopp: OOM eller panic i stället för rent avslag.
- [ ] B1.5 [VÄNTAR SHA-GRÖNT] Referens-forward på riktiga filer:
  q8 uniformt, liten prompt, teacher forcing 128 tokens svenska/
  engelska, KL/top1 mot pilot/numpy-referens. Kräver Bruce-nedladdning
  klar + båda SHA-kontroller gröna på VM102 /srv/models.
  Bevis: KL/top1 inom tolerans; RSS och byte/token loggade.
  Felsökning: lager-för-lager hidden-state-jämförelse mot referens;
  första avvikande lager är felet. Stopp: KL-avvikelse utan förklaring.

## B2 — Byte-prissatt expertcache + q0-skip

Mål: slot bär nivå och byte; governorn kan zooma per slot.
Uppskattning B2a 300–500 rader, 1–2 dagar.

- [ ] B2.1 Slot får `bits` + `bytes`; `expert_fetch(layer,eid,bits)`.
  Träff lägre nivå än begärd = uppgradering med delta-IO; högre =
  använd som är eller zooma ut i RAM utan IO.
  Bevis: syntetisk cache-test, delta-byte exakt, ingen omläsning av
  redan residenta plan. Felsökning: byte-räknare per fetch.
  Stopp: uppgradering läser om hela experten.
- [ ] B2.2 q0-skip utan renorm: q0-slot = ingen slot; moe hoppar över
  experten, router-vikter orörda efter norm_topk (ingen omnormering).
  Bevis: q0 på rank 6–7 ändrar logits exakt som referensberäkning utan
  renorm; renorm-varianten ska INTE matcha. Felsökning: jämför mot
  rank-ablation B/C-resultaten. Stopp: vikter summerar om efter skip.
- [ ] B2.3 Cache-cap i byte + antal: IO-budget i byte, RAM-budget i
  slotar (uppackad int8-slot 4,72 MB oavsett nivå); båda ur
  MemAvailable, inga hårdkodade tak. Eviction respekterar busy-hold.
  Bevis: cap följer MemAvailable i test med fejkad meminfo; eviction
  under beräkning omöjlig. Stopp: cap hårdkodad eller busy-slot evictas.
- [?] B2b BESLUTSPUNKT packad plan-residens: RAM per expert kräver
  packade plan residenta + uppackning vid användning eller plan-
  medveten kernel (+300–600 rader). Beslut efter B4-mätning: är vi
  RAM- eller IO-bundna? Avgör om 235B på 16 GB nås med motorn.
  Bevis för beslut: uppmätt RSS/byte-token från B4, inte gissning.

## B3 — Governor-hook + preload-wiring

Mål: governorn väljer nivå per slot; preload bär sannolikhet/nivå/
generation genom PILOT-kön. Uppskattning 300–500 rader, 1–3 dagar.

- [ ] B3.1 Governor-hook i `moe_ex` efter router: rank/vikt/logit-
  entropi/lager in, nivå per slot ut. BÅDA routingvägarna (par_route
  prefill + seriell decode) får samma hook — största fällan.
  Bevis: samma prompt prefill vs decode ger identiska nivåval;
  hook av = bit-identiskt. Felsökning: nivålogg per väg jämförs.
  Stopp: vägarna skiljer sig tyst.
- [ ] B3.2 Enkel första policy: router-vikt-policy kalibrerad till
  samma byte/token som fast q4; feature-loggning som träningsdata.
  q0 kall standby, q2 varm, q4 normal, q6 zoom; rank 0 nästan aldrig q0.
  Bevis: byte/token == q4-baseline ± tolerans; KL/top1 mot q8 loggade.
  Stopp: policyn överskrider bytebudgeten systematiskt.
- [ ] B3.3 Preload-wiring: PILOT-kön utökas {prob, to_bits,
  generation, bytes}; planeraren (P.1) väljer; worker läser i chunkar,
  kollar generation + io_share före varje chunk; demand-load tar över
  preloadens slot (g_pl_busy återanvänds). Preload stjäl aldrig
  bandbredd från aktuell token.
  Bevis: avbrytning under last stoppar före nästa chunk; träffkvot/
  bortkastade byte/dold latens mäts; demand-load väntar aldrig på
  preload. Felsökning: generationslogg. Stopp: preload fördröjer token.
- [ ] B3.4 PID-triangle: minne- och hastighetssetpoints styr lambda
  (kvalitet) och preload-budget i samma budget; analog ratt 0–100
  fördelar besparing (fler experter/längre KV ↔ hastighet) vid fast
  kvalitetsgolv; självkalibrering per dator vid start.
  Bevis: setpoint-steg ändrar lambda åt rätt håll utan oscillation;
  minnespress → preload 0. Stopp: oscillation eller setpoint-brott.

## B4 — Mätning

Mål: empiriska siffror, ingen gissning. 200–300 rader, 0,5–1 dag.

- [ ] B4.1 Harness: tok/s (prefill separat), topp-RSS, lästa
  byte/token + cacheträffkvot, KL/top1 mot q8, preload träffkvot/
  bortkastade byte/dold latens. Trådar/cachebudget ur nproc/
  MemAvailable loggas per körning.
  Bevis: harness reproducerar fast q4/q6-baseline kallt och varmt,
  fryst och fri routing. Stopp: byte/token avviker från teori 486/
  918/1 350/1 782 MiB kallt q2/q4/q6/q8 utan förklaring.
- [ ] B4.2 Governor+preload mot fast q4 vid samma byte/token, 128+
  tokens, svenska och engelska. Rapportera procent/KL/tid/minne.
  Bevis: tabell med alla konfigurationer; q8-referens-caveat i varje
  rad (KL mot q8 underskattar KL mot BF16).
  Stopp: vinst påstås utan samma-byte-jämförelse.
- [ ] B4.3 Beslutsunderlag B2b + nästa modellstorlek (235B-klassen)
  ur uppmätta siffror. Hermes-reservation verifierad under last:
  healthz 200 och SSH-forward svarar medan VM102 kör tungt.

## C — Upstream-patch till Colibri (slutspår efter B4)

Varför: Colibri-folket ska kunna använda det generella utan att ta
Menger-governorn. Ingen PR skickas nu och aldrig utan Marcus
godkännande; först bevis/mätning (B4) och ren patchstruktur.
Diskussionsunderlag före PR, så upstream kan säga nej billigt.

Uppdelning:
- **Upstream-lämpligt generellt:** Q30P-läsare (prefix-IO per nivå,
  validering), byte-prissatt expertcache (nivå+byte per slot,
  delta-uppgradering), preload-budget (byte+deadline, generation/
  avbrytning, träffstatistik). Varför generellt: de löser IO/RAM-
  prissättning för vilken expertströmmande motor som helst.
- **Menger-specifikt:** governor-policy (nivåval per slot, PID-
  triangle, analog ratt, q0/q2/q4/q6-semantik). Varför separat:
  policyn är vår forskningsdel och ska kunna leva i forken även om
  upstream bara tar mekaniken.

- [ ] C.1 Rebase mot riktig upstream-klon (basen är tarball-snapshot
  2026-12-22). Varför: PR mot snapshot ger falska konflikter.
  Bevis: ren rebase, tester gröna efteråt. Stopp: beteendeändring
  i default-vägen efter rebase.
- [ ] C.2 Dela upp i små separata commits: (1) Q30P-läsare+tester,
  (2) byte-prissatt cache, (3) preload-budget, (4) dokumentation.
  Governor-policy i egen commit/branch, markerad Menger-specifik.
  Varför: upstream kan ta en del utan resten. Bevis: varje commit
  bygger och testas ensam. Stopp: commit som kräver nästa för att
  kompilera.
- [ ] C.3 Benchmarkresultat mot q8 ur B4 bifogas: tok/s, RSS,
  byte/token, KL/top1, preload träffkvot/bortkastade byte, fast
  q4/q6 mot governor+preload vid samma byte/token. Varför: upstream
  tar inte patch på påståenden, bara på mätning. Caveat KL mot q8
  underskattar KL mot BF16 står i varje tabell.
- [ ] C.4 Dokumentation: Q30P-format, governor, preload, env-flaggor,
  av-läge bit-identiskt mot upstream, Apache-2.0-attribution kvar
  (LICENSE/NOTICE orörda, nya filer med licenshuvud). Varför:
  granskare ska förstå utan att läsa all kod.
- [ ] C.5 Diskussionsunderlag (issue/discussion-utkast): problem,
  mätning, vad som är generellt respektive Menger-specifikt, vad vi
  ber upstream om. Skickas först efter Marcus ja. Varför: billigare
  nej i diskussion än i PR-granskning.
- [?] C.6 BESLUT Marcus: skicka PR, bara diskussion, eller behåll i
  fork. Beslut efter B4-siffror, inte före.

## Grindar som gäller alltid

- Testaren granskar varje delsteg för P1/OOM/crash/tyst fel arkitektur
  innan det markeras klart.
- Rött test = stanna, felsök, rapportera; hoppa aldrig vidare.
- BF16-master i Modal raderas aldrig utan SHA-grönt på VM102 +
  Marcus explicita ja. Modal-token roteras efter nedladdning.
- Ingen push utan Marcus ja; Apache-2.0, attribution kvar.

## Bruce-jobb i Hermes-kön

Kökommando (körs på VM103, resurslås colibri-menger så bara ett
checkliststeg körs åt gången):

```sh
/srv/config/hermes/hermes.sh add bruce \
  "Colibri-Menger checklista B1.1-B1.2" \
  "Arbeta enligt CHECKLIST-MENGER.md ett delsteg i taget: B1.1 meta/config explicit, sedan B1.2 expert-kalla mot A2-lasaren, syntetiska tester, bevis per steg, stanna vid rott test och rapportera. Ingen push, ingen konvertering tillbaka. B1.5 vantar SHA-grona Qwen30-filer pa VM102." \
  colibri-menger
```

Status 2026-12-22: kommandot kunde inte köras från denna subagent
(direkt TCP/SSH via Tailscale-proxyn avstängd här, `Operation not
permitted` mot 100.105.107.105:22). Det väntar på parent-agenten eller
nästa Hermes-kontakt; det stör inte Bruce-nedladdningen eftersom
resurslåset är separat och jobbet bara läser checklistan. B1.1/B1.2
startades parallellt lokalt syntetiskt under samma regler.
