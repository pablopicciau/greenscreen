# Green Frame Replacer: analisi tecnica

Questo documento raccoglie le valutazioni fatte prima e durante lo sviluppo:
fattibilità, architettura scelta, alternative considerate (anche quelle
scartate, con il motivo e, dove possibile, una misura), dipendenze e licenze,
rischi e risultati misurati.

La versione 0.2 è una revisione completa della precisione e della qualità
dell'immagine, con il calcolo per-pixel spostato sulla GPU. Le sezioni
marcate **(v0.2)** descrivono cosa è cambiato e perché, con le misure.

---

## 1. Sintesi

* **Il progetto è fattibile** con hardware non recente. Il riconoscimento del
  quadro gira su CPU (OpenCV + NumPy); conversione del colore, chiave e
  compositing girano su **GPU NVIDIA con PyTorch/CUDA** (RTX 2060: ~15
  fotogrammi Full HD al secondo), con ripiego automatico sulla CPU.
* Il pannello **verde** è la scelta giusta: il verde stesso fa da "sensore"
  sia per la geometria (bordi nettissimi) sia per le occlusioni (le mani non
  sono verdi). Con un pannello bianco nessuna delle due cose è affidabile.
* **Tracking by detection**: una superficie verde uniforme non ha punti da
  inseguire, quindi il quad viene ri-misurato in ogni fotogramma dai bordi.
  Gli angoli sono le intersezioni delle **4 rette dei lati**, così un angolo
  coperto da una mano viene comunque ricostruito.
* **(v0.2) Precisione delle linee.** L'errore misurato aveva due cause
  sistematiche, non casuali: la crominanza 4:2:0 ricostruita nella posizione
  sbagliata dalla conversione rapida di FFmpeg (+0.4 px in orizzontale) e la
  soglia del bordo calcolata sui valori gamma invece che in luce lineare
  (bordi "ristretti" di 0.25 px, fino a 1-2 px con il motion blur). Corrette
  entrambe alla radice: errore medio sugli angoli da **0.98 a 0.16 px**.
* **(v0.2) Qualità dell'immagine.** Il compositing è ora in luce lineare, con
  motion blur ricavato dal tempo di esposizione stimato dal video, nitidezza
  uguale a quella della camera, campionamento anti-aliasing e chiave esatta a
  due colori sui bordi delle dita: rispetto al "composito perfetto", nei
  Reel Full HD di prova il PSNR passa da **10-21 a 35 dB** (errore
  d'immagine da 5 a 17 volte più piccolo).
* **(v0.2) Problemi noti risolti** (Reel Full HD da 15 s): verde saturo
  attaccato al pannello (errore massimo da 1383 px a 1.3 px, e la pianta non
  viene più "invasa" dal quadro), oggetto con bordo dritto davanti a un lato
  (da 84 a 1.3 px), lato coperto per 1.5 s mentre il pannello si inclina (da
  200 a 2.7 px), sfocatura di movimento assente, HDR non verificato. Il
  rendering usa ~2.7 GB di RAM (un errore di gestione della memoria della GPU
  arrivava a 12.5 GB).
* **Correzione manuale (dicembre 2026).** Un editor con il mouse permette di
  controllare e correggere il quadro fotogramma per fotogramma, sul modello
  di Mocha, Nuke e Blender. Le correzioni sono chiavi sopra la traccia
  automatica e si estendono ai fotogrammi vicini nel piano del pannello. Si
  può ritracciare da una chiave o tracciare tutto a mano (sezione 3.19).
* **Prima prova reale (dicembre 2026): il colore del pannello conta più di
  tutto il resto.** Un foglio A4 stampato in casa è uscito giallo-oliva per
  la telecamera (R 133, G 132, B 72) e non è mai stato riconosciuto. Ora un
  foglio di prova con 12 verdi e il comando `verifica` dicono quale verde
  stampare (o se la stampante ha poco ciano, o se la luce è troppo calda);
  l'analisi spiega il fallimento invece di produrre un video rotto, e un
  oggetto verde dello sfondo non può più essere scambiato per il pannello
  (sezione 3.18).

## 2. Architettura

```
                ┌──────────────────────── ANALISI (una volta per video) ────────────────────────┐
 video.mp4 ──►  │ FFmpeg: piani YUV    ──► GPU: YUV→RGB con  ──► CPU: rilevatore    ──► offline:   │ ──► traccia.json
                │ originali (fps       │   crominanza nella      (modello colore,     coerenza,   │
                │ costante, rotazione, │   posizione giusta      4 rette RANSAC,      Hermite,    │
                │ HDR→SDR libplacebo)  │                         sub-pixel in luce    LOESS,      │
                │                      │                         lineare, giunzione   esposizione │
                │                      │                         a T, lati nascosti)  e nitidezza │
                └───────────────────────────────────────────────────────────────────────────────┘
                ┌──────────────────────── RENDERING (una volta per quadro) ─────────────────────┐
 quadro.jpg ──► │ proporzioni ──► GPU: piramide in luce lineare; per ogni fotogramma, solo nel   │ ──► reel.mp4
 traccia.json ─►│ (fill/fit)      ritaglio attorno al quadro: screen plate, chiave a due colori, │     (H.264/HEVC,
 video.mp4 ───► │                 quadro con motion blur + anti-aliasing, luce, despill, grana,  │      audio copiato)
                │                 composizione in luce lineare → YUV (resto del fotogramma intatto)│
                └───────────────────────────────────────────────────────────────────────────────┘
```

Moduli (`greenframe/`):

| Modulo | Ruolo |
|---|---|
| `color.py` | **(v0.2)** luce lineare (BT.709), YUV↔RGB su GPU, posizione della crominanza (anche dopo la rotazione) |
| `device.py` | **(v0.2)** scelta GPU/CPU |
| `geometry.py` | rette, intersezioni, omografie, rapporto d'aspetto (Zhang-He), ricostruzione di un lato |
| `keyer.py` | verde generico e **(v0.2)** modello di colore del pannello |
| `detector.py` | quad in un fotogramma: maschera, rette, sub-pixel in luce lineare, **(v0.2)** giunzione a T, lati nascosti |
| `tracker.py` | passata 1: predizione, recupero, modello di colore, proporzioni, struttura `Track` (JSON) |
| `smoothing.py` | passata 2: coerenza globale, lati nascosti (interpolazione + **(v0.2)** geometria del rettangolo), LOESS robusto con soglia adattiva |
| `blur_estimation.py` | **(v0.2)** nitidezza della camera e tempo di esposizione dai bordi del pannello |
| `render.py` | **(v0.2)** rendering su GPU (sostituisce `compositor.py`) |
| `image_fit.py` | fill / fit / stretch, caricamento con EXIF |
| `video_io.py` | FFmpeg: piani YUV in lettura/scrittura, metadati, HDR, encoder |
| `pipeline.py` | analisi, rendering (lettura, GPU e codifica in parallelo), anteprima, video di debug |
| `cli.py` | riga di comando |

## 3. Alternative valutate

### 3.1 Riconoscimento del verde

| Opzione | Esito | Motivo |
|---|---|---|
| Soglie HSV (chroma key "da tutorial") | scartata | dipende dalla luminosità; nei pixel misti (bordi) non dà un alpha proporzionale |
| **Differenza di verde `G − max(R,B)`** e purezza `d/G` | **scelta** per il primo aggancio | indipendente dalle ombre; pelle/bianco/grigio hanno valore ≤ 0 |
| **(v0.2) Modello di colore del pannello** (cromaticità `R/G`, `B/G` in luce lineare, distanza di Mahalanobis) | **scelto** durante il tracking | un'ombra moltiplica i tre canali per lo stesso fattore: la cromaticità non cambia. Un altro verde saturo (pianta) cade a ~7 deviazioni standard dal pannello (soglia 4.5) mentre per `G − max(R,B)` era indistinguibile |
| Segmentazione AI (SAM 2) | non necessaria | vedi 3.7 |

Il primo aggancio prova il verde generico a più soglie e, in più,
**raggruppa i verdi presenti** (k-means a 1, 2 e 3 gruppi sulla cromaticità):
ogni gruppo diventa un modello di colore candidato. Vince la componente più
"quadrilatera" (area × IoU⁴ con il quadrilatero approssimante: un pannello
supera 0.85, una pianta o un pannello fuso con una pianta restano sotto 0.7).
Il modello si aggiorna lentamente durante il video (cambi di luce graduali)
e, se il pannello si perde, si riparte dal verde generico. La decisione
"pannello sì/no" è una tabella 3D precalcolata (64³ colori): un accesso per pixel.

Misura (scenario "verde_sfondo", pianta satura che tocca il bordo destro del
pannello): errore medio sugli angoli **da 72 px a 0.16 px** (540×960).

### 3.2 Angoli del quadro e precisione delle linee

| Opzione | Esito | Motivo |
|---|---|---|
| `approxPolyDP` / `minAreaRect` sul contorno | solo come stima iniziale | se una mano copre un angolo l'angolo trovato è sbagliato |
| Rilevatori di angoli (Harris, Shi-Tomasi) | scartata | gli angoli coperti non si vedono; gli angoli delle dita creano falsi positivi |
| **4 rette dei lati (RANSAC a copertura contigua) + intersezioni** | **scelta** | un angolo coperto viene ricostruito dai tratti visibili dei due lati |
| Sub-pixel a metà tra interno ed esterno della "verdezza" `G − max(R,B)` | **sostituita (v0.2)** | il `max` e il taglio dei valori negativi rendono il profilo non lineare: bordo spostato verso l'interno (~0.25 px) in modo diverso per ogni sfondo |
| Sub-pixel sulla luminanza (piena risoluzione) con soglia "lineare" | scartata | esatta senza compressione (0.02 px), ma con la compressione H.264 la luminanza dei bordi a basso contrasto si deforma: ±0.9 px a seconda dello sfondo |
| **(v0.2) Sub-pixel in luce lineare: proiezione del colore sulla direzione "fuori→dentro"** | **scelta** | in luce lineare il colore di un pixel di bordo è la media pesata dei due colori: la proiezione *è* la copertura, e il bordo è dove vale 0.5, per qualunque sfondo e qualunque sfocatura simmetrica (obiettivo, movimento). Bias residuo per lato ≤ 0.06 px |

La rifinitura campiona un profilo ogni ~4 px di lato (prima: 60 profili in
tutto), scarta i profili con lato interno non verde (dita sopra il bordo) o
con più attraversamenti, e misura anche la **larghezza del bordo** (serve
alla stima dell'esposizione, §3.9). La ricerca grossolana (maschera,
componenti, contorno) si fa a metà risoluzione quando il ritaglio supera
600 000 pixel: la precisione la dà comunque il sub-pixel a piena risoluzione.

### 3.3 Colore e crominanza (v0.2)

I telefoni salvano il colore a metà risoluzione (YUV 4:2:0) e ogni campione
di crominanza ha una posizione precisa (`chroma_location`, di solito "left":
allineato alle colonne pari).

| Opzione | Esito | Misura (bordo verde/sfondo, H.264 crf 20) |
|---|---|---|
| FFmpeg `-pix_fmt bgr24` (conversione rapida: un campione di crominanza replicato su 2×2 pixel) | **scartata** | bordo spostato di **+0.38 px** in orizzontale, +0.16 in verticale |
| FFmpeg con `full_chroma_int+accurate_rnd` | scartata | interpola, ma non legge la posizione della crominanza dal file |
| **Piani YUV originali + interpolazione nella posizione giusta (GPU)** | **scelta** | bias ≤ 0.03 px senza compressione |
| + **dettaglio della crominanza dalla luminanza** (regressione locale crominanza/luminanza, il dettaglio di luminanza perso nel 4:2:0 viene aggiunto dove le due sono correlate) | **scelta** | errore medio degli angoli 0.16 invece di 0.22 px; bordi di colore più nitidi per la chiave |

La rotazione dei video verticali degli smartphone (metadato) fa trasporre
a FFmpeg anche i piani di crominanza: la loro posizione cambia ("left" →
"top"/"bottom") e viene ricalcolata (`color.chroma_siting`, testato con
video ruotati).

### 3.4 Tracking temporale

| Opzione | Esito | Motivo |
|---|---|---|
| Optical flow (Lucas-Kanade) / feature (ORB, SIFT, AKAZE) | scartata | sul verde uniforme non ci sono punti da inseguire; deriva accumulata |
| Planar tracker a intensità (ESM, ECC di OpenCV) | scartata | richiede texture sulla superficie |
| CoTracker / TAPIR (point tracking neurale) | scartata | pesante, e CoTracker ha licenza **non commerciale** |
| **Tracking by detection** guidato dalla predizione | **scelta** | nessuna deriva, recupero immediato |

La predizione (velocità costante smorzata) serve solo a ritagliare la zona di
ricerca, assegnare i punti ai lati e fornire le rette dei lati nascosti.
**(v0.2)** La velocità si usa solo se gli ultimi due fotogrammi sono stati
misurati su tutti i lati: un lato ricostruito può avere qualche pixel di
errore e la velocità lo amplificherebbe (effetto a catena osservato nei test).

### 3.5 Lato completamente nascosto

| Opzione | Esito | Misura |
|---|---|---|
| Punti di fuga + rapporto d'aspetto fisico + focale, da sola | scartata | esatta su dati ideali, ma sensibile al rumore: con lati quasi paralleli alcuni fotogrammi sbagliano di oltre 30 px |
| Interpolazione offline lineare | superata | errore massimo 31 px su 25 fotogrammi |
| Ricostruzione dai 3 lati visibili + interpolazione offline di Hermite | superata (v0.2) | 2.4 px su 25 fotogrammi, ma **41 px** su 44 fotogrammi con il pannello che si inclina |
| **(v0.2)** proporzioni prese dall'**ultimo fotogramma misurato su tutti i lati** invece che dal precedente | **scelta** | niente accumulo di errori nelle occlusioni lunghe |
| **(v0.2) Interpolazione di Hermite + geometria del rettangolo in ogni fotogramma, pesate con la loro incertezza** | **scelta** | stessa occlusione di 44 fotogrammi: errore massimo **2.7 px** |

**Occlusioni lunghe (v0.2).** Il benchmark Full HD da 15 s ha mostrato un
caso che i video brevi non coprivano: un oggetto copre il lato inferiore per
1.5 s e intanto il pannello si inclina e torna indietro. L'interpolazione nel
tempo conosce solo il prima e il dopo, e a metà occlusione sbagliava di 41 px.
Ora ogni fotogramma dà anche una stima *geometrica*: un rettangolo fisico di
proporzioni note, visto da una camera di focale nota, è determinato dai tre
lati visibili. Da sola questa stima è fragile (quando i lati sono quasi
paralleli il punto di fuga è mal determinato), ma la sua incertezza si può
calcolare fotogramma per fotogramma, spostando di 0.15 px ogni angolo misurato
e osservando quanto cambia il risultato. Sui fotogrammi puliti l'errore reale
è in mediana 0.6-0.8 volte quello previsto. Prima di usarla la stima viene
verificata sui fotogrammi puliti vicini all'occlusione, dove il lato è anche
misurato: lo scarto sistematico (focale imprecisa, distorsione dell'obiettivo)
viene sottratto e la dispersione si aggiunge all'incertezza. Le due fonti si
combinano con una regressione locale robusta: l'interpolazione pesa molto
vicino ai fotogrammi puliti, la geometria a metà di un'occlusione lunga.
Un fotogramma isolato che indica un lato nascosto diverso dai vicini (il bordo
di un oggetto preso per un lato) viene ricostruito dai fotogrammi adiacenti.
Se la focale non è affidabile e la verifica non è possibile, resta la sola
interpolazione.

**Oggetto con bordo dritto davanti a un lato (v0.2).** Era il limite
dichiarato: il bordo dritto dell'oggetto copre tutto il lato, sembra un lato
*perfettamente visibile* e quindi affidabile, e il controllo di coerenza
incolpava i lati vicini (in 5 casi su 6 errori di 40-60 px). Soluzione
geometrica, il **test della giunzione a T**: il bordo vero del pannello
finisce negli angoli, mentre il bordo di un oggetto davanti *prosegue dritto
oltre gli angoli*, sopra lo sfondo. Per evitare falsi allarmi (un bordo dello
sfondo allineato per caso) il lato viene ricostruito solo se, in più, il
pannello misurato risulta *accorciato* rispetto alla ricostruzione dagli
altri tre lati: un oggetto davanti può solo nascondere, mai allungare.
Il punteggio della giunzione entra anche nel controllo di coerenza globale.
Misura su 6 varianti della scena: errore massimo **da 60.7 a 2.5 px**,
lato giusto individuato in tutti i casi.

### 3.6 Smoothing

| Opzione | Esito | Motivo |
|---|---|---|
| Kalman / One-Euro filter | scartata | filtri in tempo reale: ritardo o tremolio |
| **Regressione polinomiale locale pesata e robusta (LOESS, offline)** | **scelta** | a fase zero, pesata con la confidenza, pesi *bisquare* contro gli outlier |

**(v0.2) Soglia degli outlier adattiva.** Con la precisione attuale delle
misure (~0.15 px) la vecchia soglia (peso nullo oltre 12 px) lasciava passare
errori di misura da 3-6 px, che lo smoothing poi spalmava sui vicini. Una
soglia fissa più stretta, però, scarterebbe anche i fotogrammi di un
movimento brusco, che il polinomio locale non segue perfettamente. La
differenza è che una misura sbagliata è isolata, mentre in un movimento
brusco *diversi* fotogrammi consecutivi hanno residui simili. La soglia è ora
di 3 px, ma diventa almeno 6 volte la mediana dei residui nei ±4 fotogrammi
vicini. Nei video Full HD l'errore massimo scende da 2.9 a 1.8 px nel
movimento veloce e da 3.4 a 1.4 px con l'oggetto dritto davanti a un lato,
senza effetti sugli altri casi.

### 3.7 Occlusioni (mani)

| Opzione | Esito | Motivo |
|---|---|---|
| MediaPipe Hands | scartata | punti chiave della mano, non una maschera al pixel |
| Robust Video Matting | scartata | licenza GPL-3.0, pensato per persone intere |
| SAM 2 | non necessario | maschere binarie: bordi delle dita meno precisi di una chiave sui pixel misti |
| CorridorKey 2.0 (keyer neurale di Corridor Digital, 2026) | **valutato, non integrato** | ottimo su capelli e motion blur. **Non gira sulla RTX 2060**: lavora in bfloat16 e richiede una RTX serie 30 o successiva (README ufficiale), ~5 GB di modelli. **Licenza** (verificata sul testo): CC BY-NC-SA 4.0 *con termini aggiuntivi* che permettono di usarlo per progetti commerciali (i video prodotti sono tuoi), ma vietano di ridistribuirlo o integrarlo in altri programmi senza accordo scritto. Usabile solo come strumento esterno, con una GPU più recente; vedi 3.16 |
| Chiave morbida con screen plate (spazio gamma) | sostituita (v0.2) | con la sola differenza di verde, nei pixel misti pelle/pannello alpha è sottostimato (la pelle ha G < R): bordi delle dita "mangiati" |
| **(v0.2) Chiave in luce lineare + modello a due colori nella fascia di transizione** | **scelta** | `I = α·P + (1−α)·F` con `P` = screen plate e `F` = colore del primo piano stimato dai pixel vicini: `α = ⟨I−F, P−F⟩/‖P−F‖²` è esatto per qualunque colore delle mani e anche nella sfocatura di movimento. Bordi del pannello **+4.4 dB**, bordi delle mani **+2.8 dB** |

### 3.8 Compositing (v0.2)

* **Luce lineare**: luce, ombre, motion blur e pixel di bordo si mescolano
  come nella fotocamera. **Composizione additiva** `O = I + α·(R − P)`:
  esatta nei pixel misti, nessun alone.
* **Quadro**: piramide (mipmap) in luce lineare, campionamento trilineare con
  livello di dettaglio per pixel (dalla jacobiana dell'omografia) e
  sovracampionamento 2×2: niente moiré né scalettature anche con il quadro
  molto inclinato.
* **Motion blur**: media di più istanti nel tempo di esposizione (fino a 16,
  uno ogni ~0.75 px di movimento); angoli interpolati con un polinomio di
  secondo grado tra il fotogramma precedente e il successivo. La chiave usa
  l'area "spazzata" dal quadro durante l'esposizione.
* **Nitidezza**: sfocatura gaussiana pari a quella misurata sui bordi del
  pannello, meno la parte dovuta alla misura stessa (calibrata: con un
  obiettivo da 0.7 px il composito più fedele si ottiene esattamente a 0.7 px).
* **Luce**: luminanza lineare dello screen plate / riferimento del pannello.
  Con `--lighting 1` (predefinito) il quadro riceve esattamente luce e ombre
  del pannello.
* **Despill** solo sulla parte "primo piano" dei pixel vicini al pannello
  (non tocca il quadro né gli oggetti verdi lontani).
* **(v0.2) Verdi estranei attaccati al quadro** (una pianta, un vestito). Per
  la differenza di verde sembrano pannello: il quadro "sbordava" di 2-3 px
  sulla pianta e il despill la scoloriva per una decina di pixel (fascia
  esterna dei bordi a 12.6 dB). Ora si usa il modello di colore del pannello
  stimato nell'analisi. I pixel verdi con una tinta diversa, dove il quadro
  non arriva (oltre ~2.5 px dal bordo), sono "primo piano". Vicino a loro la
  chiave a due colori stima quanta parte di ogni pixel è pannello e quanta
  pianta. E se il colore del primo piano stimato è un verde estraneo, il
  verde che resta dopo la composizione è della pianta e non viene tolto.
  Fascia esterna dei bordi accanto alla pianta da 12.6 a 20.3 dB. Il resto
  della differenza è la crominanza 4:2:0 del video, che sfuma il confine tra
  i due verdi su 2 px. Nessun effetto dove non ci sono verdi estranei.
* **Grana**: la luminanza residua del pannello (rumore, trama) viene
  riportata sul quadro, che altrimenti apparirebbe "troppo pulito".
* **Uscita in YUV**: i piani del resto del fotogramma restano quelli
  originali (bit per bit): nessuna perdita fuori dal quadro.

### 3.9 Motion blur ed esposizione (v0.2)

Il tempo di esposizione dei telefoni cambia con la luce (1/30 s in casa,
1/1000 s al sole) e va stimato ripresa per ripresa. Il profilo di un bordo è
un gradino convoluto con la sfocatura fissa dell'immagine (gaussiana `σ`) e
con lo spostamento del bordo durante l'esposizione (rettangolo largo
`e·|v_n|`, con `v_n` velocità normale del lato, nota dalla traccia, ed `e`
frazione del tempo tra fotogrammi con otturatore aperto). La larghezza
25-75% di gaussiana ⊗ rettangolo ha forma chiusa; `σ` ed `e` si trovano con
una ricerca su griglia (errore di Huber) su tutti i lati di tutti i
fotogrammi: i bordi fermi fissano `σ`, quelli in movimento fissano `e`.
Si usano solo i lati accanto ai quali non si vede lo spessore del pannello e
solo i profili con la forma di una vera sfocatura (vedi 3.17: nel reveal il
lato della tela visto di sbieco accorciava la stima del 25-30%).
Stesso principio di *Video shutter angle estimation using optical flow and
linear blur* (arXiv 2303.10247), applicato ai bordi netti del pannello.
Misura: otturatore vero 0.50 (180°), stimato **0.53** nel video con
movimento veloce e **0.48** in un video lento con esposizione simulata da 15
istanti. Nei video lenti del benchmark la stima vale ~0.7: è un limite dei
video di prova, non del metodo. Lì l'esposizione è simulata con soli 3
istanti, e 3 copie del bordo distribuite sull'intervallo allargano il profilo
come un'esposizione continua √2 volte più lunga (0.5 · √2 = 0.71). Una vera
fotocamera espone in modo continuo. Se il pannello resta
quasi fermo l'otturatore non è osservabile (e il motion blur non serve):
si usa 180°. Opzioni `--shutter` e `--lens-blur` per forzare i valori.

### 3.10 Pannello bianco

Non supportato, per scelta: il bianco ha crominanza nulla come pareti,
riflessi, maniche chiare e le zone sovraesposte della pelle. Alternative, in
ordine di affidabilità: usare il verde (consigliato); pannello bianco con
marcatori ArUco/AprilTag su una cornice esterna + segmentazione AI per le
mani; pannello bianco puro con SAM 2 inizializzato con un clic.

### 3.11 Marcatori ArUco / AprilTag (modalità assistita)

OpenCV include già i dizionari ArUco e AprilTag. I marcatori non verdi
*dentro* l'area verde verrebbero letti come "mani": vanno su una cornice
esterna. Ogni marcatore visibile dà da solo 4 punti per l'omografia. Resta
pianificato per scene difficili; con le correzioni della v0.2 i casi che lo
rendevano necessario (verde nello sfondo, bordi dritti) sono gestiti.

### 3.12 Accelerazione e GPU (RTX 2060, 6 GB)

| Opzione | Esito | Motivo |
|---|---|---|
| OpenCV compilato con CUDA | scartata | su Windows richiede di compilare OpenCV; copre solo alcune funzioni |
| CuPy | scartata | ottimo per NumPy su GPU, ma servono kernel scritti a mano per il campionamento |
| **(v0.2) PyTorch + CUDA** | **scelta** | `grid_sample`, convoluzioni, operazioni vettoriali su GPU; ruote ufficiali per Windows; stesso codice su CPU se la GPU manca |
| Triton / `torch.compile` | rimandata | su Windows non è supportato ufficialmente |
| **NVENC** (`h264_nvenc`, `hevc_nvenc`) | **opzione** | codifica sulla GPU; libx264 resta il default per la qualità |
| **libplacebo** (Vulkan) per l'HDR | **scelta** se disponibile | tone mapping BT.2390 sulla GPU, metadati Dolby Vision; ripiego `zscale` |

Cosa gira dove: decodifica e codifica in FFmpeg (processi separati), colore,
chiave e compositing su GPU, rilevamento su CPU (contorni, RANSAC: lavoro
irregolare che la GPU non accelera). Lettura, GPU e codifica procedono in
parallelo. Ottimizzazioni misurate: niente `pin_memory` per fotogramma
(costava 25 ms), campioni del motion blur elaborati a gruppi di 4 con una
sola chiamata per gruppo, lavoro solo sul ritaglio attorno al quadro.

**Memoria (v0.2).** Il benchmark Full HD si era interrotto per memoria
esaurita. Causa: PyTorch tiene da parte la memoria della GPU liberata per
riusarla, ma il ritaglio attorno al quadro cambia dimensione a ogni
fotogramma e i blocchi vecchi spesso non vanno bene per quelli nuovi. La
riserva cresceva fino a riempire i 6 GB della scheda e, su Windows, il driver
la estendeva nella RAM del PC: **12.5 GB** di memoria del processo per un
Reel di 15 s, anche se ne servivano 1.3. Correzioni: i 16 istanti del motion
blur si elaborano a gruppi di 4 (picco da 1.3 a 0.44 GB), e oltre 1.5 GB di
riserva quella inutilizzata viene restituita. Risultato: 2.7 GB in tutto
(contesto CUDA compreso), stessa velocità.

### 3.13 Lettura/scrittura video

| Opzione | Esito | Motivo |
|---|---|---|
| `cv2.VideoWriter` | scartata | niente audio, codec limitati, conversione colore BT.601 |
| **FFmpeg in pipe, piani YUV nativi (v0.2)** | **scelta** | frame rate costante (audio in sincrono), rotazione, HDR→SDR, crominanza nella posizione giusta, BT.709 e `chroma_location` dichiarati, audio AAC copiato senza ricodifica, `+faststart`, tag `hvc1` per HEVC (compatibile Apple/Instagram) |

### 3.14 Interfaccia grafica

| Opzione | Esito | Motivo |
|---|---|---|
| PySide6 / Qt (LGPL-3.0) | rimandata | app nativa più ricca (anche riproduzione video), ma ~250 MB da installare e più codice |
| Gradio (Apache-2.0) | scartata per ora | pagina nel browser, rapida da scrivere; i file vanno "caricati" (copiati) e serve un'altra decina di pacchetti |
| **tkinter (incluso in Python)** | **scelta** | finestra nativa di Windows senza installare nulla, finestre standard di scelta dei file, anteprima con Pillow |

La finestra (`greenframe/gui.py`, avvio con `Green Frame.bat` o
`python -m greenframe`) segue il flusso naturale: video, quadri, impostazioni
in parole semplici (misure del pannello in cm, "ritaglia" o "quadro intero",
luci e ombre in percentuale), anteprima di qualunque fotogramma con il
cursore (originale e risultato affiancati), creazione dei Reel con barra di
avanzamento, tempo stimato e pulsante Annulla. Il lavoro gira in un thread
separato (la finestra resta reattiva); il motore (PyTorch) si carica in
sottofondo all'apertura. L'analisi viene salvata accanto al video e riusata
finché le misure del pannello non cambiano. Un lavoro annullato non lascia
file a metà.

### 3.15 Estensione generativa (facoltativa)

Per la modalità `fit` le bande sono riempite con una versione sfocata
dell'immagine (o un colore). Un'estensione generativa locale è possibile
(LaMa, Stable Diffusion inpainting) ma è sconsigliata come default: inventa
parti del quadro che l'artista non ha dipinto.

### 3.16 Ricerca sullo stato dell'arte e prove su video reali (novembre 2026)

Ricerca svolta sul web, con le licenze verificate **sui file LICENSE originali**
dove indicato (i siti secondari riportavano informazioni contraddittorie o
sbagliate). Il criterio è sempre lo stesso: serve a *questo* problema (pannello
verde uniforme, mani, RTX 2060 da 6 GB, uso commerciale dei Reel)?

| Lavoro (anno) | Cos'è | Verdetto per questo progetto |
|---|---|---|
| **WOFTSAM** (Šerých, Matas, arXiv 2602.19624, feb. 2026) | nuovo stato dell'arte nel tracking planare (benchmark PlanarTrack e POT-210): flusso ottico pesato (WOFT) + segmentazione SAM 2.1 tiny per stimare l'omografia e ri-agganciare il bersaglio | **idea confermata, codice non usabile**: la segmentazione-guida-l'omografia è esattamente ciò che facciamo con la chiave verde (che qui è più precisa e gratuita); il flusso ottico presuppone una superficie con texture. Licenza del codice CC BY-NC-SA 4.0 (verificata): non commerciale |
| PlanarTrack (ICCV 2023, esteso su CVIU 2025, arXiv 2510.23368) | benchmark di tracking planare difficile | i migliori tracker precedenti perdono molta precisione in condizioni difficili: conferma che non conviene affidarsi a un tracker generico |
| CoTracker3, TAPNext (ICCV 2025), AllTracker (arXiv 2506.07310) | tracciamento di punti qualunque | tracciano punti con texture: sul verde uniforme non c'è nulla da seguire. CoTracker ha licenza non commerciale |
| SAM 3 / 3.1 (Meta, 2025-2026) | segmentazione con concetti testuali, anche video | requisiti non dichiarati ufficialmente; le stime della comunità (fonti secondarie) parlano di 16-24 GB per il video: **fuori portata per 6 GB**. Sulla RTX 2060 l'opzione realistica resta SAM 2.1 tiny (quella usata da WOFTSAM) |
| **CorridorKey 2.0** (Corridor Digital, 2026) | keyer neurale per green screen: alpha lineare e colore del primo piano ricostruiti (capelli, motion blur) | richiede RTX serie 30+ (bfloat16), ~5 GB di modelli (C-RADIOv4, MoGe-2, RVM). Licenza verificata: uso per progetti commerciali permesso, risultati tuoi, ma vietata ridistribuzione/integrazione. Per mani su un pannello verde la chiave a due colori della v0.2 è già adeguata |
| MatAnyone 2 (CVPR 2026), MatAnyone-E | matting video di persone senza green screen | pensati per persone intere; licenze contraddittorie nelle fonti secondarie (da verificare). Non servono con un pannello verde |
| RelightVid, Light-A-Video, UniRelight, GenCompositor (2025) | rilluminazione e compositing con modelli di diffusione video | pesanti e soprattutto **alterano l'aspetto**: per un'opera d'arte il trasferimento fisico della luce (luminanza del pannello) è preferibile, perché non inventa nulla |

Fonti: [WOFTSAM, arXiv](https://arxiv.org/abs/2602.19624) ·
[WOFTSAM, codice](https://github.com/serycjon/WOFTSAM) ·
[PlanarTrack, arXiv](https://arxiv.org/abs/2510.23368) ·
[AllTracker, arXiv](https://arxiv.org/abs/2506.07310) ·
[TAPNext, ICCV 2025](https://www.openaccess.thecvf.com/content/ICCV2025/papers/Zholus_TAPNext_Tracking_Any_Point_TAP_as_Next_Token_Prediction_ICCV_2025_paper.pdf) ·
[CorridorKey 2.0, codice e licenza](https://github.com/nikopueringer/CorridorKey2.0) ·
[MatAnyone 2, arXiv](https://arxiv.org/abs/2512.11782) ·
[Light-A-Video, arXiv](https://arxiv.org/abs/2502.08590) ·
[GenCompositor, arXiv](https://arxiv.org/abs/2509.02460) ·
[requisiti SAM 3 (fonte secondaria)](https://smeltcore.com/models/sam-3/).

**Prove su video reali.** Tre clip gratuite Mixkit (licenza "Stock Video
Free"), 1280×720 a 23.976 fps, senza audio: un telefono con schermo verde
tenuto in mano, due con crocette di tracking nere e un pollice che si muove
sullo schermo ([esempio](https://mixkit.co/free-stock-video/business-woman-holding-a-cell-phone-with-green-screen-42621/)).
Usate solo per le prove, non incluse nel repository. Risultati della v0.2:

* nessun fotogramma perso; gli angoli arrotondati dello schermo vengono
  rispettati (li decide la chiave);
* pollice e indice con bordi dritti sopra lo schermo: **gestiti** dalla v0.2
  (nella v0.1 il lato inferiore veniva agganciato al bordo del dito);
* **crocette di tracking visibili sopra il quadro** → aggiunta la rimozione
  delle piccole isole non verdi interne al pannello (ora spariscono; resta
  solo una crocetta toccata da un dito);
* trovato un difetto di robustezza: con il filtro libplacebo presente ma
  senza driver Vulkan funzionanti, un video HDR veniva letto con zero
  fotogrammi → ora si ripiega su zscale.

**Esperimenti provati e scartati in questa revisione** (misure su verità di
riferimento sintetica e su residuo/ispezione visiva dei video reali):

| Idea | Sintetico | Video reali | Esito |
|---|---|---|---|
| Controllo di coerenza con il **residuo del miglior rettangolo 3D** (solvePnP) e possibilità di ricostruire *qualunque* lato | neutro | **peggiora**: ricostruisce il lato superiore, perfettamente visibile, invece di quello coperto dal pollice | scartato: spostare *qualunque* lato può rendere il quad un rettangolo coerente, quindi la coerenza geometrica da sola non dice quale lato è falso; deve deciderlo l'evidenza (visibilità, giunzione a T) |
| **Priorità alla giunzione a T** nella scelta del lato da ricostruire (e attivazione con giunzione ≥ 0.9) | oggetto dritto: errore medio sul lato coperto 7.5 → **2.1 px**, massimo 48 → 11 px | **peggiora**: quad degeneri | scartato: su un telefono i bordi dello schermo proseguono dritti nei bordi della scocca, quindi la giunzione a T dà falsi positivi forti (> 0.9) su lati veri |

Conseguenza onesta: il caso **"oggetto con bordo dritto davanti a un intero
lato"** è risolto nelle scene del benchmark, ma in una scena diversa (oggetto
orizzontale davanti al lato inferiore di un pannello inclinato, test 540p)
l'errore resta fino a ~45 px. Le correzioni che lo risolvono sul sintetico
peggiorano i video reali, quindi non sono state adottate.

### 3.17 Scenario "reveal": di spalle, ti giri e mostri un quadro grande

È il Reel tipico degli artisti: all'inizio la persona è di spalle e regge il
quadro davanti a sé (la camera vede la schiena e il **retro** della tela con il
telaio), poi si gira lentamente e il quadro compare, prima **di taglio** (una
striscia sottile, vista quasi di lato), poi sempre più frontale. Scena di prova
dedicata: `tools/make_reveal_video.py` (persona che ruota, tela 3D con
spessore, retro e lati, z-buffer per le occlusioni tra corpo e quadro), con
preset nel benchmark (`python tools/benchmark.py --scenarios rivelazioni --render`).

**Com'era (v0.2, scena base 100×120 cm, 540×960):** errori medi sugli angoli
441 px (quadro di taglio), 427 px (in rotazione), 157 px (frontale); quadro
"inserito" in tutti i 50 fotogrammi in cui si vede solo il retro; il pannello
vero restava verde in 69 fotogrammi; PSNR rispetto al composito perfetto 10.8 dB.

**Cause** (trovate dai dati, fotogramma per fotogramma):

1. *Aggancio sbagliato all'inizio.* Senza pannello visibile, il programma
   agganciava una piccola zona verdastra dello sfondo (4 000 px, confidenza
   0.3-0.4, lati mai misurati del tutto) e imparava da lei il "colore del
   pannello".
2. *Una previsione sbagliata impedisce di vedere la verità.* Quando il quadro
   vero compariva, i punti di bordo venivano cercati vicino ai lati *previsti*
   (quelli del bersaglio sbagliato): il lato vero non veniva mai misurato e la
   ricostruzione dei lati nascosti perpetuava l'errore fino alla fine.
3. *Limiti geometrici pensati per la ricerca da zero.* Di taglio il quad vero
   ha angoli interni di 19.7° e 160.3° (a 84° di vista): scartato perché fuori
   dall'intervallo 20°-160°.
4. (Durante lo sviluppo della correzione) il tracking all'indietro, perso il
   pannello vicino al profilo, faceva una ricerca libera e riagganciava la zona
   dello sfondo.

**Correzioni:**

* **Rilevamento "forte"** (confidenza ≥ 0.6 e almeno 3 lati misurati per oltre
  metà): solo questi insegnano il colore del pannello.
* **Ri-aggancio**: se il bersaglio attuale è debole si cerca anche su tutto il
  fotogramma, senza previsione né modello di colore; un candidato forte e
  diverso, nettamente migliore, lo sostituisce (e si dimentica ciò che si era
  appreso dal bersaglio precedente).
* **Tratti deboli scartati**: un tratto di traccia senza almeno 3 rilevamenti
  forti, o molto più piccolo del tratto principale, non era il pannello:
  nessun inserimento.
* **Tracking all'indietro** (possibile perché l'analisi è offline): dal primo
  istante in cui il pannello è sicuro si torna indietro nel tempo seguendolo
  mentre si assottiglia verso il profilo. Si limita a *seguire* (nessuna
  ricerca libera) e si innestano solo misure vere e continue.
* **Soglie da inseguimento**: con una posizione prevista sono ammessi angoli
  interni fino a 6°/174° e un'area minima più piccola; la ricerca da zero resta
  severa.

* **Quadri grandi fuori inquadratura** (stessa causa, scoperta nelle varianti
  120×150 e 150×100 cm): quando un lato esce dall'inquadratura il bordo del
  fotogramma non è il bordo del quadro. Il quad deve ora **coprire tutto il
  verde visibile** e, se le proporzioni sono note (`--aspect`) o stimate in
  modo coerente, i lati mai visti vengono ricostruiti dalle proporzioni
  (prima la ricostruzione era stretta e sbagliata: errore frontale 229 px →
  10 px nella variante orizzontale).
* **Etichette degli angoli** con la rotazione nell'altro verso: il lato "alto"
  è quello con il punto medio più in alto, e un primo aggancio di taglio con
  gli angoli scambiati viene riorientato sul resto della traccia.

**Risultati** (540×960, 4 s, 120 fotogrammi: 50 di spalle, poi di taglio, in
rotazione e frontale; errore medio / massimo sugli angoli per fase; composito
confrontato con quello perfetto, con `--aspect` delle misure vere):

| Scena | di taglio | in rotazione | frontale | verde rimasto | PSNR composito |
|---|---|---|---|---|---|
| v0.2, tela 100×120 cm | 441 px | 427 px | 157 px | 69 fotogrammi | 10.8 dB |
| **tela 100×120 cm** | **3.1 / 8.4 px** | **2.5 / 7.9 px** | **0.33 / 3.9 px** | **nessuno** | **29.3 dB** |
| si gira dall'altra parte | 6.7 / 25 px | 0.74 / 4.6 px | 0.17 / 0.6 px | nessuno | 33.2 dB |
| giro veloce (~1 s) | 7.0 / 15 px | 4.0 / 12 px | 0.19 / 2.3 px | nessuno | 30.7 dB |
| grande 120×150 cm, esce dai lati | 16 / 50 px | 3.4 / 13 px | 15 / 30 px (\*) | nessuno | 13.4 dB (\*) |
| orizzontale 150×100 cm, esce dai lati | 18 / 76 px | 4.5 / 12 px | 10 / 25 px (\*) | nessuno | 14.5 dB (\*) |
| lati della tela verdi | 86 / 145 px | 9.6 / 44 px | 0.28 / 3.8 px | 15 fotogrammi di spalle, 5 di taglio, 1 in rotazione | 27.1 dB |

In tutte le varianti il quadro viene agganciato dal primo fotogramma in cui il
fronte è visibile, nessun fotogramma è perso e mentre si vede il retro il
risultato non cambia (un quad estrapolato di un fotogramma prima del reveal
esiste, ma non modifica nessun pixel: il rendering sostituisce solo il verde).
Gli errori "di taglio" riguardano 4-5 fotogrammi in cui il quadro è una
striscia sottile: lo spostamento è soprattutto *lungo* la striscia e si vede
poco. Le scene classiche (sezione 6) danno risultati identici a prima.

(\*) **Limite**: se alla fine il quadro esce dall'inquadratura da *entrambi*
i lati, la sua posizione orizzontale non si può misurare (si vedono solo i
lati alto e basso, uniformi). Le proporzioni restano esatte e non resta
verde, ma la parte visibile del dipinto può essere spostata del 2-3% della
larghezza. Il PSNR misura proprio questo spostamento del contenuto, che a
occhio non si nota perché i bordi del quadro sono fuori campo.
**Alternativa:** tenere almeno un bordo verticale nell'inquadratura.

**Lati della tela verdi** (spessore dipinto di verde): mentre si è di spalle
e quando il quadro è di taglio si vedono solo i lati verdi, che si fondono
con il fronte e restano come strisce verdi. Nessun programma sa con cosa
sostituirle (non fanno parte del quadro da inserire). **Alternativa:**
colorare di verde solo il fronte (guida alle riprese).

**Esposizione (motion blur) durante la rotazione.** Nel reveal la stima
dell'otturatore risultava troppo corta del 25-30%: con l'esposizione simulata
in modo continuo (15 istanti), otturatore vero 0.25 / 0.50 / 0.75 → stimato
0.17 / 0.36 / 0.56, quindi un quadro più nitido della scena proprio mentre
gira. Causa, verificata con una tela sottile (0.2 cm: stima 0.52, corretta):
il **lato della tela visto di sbieco**. Il lato del quadro più vicino alla
camera è quello che si muove più veloce nell'immagine, e ha attaccata la
striscia bianca dello spessore, che si muove con lui e si mescola nella
sfocatura di movimento. La larghezza misurata del bordo non segue più il
modello gaussiana ⊗ rettangolo. Correzioni:

1. **geometria**: dalla prospettiva del quad (con la focale stimata) si
   calcola per ogni lato se la faccia laterale è visibile
   (`geometry.side_face_visibility`, senza conoscere lo spessore); quei lati
   non entrano nella stima. Il lato opposto confina direttamente con lo
   sfondo e resta valido;
2. **forma del profilo**: la larghezza si misura solo su profili simmetrici,
   con il rapporto giusto tra larghezza 10-90% e 25-75%, piatti oltre la
   transizione e spiegabili come miscela di *due* colori (un terzo colore
   nella transizione tradisce la striscia o un dito).

| otturatore vero | 0.25 | 0.50 | 0.75 | 0.50 tela sottile |
|---|---|---|---|---|
| prima | 0.17 | 0.36 | 0.56 | 0.52 |
| **dopo** | **0.32** | **0.52** | **0.75** | **0.51** |

Le scene classiche non cambiano (0.62 / 0.61 / 0.66 / 0.51 contro 0.63 /
0.62 / 0.63 / 0.52) e nemmeno la nitidezza stimata sulle tre clip reali
(quasi ferme: l'otturatore lì non è misurabile né serve). Resta una
sovrastima con esposizioni brevi (0.25 → 0.32). In quel caso la sfocatura di
movimento è comunque piccola e un errore relativo grande pesa poco in pixel.

**Verifica in Full HD** (1080×1920, 8 s, 240 fotogrammi, tela 100×120 cm,
esposizione simulata con 9 istanti, `--aspect 100x120`):

| Fase | fotogrammi | agganciati | errore medio | errore massimo |
|---|---|---|---|---|
| di spalle (retro) | 100 | — (nessun pixel modificato) | — | — |
| di taglio | 10 | 10 | 7.2 px | 51 px (quasi di profilo) |
| in rotazione | 15 | 15 | **0.36 px** | 1.7 px |
| frontale | 115 | 115 | **0.17 px** | 3.5 px |

Otturatore stimato 0.57 (vero 0.50). Con 9 istanti il valore atteso è 0.56:
9 copie discrete del bordo lo allargano come un'esposizione continua più
lunga del 12%. Prima delle correzioni sul lato della tela, con 3 istanti, la
stima era 0.83. Tempi sul server di prova (solo CPU, senza GPU) per questi
8 s di Full HD: analisi 79 s, rendering e codifica 220 s. A parità di
macchina l'analisi del reveal costa circa il doppio di quella delle scene
classiche (17-25 s contro 8-10 s per 4 s a 540×960), per il ri-aggancio e il
tracking all'indietro; sulla RTX 2060 il rendering usa la GPU (sezione 6).

**Limiti che restano** (oltre ai due della tabella):

* la prova è su una scena sintetica: manca una ripresa reale di reveal;
* fotogrammi quasi di profilo: errore fino a ~50 px in Full HD lungo la
  striscia (2-3 fotogrammi per giro, quadro largo pochi pixel);
* esposizioni molto brevi (otturatore 90° o meno) vengono stimate un po'
  lunghe (0.25 → 0.32); se il motion blur sul quadro sembra eccessivo:
  `--shutter 90`.

### 3.18 Prima prova reale: foglio A4 stampato (dicembre 2026)

**Cosa è successo.** La prima ripresa reale dell'utente (pannello: un foglio
A4 stampato in casa, video arrivato via WhatsApp a 478×850, 200 fotogrammi)
è fallita: nella sua prova la sostituzione partiva solo verso il
fotogramma 130 e i fotogrammi erano rotti (chiave slavata, macchie nere,
bordo oliva). Misurato nel video, il foglio è **giallo-oliva**: R 133,
G 132, B 72, cioè `d = G − max(R,B) = −1`. Per il programma non è verde:
con la versione attuale il pannello non viene trovato in nessun fotogramma
(0/200). Le prove sintetiche con lo stesso colore lo confermano: il colore
dell'utente non viene mai trovato; un verde al limite (`d = 22`) viene
trovato ma con un errore dieci volte più grande; un verde buono (`d = 85`)
dà un risultato perfetto. La causa più probabile è la stampa (poco ciano:
un verde stampato senza abbastanza ciano diventa giallo), aggravata da una
luce calda.

**Perché non abbassare le soglie.** Per cromaticità il foglio giallo-oliva è
comunque ben separato da pelle, parete e maglione (9-20 deviazioni
standard): una modalità "pannello di qualsiasi colore" è fattibile, ma
richiede di generalizzare rilevamento, modello di colore, alpha del
rendering, screen plate e despill, tutti costruiti sulla differenza di
verde. Con un pannello giallo-oliva la separazione dalle dita (pelle
rosata, tinta vicina) resterebbe comunque peggiore. Non è affidabile: resta
un'opzione per il futuro. La soluzione concreta è **misurare il colore
prima di girare**.

**Foglio di prova e comando `verifica`** (`panel_sheet.py`, `panel_check.py`):

* 12 campioni: 6 tinte (120°-170° in sRGB, dal verde pieno al verde-azzurro,
  perché le stampanti tendono al giallo) per 2 luminosità; 4 marcatori
  ArUco 4×4 agli angoli; la carta tra i campioni fa da riferimento del
  bianco. PDF scritto direttamente, immagine a 300 dpi compressa senza
  perdita (FlateDecode): nessun artefatto JPEG sui colori;
* `verifica` trova i marcatori (ne bastano 2 su 4), raddrizza il foglio con
  l'omografia e misura le mediane nel 60% centrale di ogni campione; su un
  video usa fino a 8 fotogrammi e ne combina le misure;
* giudizio con le due misure del programma, nei valori del video:

  | giudizio | `d = G − max(R,B)` | purezza `d/G` |
  |---|---|---|
  | ottimo | ≥ 60 | ≥ 0.40 |
  | buono | ≥ 40 | ≥ 0.30 |
  | al limite | ≥ 20 | ≥ 0.20 |
  | non adatto | sotto | sotto |

  (il rilevamento parte da `d ≥ 14` e purezza ≥ 0.16, ma lì la chiave è
  pessima). Classifica: `d × min(purezza / 0.35, 1)`;
* diagnosi: **luce calda o fredda** dal bianco della carta (R/B > 1.25 o
  < 0.8); **stampa che tende al giallo** se, dopo aver tolto il colore della
  luce (divisione per la carta), la tinta dei campioni è in media più di
  25° più gialla di quella del file: poco ciano; sovraesposizione,
  colore non uniforme (riflessi);
* senza foglio di prova (cartoncino, stoffa, tela dipinta, foglio già
  stampato) cerca le zone grandi, uniformi e compatte con tinta tra 45° e
  200° (apposta anche gialle e azzurre, per spiegare perché non vanno) e
  le giudica. Sul video dell'utente trova il foglio e risponde "per la
  telecamera non è verde: il rosso è alto quanto il verde, appare
  giallo/oliva".

Provato su riprese simulate del foglio (prospettiva, luce, stampa con
poco ciano, foglio in parte fuori campo): misure entro 4 livelli dal
valore atteso, diagnosi di luce e ciano corrette.

**L'analisi spiega il fallimento.** Durante il tracking vengono tenuti 8
fotogrammi rimpiccioliti; se il pannello non si trova mai, l'analisi
giudica la zona colorata più grande e lo dice ("appare giallo/oliva");
`run` e `render` non creano un video finale identico all'originale (codice
di uscita 1). Se il pannello è trovato ma con purezza sotto 0.30, avviso
di verde debole.

**Un difetto trovato strada facendo: bersaglio sbagliato.** Riproducendo
la prova con un video sintetico dal pannello giallo-oliva, il programma ha
agganciato una piccola macchia verde dello sfondo (un'ellisse, 0.8% del
fotogramma) e ci ha inserito il quadro per tutti i 30 fotogrammi: 3
rilevamenti "forti" su 30, esattamente il minimo per non scartare il
tratto. Con un pannello riconoscibile non succede (il pannello vince), ma
con un pannello sbagliato il risultato sarebbe stato un quadro appiccicato
a una pianta. Correzione: un rilevamento è "forte" solo se ha la **forma di
un quadrilatero**. Per ogni angolo si misura il verde nel parallelogramma
che copre il 15% dei due lati adiacenti; un angolo è vuoto sotto il 30%.
Le dita possono coprirne due; gli angoli fuori dall'inquadratura (quadri
grandi) non contano. L'ellisse ha i quattro angoli vuoti (0-0.18): nessun
rilevamento forte, tratto scartato, nessun inserimento.

Verifica sul benchmark (10 scene a 540×960 da 4 s: le 4 classiche e le 6 di
reveal, compresi i quadri grandi fuori inquadratura e i lati verdi), con e
senza il controllo degli angoli: tracce **identiche** (differenza massima
0.000 px, stessi rilevamenti forti, stessi fotogrammi di aggancio). Il
controllo non tocca mai un pannello vero; toglie solo il bersaglio
sbagliato. La versione della traccia passa a 4, quindi le tracce vecchie
vengono rifatte.

### 3.19 Correzione manuale del tracciamento (dicembre 2026)

**Richiesta.** Partire dal tracciamento automatico e poter controllare e
correggere il quadro con il mouse, fotogramma per fotogramma, fino al
tracciamento completamente manuale.

**Come lo fanno i programmi di riferimento** (dalla documentazione ufficiale):

| Programma | Come si corregge | Cosa abbiamo preso |
|---|---|---|
| **Mocha Pro** (Boris FX), AdjustTrack | Prima si traccia, poi si spostano i punti di riferimento dove la traccia deriva. Ogni spostamento crea keyframe che si **sommano** alla traccia ("offset", visibili nei grafici); un punto agisce solo entro l'intervallo delle sue chiavi. Finestre di zoom, spostamento a passi di 0.1 px, pulsante "Auto" che stima la posizione | strato di correzioni sopra la traccia automatica, che resta intatta; lente d'ingrandimento; spostamento fine con le frecce; «Aggancia ai bordi» come l'"Auto" |
| **Nuke** (Foundry), keyframe tracking | Si trascina l'ancora nei fotogrammi che servono e ogni correzione è un keyframe; il tracker ricalcola tra le due chiavi più vicine; più chiavi nelle zone difficili; finestra di zoom; qualità colorata dal verde al rosso | «Ritraccia» da una chiave fino alla successiva; timeline colorata come il "semaforo"; «Prossimo dubbio» |
| **Blender**, plane track | Spostare un angolo crea una chiave ("Auto Keyframe"); il piano viene ricalcolato dalla chiave lungo il movimento fino alla chiave successiva, fondendo le due propagazioni per una transizione morbida | correzione nel **piano del pannello**, propagata lungo il movimento della traccia e interpolata tra chiavi vicine |
| **CVAT** (annotazione video) | Modalità "track": si annotano alcuni keyframe, quelli in mezzo sono interpolati; "outside" quando l'oggetto non c'è; tracker automatici (anche SAM 2) per propagare | tracciamento completamente manuale con interpolazione tra chiavi; esclusione dei fotogrammi |
| **After Effects**, corner pin | Keyframe sugli angoli; per correggere una traccia che deriva si tengono poche chiavi (una ogni ~10 fotogrammi) e le si sposta | una correzione si estende ai vicini: poche chiavi bastano |

**Modello delle correzioni** (`track_edit.py`). Strati, dal basso: traccia
automatica, fotogrammi ritracciati, chiavi dell'utente, fotogrammi esclusi.
La traccia automatica non viene mai modificata e una nuova analisi del video
conserva le correzioni (sono angoli nelle coordinate del video: valgono finché
il video è lo stesso).

* Nella chiave il quad è esattamente quello scelto.
* La correzione di una chiave si misura **nel piano del pannello**: gli angoli
  scelti espressi nelle coordinate del quad automatico (un quadrato unitario
  in prospettiva). Così segue movimento e prospettiva: spostare il lato
  sinistro del 5% resta "5%" anche quando il quadro raddoppia di dimensione
  (verificato nei test). È il principio di Blender, con la traccia
  automatica come modello del movimento.
* Tra due chiavi distanti al massimo 2 × raggio la correzione è interpolata
  linearmente (come Mocha e CVAT); altrimenti ogni correzione svanisce con
  una curva a coseno entro il raggio (12 fotogrammi, 0.4 s, regolabile).
  Diversamente da Mocha, che smette di correggere oltre l'ultima chiave,
  qui una correzione isolata non crea un gradino. Le correzioni tipiche sono
  locali (pochi fotogrammi di taglio nel reveal, una mano su un lato):
  svanendo da sole non spostano i fotogrammi lontani, dove la traccia era
  già giusta.
* Dove la traccia manca, i fotogrammi tra due ancore (chiavi o fotogrammi
  tracciati) vengono interpolati **solo se almeno una delle due è una
  chiave**. I buchi della traccia senza chiavi restano buchi: lì il tracker
  aveva deciso di non inserire (per esempio il retro della tela).
* Le esclusioni vincono su tutto.
* Una chiave su un quad quasi di taglio (area sotto 50 px²), o che sposta il
  pannello di più del 60%, vale solo nel suo fotogramma: il piano lì non è
  un riferimento affidabile.

**Editor** (`editor.py`, `editor_model.py`, `frame_cache.py`, `retrack.py`):

* fotogrammi letti una volta sola e tenuti in memoria in JPEG a 1280 px,
  come la cache in RAM di Mocha e Nuke o i proxy di Blender. Così il cursore
  e la riproduzione sono immediati e gli indici coincidono con quelli
  dell'analisi. Memoria: 7 MB per 120 fotogrammi 540×960, circa 50-60 MB per
  15 s in Full HD;
* lente 4× mentre si trascina, quadro sovrapposto in trasparenza con le
  stesse proporzioni del Reel, contorni tratteggiati dei fotogrammi vicini,
  zoom con la rotella e spostamento della vista con il tasto destro;
* timeline colorata con le chiavi, selezione di un tratto con Maiusc,
  annulla/ripeti, scorciatoie da tastiera;
* «Ritraccia»: il tracker dell'analisi riparte dalla chiave (solo
  inseguimento, senza ricerca libera) fino alla chiave successiva o al
  primo fotogramma perso. Il risultato è lisciato come nell'analisi, con la
  chiave come primo campione sicuro;
* «Aggancia ai bordi»: rilevamento con la posizione scelta come previsione;
  accettato solo se resta entro il 12% della diagonale.

**Misure** (video sintetici con verità di riferimento):

* «Aggancia ai bordi»: un angolo spostato a mano di (6, −5) px torna a
  0.01 px dalla misura automatica; con i quattro angoli spostati di 3-4 px,
  errore finale sotto 1 px rispetto alla posizione vera;
* «Ritraccia» partendo dalla posizione vera: in avanti, stessa precisione
  dell'analisi completa in ogni fotogramma (entro 0.15 px). All'indietro, su
  un tratto breve con un movimento brusco, l'errore medio resta entro
  0.2 px da quello dell'analisi;
* la finestra vera è stata provata sotto uno schermo virtuale (Xvfb, Tk 9):
  trascinamento con la lente, creazione, esclusione, annulla, aggancio,
  ritracciamento, salvataggio; dalla finestra principale le correzioni
  arrivano all'anteprima e al Reel.

**Limiti**:

* «Ritraccia» e «Aggancia ai bordi» funzionano solo con un pannello verde
  riconoscibile. Con un pannello non verde (il foglio giallo-oliva della
  3.18) resta il tracciamento a mano con le chiavi;
* nei buchi l'interpolazione tra chiavi è lineare negli angoli. Va bene per
  tratti brevi; con un pannello che si muove servono chiavi ogni pochi
  fotogrammi;
* la lente lavora sull'anteprima (al massimo 1280 px): il trascinamento ha
  una precisione di circa mezzo pixel del video. Per la precisione piena
  c'è «Aggancia ai bordi»;
* provata con Tk 9 su Linux; su Windows Python usa Tk 8.6, con gli stessi
  widget di base. Va provata sul tuo PC.

**Sviluppi valutati e non fatti**: un tracker basato sulla segmentazione
(SAM 2, licenza Apache-2.0, come in CVAT) seguirebbe anche pannelli non
verdi e propagherebbe le correzioni. È però pesante per una RTX 2060 da 6 GB
e tutto da provare. CoTracker resta escluso per la licenza non commerciale
(3.16).

## 4. Dipendenze e licenze

| Componente | Licenza | Note per la distribuzione |
|---|---|---|
| Python | PSF | libera |
| NumPy, SciPy | BSD-3-Clause | libere |
| OpenCV ≥ 4.8 (opencv-contrib-python) | Apache-2.0 | i wheel includono FFmpeg (LGPL-2.1) e, nella versione con GUI, Qt (LGPL-3.0) |
| **PyTorch** | BSD-3-Clause | i wheel CUDA includono le librerie NVIDIA (ridistribuibili secondo la licenza CUDA) |
| FFmpeg | LGPL-2.1+ / **GPL** se compilato con libx264 | le build Windows comuni (gyan.dev) sono GPL: uso personale libero; per *ridistribuire* l'eseguibile servono gli obblighi GPL |
| imageio-ffmpeg | BSD-2-Clause | scarica un binario FFmpeg GPL |
| Pillow (scritte del foglio di prova, facoltativa) | MIT-CMU | i marcatori ArUco sono già in OpenCV |
| Da evitare | | CoTracker (CC-BY-NC), **WOFTSAM** (codice CC BY-NC-SA), Ultralytics YOLO (AGPL-3.0), Robust Video Matting (GPL-3.0) |
| Non integrabili (uso solo esterno) | | **CorridorKey**: uso commerciale dei risultati permesso, ma vietato ridistribuirlo o integrarlo nel software (vedi 3.16) |

Nessun abbonamento, nessuna API a pagamento, nessun servizio cloud: dopo
l'installazione tutto funziona offline.

## 5. Rischi tecnici e mitigazioni

| Rischio | Gravità | Mitigazione | Stato |
|---|---|---|---|
| Superficie verde uniforme senza texture | alta | tracking by detection sui bordi | risolto |
| Angolo coperto da una mano | alta | rette dei lati + intersezione | risolto |
| Precisione delle linee (crominanza 4:2:0, gamma) | alta | crominanza nella posizione giusta, sub-pixel in luce lineare | **risolto (v0.2)**: 0.16 px |
| Lato intero coperto da un oggetto irregolare | media | ricostruzione, coerenza globale, Hermite + **(v0.2)** geometria del rettangolo | **risolto (v0.2)**: 1.5 s di occlusione con il pannello che si inclina, da 41 a 2.7 px |
| Memoria che cresce durante il rendering (GPU con riserva estesa nella RAM, Windows) | alta | campioni a gruppi, riserva limitata | **risolto (v0.2)**: da 12.5 a 2.7 GB |
| Lato intero coperto da un oggetto con **bordo dritto** | media | giunzione a T + vincolo "solo accorciare" + coerenza | **parziale**: ≤ 2.5 px nelle scene del benchmark, fino a ~45 px con un oggetto orizzontale davanti a un pannello inclinato (vedi 3.16) |
| Marcatori di tracking, macchie, riflessi sul pannello | media | piccole isole non verdi interne sostituite come il pannello | **risolto**, provato su video reali (resta una crocetta toccata da un dito) |
| Video HDR su PC senza driver Vulkan | media | libplacebo usato solo se Vulkan si inizializza davvero, altrimenti zscale | **risolto** |
| Verde saturo dello sfondo attaccato al pannello | media | modello di colore del pannello, raggruppamento dei verdi; nel rendering chiave a due colori e despill guidati dalla tinta | **risolto (v0.2)** (resta irrisolvibile un verde *identico* al pannello) |
| Sfocatura di movimento | media | motion blur con esposizione stimata; lati con lo spessore della tela visibile esclusi dalla stima | **risolto (v0.2)**; nel reveal stima corretta da −30% a ±0.03 (resta +0.07 con esposizioni brevi, 3.17) |
| Quadro più nitido/pulito della scena | media | nitidezza stimata, grana | **risolto (v0.2)** |
| Bordi delle dita "mangiati" o con alone | media | chiave a due colori in luce lineare, despill | **risolto (v0.2)** |
| Video HDR dell'iPhone | media | libplacebo/zscale | **gestito e testato (v0.2)** su un video HLG generato; da provare su un file reale |
| Video verticali (rotazione nei metadati) | media | rotazione e posizione della crominanza | **testato (v0.2)** |
| Frame rate variabile dei telefoni | media | frame rate costante in lettura | gestito |
| Pannello lucido con riflessi | media | — | da evitare in ripresa (guida) |
| Pannello stampato che per la telecamera non è verde (prima prova reale: giallo-oliva) | alta | foglio di prova con 12 verdi e comando `verifica`; l'analisi spiega il fallimento e non crea il video | **gestito** (3.18); resta da provare con un pannello adatto |
| Oggetto verde dello sfondo agganciato quando il pannello non si riconosce | alta | rilevamento "forte" solo con forma da quadrilatero (angoli pieni) | **risolto** (3.18) |
| Errori del tracciamento in punti difficili (quadro di taglio, lato coperto, pannello perso) | media | editor: chiavi trascinate col mouse, aggancio ai bordi, ritraccia da una chiave, esclusioni, tracciamento a mano | **gestito** (3.19); da provare sul tuo PC (Tk 8.6) |
| Pannello curvo (cartoncino che si flette) | bassa | la chiave decide i bordi visibili (maschera allargata di 2 px) | da verificare su riprese reali |

## 6. Risultati misurati

Il sistema è misurato su video sintetici con **verità di riferimento**
(`tools/make_synthetic_video.py`), ora con formazione dell'immagine
**fisicamente corretta**: scena, sfocatura dell'obiettivo e di movimento
composte in luce lineare, poi curva gamma BT.709, YUV 4:2:0 con crominanza
"left" e compressione H.264 (crf 20). Il generatore precedente mescolava i
colori sui valori gamma: premiava proprio la soglia sbagliata e nascondeva
metà dell'errore reale.

`tools/benchmark.py` confronta anche il risultato finale con il **composito
perfetto**: lo stesso fotogramma sintetico con il quadro "stampato" sul
pannello (stessa luce, mani, ombre, motion blur e grana; quadro reso con
anti-aliasing 3×3). PSNR in dB, più alto è meglio.

### Reel Full HD verticali da 15 s (1080×1920, 30 fps)

Quattro scene da 450 fotogrammi, **versione originale (v0.1) → versione
attuale**. Qualità del composito su un fotogramma ogni 5 (90 per scena).
Portatile con i7-9750H e RTX 2060 (6 GB), codifica libx264.

| Scena | errore medio angoli | errore massimo | lato coperto (max) | PSNR composito | PSNR bordi | PSNR bordi mani |
|---|---|---|---|---|---|---|
| standard (mani, angolo e lato coperti) | 7,40 → **0,19** px | 200,1 → **2,7** px | 200,1 → **2,7** px | 19,1 → **34,8** dB | 20,3 → **29,2** dB | 18,5 → **26,4** dB |
| oggetto dritto davanti a un lato | 5,62 → **0,17** px | 83,8 → **1,3** px | 83,8 → **1,3** px | 20,2 → **35,2** dB | 20,7 → **29,2** dB | 19,6 → **26,5** dB |
| pianta verde attaccata al pannello | 383,5 → **0,16** px | 1382,7 → **1,3** px | — | 10,2 → **35,0** dB | 13,0 → **27,5** dB | 14,8 → **26,3** dB |
| movimento veloce (2.5×) | 1,61 → **0,26** px | 7,6 → **1,8** px | — | 20,8 → **35,0** dB | 20,4 → **29,1** dB | 21,1 → **26,4** dB |

| Scena | tremolio | aspetto (vero 0,8) | otturatore (vero 0,5) | analisi | rendering + codifica |
|---|---|---|---|---|---|
| standard | 0,187 → **0,082** px | 0,7999 | 0,69 | 77 → **31 s** | 99 → **38 s** |
| oggetto dritto | 0,407 → **0,072** px | 0,8000 | 0,69 | 65 → **27 s** | 96 → **38 s** |
| pianta verde | 1,022 → **0,073** px | 0,8000 | 0,71 | 51 → **27 s** | 88 → **38 s** |
| movimento veloce | 0,300 → **0,110** px | 0,7998 | 0,54 | 62 → **29 s** | 104 → **41 s** |

Note:

* **errore massimo**: l'angolo più sbagliato dell'intero video. **Lato
  coperto**: 1.5 s (44 fotogrammi) con il lato inferiore nascosto mentre il
  pannello si inclina; nella scena "oggetto dritto" il bordo dell'oggetto è
  perfettamente rettilineo (il caso più difficile per il rilevamento).
* **PSNR**: rispetto al composito perfetto. Nella fascia di ±3 px attorno ai
  lati il limite pratico è ~29 dB, dato dalla compressione H.264 e dalla
  crominanza 4:2:0 del video di partenza. Accanto alla pianta verde (27.5 dB)
  la crominanza 4:2:0 sfuma su 2 px anche il confine tra due verdi.
* **Otturatore**: nelle scene lente i video di prova simulano l'esposizione
  con 3 istanti, che allargano il bordo come un'esposizione continua √2 volte
  più lunga (0.5 · √2 = 0.71): la stima ~0.7 è corretta *per quei video*.
  Scena veloce (9 istanti): 0.54. Esposizione continua simulata con 15
  istanti: 0.48 (vedi 3.9).
* **Memoria**: ~2.7 GB di RAM del processo durante il rendering (contesto
  CUDA compreso); prima della correzione descritta in 3.12, 12.5 GB.
* La versione originale lavorava solo sulla CPU; i tempi dipendono anche dal
  carico del PC durante la misura.

### Video brevi 540×960 da 4 s (usati durante lo sviluppo)

Stesse quattro scene, 120 fotogrammi; l'occlusione del lato dura solo 11
fotogrammi (per questo i video brevi non mostravano il problema delle
occlusioni lunghe). Versione originale → versione attuale.

| Scena | errore medio angoli | errore massimo | PSNR composito | PSNR bordi | PSNR bordi mani |
|---|---|---|---|---|---|
| standard | 0,98 → **0,16** px | 2,5 → **0,4** px | 21,6 → **34,1** dB | 21,2 → **29,7** dB | **28,5** dB |
| oggetto dritto | 0,95 → **0,16** px | 2,5 → **0,5** px | 21,5 → **34,1** dB | 21,2 → **29,7** dB | **28,6** dB |
| pianta verde | 72,2 → **0,16** px | 473,3 → **0,6** px | 11,8 → **33,7** dB | 14,6 → **28,0** dB | **28,6** dB |
| movimento veloce | 1,05 → **0,17** px | 2,9 → **1,0** px | 21,2 → **34,5** dB | 21,0 → **29,4** dB | **28,4** dB |

(La versione originale del benchmark non misurava i bordi delle mani.)

## 7. Roadmap

| Fase | Contenuto | Stato |
|---|---|---|
| 1 | rilevamento del rettangolo verde, angoli, omografia | fatto |
| 2 | tracking temporale, prospettiva, recupero, smoothing, lati nascosti | fatto |
| 3 | occlusioni: chiave morbida, despill, luce, composizione additiva | fatto |
| 3c | motion blur sintetico sull'immagine inserita | **fatto (v0.2)**, con esposizione stimata |
| 3d | precisione: crominanza, luce lineare, modello di colore, giunzione a T | **fatto (v0.2)** |
| 3e | rendering su GPU, chiave a due colori, nitidezza, HDR con libplacebo | **fatto (v0.2)** |
| 3f | ricerca sullo stato dell'arte, prove su video reali, rimozione dei marcatori | **fatto** (3.16) |
| 3b | modalità assistita ArUco/AprilTag | da fare (facoltativa) |
| 4 | segmentazione AI per pannello bianco | da fare (facoltativa) |
| 5 | finestra del programma (scelta dei file, anteprima, esportazione di più quadri, annulla) | **fatto** (tkinter) |
| 5b | correzione manuale degli angoli nella finestra | da fare |

**Prossimo passo consigliato:** provare il programma su una ripresa reale
(con il video di debug) e tarare i parametri sui risultati.
