# Predizione dei fattori di trascrizione

Infrastruttura sperimentale di tesi per confrontare StrucTFactor con possibili rappresentazioni proteiche basate su ESM. Il benchmark iniziale è D(rl,nr,3), con **2.540 proteine**, di cui **635 TF** e **1.905 non-TF**. Le medie pubblicate da Liebold et al. sono **MCC 0.686**, **AU-ROC 0.905** e **AU-PRC 0.839** su cinque test set. Il PDF è nella directory superiore alla repository. [Paper](https://doi.org/10.1093/bioinformatics/btae762)

## Installazione

Eseguire i comandi dalla directory che contiene questo README. Gli esempi sono per Linux con Python 3.10 e presuppongono che `python3.10` sia nel PATH. Le versioni dirette sono fissate in `requirements.txt` e `configs/*.txt`. Per registrare anche le dipendenze transitive effettive conservare l'output di `pip freeze` con ogni esecuzione. Per GPU NVIDIA usare una wheel CUDA compatibile con il driver della macchina. [Wheel PyTorch](https://pytorch.org/get-started/previous-versions/#v260)

```bash
PYTORCH_INDEX=https://download.pytorch.org/whl/cpu
# Per GPU NVIDIA con driver compatibile, usare https://download.pytorch.org/whl/cu124

python3.10 -m venv .venv
.venv/bin/python -m pip install torch==2.6.0 --index-url "$PYTORCH_INDEX"
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q

python3.10 -m venv .venv-baseline
.venv-baseline/bin/python -m pip install torch==2.6.0 --index-url "$PYTORCH_INDEX"
.venv-baseline/bin/python -m pip install -r configs/baseline.txt
```

L'ambiente isolato della baseline usa versioni Python e PyTorch moderne per il launcher. Il file storico `vendor/StrucTFactor/stf.yml` degli autori specifica Python 3.6.12, PyTorch 1.10.2 e scikit-learn 0.21.3. Per una riproduzione storica si può provare l'ambiente Conda a parte, eseguendo il codice originale in quel checkout. Prima di addestrare verificare che gli indici prodotti con quell'ambiente coincidano con i test set pubblicati. Il setup Conda storico non è stato collaudato qui. [Ambiente storico](https://github.com/lieboldj/StrucTFactor/blob/c1333b37c0d0c0864b3d3c0985c431edd0da98ef/stf.yml)

## Acquisizione dei dati e dei pesi

Lo script acquisisce il commit StrucTFactor `c1333b37c0d0c0864b3d3c0985c431edd0da98ef` in `vendor/StrucTFactor`. Il checkout contiene il PDB di esempio e un modello per inferenza singola. Le dimensioni Figshare osservate sono 400.637.276 byte per i dataset e 4.267.415.464 byte per l'archivio pesi e risultati. I comandi scaricano il solo archivio dati e prelevano i due file necessari dall'archivio grande tramite richieste HTTP Range. `--max-bytes` nell'estrazione limita la dimensione decompressa e `--max-transfer` limita il traffico Range. [Commit StrucTFactor](https://github.com/lieboldj/StrucTFactor/commit/c1333b37c0d0c0864b3d3c0985c431edd0da98ef) · [Link ufficiali degli archivi](https://github.com/lieboldj/StrucTFactor/blob/c1333b37c0d0c0864b3d3c0985c431edd0da98ef/download_data.py)

```bash
.venv/bin/python -m scripts.acquire_baseline source
.venv/bin/python -m scripts.acquire_baseline info datasets
.venv/bin/python -m scripts.acquire_baseline info weights
.venv/bin/python -m scripts.acquire_baseline download datasets --max-bytes 410000000
.venv/bin/python -m scripts.acquire_baseline extract data/archives/datasets.zip \
  data_bib/AFfiltered/03_norm_Com.fasta data/strucTFactor/03_norm_Com.fasta --max-bytes 1000000
.venv/bin/python -m scripts.acquire_baseline extract data/archives/datasets.zip \
  data_bib/uniprot/04_final/AFall_spatial_str.tsv data/strucTFactor/AFall_spatial_str.tsv --max-bytes 180000000

member=results/CV_AFfiltered_expTFs_clu03_norm_spatial0_Com
.venv/bin/python -m scripts.acquire_baseline fetch-member weights "$member/prediction_result.tsv" \
  data/strucTFactor/published_predictions.tsv --max-bytes 100000 --max-transfer 2000000
.venv/bin/python -m scripts.acquire_baseline fetch-member weights "$member/own_model0.pt" \
  models/strucTFactor/own_model0.pt --max-bytes 6000000 --max-transfer 6000000
```

Se il fold 0 è già disponibile, acquisire selettivamente i quattro checkpoint mancanti. Il limite di trasferimento si applica a ciascuna invocazione e comprende i range ZIP richiesti per individuare ed estrarre il membro.

```bash
member=results/CV_AFfiltered_expTFs_clu03_norm_spatial0_Com
for fold in 1 2 3 4; do
  checkpoint="models/strucTFactor/own_model${fold}.pt"
  [ -f "$checkpoint" ] && continue
  .venv/bin/python -m scripts.acquire_baseline fetch-member weights \
    "$member/own_model${fold}.pt" "$checkpoint" \
    --max-bytes 6000000 --max-transfer 6000000 || break
done
```

Lo SHA-256 osservato per `datasets.zip` è `dca93dc54af4b5daa8980ea226f67e36329f847d19c9ea591df6470e7c5b7e1c`. Il comando `download weights --max-bytes 4300000000` è disponibile se serve l'intero archivio e si è verificato spazio e traffico. L'acquisizione crea solo file nuovi. Se i file sono già presenti, saltare i relativi comandi.

## Dataset e protocollo

```bash
.venv/bin/python -m scripts.prepare_data data/strucTFactor/03_norm_Com.fasta data/processed-published \
  --published-predictions data/strucTFactor/published_predictions.tsv
```

La procedura verifica accession UniProt, campo `TF=0/1`, lunghezze 1–1.000, alfabeto di 20 aminoacidi, duplicati e conflitti. I dati invalidi bloccano lo split. Il FASTA originale viene letto nell'ordine degli autori. L'esportazione produce `dataset.fasta`, `audit.json`, `statistics.json` e `splits.json` con accession, provenienza e hash del FASTA.

- Il TSV depositato con i pesi fornisce i **test set originali** di StrucTFactor, ciascuno con 508 proteine, di cui 127 TF. Il manifest versionato in `configs/strucTFactor_splits.json` conserva gli accession nell’ordine pubblicato, le etichette verificate con il FASTA e gli SHA-256 delle fonti.
- Le assegnazioni originali **training/validation non sono state trovate** negli archivi ispezionati. Da ciascun complemento dei test set si ricavano 1.828 proteine per training e 204 per validation con `train_test_split` stratificato, seed 42 e arrotondamento per eccesso per la validation. Le proporzioni nominali sono 72%/8%/20%. Il manifest registra questa origine mista.
- Con `--original-splits FILE` si può conservare un manifest esterno verificato contenente `source` e `folds`, ciascuno con le liste `train`, `validation` e `test`. Senza sorgenti esterne si rigenerano anche i test con `StratifiedKFold`, marcandoli come rigenerati. Con scikit-learn 1.5.0 la sovrapposizione con i test pubblicati è risultata fra 92 e 116 accession per fold su 508.
- Ogni fold è una partizione senza sovrapposizioni e ogni proteina entra una volta nei test. Il controllo dei duplicati esatti integra il dataset non ridondante degli autori. Il codice non ricalcola le similarità MMseqs2. Usare il test solo per la valutazione finale di ciascun fold. [Sezioni 2.4 e 2.8 del paper](https://doi.org/10.1093/bioinformatics/btae762)

## Baseline StrucTFactor

Per l’inferenza su tutti i fold usare `--checkpoint-dir`. Il launcher carica `own_modelN.pt` nel fold `N` e usa il manifest versionato per le partizioni. Per il solo fold 0 usare `--checkpoint models/strucTFactor/own_model0.pt` e una directory di output dedicata. La struttura secondaria è già nel TSV. Il launcher salva le partizioni, gli score a piena precisione e un `run.json` con i checkpoint, il seed e la modalità deterministica.

```bash
.venv-baseline/bin/python -m scripts.baseline_cv \
  data/strucTFactor/03_norm_Com.fasta data/strucTFactor/AFall_spatial_str.tsv \
  results/baseline-official --checkpoint-dir models/strucTFactor --run

.venv/bin/python -m scripts.evaluate results/baseline-official-eval \
  results/baseline-official/predictions_{0,1,2,3,4}.csv \
  --manifest configs/strucTFactor_splits.json \
  --published-predictions data/strucTFactor/published_predictions.tsv
```

Fornire i cinque CSV nell’ordine dei fold. Per valutare un solo CSV usare `--fold N` (default 0). Con `--manifest` l’evaluator richiede esattamente gli accession e le etichette del test set indicato e accetta righe in qualsiasi ordine. Il confronto con il TSV degli autori usa il manifest versionato come default e registra divergenze di classe, scarti assoluti medio e massimo e quanti score superano la tolleranza di arrotondamento di 0,00005.

`--config` legge `seed` e `deterministic` da `configs/experiment.json` per impostare Python, NumPy e PyTorch. Gli split congelati conservano il seed con cui sono stati generati. Senza `--run` il comando mostra soltanto il piano. I default del percorso di training già esistente sono 50 epoche, batch 128, learning rate 0.001 ed early stopping a 100 epoche. `--all-folds` attiva cinque fold in quel percorso. `--device cuda:0` seleziona la GPU. [Launcher originale](https://github.com/lieboldj/StrucTFactor/blob/c1333b37c0d0c0864b3d3c0985c431edd0da98ef/strucTFactor/run_cross_val.sh)

Su Debian o Ubuntu si può installare DSSP con `sudo apt-get install dssp`. Per un PDB singolo usare `predictTFwithStrucTFactor.py` del checkout con il checkpoint incluso. Il comando upstream cerca un eseguibile chiamato `dssp`. Con DSSP 4.0.4 il PDB di esempio richiede `HEADER` e `CRYST1`. Si può preparare una copia con la funzione `pdb_for_dssp`, che preserva le coordinate e inserisce la cella convenzionale per PDB senza dati cristallografici.

```bash
mkdir -p results/baseline-example
.venv/bin/python -c 'from pathlib import Path; from src.features.structure import pdb_for_dssp; p=Path("vendor/StrucTFactor/strucTFactor/example.pdb"); Path("results/baseline-example/example.pdb").write_text(pdb_for_dssp(p.read_text()))'
# Aggiungere al PATH il comando dssp o un alias eseguibile a mkdssp.
(cd vendor/StrucTFactor/strucTFactor && ../../../.venv-baseline/bin/python predictTFwithStrucTFactor.py \
  -i ../../../results/baseline-example/example.pdb -ckpt strucTFactor_model.pt -g cpu \
  -o ../../../results/baseline-example/prediction.tsv)
```

## Infrastruttura sperimentale e metriche

Caricare `ExperimentConfig` da `configs/experiment.json`, quindi chiamare `seed_everything` **prima** di costruire modello e loader. `ProteinDataset` e `make_loader` restituiscono accession, sequenze grezze ed etichette. Il futuro encoder può essere applicato in un collator personalizzato o in `forward(model, inputs, device)`. `fit` riapplica seed e modalità deterministica all’avvio e accetta un modello con un logit per proteina, registra train e validation in JSONL e salva `best.pt` per loss di validation e `last.pt`. `load_checkpoint` ripristina modello, epoca e, se richiesto, ottimizzatore. La ripresa bit-per-bit richiederebbe anche stato RNG e stato del loader. Per il test usare il checkpoint selezionato e scrivere le predizioni con `export_predictions`.

`scripts.evaluate` accetta un CSV o cinque CSV di test con accession disgiunti e colonne `accession,label,score`. Produce JSON e PNG ROC/PR. AU-ROC e AU-PRC usano score continui. L'evaluator ufficiale definisce AU-PRC mediante **Average Precision**, ossia la somma delle precisioni pesate dagli incrementi di recall. Per tutte le metriche binarie un TF ha score **> 0.5**. La matrice ha righe reali e colonne predette, ordinate come non-TF, TF. Un denominatore nullo dà `null`. AU-ROC è indefinita senza entrambe le classi e AP senza positivi. L'aggregazione usa media e deviazione standard di popolazione dei valori definiti e riporta il conteggio dei fold validi. L'evaluator locale calcola MCC e AP anche quando una cella della matrice vale zero, se la metrica resta definita. [Evaluator ufficiale](https://github.com/lieboldj/StrucTFactor/blob/c1333b37c0d0c0864b3d3c0985c431edd0da98ef/strucTFactor/deeptfactor/evaluationcv.py)

## Smoke test ESM

Gli script usano le catene A di crambina e ubiquitina, con 46 e 76 residui. La cache si può tenere nella directory locale ignorata da Git. Entrambi gli script richiedono `--allow-download` per ottenere pesi mancanti. [Crambina](https://www.rcsb.org/structure/1CRN) · [Ubiquitina](https://www.rcsb.org/structure/1UBQ)

```bash
export HF_HOME="$PWD/.cache/huggingface"
.venv/bin/python -m pip install -r configs/esm.txt
.venv/bin/python -m scripts.smoke_esm2 results/smoke-esm2 --device cpu --allow-download
```

ESM-2 usa la variante da 8M parametri nel port Transformers con revisione fissata e pesi safetensors, circa 31,4 MB. Produce un array NumPy di 320 componenti per residuo, escludendo i token speciali e verificando forma e valori finiti. [Pesi ESM-2](https://huggingface.co/biohub/esm2_t6_8M_UR50D/tree/c731040fcd8d73dceaa04b0a8e6329b345b0f5df)

```bash
python3.10 -m venv .venv-esmfold
.venv-esmfold/bin/python -m pip install torch==2.6.0 --index-url "$PYTORCH_INDEX"
.venv-esmfold/bin/python -m pip install -r configs/esmfold.txt
mkdssp --version
.venv-esmfold/bin/python -m scripts.smoke_esmfold results/smoke-esmfold \
  --device cuda:0 --dssp mkdssp --allow-download
```

ESMFold v1 usa il port Transformers in ambiente isolato e la revisione fissata dallo script. Il solo checkpoint richiede **8,44 GB** di download e spazio in cache. Verificare anche la memoria di caricamento e la VRAM prima di eseguirlo. È disponibile `--device cpu`, con conversione dello stem a float32 e maggiore fabbisogno RAM. Lo script salva PDB e CSV DSSP e confronta la sequenza e la copertura con l'input. La scelta del port evita le dipendenze OpenFold e CUDA compilate del pacchetto nativo per questo smoke test. [Pesi ESMFold](https://huggingface.co/biohub/esmfold_v1/tree/75a3841ee059df2bf4d56688166c8fb459ddd97a) · [Codice ESM](https://github.com/facebookresearch/esm)

## Verifica e decisioni aperte

Con il checkpoint ufficiale del fold 0 e PyTorch 2.6.0 CPU sono stati ottenuti **MCC 0.7270**, **AU-ROC 0.9101** e **AU-PRC 0.8388**. Per tutte le 508 proteine coincidono identificativi, etichette e classi pubblicate. Lo scarto massimo assoluto sui punteggi depositati è 0.000049904, entro la tolleranza di 0.00005. Il manifest è stato verificato contro gli identificativi e le etichette pubblicati per tutti i cinque fold. In questa esecuzione la risoluzione DNS di Figshare ha impedito il download dei checkpoint dei fold 1–4, per i quali restano da eseguire inferenza e confronto degli score. L’inferenza di esempio con il checkpoint incluso e DSSP 4.0.4 è riuscita. ESM-2 ha prodotto matrici 46×320 e 76×320 su CPU. La ri-istruzione della baseline e l’inferenza ESMFold end-to-end restano da eseguire. La macchina di verifica aveva solo CPU, circa 7 GiB di RAM disponibile e nessuna GPU CUDA.

Da concordare con il relatore l'uso di ESM-2, ESMFold o di una combinazione, la variante e il livello di lettura di ESM-2, il trattamento di qualità/coverage di ESMFold e l'accettabilità di rigenerare training e validation a parità di test originali. Se servono assegnazioni storiche esatte per tutti i ruoli, occorre ottenere i manifest dagli autori o risalire all'ambiente e al run che li hanno prodotti.

Il codice e il paper StrucTFactor sono attribuiti a Liebold et al. secondo CC BY 4.0. ESM e i pesi usati per gli smoke test riportano licenza MIT. Gli artefatti originali vengono acquisiti localmente e restano esclusi dal versionamento. [Licenza StrucTFactor](https://github.com/lieboldj/StrucTFactor/blob/c1333b37c0d0c0864b3d3c0985c431edd0da98ef/LICENSE) · [Licenza ESM](https://github.com/facebookresearch/esm/blob/main/LICENSE)
