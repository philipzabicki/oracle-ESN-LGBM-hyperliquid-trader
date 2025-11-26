oracle-esn-lgbm-trader/
├── README.md
├── pyproject.toml                 # src-layout + editable install (rozwiązuje importy)
├── .gitignore
├── .github/workflows/ci.yml
├── schemas/                       # JSON Schema do walidacji configów
│   ├── features.schema.json
│   ├── esn.schema.json
│   ├── lgbm.schema.json
│   └── hpo.schema.json
├── configs/
│   ├── registry.json              # rejestr 14 TF + ścieżki configów
│   ├── shared/
│   │   ├── data.json              # ścieżki, symbol, cache, fee/slip, itp.
│   │   ├── oracle.json            # GA: liczba okien, fitness, seed
│   │   └── lgbm.json              # paramy bazowe LGBM (GPU/CPU, eval, early_stop)
│   └── intervals/
│       ├── 1m/
│       │   ├── features.json      # *tylko* parametry TA dla 1m (3 biny × 5 setów / wskaźnik)
│       │   ├── esn.json           # hiperparametry ESN dla 1m
│       │   └── hpo_esn.json       # przestrzeń Optuny dla ESN (sampler/pruner)
│       ├── 3m/
│       │   ├── features.json
│       │   ├── esn.json
│       │   └── hpo_esn.json
│       └── ... (aż do 1M)
├── data/
│   ├── raw/                       # zrzuty z Binance/HL (gitignored)
│   └── processed/                 # po feature_generation (gitignored)
├── artifacts/
│   ├── features_meta/             # meta: hashe features.json → lista kolumn, mapowania
│   ├── esn/
│   │   ├── 1m/
│   │   │   └── v2025-11-03_01/    # wersje modelu
│   │   │       ├── model.pkl
│   │   │       ├── scaler.pkl
│   │   │       ├── config_hash.json
│   │   │       └── columns.json   # kolejność featurów do inference
│   │   └── ...
│   └── lgbm/
│       └── v2025-11-03_01/
│           ├── model.txt
│           ├── features_used.json
│           └── config_hash.json
├── src/
│   └── oracle_esn_lgbm_trader/    # *pakiet* — importy absolutne typu oracle_esn_lgbm_trader.x
│       ├── __init__.py
│       ├── utils/
│       │   ├── io_json.py         # load_json, dump_json, jsonschema_validate
│       │   ├── hashing.py         # sha256(config) → hash, ścieżki artefaktów
│       │   └── time_sync.py       # “candle_complete”, alignment TF
│       ├── data/
│       │   ├── binance_loader.py
│       │   └── hyperliquid_loader.py
│       ├── oracle/
│       │   ├── ga_runner.py       # okna, GA, fitness “po kosztach”
│       │   └── label_assembler.py # sklejanie 100 osobników → 1 sekwencja + credit assignment
│       ├── features/
│       │   ├── feature_generation.py  # buduje macierz cech na podstawie features.json (per TF)
│       │   └── naming.py              # konwencje nazw kolumn, fingerprint paramów
│       ├── esn/
│       │   ├── models.py          # ESN + wariant A/B targetu
│       │   ├── train.py           # trening ESN per TF
│       │   └── hpo.py             # Optuna dla ESN (study per TF)
│       ├── lgbm/
│       │   ├── train.py           # stacking/meta-labeling, GPU on/off
│       │   └── infer.py
│       └── bot/
│           ├── runtime_state.py   # stan pozycji, rolling buffory per TF
│           ├── feature_builder.py # buduje cechy live wg *tych samych* features.json
│           ├── esn_runner.py      # ładuje 14 ESN, zwraca wektor sygnałów
│           ├── decision.py        # LGBM inference + reguły risk (min notion., spread, lev cap)
│           └── executor.py        # zlecenia HL (open/close/flip), retry, idempotencja
├── scripts/
│   ├── fetch_binance.py           # CLI: pobierz klines per TF
│   ├── build_oracle.py            # GA + sklejenie + zapis labeli
│   ├── make_features.py           # generuje macierz cech (per TF) → artifacts/features_meta
│   ├── train_esn_one.py           # --interval 1h | --all (korzysta z configs/intervals/<TF>)
│   ├── hpo_esn.py                 # odpala Optunę według hpo_esn.json (sampler/pruner/storage)
│   ├── train_lgbm.py
│   └── run_bot.py                 # pętla 1m: build features → ESN → LGBM → HL
└── tests/
    ├── test_configs_validation.py  # walidacja JSON schema
    ├── test_feature_generation.py
    ├── test_esn_training.py
    └── test_bot_pipeline.py
