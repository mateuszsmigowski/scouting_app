# Machine Learning Scouting Platform

Platforma skautingowa oparta na uczeniu maszynowym, służąca do profilowania, wyszukiwania i analizy statystycznej zawodników piłki nożnej.

---

## 1. Wymagania i Instalacja

Aby uruchomić projekt lokalnie, należy utworzyć wirtualne środowisko i zainstalować wymagane pakiety.

### Przygotowywanie środowiska

```bash
python -m venv .venv
.\.venv\Scripts\activate
```

```
python3 -m venv .venv
source .venv/bin/activate
```
```
pip install -r requirements.txt
```

## 2. Uruchamianie projektu

Architektura projektu wymaga uruchomienia kroków w określonej kolejności. Aplikacja Streamlit korzysta z wcześniej przygotowanego pliku `players_data_hybrid.csv` oraz artefaktów zapisanych w folderze `artifacts/`.

```mermaid
flowchart TD
    classDef default fill:#f8f9fa,stroke:#ced4da,stroke-width:2px,rx:10px,ry:10px,color:#212529;
    classDef db fill:#e3f2fd,stroke:#90caf9,stroke-width:2px,rx:10px,ry:10px,color:#0d47a1;
    classDef proc fill:#e8f5e9,stroke:#a5d6a7,stroke-width:2px,rx:15px,ry:15px,color:#1b5e20;
    classDef artifact fill:#fff3e0,stroke:#ffcc80,stroke-width:2px,rx:10px,ry:10px,color:#e65100;
    classDef ui fill:#f3e5f5,stroke:#ce93d8,stroke-width:2px,rx:8px,ry:8px,color:#4a148c;

    subgraph OFFLINE_1 [Step 1: Metadata Update]
        BASE[(Historical CSV 24/25)]:::db
        FBREF[(FBref via soccerdata)]:::db
        UPDATE(Soft metadata update\nAge, Squad, League):::proc
        HYBRID[(players_data_hybrid.csv)]:::db

        BASE --> UPDATE
        FBREF --> UPDATE
        UPDATE --> HYBRID
    end

    subgraph OFFLINE_2 [Step 2: Data Preparation & Artifacts]
        HYBRID_IN[(players_data_hybrid.csv)]:::db
        CLEAN(Cleaning & feature engineering):::proc
        TRAIN(Artifact building\nStandardScaler, IsolationForest):::proc
        ARTIFACTS{{Artifacts\nscaler*.pkl, model_if*.pkl, feature_columns*.pkl}}:::artifact
        CLEANDB[(players_clean*.csv)]:::db

        HYBRID_IN --> CLEAN
        CLEAN --> TRAIN
        TRAIN --> ARTIFACTS
        TRAIN --> CLEANDB
    end

    subgraph ONLINE [Application]
        UI_IN[User Interface\nFilters, player selection, weights]:::ui
        LOAD(Load cached data and artifacts):::proc
        LOGIC(Algorithms\nk-NN / TOPSIS / Isolation Forest):::proc
        UI_OUT[Tables, market values, charts]:::ui

        UI_IN --> LOAD
        LOAD --> LOGIC
        LOGIC --> UI_OUT
    end

    HYBRID --> HYBRID_IN
    CLEANDB --> LOAD
    ARTIFACTS --> LOAD
```

### Krok 1: Aktualizacja metadanych

Skrypt `update_metadata.py` aktualizuje wiek, klub i ligę zawodników jako soft update. Źródłem danych wejściowych jest baza CSV, a bieżące metadane są pobierane z FBref przy użyciu biblioteki `soccerdata`.

```bash
python update_metadata.py
```

Po wykonaniu tego kroku powstaje plik `data/players_data_hybrid.csv`.

### Krok 2: Przygotowanie danych i budowa artefaktów

Skrypt `prepare_data.py` filtruje rekordy, tworzy metryki per 90 minut, przygotowuje osobne zbiory dla zawodników z pola i bramkarzy, a następnie zapisuje artefakty modeli oraz oczyszczone pliki CSV.

```bash
python prepare_data.py
```

Po wykonaniu tego kroku w katalogu `artifacts/` powinny znaleźć się między innymi:

- `players_clean.csv`
- `players_clean_gk.csv`
- `scaler.pkl`
- `scaler_gk.pkl`
- `model_if.pkl`
- `model_if_gk.pkl`
- `feature_columns.pkl`
- `feature_columns_gk.pkl`

### Krok 3: Uruchomienie aplikacji Streamlit

Aplikacja korzysta z wcześniej zapisanych danych oraz artefaktów. Dane tabelaryczne mogą być cache'owane przez `st.cache_data`, a zasoby takie jak modele i scallery przez `st.cache_resource`.

```bash
streamlit run app.py
```

Po uruchomieniu aplikacji interfejs powinien otworzyć się w przeglądarce.

---

## 3. Architektura Danych

Projekt bazuje na danych statystycznych z portalu FBref. Z ponad 100 kolumn na razie wybrano najważniejsze, aby zachować skuteczność algorytmów odległościowych i uprościć interfejs graficzny do kilkunastu priorytezowanych cech. Proces selekcji cech można zrobić dokładniej używając innych metod niż na razie na logike.

### Zawodnicy z pola i bramkarze

Projekt wykorzystuje dwa osobne pipeline'y danych:

- **Outfield players** — osobny zestaw cech, oczyszczony plik danych i artefakty modelowe.
- **Goalkeepers** — osobny zestaw cech bramkarskich, osobny plik danych i osobne artefakty modelowe.

Takie rozdzielenie ogranicza mieszanie cech o zupełnie innym znaczeniu statystycznym i lepiej odpowiada strukturze danych piłkarskich.


### Cechy zachowane (Sygnał)

Dla zawodników z pola wykorzystywane jest 17 atrybutów budujących profil zawodnika, dzielących się na 3 kategorie:
* **Ofensywa:** np. oczekiwane gole bez karnych (npxG), oczekiwane asysty (xAG), akcje kreujące strzał (SCA).
* **Posiadanie / Dystrybucja:** np. podania progresywne (PrgP), progresywne prowadzenie piłki (PrgC), skuteczność podań (Cmp%).
* **Defensywa:** np. wygrane pojedynki główkowe (Won%), odbiory (Tkl), przechwyty (Int), odzyskane piłki (Recov).

Zostawiono również kolumny metadanych (Imię, Wiek, Pozycja, Liga) na potrzeby filtrowania w interfejsie.

Dla bramkarzy stosowany jest osobny zestaw cech, obejmujący między innymi obrony, strzały celne przeciwko, wskaźniki PSxG, zatrzymane dośrodkowania i działania poza polem karnym.


### Cechy usunięte
* **Zdarzenia losowe i wysoce sytuacyjne:** Wykluczono czerwone kartki, błędy prowadzące do goli czy rzuty rożne, gdyż nie budują one stałego profilu motoryczno-technicznego gracza.
* **Statystyki bramkarskie:** Całkowicie wykluczono kolumny przeznaczone dla bramkarzy (np. PSxG, obrony), aby nie zaburzać przestrzeni wektorowej zawodników z pola. -- Dla bramkarzy można zrobić coś osobno - albo przetestować czy ich dane mają wgl wpływ na aktualny wybór zawodników. 

### Utworzone zmienne (Przeliczanie "Per 90")
Wszystkie surowe wartości absolutne (np. łączna liczba podań w sezonie) zostały przeliczone na 90 minut gry (np. `PrgP_per90`). Podzielono wartości absolutne przez liczbę rozegranych 90 minut meczów (kolumna `90s` - nie muszą to być ciągłe rozegrane 90 minut). Ustawiono próg odcięcia na poziomie 900 rozegranych minut, aby odfiltrować mniej istotnych zawodników - Z progiem można poeksperymentować.

---

## 4. Wykorzystane Algorytmy
* **k-NN (k-Nearest Neighbors):** Do wyszukiwania zawodników o profilu statystycznym najbardziej zbliżonym do wybranego gracza referencyjnego (Można poeksperymentować z parametrami pewnie).
* **TOPSIS (Technique for Order of Preference by Similarity to Ideal Solution):** Do budowania spersonalizowanych rankingów na podstawie wag zdefiniowanych przez użytkownika.
* **Isolation Forest:** Model detekcji anomalii służący do identyfikacji graczy o unikalnych, nietypowych profilach - Nie testowałem jak poprawnie działa i czy wyniki mają sens "na logike".

---


## 5. Wartości z Transfermarkt

Aplikacja pozwala pobierać market value dla wybranych zawodników lub dla całej aktualnie wyświetlanej tabeli wyników.
Robione jest to aktualnie na rządanie aby uniknąć sytuacji zablokowania dostępu do strony Transfermarkt

---