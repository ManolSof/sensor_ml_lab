# Sensor ML Lab

Πρώτη έκδοση της εφαρμογής για τη διπλωματική εργασία με θέμα την επίδραση των χαρακτηριστικών των αισθητήρων και των ηλεκτρονικών κυκλωμάτων μέτρησης στην απόδοση αλγορίθμων μηχανικής μάθησης.

## Τι κάνει αυτή η έκδοση

- Φορτώνει δεδομένα αισθητήρων από CSV (είτε με ανέβασμα είτε από τον φάκελο `data/`).
- Προσθέτει λευκό γκαουσιανό θόρυβο (AWGN) με βάση το SNR σε dB.
- Προσομοιώνει κβάντιση ADC ανάλυσης 2 έως 16 bits.
- Εμφανίζει διάγραμμα σύγκρισης του σήματος πριν και μετά την τροποποίηση.
- Συγκρίνει KNN και Random Forest στα αρχικά και στα τροποποιημένα δεδομένα (Accuracy και weighted F1-score), είτε μόνο στο Test set είτε και στο Train set.

## Datasets (στον φάκελο `data/`)

1. **Room Occupancy Estimation** (UCI #864): https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation  
   Target: `Room_Occupancy_Count` (χωρίς `Date`, `Time`, `S6_PIR`, `S7_PIR`).
2. **MultimodalGasData** (Mendeley): https://data.mendeley.com/datasets/zkwgkjkjn9/2  
   Target: `Gas` (χωρίς `Serial Number` και τη στήλη εικόνας).
3. **Accelerometer Gyro Mobile Phone** (UCI #755): https://archive.ics.uci.edu/dataset/755/accelerometer+gyro+mobile+phone+dataset  
   Target: `Activity` (χωρίς `timestamp`).

## Δομή έργου

- `app.py`: διεπαφή Streamlit
- `src/sensor_sim.py`: θόρυβος AWGN και κβάντιση ADC
- `src/ml_engine.py`: διαχωρισμός Train/Test, KNN και Random Forest
- `data/`: τα 3 αρχεία CSV
- `requirements.txt`: απαιτούμενες βιβλιοθήκες

## Εκτέλεση τοπικά

```bash
pip install -r requirements.txt
streamlit run app.py